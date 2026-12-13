"""Public bake and standalone packaging operations."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ._cache import ArtifactCache
from ._geometry import Evolution
from ._lines import TrackingConfig, streamline_manifest_entry, track_streamlines, write_streamline_json
from .inputs import Series, integers
from .ppv import PPVCube

WEB = Path(__file__).parent / "web"
QUALITY = {"medium": (2, 32, 0.9), "high": (0, 64, 1.1)}


class _DensityFrames(Sequence):
    """Reopen staged density as memory maps without keeping the whole series in RAM."""

    def __init__(self, directory, count):
        self.directory = directory
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        return np.load(self.directory / f"{index}.npy", mmap_mode="r", allow_pickle=False)


class _PPVResolutionFrames(Sequence):
    """Render the same PPV cube at several spectral bin widths."""

    def __init__(self, cube: PPVCube, widths_kms: Sequence[float], base_bin_width_kms: float,
                 native_resolution_kms: float | None = None,
                 bin_counts: Sequence[int] | None = None):
        self.cube = cube
        self.widths_kms = tuple(widths_kms)
        self.base_bin_width_kms = base_bin_width_kms
        self.native_resolution_kms = native_resolution_kms
        self.bin_counts = None if bin_counts is None else tuple(bin_counts)

    def __len__(self):
        return len(self.widths_kms)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        width_kms = self.widths_kms[index]
        bins_per_group = max(1, round(width_kms / self.base_bin_width_kms))
        intensity = self.cube.intensity
        if self.cube.source_kind == "observed":
            observation = self.cube.observation or {}
            native_resolution = self.native_resolution_kms or observation.get("instrumental_resolution_fwhm_kms")
            native_resolution = float(native_resolution or self.base_bin_width_kms)
            target_sigma = width_kms / 2.354820045
            native_sigma = native_resolution / 2.354820045
            rebin_sigma = width_kms / math.sqrt(12.0)
            additional_sigma = math.sqrt(max(target_sigma**2 - native_sigma**2 - rebin_sigma**2, 0.0))
            sigma_channels = additional_sigma / self.base_bin_width_kms
            valid = self.cube.valid_mask
            weights = np.ones(intensity.shape, dtype=np.float32) if valid is None else valid.astype(np.float32)
            if sigma_channels > 1e-6:
                numerator = gaussian_filter1d(
                    intensity * weights, sigma_channels, axis=2, mode="nearest", truncate=4.0,
                )
                weights = gaussian_filter1d(
                    weights, sigma_channels, axis=2, mode="nearest", truncate=4.0,
                )
                intensity = np.divide(
                    numerator, weights, out=np.zeros_like(numerator), where=weights > 1e-6,
                )
            target_count = self.bin_counts[index] if self.bin_counts is not None else math.ceil(
                intensity.shape[2] / bins_per_group
            )
            input_count = intensity.shape[2]
            source_edges = np.arange(input_count + 1, dtype=np.float64) - 0.5
            target_edges = np.linspace(-0.5, input_count - 0.5, target_count + 1)
            coarse = np.zeros((*intensity.shape[:2], target_count), dtype=np.float32)
            for target_index in range(target_count):
                left, right = target_edges[target_index:target_index + 2]
                overlap = np.maximum(
                    0.0,
                    np.minimum(source_edges[1:], right) - np.maximum(source_edges[:-1], left),
                )
                weighted_overlap = weights * overlap.astype(np.float32)[None, None, :]
                denominator = weighted_overlap.sum(axis=2)
                numerator = (intensity * weighted_overlap).sum(axis=2)
                if self.cube.bin_quantity == "integrated":
                    coarse[:, :, target_index] = np.where(
                        denominator > 1e-6, numerator, 0.0,
                    )
                else:
                    coarse[:, :, target_index] = np.divide(
                        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-6,
                    )
            source_centers = np.arange(input_count, dtype=np.float64)
            assignments = np.searchsorted(target_edges[1:], source_centers, side="right")
            assignments = np.minimum(assignments, target_count - 1)
            if self.cube.bin_quantity == "integrated":
                coarse /= np.diff(target_edges).astype(np.float32)[None, None, :]
            return coarse[:, :, assignments]
        binned = np.empty(intensity.shape, dtype=np.float32)
        for start in range(0, intensity.shape[2], bins_per_group):
            stop = min(start + bins_per_group, intensity.shape[2])
            values = intensity[:, :, start:stop]
            reduced = values.mean(axis=2, dtype=np.float64)
            binned[:, :, start:stop] = reduced[:, :, None]
        return binned


def _resample_ppv_grid(cube: PPVCube, bin_width_kms: float = 0.02) -> PPVCube:
    """Resample a spectrum onto the common PPV bin grid for playback variants."""
    old_count = cube.intensity.shape[2]
    velocity_extent = (old_count - 1) * cube.bin_width_kms
    target_count = max(2, int(math.ceil(velocity_extent / bin_width_kms)) + 1)
    resampled = np.empty((*cube.intensity.shape[:2], target_count), dtype=np.float32)
    source_quantity_scale = 1.0 / cube.bin_width_kms if cube.bin_quantity == "integrated" else 1.0
    target_quantity_scale = bin_width_kms if cube.bin_quantity == "integrated" else 1.0
    source_intensity = cube.intensity * source_quantity_scale
    source_positions = np.arange(target_count, dtype=np.float64) * (bin_width_kms / cube.bin_width_kms)
    source_positions = np.minimum(source_positions, old_count - 1)
    lower = np.floor(source_positions).astype(np.intp)
    upper = np.minimum(lower + 1, old_count - 1)
    fraction = (source_positions - lower).astype(np.float32)
    for target_index, (lower_index, upper_index, blend) in enumerate(zip(lower, upper, fraction)):
        lower_plane = source_intensity[:, :, lower_index]
        upper_plane = source_intensity[:, :, upper_index]
        resampled[:, :, target_index] = (
            lower_plane + (upper_plane - lower_plane) * blend
        ) * target_quantity_scale
    return PPVCube(
        resampled,
        cube.v_start_kms,
        bin_width_kms,
        cube.scalar_units,
        cube.bin_quantity,
        cube.systemic_velocity_kms,
        cube.source_kind,
        cube.observation,
        None,
    )


def bake(series: Series, output: str | Path, *, backend: str = "cpu", workers: int | None = None,
         quality: str = "medium", line_count: int = 12, fps: int = 30, sparse: bool = True,
         log_density: bool = True, density_range: tuple[float, float] | None = None,
         cache_dir: str | Path = ".ivr-cache", force_recompute: bool = False) -> Path:
    """Generate a data bundle in a new directory.

    Input subcubes stay on their native grid. Temporary disk use is approximately
    four bytes per evolution voxel per frame, plus staging and encoder assets.
    Returns the generated data-bundle directory. ``ivr serve`` supplies the
    separately packaged viewer assets when serving that directory.
    """
    from ._bake import bake_volume_frames
    from ._coverage import supplement_branches

    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new bundle directory: {output}")
    if backend not in ("cpu", "cuda") or quality not in QUALITY:
        raise ValueError("backend must be cpu or cuda and quality must be medium or high")
    if workers is not None and (backend != "cpu" or integers((workers,), "workers", 1)[0] < 1):
        raise ValueError("workers must be a positive integer and requires the CPU backend")
    line_count, = integers((line_count,), "line_count", 1)
    fps, = integers((fps,), "fps", 1)
    tracking = TrackingConfig(threshold=0, line_count=line_count,
                              velocity_to_pc_per_myr=float(series.velocity_to_pc_per_myr))
    tracking.validate()
    if fps < 1:
        raise ValueError("fps must be positive")
    for unit in (series.density_units, series.magnetic_units):
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("density_units and magnetic_units must be nonempty strings")
    if density_range is not None:
        low, high = map(float, density_range)
        if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high):
            raise ValueError("density_range must be finite, nonnegative and increasing")
        density_range = (low, high)

    evolution = Evolution(series)
    cache = ArtifactCache(cache_dir)
    cache_key = cache.make_key("mhd-preprocess-v2", [evolution.content_fingerprint], {
        "spacing_pc": evolution.spacing,
        "periodic_shape": series.periodic_shape,
        "line_count": line_count,
        "velocity_to_pc_per_myr": float(series.velocity_to_pc_per_myr),
        "magnetic_units": series.magnetic_units,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    speed, preintegration, samples = QUALITY[quality]
    with tempfile.TemporaryDirectory(prefix=".ivr-", dir=output.parent) as temporary:
        work = Path(temporary)
        density_directory = work / "density"
        staged = work / "bundle"
        staged.mkdir()
        required_cache_files = [*(f"density/{index}.npy" for index in range(len(evolution.frames))),
                                "streamlines.json", "preprocess.json"]
        with cache.lock(cache_key):
            cache_hit = not force_recompute and cache.restore(cache_key, work, required_cache_files)
            if cache_hit:
                preprocess = json.loads((work / "preprocess.json").read_text(encoding="utf-8"))
            else:
                density_directory.mkdir()
                maximum = 0.0
                for index, frame in enumerate(evolution.frames):
                    canvas = evolution.density(frame)
                    maximum = max(maximum, float(canvas.max()))
                    np.save(density_directory / f"{index}.npy", canvas, allow_pickle=False)
                    del canvas
                result = track_streamlines(evolution.frames, source_dimensions=evolution.dimensions,
                                           canvas_origin=evolution.origin, config=tracking,
                                           source_loader=evolution.load_fields)
                coverage = None
                if any(frame.components for frame in evolution.frames):
                    result, coverage = supplement_branches(result, evolution.frames, evolution.load_fields)
                payload = write_streamline_json(work / "streamlines.json", result,
                                                magnetic_units=series.magnetic_units)
                preprocess = {
                    "maximum_density": maximum,
                    "streamline_entry": streamline_manifest_entry("streamlines.json", payload),
                    "branch_coverage": coverage,
                    "canvas_cell_bounds": payload["canvas_cell_bounds"],
                }
                (work / "preprocess.json").write_text(
                    json.dumps(preprocess, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                cache.publish(cache_key, work, required_cache_files)

        maximum = float(preprocess["maximum_density"])
        frames = _DensityFrames(density_directory, len(evolution.frames))
        clim = density_range if density_range is not None else (0.0, maximum or 1.0)
        has_visible_density = maximum > clim[0]
        config = bake_volume_frames(
            frames, output=staged / "density.webm", config_output=staged / "volume_config.json",
            transfer_output=staged / "transfer.png", preintegrated_output=staged / "transfer_preintegrated.png",
            indirection_output=staged / "brick_indirection.png", cmap="turbo", clim=clim,
            log_scale=log_density, spacing=(evolution.spacing,) * 3, backend=backend, workers=workers,
            fps=fps, gutter=1, sparse_bricks=sparse and has_visible_density, auto_crop=has_visible_density,
            shadow_steps=0, lossless=True, encoder_speed=speed, preintegration_samples=preintegration,
            samples_per_voxel=samples,
        )
        shutil.copy2(work / "streamlines.json", staged / "streamlines.json")
        if preprocess["branch_coverage"] is not None:
            config["branch_coverage"] = preprocess["branch_coverage"]
        config.update(streamlines=preprocess["streamline_entry"],
                      scalar_units=series.density_units, canvas_origin=evolution.origin.tolist(),
                      periodic_shape=list(series.periodic_shape) if series.periodic_shape is not None else None,
                      views=[{"id": "evolution", "label": "evolution", "density_preset": "onion_shells",
                              "first_frame": 0, "frame_count": len(frames),
                              "source_cell_bounds": preprocess["canvas_cell_bounds"]}])
        (staged / "volume_config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"bundle destination appeared during bake: {output}")
        staged.rename(output)
    return output


def bake_ppv(cube: PPVCube, output: str | Path, *, backend: str = "cpu", workers: int | None = None,
             quality: str = "medium", bin_widths_kms: Sequence[float] | None = None,
             fps: int = 30, scalar_range: tuple[float, float] | None = None,
             log_intensity: bool = False, cache_dir: str | Path = ".ivr-cache",
             force_recompute: bool = False, native_resolution_kms: float | None = None) -> Path:
    """Bake one ``(X, Y, V)`` PPV cube into data assets with selectable spectral bin widths."""
    from ._bake import bake_volume_frames, validate_frames

    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new bundle directory: {output}")
    if backend not in ("cpu", "cuda") or quality not in QUALITY:
        raise ValueError("backend must be cpu or cuda and quality must be medium or high")
    if workers is not None and (backend != "cpu" or integers((workers,), "workers", 1)[0] < 1):
        raise ValueError("workers must be a positive integer and requires the CPU backend")
    fps, = integers((fps,), "fps", 1)
    if fps < 1:
        raise ValueError("fps must be positive")
    if not isinstance(cube, PPVCube):
        raise TypeError("cube must be a PPVCube")
    source_bin_count = cube.intensity.shape[2]
    source_bin_width_kms = cube.bin_width_kms
    base_bin_width_kms = cube.bin_width_kms if cube.source_kind == "observed" else 0.02
    if cube.source_kind != "observed":
        cube = _resample_ppv_grid(cube, base_bin_width_kms)
    if native_resolution_kms is not None:
        native_resolution_kms = float(native_resolution_kms)
        if not math.isfinite(native_resolution_kms) or native_resolution_kms <= 0:
            raise ValueError("native_resolution_kms must be finite and positive")
    native_resolution = native_resolution_kms
    if native_resolution is None and cube.observation:
        native_resolution = cube.observation.get("instrumental_resolution_fwhm_kms")
    if cube.source_kind == "observed":
        native_resolution = float(native_resolution or base_bin_width_kms)
        total_spectral_extent = source_bin_count * base_bin_width_kms
        maximum_native_bin_count = min(
            source_bin_count,
            math.floor(total_spectral_extent / native_resolution + 1e-9),
        )
        if maximum_native_bin_count < 2:
            raise ValueError(
                "native spectral resolution is too coarse for this velocity window to contain two output bins"
            )
        observed_bin_counts = tuple(range(maximum_native_bin_count, 2, -1)) or (maximum_native_bin_count,)
        widths = tuple(total_spectral_extent / count for count in observed_bin_counts)
        minimum_group = 1
        source_resolution_assumption = (
            "native spectral FWHM supplied by the user"
            if native_resolution_kms is not None
            else "header native spectral FWHM"
            if cube.observation and cube.observation.get("instrumental_resolution_fwhm_kms") is not None
            else "channel spacing used as a conservative minimum-resolution assumption"
        )
    else:
        minimum_group = 1
        source_resolution_assumption = "MHD conversion bin width"
        observed_bin_counts = None
    bin_count = cube.intensity.shape[2]
    if cube.source_kind == "observed" and bin_widths_kms is not None:
        raise ValueError("custom bin widths are not supported for observed cubes because they require explicit overlap regridding")
    if cube.source_kind != "observed" and bin_widths_kms is None:
        maximum_width_steps = max(1, math.ceil(bin_count / 3))
        widths = tuple(step * base_bin_width_kms for step in range(minimum_group, maximum_width_steps + 1))
        if not widths:
            widths = (minimum_group * base_bin_width_kms,)
    elif cube.source_kind != "observed":
        raw_widths = tuple(float(width) for width in bin_widths_kms)
        minimum_bin_width = minimum_group * base_bin_width_kms
        if not raw_widths or any(not math.isfinite(width) or width < minimum_bin_width for width in raw_widths):
            raise ValueError(f"bin_widths_kms must contain finite widths of at least {minimum_bin_width} km/s")
        widths = tuple(sorted(set(raw_widths)))
        if not math.isclose(widths[0], minimum_bin_width, rel_tol=0, abs_tol=1e-9):
            widths = (minimum_bin_width, *widths)
        if any(not math.isclose(width / base_bin_width_kms, round(width / base_bin_width_kms), abs_tol=1e-8)
               for width in widths):
            raise ValueError(f"bin widths must be multiples of {base_bin_width_kms} km/s")

    cache = ArtifactCache(cache_dir)
    fingerprint_arrays = [("intensity", np.ascontiguousarray(cube.intensity))]
    if cube.valid_mask is not None:
        fingerprint_arrays.append(("valid_mask", np.ascontiguousarray(cube.valid_mask)))
    source_fingerprint = cache.fingerprint_arrays(
        fingerprint_arrays,
        {"v_start_kms": cube.v_start_kms, "bin_width_kms": cube.bin_width_kms, "scalar_units": cube.scalar_units,
         "bin_quantity": cube.bin_quantity, "systemic_velocity_kms": cube.systemic_velocity_kms,
         "source_kind": cube.source_kind, "observation": cube.observation},
    )
    cache_key = cache.make_key("ppv-resolution-frames-v3", [source_fingerprint],
                {"widths_kms": widths, "base_bin_width_kms": base_bin_width_kms,
                 "native_resolution_kms": native_resolution,
                 "source_kind": cube.source_kind})
    required_cache_files = [f"frames/{index}.npy" for index in range(len(widths))]
    with cache.lock(cache_key):
        entry = None if force_recompute else cache.valid_entry(cache_key, required_cache_files)
        if entry is None:
            with tempfile.TemporaryDirectory(prefix=".ivr-ppv-cache-", dir=cache.root) as temporary:
                frame_directory = Path(temporary) / "frames"
                frame_directory.mkdir()
                source_frames = _PPVResolutionFrames(
                    cube, widths, base_bin_width_kms, native_resolution, observed_bin_counts,
                )
                for index, frame in enumerate(source_frames):
                    np.save(frame_directory / f"{index}.npy", frame, allow_pickle=False)
                    del frame
                cache.publish(cache_key, temporary, required_cache_files)
            entry = cache.valid_entry(cache_key, required_cache_files)
        if entry is None:
            raise RuntimeError("PPV intermediate cache could not be validated after writing")

    frames = _DensityFrames(entry / "frames", len(widths))
    x_size, y_size, v_size, data_min, data_max = validate_frames(frames)
    if scalar_range is None:
        scalar_range = (data_min, data_max)
        if data_max <= data_min:
            if data_min == 0:
                scalar_range = (0.0, 1.0)
            else:
                margin = max(abs(data_min) * 1e-6, 1e-6)
                scalar_range = (data_min - margin, data_max + margin)
    else:
        low, high = map(float, scalar_range)
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("scalar_range must be finite and increasing")
        scalar_range = (low, high)

    output.parent.mkdir(parents=True, exist_ok=True)
    speed, preintegration, samples = QUALITY[quality]
    with tempfile.TemporaryDirectory(prefix=".ivr-ppv-", dir=output.parent) as temporary:
        work = Path(temporary)
        staged = work / "bundle"
        staged.mkdir()
        config = bake_volume_frames(
            frames, output=None, frame_images_directory=staged / "frames",
            config_output=staged / "volume_config.json",
            transfer_output=staged / "transfer.png", preintegrated_output=staged / "transfer_preintegrated.png",
            cmap="turbo", clim=scalar_range, log_scale=log_intensity, scalar_name="intensity",
            spacing=(1.0, 1.0, 1.0), backend=backend, workers=workers, fps=fps,
            gutter=1, sparse_bricks=False, auto_crop=False, shadow_steps=0,
            lossless=True, encoder_speed=speed, preintegration_samples=preintegration,
            samples_per_voxel=samples, keyframe_interval=1,
        )
        config.update(
            schema_version=7,
            scalar_units=cube.scalar_units,
            canvas_origin=[0, 0, 0],
            periodic_shape=None,
            ppv={
                "axis": "Z",
                "axis_order": "XYV",
                "source_kind": cube.source_kind,
                "velocity_start_kms": cube.v_start_kms,
                "systemic_velocity_kms": cube.systemic_velocity_kms,
                "display_grid_bin_width_kms": base_bin_width_kms,
                "input_bin_width_kms": source_bin_width_kms,
                "input_bin_count": source_bin_count,
                "bin_width_kms": base_bin_width_kms,
                "bin_quantity": cube.bin_quantity,
                "bin_count": v_size,
                "bin_widths_kms": list(widths),
                "bin_counts": list(observed_bin_counts) if observed_bin_counts is not None else [
                    int(math.ceil(v_size / max(1, round(width / base_bin_width_kms)))) for width in widths
                ],
                "resolution_floor_kms": (
                    min(widths) if observed_bin_counts is not None else minimum_group * base_bin_width_kms
                ),
                "effective_native_resolution_fwhm_kms": native_resolution,
                "resolution_floor_assumption": source_resolution_assumption,
                "observation": cube.observation,
                "thermal_model": "gaussian",
                "thermal_sigma_formula": "sqrt(k_B*T/m)",
                "default_temperature_k": 0.0,
                "default_emitter": "12CO",
                "default_molecular_mass_amu": 27.994915,
            },
            views=[{
                "id": "ppv",
                "label": "PPV cube",
                "density_preset": "linear",
                "first_frame": 0,
                "frame_count": len(widths),
                "source_cell_bounds": [[-0.5, -0.5, -0.5], [x_size - 0.5, y_size - 0.5, v_size - 0.5]],
            }],
        )
        (staged / "volume_config.json").write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"bundle destination appeared during bake: {output}")
        staged.rename(output)
    return output


def _offline_modules() -> tuple[dict[str, bytes], str]:
    import hashlib
    from ._pack import _PINNED_RESOURCES

    modules = {}
    for name, (url, digest) in _PINNED_RESOURCES.items():
        # Windows checkouts predating .gitattributes may still use CRLF.
        data = (WEB / "vendor" / url.rsplit("/", 1)[1]).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"bundled Three.js resource failed integrity check: {name}")
        modules[name] = data
    license_text = modules.pop("license").decode("utf-8")
    return modules, license_text


def _html_destination(output: str | Path) -> Path:
    output = Path(output).absolute()
    if output.suffix.lower() != ".html" or output.exists() or output.is_symlink():
        raise ValueError("choose a new output file ending in .html")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def build_fits_viewer(
    output: str | Path = "fits-viewer.html",
    *,
    example_fits: str | Path | None = None,
    example_settings: str | Path | None = None,
) -> Path:
    """Build an offline FITS app with an optional embedded example."""
    from ._pack import fits_viewer_html

    if example_settings is not None and example_fits is None:
        raise ValueError("example_settings requires example_fits")
    fits_path = Path(example_fits) if example_fits is not None else None
    settings_path = Path(example_settings) if example_settings is not None else None
    output = _html_destination(output)
    modules, license_text = _offline_modules()
    with tempfile.TemporaryDirectory(prefix=".ivr-fits-") as temporary:
        html = fits_viewer_html(WEB, modules, license_text, Path(temporary),
                                example_fits=fits_path, example_settings=settings_path)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)
    return output


def pack(bundle: str | Path, output: str | Path, *, max_embed_mib: float = 256) -> Path:
    """Write a single offline HTML containing the viewer, data and Three.js."""
    from ._pack import build_standalone_html

    bundle, output = Path(bundle).resolve(), _html_destination(output)
    if not math.isfinite(max_embed_mib) or max_embed_mib <= 0:
        raise ValueError("max_embed_mib must be finite and positive")
    modules, license_text = _offline_modules()
    html, _ = build_standalone_html(index_path=WEB / "index.html", config_path=bundle / "volume_config.json",
                                   maximum_embed_bytes=int(max_embed_mib * 1024**2), javascript_modules=modules,
                                   javascript_license=license_text)
    with tempfile.TemporaryDirectory(prefix=".ivr-pack-", dir=output.parent) as temporary:
        staged = Path(temporary) / "standalone.html"
        staged.write_text(html, encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return output
