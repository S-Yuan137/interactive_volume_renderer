"""Public bake and standalone packaging operations."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ._geometry import Evolution
from ._lines import TrackingConfig, streamline_manifest_entry, track_streamlines, write_streamline_json
from .inputs import Series, integers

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


def bake(series: Series, output: str | Path, *, backend: str = "cpu", workers: int | None = None,
         quality: str = "medium", line_count: int = 12, fps: int = 30, sparse: bool = True,
         log_density: bool = True, density_range: tuple[float, float] | None = None) -> Path:
    """Generate a self-contained hosted bundle in a new directory.

    Input subcubes stay on their native grid. Temporary disk use is approximately
    four bytes per evolution voxel per frame, plus staging and encoder assets.
    Returns the generated index.html path.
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
    output.parent.mkdir(parents=True, exist_ok=True)
    speed, preintegration, samples = QUALITY[quality]
    with tempfile.TemporaryDirectory(prefix=".ivr-", dir=output.parent) as temporary:
        work = Path(temporary)
        density_directory = work / "density"
        density_directory.mkdir()
        staged = work / "bundle"
        staged.mkdir()
        maximum = 0.0
        for index, frame in enumerate(evolution.frames):
            canvas = evolution.density(frame)
            maximum = max(maximum, float(canvas.max()))
            np.save(density_directory / f"{index}.npy", canvas, allow_pickle=False)
            del canvas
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
        result = track_streamlines(evolution.frames, source_dimensions=evolution.dimensions,
                                   canvas_origin=evolution.origin, config=tracking,
                                   source_loader=evolution.load_fields)
        if any(frame.components for frame in evolution.frames):
            result, coverage = supplement_branches(result, evolution.frames, evolution.load_fields)
            config["branch_coverage"] = coverage
        payload = write_streamline_json(staged / "streamlines.json", result, magnetic_units=series.magnetic_units)
        config.update(streamlines=streamline_manifest_entry("streamlines.json", payload),
                      scalar_units=series.density_units, canvas_origin=evolution.origin.tolist(),
                      periodic_shape=list(series.periodic_shape) if series.periodic_shape is not None else None,
                      views=[{"id": "evolution", "label": "evolution", "density_preset": "onion_shells",
                              "first_frame": 0, "frame_count": len(frames),
                              "source_cell_bounds": payload["canvas_cell_bounds"]}])
        (staged / "volume_config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in ("index.html", "favicon.svg"):
            shutil.copyfile(WEB / name, staged / name)
        shutil.copytree(WEB / "vendor", staged / "vendor")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"bundle destination appeared during bake: {output}")
        staged.rename(output)
    return output / "index.html"


def pack(bundle: str | Path, output: str | Path, *, max_embed_mib: float = 256) -> Path:
    """Write a single offline HTML containing the viewer, data and Three.js."""
    from ._pack import _PINNED_RESOURCES, build_standalone_html
    import hashlib

    bundle, output = Path(bundle).resolve(), Path(output).absolute()
    if output.suffix.lower() != ".html" or output.exists() or output.is_symlink():
        raise ValueError("choose a new output file ending in .html")
    if not math.isfinite(max_embed_mib) or max_embed_mib <= 0:
        raise ValueError("max_embed_mib must be finite and positive")
    modules = {}
    for name, (url, digest) in _PINNED_RESOURCES.items():
        data = (WEB / "vendor" / url.rsplit("/", 1)[1]).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"bundled Three.js resource failed integrity check: {name}")
        modules[name] = data
    license_text = modules.pop("license").decode("utf-8")
    html, _ = build_standalone_html(index_path=bundle / "index.html", config_path=bundle / "volume_config.json",
                                   maximum_embed_bytes=int(max_embed_mib * 1024**2), javascript_modules=modules,
                                   javascript_license=license_text)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ivr-pack-", dir=output.parent) as temporary:
        staged = Path(temporary) / "standalone.html"
        staged.write_text(html, encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staged.rename(output)
    return output
