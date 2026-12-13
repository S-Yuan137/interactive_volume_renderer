"""Input and conversion helpers for position-position-velocity cubes."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PPVCube:
    """A single PPV cube in XYZ order, with velocity as the third axis.

    ``v_start_kms`` is the velocity coordinate of bin zero and
    ``bin_width_kms`` is the positive spacing between bin coordinates.
    """

    intensity: np.ndarray
    v_start_kms: float
    bin_width_kms: float
    scalar_units: str = "input units"
    bin_quantity: str = "per_bin"
    systemic_velocity_kms: float = 0.0
    source_kind: str = "observed"
    observation: dict[str, Any] | None = None
    valid_mask: np.ndarray | None = None

    def __post_init__(self):
        intensity = np.asarray(self.intensity)
        if intensity.ndim != 3 or any(size < 1 for size in intensity.shape):
            raise ValueError("intensity must be a nonempty three-dimensional XYZ array")
        if intensity.dtype.kind not in "buif":
            raise ValueError("intensity must contain real numeric values")
        with np.errstate(over="ignore", invalid="ignore"):
            intensity = intensity.astype(np.float32, copy=False)
        if not np.isfinite(intensity).all():
            raise ValueError("intensity must contain only finite values")

        v_start = _finite_scalar(self.v_start_kms, "v_start_kms")
        bin_width = _finite_scalar(self.bin_width_kms, "bin_width_kms")
        systemic_velocity = _finite_scalar(self.systemic_velocity_kms, "systemic_velocity_kms")
        if bin_width <= 0:
            raise ValueError("bin_width_kms must be finite and positive")
        if not isinstance(self.scalar_units, str) or not self.scalar_units.strip():
            raise ValueError("scalar_units must be a nonempty string")
        if self.bin_quantity not in {"per_bin", "integrated"}:
            raise ValueError("bin_quantity must be 'per_bin' or 'integrated'")
        if self.source_kind not in {"observed", "mhd"}:
            raise ValueError("source_kind must be 'observed' or 'mhd'")
        valid_mask = self.valid_mask
        if valid_mask is not None:
            valid_mask = np.asarray(valid_mask)
            if valid_mask.shape != intensity.shape:
                raise ValueError("valid_mask must have the same XYZ shape as intensity")
            if valid_mask.dtype.kind not in "buif" or not np.isfinite(valid_mask).all():
                raise ValueError("valid_mask must contain only finite boolean or 0/1 values")
            if not np.logical_or(valid_mask == 0, valid_mask == 1).all():
                raise ValueError("valid_mask must contain only True/False or 0/1")
            valid_mask = valid_mask.astype(bool, copy=False)
        observation = None if self.observation is None else dict(self.observation)
        if observation is not None:
            try:
                json.dumps(observation, allow_nan=False)
            except (TypeError, ValueError) as error:
                raise ValueError("observation metadata must be finite and JSON serializable") from error
        object.__setattr__(self, "intensity", intensity)
        object.__setattr__(self, "v_start_kms", v_start)
        object.__setattr__(self, "bin_width_kms", bin_width)
        object.__setattr__(self, "systemic_velocity_kms", systemic_velocity)
        object.__setattr__(self, "valid_mask", valid_mask)
        object.__setattr__(self, "observation", observation)


def _finite_scalar(value, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite scalar")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite scalar") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite scalar")
    return result


def load_ppv_npz(path: str | Path, *, source_kind: str = "observed") -> PPVCube:
    """Load ``intensity`` and velocity-axis metadata from an NPZ file."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = ("intensity", "v_start_kms", "bin_width_kms")
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise ValueError(f"{path}: missing required PPV arrays/scalars: {', '.join(missing)}")
        intensity = archive["intensity"]
        metadata = {}
        for name in ("v_start_kms", "bin_width_kms"):
            value = np.asarray(archive[name])
            if value.ndim != 0:
                raise ValueError(f"{path}: {name} must be a scalar")
            metadata[name] = _finite_scalar(value.item(), name)
        if "scalar_units" in archive.files:
            unit_value = np.asarray(archive["scalar_units"])
            if unit_value.ndim != 0:
                raise ValueError(f"{path}: scalar_units must be a scalar string")
            metadata["scalar_units"] = str(unit_value.item())
        if "bin_quantity" in archive.files:
            quantity_value = np.asarray(archive["bin_quantity"])
            if quantity_value.ndim != 0:
                raise ValueError(f"{path}: bin_quantity must be a scalar string")
            metadata["bin_quantity"] = str(quantity_value.item())
        if "systemic_velocity_kms" in archive.files:
            systemic_value = np.asarray(archive["systemic_velocity_kms"])
            if systemic_value.ndim != 0:
                raise ValueError(f"{path}: systemic_velocity_kms must be a scalar")
            metadata["systemic_velocity_kms"] = _finite_scalar(systemic_value.item(), "systemic_velocity_kms")
        if "valid_mask" in archive.files:
            metadata["valid_mask"] = archive["valid_mask"]
        if "observation_json" in archive.files:
            observation_value = np.asarray(archive["observation_json"])
            if observation_value.ndim != 0:
                raise ValueError(f"{path}: observation_json must be a scalar string")
            try:
                metadata["observation"] = json.loads(str(observation_value.item()))
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"{path}: observation_json must contain a JSON object") from error
        metadata["source_kind"] = source_kind
    return PPVCube(intensity=intensity, **metadata)


def _header_value(header, *names):
    for name in names:
        value = header.get(name)
        if value is not None:
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(numeric):
                return numeric
    return None


def load_ppv_fits(
    path: str | Path,
    hdu: int | str = 0,
    doppler_convention: str = "radio",
    systemic_velocity_kms: float | None = None,
) -> PPVCube:
    """Load a FITS observation cube and normalize its axes to increasing XYZ.

    FITS pixel axes 1 and 2 become the output X and Y axes in that order.
    The spectral axis becomes Z. A decreasing spectral axis is flipped so the
    returned velocity coordinate always increases with Z. FITS WCS must
    describe a separable, linear spectral coordinate with uniform velocity
    spacing. Unsupported axis coupling and nonlinear grids are rejected rather
    than approximated silently.

    Nonfinite or FITS-blank voxels are represented by zero intensity and a
    ``valid_mask``. Consumers that convolve spectra should use that mask to
    normalize the kernel near invalid samples.
    """
    try:
        from astropy import units as u
        from astropy.io import fits
        from astropy.wcs import WCS
    except ImportError as error:
        raise ImportError("FITS input requires Astropy. Install it with `python -m pip install astropy`.") from error

    source = Path(path)
    if doppler_convention not in {"radio", "optical", "relativistic"}:
        raise ValueError("doppler_convention must be radio, optical, or relativistic")
    try:
        with fits.open(source, memmap=False) as hdus:
            image_hdu = hdus[hdu]
            if image_hdu.data is None:
                raise ValueError(f"{source}: selected FITS HDU has no image data")
            data = np.asarray(image_hdu.data)
            header = image_hdu.header.copy()
    except (OSError, IndexError, KeyError) as error:
        raise ValueError(f"could not read FITS image {source} HDU {hdu!r}: {error}") from error

    if data.ndim != 3 or any(size < 1 for size in data.shape):
        raise ValueError(f"{source}: FITS image must be a nonempty three-dimensional cube")
    if data.dtype.kind not in "buif":
        raise ValueError(f"{source}: FITS image must contain real numeric values")

    wcs_header = header.copy()
    legacy_velref = _header_value(header, "VELREF")
    if legacy_velref == 0:
        # WCSLIB warns on the common GILDAS floating-point `VELREF=0` card.
        # Zero carries no legacy frame code, so the explicit CTYPE/CUNIT WCS
        # remains authoritative and the original input header stays untouched.
        wcs_header.remove("VELREF", ignore_missing=True)
    try:
        wcs = WCS(wcs_header, naxis=3)
    except Exception as error:
        raise ValueError(f"{source}: invalid FITS WCS: {error}") from error
    physical_types = list(wcs.world_axis_physical_types or ())
    spectral_world_axes = [
        index for index, physical_type in enumerate(physical_types)
        if physical_type is not None and physical_type.startswith(("spect.", "em."))
    ]
    if len(spectral_world_axes) != 1:
        raise ValueError(f"{source}: WCS must identify exactly one spectral world axis")
    spectral_world_axis = spectral_world_axes[0]
    correlation = np.asarray(wcs.axis_correlation_matrix, dtype=bool)
    if correlation.shape != (3, 3):
        raise ValueError(f"{source}: coupled or nonstandard FITS WCS axes are not supported")
    spectral_pixel_axes = np.flatnonzero(correlation[spectral_world_axis])
    if spectral_pixel_axes.size != 1:
        raise ValueError(f"{source}: spectral WCS axis must depend on exactly one FITS pixel axis")
    spectral_pixel_axis = int(spectral_pixel_axes[0])
    if np.count_nonzero(correlation[:, spectral_pixel_axis]) != 1:
        raise ValueError(f"{source}: spectral pixel axis is coupled to other world coordinates")
    numpy_axis_for_pixel = [data.ndim - 1 - pixel_axis for pixel_axis in range(3)]
    spectral_numpy_axis = numpy_axis_for_pixel[spectral_pixel_axis]
    spectral_length = data.shape[spectral_numpy_axis]

    try:
        spectral_wcs = wcs.sub(["spectral"])
        spectral_values = np.asarray(
            spectral_wcs.pixel_to_world_values(np.arange(spectral_length, dtype=np.float64)),
            dtype=np.float64,
        )
    except Exception as error:
        raise ValueError(f"{source}: could not isolate a linear spectral WCS axis: {error}") from error
    if spectral_values.shape != (spectral_length,) or not np.isfinite(spectral_values).all():
        raise ValueError(f"{source}: spectral WCS did not produce finite channel coordinates")

    ctype = str(header.get(f"CTYPE{spectral_pixel_axis + 1}", "")).strip().upper()
    cunit = spectral_wcs.world_axis_units[0] or str(header.get(f"CUNIT{spectral_pixel_axis + 1}", ""))
    try:
        spectral_unit = u.Unit(cunit)
    except Exception as error:
        raise ValueError(f"{source}: invalid spectral-axis unit {cunit!r}") from error

    rest_frequency_hz = _header_value(header, "RESTFRQ", "RESTFREQ")
    if spectral_unit.is_equivalent(u.m / u.s):
        velocity_values = (spectral_values * spectral_unit).to_value(u.km / u.s)
        coordinate_kind = "velocity"
    elif spectral_unit.is_equivalent(u.Hz):
        if rest_frequency_hz is None or rest_frequency_hz <= 0:
            raise ValueError(f"{source}: frequency axis requires a positive RESTFRQ or RESTFREQ")
        equivalency = {
            "radio": u.doppler_radio,
            "optical": u.doppler_optical,
            "relativistic": u.doppler_relativistic,
        }[doppler_convention](rest_frequency_hz * u.Hz)
        velocity_values = (spectral_values * spectral_unit).to_value(u.km / u.s, equivalencies=equivalency)
        coordinate_kind = "frequency"
    else:
        raise ValueError(f"{source}: spectral WCS unit {cunit!r} must describe velocity or frequency")

    if spectral_length < 2:
        raise ValueError(f"{source}: spectral axis must contain at least two bins")
    differences = np.diff(velocity_values)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError(f"{source}: spectral velocity coordinates must be strictly monotonic")
    bin_width_kms = float(np.median(np.abs(differences)))
    tolerance = max(bin_width_kms * 1e-5, 1e-10)
    if np.max(np.abs(np.abs(differences) - bin_width_kms)) > tolerance:
        raise ValueError(f"{source}: nonlinear or nonuniform spectral grids are not supported")
    if bin_width_kms <= 0 or not math.isfinite(bin_width_kms):
        raise ValueError(f"{source}: spectral bin spacing must be finite and positive")

    spatial_pixel_axes = [axis for axis in range(3) if axis != spectral_pixel_axis]
    output_axes = [numpy_axis_for_pixel[axis] for axis in spatial_pixel_axes]
    output_axes.append(spectral_numpy_axis)
    ordered_data = np.transpose(data, output_axes)
    velocity_start = float(velocity_values[0])
    if differences[0] < 0:
        ordered_data = np.flip(ordered_data, axis=2)
        velocity_start = float(velocity_values[-1])

    numeric_data = np.asarray(ordered_data, dtype=np.float64)
    valid_mask = np.isfinite(numeric_data)
    if not valid_mask.any():
        raise ValueError(f"{source}: FITS cube contains no finite samples")
    invalid_count = int(valid_mask.size - np.count_nonzero(valid_mask))
    safe_data = np.where(valid_mask, numeric_data, 0.0).astype(np.float32)

    beam = {
        key.lower(): value
        for key in ("BMAJ", "BMIN", "BPA")
        if (value := _header_value(header, key)) is not None
    }
    header_velocity_reference = _header_value(header, "VLSR", "VSYS")
    systemic = systemic_velocity_kms
    if systemic is None:
        systemic = header_velocity_reference if header_velocity_reference is not None else 0.0
    observation = {
        "source_format": "FITS",
        "fits_hdu": str(hdu),
        "line": str(header.get("LINE", "")).strip() or None,
        "brightness_unit": str(header.get("BUNIT", "")).strip() or None,
        "spectral_ctype": ctype or None,
        "spectral_coordinate_kind": coordinate_kind,
        "spectral_cunit": str(cunit),
        "spectral_frame": str(header.get("SPECSYS", "")).strip() or None,
        "rest_frequency_hz": rest_frequency_hz,
        "doppler_convention": doppler_convention if coordinate_kind == "frequency" else None,
        "beam_deg": beam or None,
        "channel_spacing_kms": bin_width_kms,
        "instrumental_resolution_fwhm_kms": None,
        "resolution_note": (
            "No instrumental spectral FWHM was identified in the FITS header. "
            "Channel spacing is a sampling interval, not a measured line-spread width. "
            "Use it as a conservative minimum display bin width unless the instrument response is supplied."
        ),
        "header_velocity_reference_kms": header_velocity_reference,
        "invalid_voxel_count": invalid_count,
    }
    bunit = str(header.get("BUNIT", "")).strip() or "input units"
    return PPVCube(
        intensity=safe_data,
        v_start_kms=velocity_start,
        bin_width_kms=bin_width_kms,
        scalar_units=bunit,
        bin_quantity="per_bin",
        systemic_velocity_kms=systemic,
        source_kind="observed",
        observation=observation,
        valid_mask=valid_mask if invalid_count else None,
    )


def _real_array(value, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a real numeric array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array.astype(np.float64, copy=False)


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    if isinstance(value, (int, np.integer)):
        integer = int(value)
    elif isinstance(value, (float, np.floating)) and math.isfinite(float(value)) and float(value).is_integer():
        integer = int(value)
    else:
        raise ValueError(f"{name} must be a positive integer")
    if integer < 1:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def mhd_to_ppv(
    rho,
    vz,
    velocity_min_kms,
    bin_width_kms,
    bins,
    mask=None,
    velocity_scale_to_kms=1,
    los_spacing=1,
    systemic_velocity_kms=None,
) -> PPVCube:
    """Deposit an XYZ density/LOS-velocity cube into a single PPV cube.

    For each source cell, density times ``los_spacing`` is linearly shared
    between the two adjacent velocity bins. Bin zero is located at
    ``velocity_min_kms``. Contributions beyond the bin axis are clipped
    at the edge, so only the fraction that lies within the represented
    velocity range is retained. Thermal broadening is intentionally left to
    the interactive viewer.
    """
    density = _real_array(rho, "rho")
    velocity = _real_array(vz, "vz")
    if density.ndim != 3 or any(size < 1 for size in density.shape):
        raise ValueError("rho must be a nonempty three-dimensional XYZ array")
    if velocity.shape != density.shape:
        raise ValueError(f"vz must have the same XYZ shape as rho ({density.shape})")
    if (density < 0).any():
        raise ValueError("rho must be nonnegative")

    velocity_min = _finite_scalar(velocity_min_kms, "velocity_min_kms")
    bin_width = _finite_scalar(bin_width_kms, "bin_width_kms")
    if bin_width <= 0:
        raise ValueError("bin_width_kms must be finite and positive")
    velocity_scale = _finite_scalar(velocity_scale_to_kms, "velocity_scale_to_kms")
    if velocity_scale <= 0:
        raise ValueError("velocity_scale_to_kms must be finite and positive")
    line_of_sight_spacing = _finite_scalar(los_spacing, "los_spacing")
    if line_of_sight_spacing <= 0:
        raise ValueError("los_spacing must be finite and positive")
    bin_count = _positive_integer(bins, "bins")

    if mask is not None:
        valid_mask = np.asarray(mask)
        if valid_mask.shape != density.shape:
            raise ValueError(f"mask must have the same XYZ shape as rho ({density.shape})")
        if valid_mask.dtype.kind not in "buif" or not np.isfinite(valid_mask).all():
            raise ValueError("mask must contain only finite boolean or 0/1 values")
        if not np.logical_or(valid_mask == 0, valid_mask == 1).all():
            raise ValueError("mask must contain only True/False or 0/1")
        density = np.where(valid_mask.astype(bool, copy=False), density, 0.0)

    velocity = velocity * velocity_scale
    if not np.isfinite(velocity).all():
        raise ValueError("vz converted to km/s must contain only finite values")
    bin_coordinate = (velocity - velocity_min) / bin_width
    if not np.isfinite(bin_coordinate).all():
        raise ValueError("velocity bin coordinates must be finite")

    pixels = density.shape[0] * density.shape[1]
    if bin_count > np.iinfo(np.intp).max // pixels:
        raise ValueError("PPV output dimensions exceed the supported array size")
    output_size = pixels * bin_count
    flat_density = density.reshape(-1)
    flat_coordinate = bin_coordinate.reshape(-1)
    flat_pixel = np.repeat(np.arange(pixels, dtype=np.intp), density.shape[2])
    contribution = flat_density * line_of_sight_spacing

    output = np.zeros(output_size, dtype=np.float64)
    # Drop velocities outside the interpolation support before converting to
    # integer indices. This also safely handles finite but very large inputs.
    supported = (flat_coordinate > -1.0) & (flat_coordinate < bin_count)
    coordinate = flat_coordinate[supported]
    pixel = flat_pixel[supported]
    cell_contribution = contribution[supported]
    lower = np.floor(coordinate).astype(np.int64)
    fraction = coordinate - lower
    lower_valid = (lower >= 0) & (lower < bin_count)
    if lower_valid.any():
        np.add.at(output, pixel[lower_valid] * bin_count + lower[lower_valid],
                  cell_contribution[lower_valid] * (1.0 - fraction[lower_valid]))
    upper = lower + 1
    upper_valid = (upper >= 0) & (upper < bin_count)
    if upper_valid.any():
        np.add.at(output, pixel[upper_valid] * bin_count + upper[upper_valid],
                  cell_contribution[upper_valid] * fraction[upper_valid])

    with np.errstate(over="ignore", invalid="ignore"):
        intensity = output.reshape(density.shape[0], density.shape[1], bin_count).astype(np.float32)
    if not np.isfinite(intensity).all():
        raise ValueError("PPV intensity exceeds the supported finite float32 range")
    if systemic_velocity_kms is None:
        systemic_weights = density.reshape(-1)
        systemic_velocities = velocity.reshape(-1)
        weight_total = float(systemic_weights.sum())
        systemic_velocity = float(np.dot(systemic_weights, systemic_velocities) / weight_total) if weight_total > 0 else 0.0
    else:
        systemic_velocity = _finite_scalar(systemic_velocity_kms, "systemic_velocity_kms")
    return PPVCube(intensity, velocity_min, bin_width, bin_quantity="integrated",
                   systemic_velocity_kms=systemic_velocity, source_kind="mhd")
