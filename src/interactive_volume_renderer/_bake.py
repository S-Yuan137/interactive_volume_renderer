"""Bake scalar 3D NumPy frames into a browser-ready volume-atlas video.

The public input contract is a sequence (normally ``list[np.ndarray]``) of
equally shaped arrays in physical ``(X, Y, Z)`` order.  This module contains no
data-loading policy; the production NPZ adapter lives in :mod:`build_mhd_demo`.

Density remains scalar until the browser applies the transfer function.  To
keep playback inexpensive, the slow spatial work is moved into this baker:

* one transfer-aware XYZ bounding box is unioned across time and empty outer
  margins are cropped without changing the per-frame array contract;
* a low-resolution illumination volume is computed from gradients and
  directional self-shadowing;
* a conservative empty-space distance volume is computed for ray skipping;
* both helpers share one tagged 8-bit helper atlas inside the same opaque VP9
  frame as density, preserving the common hardware-decoding path.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any
import uuid
import warnings

import numpy as np
from PIL import Image
import pyvista as pv
from scipy import ndimage


FrameList = Sequence[np.ndarray]
_EMPTY_CODE_MAX = 114.0 / 255.0
_LIGHT_CODE_MIN = 141.0 / 255.0
_COMMON_VP9_HARDWARE_MAX_DIMENSION = 8192
_COMMON_VP9_HARDWARE_MAX_PIXELS = 7680 * 4320
_RECOMMENDED_ATLAS_PIXELS = 4096 * 4096


@lru_cache(maxsize=1)
def _cuda_modules() -> tuple[Any, Any]:
    """Load and validate the optional CUDA backend only when requested."""

    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cuda_ndimage
    except ImportError as error:
        raise RuntimeError(
            "CUDA baking requires CuPy; install the wheel matching your CUDA "
            "runtime (for this project: python -m pip install cupy-cuda12x), "
            "or call bake_volume_frames(..., backend='cpu')"
        ) from error
    try:
        device_count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as error:
        raise RuntimeError(
            "CUDA baking could not initialise an NVIDIA device; use backend='cpu' "
            "or check the driver/WSL GPU configuration"
        ) from error
    if device_count < 1:
        raise RuntimeError("CUDA baking requested but no NVIDIA CUDA device was found")
    return cp, cuda_ndimage


def _normalise_int_tuple(
    value: int | Sequence[int],
    length: int,
    name: str,
    *,
    minimum: int,
) -> tuple[int, ...]:
    if isinstance(value, (int, np.integer)):
        result = (int(value),) * length
    else:
        if len(value) != length:
            raise ValueError(f"{name} must be an int or contain {length} values")
        result = tuple(int(item) for item in value)
    if any(item < minimum for item in result):
        raise ValueError(f"{name} values must be >= {minimum}, got {result}")
    return result


def _automatic_block_edge(
    dimensions: tuple[int, int, int],
    *,
    target_cells_short_axis: int,
    candidates: Sequence[int],
) -> int:
    """Choose an isotropic block edge from a scale-independent grid target."""

    shortest = min(dimensions)
    usable = [int(value) for value in candidates if 1 <= int(value) <= shortest]
    if not usable:
        return 1
    return min(
        usable,
        key=lambda value: (
            abs(shortest / value - target_cells_short_axis),
            value,
        ),
    )


def _resolve_block_size(
    value: str | int | Sequence[int],
    dimensions: tuple[int, int, int],
    *,
    name: str,
    minimum: int,
    target_cells_short_axis: int,
    candidates: Sequence[int],
) -> tuple[int, int, int]:
    if isinstance(value, str):
        if value.strip().lower() != "auto":
            raise ValueError(f"{name} must be 'auto', an int, or three XYZ ints")
        edge = _automatic_block_edge(
            dimensions,
            target_cells_short_axis=target_cells_short_axis,
            candidates=candidates,
        )
        return (edge, edge, edge)
    return _normalise_int_tuple(value, 3, name, minimum=minimum)  # type: ignore[return-value]


def _validate_spacing(spacing: Sequence[float]) -> tuple[float, float, float]:
    if len(spacing) != 3:
        raise ValueError("spacing must be physical (sx, sy, sz)")
    result = tuple(float(value) for value in spacing)
    if not all(math.isfinite(value) and value > 0.0 for value in result):
        raise ValueError(f"spacing values must be finite and positive, got {result}")
    return result  # type: ignore[return-value]


def _validate_direction(direction: Sequence[float]) -> tuple[float, float, float]:
    if len(direction) != 3:
        raise ValueError("light_direction must contain three XYZ values")
    vector = np.asarray(direction, dtype=np.float64)
    if not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-12:
        raise ValueError(f"light_direction must be finite and non-zero, got {direction}")
    vector /= np.linalg.norm(vector)
    return tuple(float(value) for value in vector)  # type: ignore[return-value]


def validate_frames(frames: FrameList) -> tuple[int, int, int, float, float]:
    """Validate frames and return ``X, Y, Z, global_min, global_max``.

    Frames are never stacked, avoiding another full 4D allocation and allowing
    future lists of memory-mapped arrays to use the same API.
    """

    if isinstance(frames, np.ndarray):
        raise TypeError(
            "frames must be a sequence of 3D arrays, not one 4D ndarray; "
            "use [data[t] for t in range(data.shape[0])]"
        )
    if not isinstance(frames, Sequence):
        raise TypeError("frames must be a sequence (normally list[np.ndarray])")
    if len(frames) == 0:
        raise ValueError("frames must contain at least one 3D array")

    first = frames[0]
    if not isinstance(first, np.ndarray) or first.ndim != 3:
        raise TypeError("frame 0 must be a 3D numpy.ndarray with shape (X, Y, Z)")
    expected_shape = first.shape
    if any(size < 2 for size in expected_shape):
        raise ValueError(f"each frame axis must contain at least 2 voxels, got {expected_shape}")

    global_min = math.inf
    global_max = -math.inf
    for index, frame in enumerate(frames):
        if not isinstance(frame, np.ndarray):
            raise TypeError(f"frame {index} is {type(frame).__name__}, expected numpy.ndarray")
        if frame.ndim != 3:
            raise ValueError(f"frame {index} has ndim={frame.ndim}, expected 3")
        if frame.shape != expected_shape:
            raise ValueError(
                f"frame {index} has shape {frame.shape}; expected {expected_shape} (X, Y, Z)"
            )
        if not np.issubdtype(frame.dtype, np.number) or np.issubdtype(
            frame.dtype, np.complexfloating
        ):
            raise TypeError(f"frame {index} must contain real numeric values, got {frame.dtype}")
        if not np.isfinite(frame).all():
            raise ValueError(f"frame {index} contains NaN or infinite values")
        global_min = min(global_min, float(frame.min()))
        global_max = max(global_max, float(frame.max()))

    x_size, y_size, z_size = (int(size) for size in expected_shape)
    return x_size, y_size, z_size, global_min, global_max


def _write_transfer_function(
    output: Path,
    cmap: str,
    opacity: str | Sequence[float] | None,
) -> np.ndarray:
    """Write a PyVista-compatible 1D RGBA transfer function.

    ``None`` remains a compatibility alias for PyVista's ``"linear"``
    opacity preset.  Keeping transfer generation in PyVista means named
    opacity presets and control-point sequences behave like
    :meth:`pyvista.Plotter.add_volume`.
    """

    lut = pv.LookupTable(cmap=cmap, scalar_range=(0.0, 1.0), n_values=256)
    samples = np.linspace(0.0, 1.0, 256)
    rgb = np.asarray([lut.map_value(value)[:3] for value in samples])
    opacity_mapping: str | Sequence[float] = "linear" if opacity is None else opacity
    try:
        alpha = np.asarray(
            pv.opacity_transfer_function(opacity_mapping, 256), dtype=np.float64
        ).reshape(-1)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(
            "opacity must be a PyVista opacity preset string or a finite "
            "sequence of control values"
        ) from error
    if alpha.size != 256 or not np.isfinite(alpha).all():
        raise ValueError("PyVista returned an invalid 256-sample opacity transfer function")
    # PyVista returns uint8 for its built-in transfer function helper.  The
    # normalisation also tolerates a future floating [0, 1] return value.
    if float(alpha.max(initial=0.0)) > 1.0:
        alpha /= 255.0
    np.clip(alpha, 0.0, 1.0, out=alpha)
    rgba = np.rint(np.column_stack((rgb, alpha)) * 255.0).astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba.reshape(1, 256, 4), "RGBA").save(output)
    return rgba


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert normalised sRGB values to linear-light RGB."""

    return np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        np.power((rgb + 0.055) / 1.055, 2.4),
    )


def _write_preintegrated_transfer_function(
    output: Path,
    transfer_rgba: np.ndarray,
    integration_samples: int,
) -> np.ndarray:
    """Write a 256x256 preintegrated RGBA transfer table.

    Image rows represent the scalar at the front of a unit-voxel segment and
    columns represent its scalar at the back.  Integration is front-to-back
    emission/absorption in linear-light RGB.  RGB is stored unassociated and
    alpha is the integrated unit-voxel extinction.  Storing extinction instead
    of ``1 - exp(-extinction)`` uses the complete 8-bit alpha range and lets
    the viewer rescale it accurately for arbitrary ray-step lengths.
    """

    transfer = np.asarray(transfer_rgba, dtype=np.float64) / 255.0
    colors = _srgb_to_linear(transfer[:, :3])
    opacities = transfer[:, 3]

    start = np.arange(256, dtype=np.float64)[:, None]
    end = np.arange(256, dtype=np.float64)[None, :]
    transmittance = np.ones((256, 256), dtype=np.float64)
    accumulated_opacity = np.zeros_like(transmittance)
    unit_extinction = np.zeros_like(transmittance)
    premultiplied_rgb = np.zeros((256, 256, 3), dtype=np.float64)

    for sample_index in range(integration_samples):
        # Midpoint quadrature avoids giving either segment endpoint extra
        # scalar weight; row/column order still preserves ray direction.
        t = (sample_index + 0.5) / integration_samples
        position = start + (end - start) * t
        lower = np.floor(position).astype(np.int16)
        upper = np.minimum(lower + 1, 255)
        fraction = position - lower

        sample_alpha = (
            opacities[lower] * (1.0 - fraction) + opacities[upper] * fraction
        )
        sample_rgb = (
            colors[lower] * (1.0 - fraction[..., None])
            + colors[upper] * fraction[..., None]
        )
        sample_extinction = sample_alpha / integration_samples
        substep_alpha = -np.expm1(-sample_extinction)
        contribution = transmittance * substep_alpha
        premultiplied_rgb += contribution[..., None] * sample_rgb
        accumulated_opacity += contribution
        unit_extinction += sample_extinction
        transmittance *= 1.0 - substep_alpha

    unassociated_rgb = np.divide(
        premultiplied_rgb,
        accumulated_opacity[..., None],
        out=np.zeros_like(premultiplied_rgb),
        where=accumulated_opacity[..., None] > 1e-12,
    )
    result = np.rint(
        np.clip(
            np.concatenate((unassociated_rgb, unit_extinction[..., None]), axis=2),
            0.0,
            1.0,
        )
        * 255.0
    ).astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result, "RGBA").save(output)
    return result


def _grid_layout(depth: int, tile_width: int, tile_height: int) -> tuple[int, int]:
    cols = max(1, min(depth, math.ceil(math.sqrt(depth * tile_height / tile_width))))
    return cols, math.ceil(depth / cols)


def _helper_layout(
    *,
    helper_depth: int,
    helper_stride: tuple[int, int],
    main_depth: int,
    main_cols: int,
    main_rows: int,
    main_stride: tuple[int, int],
    preferred_max_dimension: int | None = None,
    max_aspect_ratio: float = 2.0,
) -> dict[str, Any]:
    """Pack helper tiles into unused main space or minimally extend the atlas.

    When possible, prefer a coded size below ``preferred_max_dimension``.  A
    slightly larger raw area is a good trade when it keeps VP9 on the browser's
    hardware decoder; the old area-only choice could select a 9k-wide atlas
    even when an almost identical sub-8192 placement existed.
    """

    helper_stride_x, helper_stride_y = helper_stride
    main_stride_x, main_stride_y = main_stride
    main_width = main_cols * main_stride_x
    main_height = main_rows * main_stride_y

    used_last_row = main_depth - main_cols * (main_rows - 1)
    tail_origin = (used_last_row * main_stride_x, (main_rows - 1) * main_stride_y)
    tail_width = main_width - tail_origin[0]
    tail_height = main_stride_y

    tail_candidates: list[tuple[int, int, int, int]] = []
    for cols in range(1, helper_depth + 1):
        rows = math.ceil(helper_depth / cols)
        width = cols * helper_stride_x
        height = rows * helper_stride_y
        if width <= tail_width and height <= tail_height:
            tail_candidates.append((width * height, max(width, height), cols, rows))
    if tail_candidates:
        _, _, cols, rows = min(tail_candidates)
        return {
            "origin": tail_origin,
            "cols": cols,
            "rows": rows,
            "atlas_content_size": (main_width, main_height),
            "placement": "main_tail",
        }

    candidates: list[
        tuple[tuple[float, ...], bool, str, int, int, int, int]
    ] = []
    for cols in range(1, helper_depth + 1):
        rows = math.ceil(helper_depth / cols)
        helper_width = cols * helper_stride_x
        helper_height = rows * helper_stride_y

        bottom_width = max(main_width, helper_width)
        bottom_height = main_height + helper_height
        for placement, total_width, total_height in (
            ("bottom", bottom_width, bottom_height),
            (
                "right",
                main_width + helper_width,
                max(main_height, helper_height),
            ),
        ):
            atlas_width = total_width + total_width % 2
            atlas_height = total_height + total_height % 2
            coded_width = math.ceil(atlas_width / 16) * 16
            coded_height = math.ceil(atlas_height / 16) * 16
            aspect = max(
                atlas_width / atlas_height,
                atlas_height / atlas_width,
            )
            hardware_safe = (
                preferred_max_dimension is not None
                and coded_width <= preferred_max_dimension
                and coded_height <= preferred_max_dimension
            )
            score = (
                float(coded_width * coded_height),
                float(atlas_width * atlas_height),
                aspect,
                float(max(atlas_width, atlas_height)),
            )
            candidates.append(
                (
                    score,
                    hardware_safe,
                    placement,
                    cols,
                    rows,
                    total_width,
                    total_height,
                )
            )

    safe = [candidate for candidate in candidates if candidate[1]]
    pool = safe or candidates
    balanced = [candidate for candidate in pool if candidate[0][2] <= max_aspect_ratio]
    pool = balanced or pool
    _, _, placement, cols, rows, total_width, total_height = min(
        pool, key=lambda candidate: candidate[0]
    )
    if placement == "bottom":
        origin = (0, main_height)
    else:
        origin = (main_width, 0)
    return {
        "origin": origin,
        "cols": cols,
        "rows": rows,
        "atlas_content_size": (total_width, total_height),
        "placement": placement,
    }


def _optimise_combined_layout(
    *,
    main_depth: int,
    main_stride: tuple[int, int],
    helper_depth: int,
    helper_stride: tuple[int, int],
    max_aspect_ratio: float = 2.0,
    preferred_max_dimension: int | None = _COMMON_VP9_HARDWARE_MAX_DIMENSION,
) -> tuple[int, int, dict[str, Any]]:
    """Choose the main grid and helper placement as one offline problem.

    Video decoders normally allocate 16-by-16 coded blocks.  Searching every
    possible main-atlas column count is cheap compared with baking a frame, and
    avoids a locally square main grid forcing the helper into a larger final
    video.  A moderate aspect-ratio limit keeps the result friendly to browser
    decoders and GPU maximum-texture dimensions.
    """

    if preferred_max_dimension is not None and (
        isinstance(preferred_max_dimension, bool)
        or not isinstance(preferred_max_dimension, int)
        or preferred_max_dimension <= 0
    ):
        raise ValueError("preferred_max_dimension must be a positive integer or None")

    def evaluate(
        column_range: range,
        helper_limit: int | None,
    ) -> list[tuple[tuple[float, ...], bool, int, int, dict[str, Any]]]:
        evaluated: list[
            tuple[tuple[float, ...], bool, int, int, dict[str, Any]]
        ] = []
        for main_cols in column_range:
            main_rows = math.ceil(main_depth / main_cols)
            packed_helper = _helper_layout(
                helper_depth=helper_depth,
                helper_stride=helper_stride,
                main_depth=main_depth,
                main_cols=main_cols,
                main_rows=main_rows,
                main_stride=main_stride,
                preferred_max_dimension=helper_limit,
                max_aspect_ratio=max_aspect_ratio,
            )
            content_width, content_height = packed_helper["atlas_content_size"]
            atlas_width = content_width + content_width % 2
            atlas_height = content_height + content_height % 2
            aspect = max(atlas_width / atlas_height, atlas_height / atlas_width)
            coded_width = math.ceil(atlas_width / 16) * 16
            coded_height = math.ceil(atlas_height / 16) * 16
            hardware_safe = (
                preferred_max_dimension is not None
                and coded_width <= preferred_max_dimension
                and coded_height <= preferred_max_dimension
            )
            score = (
                float(coded_width * coded_height),
                float(atlas_width * atlas_height),
                aspect,
                float(max(atlas_width, atlas_height)),
            )
            evaluated.append(
                (score, hardware_safe, main_cols, main_rows, packed_helper)
            )
        return evaluated

    search_range = range(1, main_depth + 1)
    if preferred_max_dimension is not None:
        max_cols = min(
            main_depth,
            preferred_max_dimension // main_stride[0],
        )
        max_rows = preferred_max_dimension // main_stride[1]
        if max_cols >= 1 and max_rows >= 1:
            min_cols = max(1, math.ceil(main_depth / max_rows))
            if min_cols <= max_cols:
                search_range = range(min_cols, max_cols + 1)

    candidates = evaluate(search_range, preferred_max_dimension)
    safe = [candidate for candidate in candidates if candidate[1]]
    if safe:
        candidates = safe
    elif search_range.start != 1 or search_range.stop != main_depth + 1:
        # No decoder-safe packing exists inside the cheaply bounded search.
        # Preserve the old unrestricted best-effort behaviour as a fallback.
        candidates = evaluate(range(1, main_depth + 1), None)

    balanced = [
        candidate for candidate in candidates if candidate[0][2] <= max_aspect_ratio
    ]
    pool = balanced or candidates
    _, _, main_cols, main_rows, packed_helper = min(
        pool, key=lambda item: item[0]
    )
    return main_cols, main_rows, packed_helper


def _normalise_density(
    frame: np.ndarray,
    vmin: float,
    vmax: float,
    *,
    log_scale: bool = False,
) -> np.ndarray:
    """Map physical scalars into the clipped [0, 1] baking domain."""

    if log_scale:
        # A signed log1p transform is defined for the complete real line and
        # leaves zero exactly at zero.  Use float64 for the transform so both
        # float32 and float64 sources remain stable near zero and across a
        # clim that straddles zero; the baked density is ultimately 8-bit.
        density64 = np.asarray(frame, dtype=np.float64)
        mapped = (
            np.sign(density64)
            * np.log1p(np.abs(density64))
            / math.log(10.0)
        )
        bounds = np.asarray((vmin, vmax), dtype=np.float64)
        mapped_bounds = (
            np.sign(bounds) * np.log1p(np.abs(bounds)) / math.log(10.0)
        )
        mapped_min, mapped_max = float(mapped_bounds[0]), float(mapped_bounds[1])
        mapped_scale = mapped_max - mapped_min
        if not math.isfinite(mapped_scale) or mapped_scale <= 0.0:
            raise ValueError(
                "signed-log transformed clim must remain finite and increasing, "
                f"got {(mapped_min, mapped_max)} from {(vmin, vmax)}"
            )
        return np.clip(
            (mapped - mapped_min) / mapped_scale,
            0.0,
            1.0,
        ).astype(np.float32, copy=False)
    density = np.asarray(frame, dtype=np.float32)
    scale = max(vmax - vmin, np.finfo(np.float32).eps)
    return np.clip((density - vmin) / scale, 0.0, 1.0)


def _playback_budget(
    atlas_size: tuple[int, int],
    fps: int,
) -> dict[str, Any]:
    """Describe decoded-pixel pressure without assuming a particular browser."""

    atlas_width, atlas_height = atlas_size
    atlas_pixels = atlas_width * atlas_height
    atlas_megapixels = atlas_pixels / 1_000_000.0
    luma_megapixels_per_second = atlas_megapixels * fps
    playback_warnings: list[str] = []
    outside_common_decode_envelope = (
        max(atlas_width, atlas_height) > _COMMON_VP9_HARDWARE_MAX_DIMENSION
        or atlas_pixels > _COMMON_VP9_HARDWARE_MAX_PIXELS
    )
    if outside_common_decode_envelope:
        playback_warnings.append(
            f"atlas {atlas_width}x{atlas_height} lies outside a common VP9 "
            f"hardware-decoder envelope (axis <= "
            f"{_COMMON_VP9_HARDWARE_MAX_DIMENSION}, picture <= "
            f"{_COMMON_VP9_HARDWARE_MAX_PIXELS / 1_000_000:.1f} MP); "
            "browser playback may fall back to software decoding"
        )
    if atlas_pixels > _RECOMMENDED_ATLAS_PIXELS:
        playback_warnings.append(
            f"atlas is {atlas_megapixels:.1f} MP/frame and requires "
            f"{luma_megapixels_per_second:.0f} MP/s at {fps} fps; "
            "consider a fixed ROI, spatial downsampling, or sparse-brick storage"
        )
    return {
        "atlas_pixels_per_frame": atlas_pixels,
        "atlas_megapixels_per_frame": atlas_megapixels,
        "luma_megapixels_per_second": luma_megapixels_per_second,
        "common_vp9_hardware_max_dimension": _COMMON_VP9_HARDWARE_MAX_DIMENSION,
        "common_vp9_hardware_max_pixels": _COMMON_VP9_HARDWARE_MAX_PIXELS,
        "recommended_atlas_pixels": _RECOMMENDED_ATLAS_PIXELS,
        "warnings": playback_warnings,
    }


def _visible_union_crop(
    frames: FrameList,
    *,
    source_dimensions: tuple[int, int, int],
    vmin: float,
    vmax: float,
    log_scale: bool,
    visible_threshold: float,
    padding: tuple[int, int, int],
    align_to: tuple[int, int, int] | None,
) -> tuple[tuple[slice, slice, slice], dict[str, Any]]:
    """Find one conservative XYZ crop shared by every time step.

    A single union crop keeps all frames identically shaped, so moving objects
    never change the atlas layout during playback.  Only one normalised frame
    and its three 1D occupancy projections are live at a time.
    """

    lower = np.asarray(source_dimensions, dtype=np.int64)
    upper = np.zeros(3, dtype=np.int64)
    found_visible = False

    for frame in frames:
        density = _normalise_density(frame, vmin, vmax, log_scale=log_scale)
        visible = density >= visible_threshold
        if not visible.any():
            continue
        found_visible = True
        for axis in range(3):
            other_axes = tuple(candidate for candidate in range(3) if candidate != axis)
            indices = np.flatnonzero(np.any(visible, axis=other_axes))
            lower[axis] = min(lower[axis], int(indices[0]))
            upper[axis] = max(upper[axis], int(indices[-1]) + 1)

    if not found_visible:
        raise ValueError(
            "all frames are empty at the current transfer-function visibility "
            f"threshold ({visible_threshold:.6g} in normalised density)"
        )

    visible_lower = lower.copy()
    visible_upper = upper.copy()
    source = np.asarray(source_dimensions, dtype=np.int64)
    pad = np.asarray(padding, dtype=np.int64)
    lower = np.maximum(lower - pad, 0)
    upper = np.minimum(upper + pad, source)

    if align_to is not None:
        alignment = np.asarray(align_to, dtype=np.int64)
        lower = (lower // alignment) * alignment
        upper = np.minimum(((upper + alignment - 1) // alignment) * alignment, source)

    # The browser interpolates between adjacent texels, so retain at least two
    # samples on every axis even when padding and block alignment are disabled.
    for axis in range(3):
        if upper[axis] - lower[axis] >= 2:
            continue
        if upper[axis] < source[axis]:
            upper[axis] += 1
        else:
            lower[axis] -= 1

    bounds = tuple((int(lower[axis]), int(upper[axis])) for axis in range(3))
    slices = tuple(slice(start, stop) for start, stop in bounds)
    metadata = {
        "visible_bounds": [
            [int(visible_lower[axis]), int(visible_upper[axis])] for axis in range(3)
        ],
        "bounds": [[start, stop] for start, stop in bounds],
        "origin": [start for start, _ in bounds],
    }
    return slices, metadata  # type: ignore[return-value]


def _smoothstep(edge0: float, edge1: float, values: np.ndarray) -> np.ndarray:
    t = np.clip((values - edge0) / max(edge1 - edge0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _block_max(volume: np.ndarray, block_size: tuple[int, int, int]) -> np.ndarray:
    target_shape = tuple(math.ceil(size / block) for size, block in zip(volume.shape, block_size))
    padded_shape = tuple(count * block for count, block in zip(target_shape, block_size))
    padding = tuple((0, padded - size) for padded, size in zip(padded_shape, volume.shape))
    padded = np.pad(volume, padding, mode="constant", constant_values=0.0)
    bx, by, bz = block_size
    hx, hy, hz = target_shape
    reshaped = padded.reshape(hx, bx, hy, by, hz, bz)
    return reshaped.max(axis=(1, 3, 5))


def _block_mean(volume: np.ndarray, block_size: tuple[int, int, int]) -> np.ndarray:
    target_shape = tuple(math.ceil(size / block) for size, block in zip(volume.shape, block_size))
    padded_shape = tuple(count * block for count, block in zip(target_shape, block_size))
    padding = tuple((0, padded - size) for padded, size in zip(padded_shape, volume.shape))
    # Edge padding avoids darkening a partial physical block at the domain edge.
    padded = np.pad(volume, padding, mode="edge")
    bx, by, bz = block_size
    hx, hy, hz = target_shape
    reshaped = padded.reshape(hx, bx, hy, by, hz, bz)
    return reshaped.mean(axis=(1, 3, 5), dtype=np.float32)


def _bake_helper_volume(
    density: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    block_size: tuple[int, int, int],
    visible_threshold: float,
    light_direction: tuple[float, float, float],
    shadow_steps: int,
    shadow_step_voxels: float,
    shadow_strength: float,
    guard_cells: int,
    max_skip_voxels: float,
    light_range: tuple[float, float],
) -> tuple[np.ndarray, dict[str, float]]:
    """Return one tagged low-resolution helper volume as uint8 ``(HX,HY,HZ)``."""

    edge_order = 2 if min(density.shape) >= 3 else 1
    gradient = np.gradient(density, *spacing, edge_order=edge_order)
    magnitude = np.sqrt(sum(component * component for component in gradient))
    inverse_magnitude = 1.0 / np.maximum(magnitude, 1e-6)
    normals = tuple(-component * inverse_magnitude for component in gradient)
    light = np.asarray(light_direction, dtype=np.float32)
    diffuse = np.clip(
        normals[0] * light[0] + normals[1] * light[1] + normals[2] * light[2],
        0.0,
        1.0,
    )

    shadow_integral = np.zeros_like(density, dtype=np.float32)
    if shadow_steps > 0:
        reference_spacing = min(spacing)
        spacing_array = np.asarray(spacing, dtype=np.float32)
        physical_step = shadow_step_voxels * reference_spacing
        for step in range(1, shadow_steps + 1):
            # scipy shift samples input at output-shift, so a negative shift
            # follows the ray from each voxel towards the light.
            shift = -light * (step * physical_step) / spacing_array
            shadow_integral += ndimage.shift(
                density,
                shift=tuple(float(value) for value in shift),
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
        transmittance = np.exp(-shadow_strength * shadow_step_voxels * shadow_integral)
    else:
        transmittance = np.ones_like(density)

    gradient_per_voxel = magnitude * min(spacing)
    confidence = _smoothstep(0.0025, 0.025, gradient_per_voxel)
    surface_light = 0.42 + 0.78 * (0.15 + 0.85 * diffuse) * (
        0.45 + 0.55 * transmittance
    )
    illumination = 1.0 + confidence * (surface_light - 1.0)
    np.clip(illumination, light_range[0], light_range[1], out=illumination)

    low_light = _block_mean(illumination, block_size)
    occupied = _block_max(density, block_size) >= visible_threshold
    guard = ndimage.binary_dilation(occupied, iterations=guard_cells) if guard_cells else occupied

    macro_distance = ndimage.distance_transform_edt(~guard)
    conservative_voxels = np.maximum(macro_distance - 1.0, 0.0) * min(block_size)
    skip_normalised = np.clip(conservative_voxels / max_skip_voxels, 0.0, 1.0)

    light_normalised = np.clip(
        (low_light - light_range[0]) / (light_range[1] - light_range[0]),
        0.0,
        1.0,
    )
    # Leave a dead band around the .5 tag so even the optional lossy profile
    # cannot easily turn distance into lighting (or vice versa).
    helper = np.where(
        guard,
        _LIGHT_CODE_MIN + (1.0 - _LIGHT_CODE_MIN) * light_normalised,
        _EMPTY_CODE_MAX * skip_normalised,
    )
    helper_u8 = np.rint(helper * 255.0).astype(np.uint8)
    stats = {
        "guard_fraction": float(guard.mean()),
        "skippable_fraction": float((conservative_voxels > 0.0).mean()),
        "mean_light": float(low_light[guard].mean()) if guard.any() else 1.0,
    }
    return helper_u8, stats


def _cuda_block_reduce(
    volume: Any,
    block_size: tuple[int, int, int],
    *,
    reduction: str,
    cp: Any,
) -> Any:
    target_shape = tuple(
        math.ceil(size / block) for size, block in zip(volume.shape, block_size)
    )
    padded_shape = tuple(
        count * block for count, block in zip(target_shape, block_size)
    )
    padding = tuple(
        (0, padded - size) for padded, size in zip(padded_shape, volume.shape)
    )
    mode = "constant" if reduction == "max" else "edge"
    padded = cp.pad(volume, padding, mode=mode)
    bx, by, bz = block_size
    hx, hy, hz = target_shape
    reshaped = padded.reshape(hx, bx, hy, by, hz, bz)
    if reduction == "max":
        return reshaped.max(axis=(1, 3, 5))
    return reshaped.mean(axis=(1, 3, 5), dtype=cp.float32)


def _bake_helper_volume_cuda(
    density: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    block_size: tuple[int, int, int],
    visible_threshold: float,
    light_direction: tuple[float, float, float],
    shadow_steps: int,
    shadow_step_voxels: float,
    shadow_strength: float,
    guard_cells: int,
    max_skip_voxels: float,
    light_range: tuple[float, float],
    cp: Any,
    cuda_ndimage: Any,
) -> tuple[np.ndarray, dict[str, float]]:
    """CUDA equivalent of ``_bake_helper_volume`` using CuPy arrays."""

    gpu_density = cp.asarray(density, dtype=cp.float32)
    edge_order = 2 if min(density.shape) >= 3 else 1
    gradient = cp.gradient(gpu_density, *spacing, edge_order=edge_order)
    magnitude = cp.sqrt(
        gradient[0] * gradient[0]
        + gradient[1] * gradient[1]
        + gradient[2] * gradient[2]
    )
    inverse_magnitude = 1.0 / cp.maximum(magnitude, 1e-6)
    light_host = np.asarray(light_direction, dtype=np.float32)
    light = cp.asarray(light_host)
    diffuse = cp.clip(
        -(
            gradient[0] * light[0]
            + gradient[1] * light[1]
            + gradient[2] * light[2]
        )
        * inverse_magnitude,
        0.0,
        1.0,
    )

    shadow_integral = cp.zeros_like(gpu_density, dtype=cp.float32)
    if shadow_steps > 0:
        reference_spacing = min(spacing)
        spacing_array = np.asarray(spacing, dtype=np.float32)
        physical_step = shadow_step_voxels * reference_spacing
        for step in range(1, shadow_steps + 1):
            shift = -light_host * (step * physical_step) / spacing_array
            shadow_integral += cuda_ndimage.shift(
                gpu_density,
                shift=tuple(float(value) for value in shift),
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
        transmittance = cp.exp(
            -shadow_strength * shadow_step_voxels * shadow_integral
        )
    else:
        transmittance = cp.ones_like(gpu_density)

    gradient_per_voxel = magnitude * min(spacing)
    confidence_x = cp.clip(
        (gradient_per_voxel - 0.0025) / (0.025 - 0.0025), 0.0, 1.0
    )
    confidence = confidence_x * confidence_x * (3.0 - 2.0 * confidence_x)
    surface_light = 0.42 + 0.78 * (0.15 + 0.85 * diffuse) * (
        0.45 + 0.55 * transmittance
    )
    illumination = 1.0 + confidence * (surface_light - 1.0)
    illumination = cp.clip(illumination, light_range[0], light_range[1])

    low_light = _cuda_block_reduce(
        illumination, block_size, reduction="mean", cp=cp
    )
    occupied = (
        _cuda_block_reduce(gpu_density, block_size, reduction="max", cp=cp)
        >= visible_threshold
    )
    guard = (
        cuda_ndimage.binary_dilation(occupied, iterations=guard_cells)
        if guard_cells
        else occupied
    )
    macro_distance = cuda_ndimage.distance_transform_edt(~guard).astype(
        cp.float32, copy=False
    )
    conservative_voxels = cp.maximum(macro_distance - 1.0, 0.0) * min(block_size)
    skip_normalised = cp.clip(conservative_voxels / max_skip_voxels, 0.0, 1.0)

    light_normalised = cp.clip(
        (low_light - light_range[0]) / (light_range[1] - light_range[0]),
        0.0,
        1.0,
    )
    helper = cp.where(
        guard,
        _LIGHT_CODE_MIN + (1.0 - _LIGHT_CODE_MIN) * light_normalised,
        _EMPTY_CODE_MAX * skip_normalised,
    )
    helper_u8 = cp.asnumpy(cp.rint(helper * 255.0).astype(cp.uint8))
    guard_any = bool(cp.any(guard).get())
    stats = {
        "guard_fraction": float(cp.mean(guard).get()),
        "skippable_fraction": float(cp.mean(conservative_voxels > 0.0).get()),
        "mean_light": float(cp.mean(low_light[guard]).get()) if guard_any else 1.0,
    }
    return helper_u8, stats


def _write_padded_tile(
    atlas: np.ndarray,
    tile: np.ndarray,
    *,
    x0: int,
    y0: int,
    gutter: tuple[int, int],
) -> None:
    gutter_x, gutter_y = gutter
    padded = np.pad(tile, ((gutter_y, gutter_y), (gutter_x, gutter_x)), mode="edge")
    height, width = padded.shape
    atlas[y0 : y0 + height, x0 : x0 + width] = padded


def _sparse_brick_union(
    frames: FrameList,
    *,
    crop_slices: tuple[slice, slice, slice],
    cropped_dimensions: tuple[int, int, int],
    brick_size: tuple[int, int, int],
    vmin: float,
    vmax: float,
    log_scale: bool,
    visible_threshold: float,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Return time-union brick occupancy and its deterministic slot order.

    The boolean grid is indexed ``(brick_x, brick_y, brick_z)``.  Slots use
    the same row-major traversal as the indirection PNG: X changes fastest,
    then Y, then Z.  Only one normalised source frame is resident at a time.
    """

    brick_grid = tuple(
        math.ceil(size / block)
        for size, block in zip(cropped_dimensions, brick_size)
    )
    occupied_union = np.zeros(brick_grid, dtype=bool)
    for frame in frames:
        density = _normalise_density(
            frame[crop_slices], vmin, vmax, log_scale=log_scale
        )
        occupied_union |= _block_max(density, brick_size) >= visible_threshold

    gx, gy, gz = brick_grid
    active = [
        (brick_x, brick_y, brick_z)
        for brick_z in range(gz)
        for brick_y in range(gy)
        for brick_x in range(gx)
        if occupied_union[brick_x, brick_y, brick_z]
    ]
    return occupied_union, active


def _sparse_indirection_image(
    brick_grid: tuple[int, int, int],
    active_bricks: Sequence[tuple[int, int, int]],
) -> np.ndarray:
    """Encode slot+1 as little-endian RGB; zero denotes an absent brick."""

    gx, gy, gz = brick_grid
    if len(active_bricks) > 0xFFFFFF:
        raise ValueError(
            "sparse brick atlas has more than 16,777,215 active bricks; "
            "RGB24 indirection cannot address every slot"
        )
    image = np.zeros((gy * gz, gx, 3), dtype=np.uint8)
    for slot, (brick_x, brick_y, brick_z) in enumerate(active_bricks):
        code = slot + 1
        row = brick_y + brick_z * gy
        image[row, brick_x] = (
            code & 0xFF,
            (code >> 8) & 0xFF,
            (code >> 16) & 0xFF,
        )
    return image


def _write_sparse_density_tiles(
    atlas: np.ndarray,
    density: np.ndarray,
    *,
    active_bricks: Sequence[tuple[int, int, int]],
    brick_size: tuple[int, int, int],
    main_layout: dict[str, Any],
) -> None:
    """Pack active bricks, sourcing gutters from the complete density field."""

    density_u8 = np.rint(np.clip(density, 0.0, 1.0) * 255.0).astype(np.uint8)
    x_size, y_size, z_size = density_u8.shape
    brick_x_size, brick_y_size, brick_z_size = brick_size
    gutter_x, gutter_y = main_layout["gutter"]
    origin_x, origin_y = main_layout["origin"]
    stride_x, stride_y = main_layout["tile_stride"]
    columns = main_layout["cols"]

    for slot, (brick_x, brick_y, brick_z) in enumerate(active_bricks):
        first_x = brick_x * brick_x_size
        first_y = brick_y * brick_y_size
        x_indices = np.clip(
            np.arange(first_x - gutter_x, first_x + brick_x_size + gutter_x),
            0,
            x_size - 1,
        )
        y_indices = np.clip(
            np.arange(first_y - gutter_y, first_y + brick_y_size + gutter_y),
            0,
            y_size - 1,
        )
        for local_z in range(brick_z_size):
            atlas_slice = slot * brick_z_size + local_z
            row, col = divmod(atlas_slice, columns)
            source_z = min(brick_z * brick_z_size + local_z, z_size - 1)
            # np.ix_ keeps public X/Y order; transpose maps it to image Y/X.
            padded_tile = density_u8[np.ix_(x_indices, y_indices, [source_z])][
                :, :, 0
            ].T
            height, width = padded_tile.shape
            tile_x = origin_x + col * stride_x
            tile_y = origin_y + row * stride_y
            atlas[tile_y : tile_y + height, tile_x : tile_x + width] = padded_tile


def _build_atlas(
    density: np.ndarray,
    helper: np.ndarray,
    *,
    main_layout: dict[str, Any],
    helper_layout: dict[str, Any],
    atlas_size: tuple[int, int],
) -> np.ndarray:
    """Pack ``(X,Y,Z)`` density and helper volumes into one grayscale atlas."""

    atlas_width, atlas_height = atlas_size
    atlas = np.zeros((atlas_height, atlas_width), dtype=np.uint8)
    density_u8 = np.rint(np.clip(density, 0.0, 1.0) * 255.0).astype(np.uint8)

    main_origin_x, main_origin_y = main_layout["origin"]
    main_stride_x, main_stride_y = main_layout["tile_stride"]
    for z_index in range(density.shape[2]):
        row, col = divmod(z_index, main_layout["cols"])
        # Public data are (X,Y,Z); image memory is row=Y, column=X.
        tile = density_u8[:, :, z_index].T
        _write_padded_tile(
            atlas,
            tile,
            x0=main_origin_x + col * main_stride_x,
            y0=main_origin_y + row * main_stride_y,
            gutter=main_layout["gutter"],
        )

    helper_origin_x, helper_origin_y = helper_layout["origin"]
    helper_stride_x, helper_stride_y = helper_layout["tile_stride"]
    for z_index in range(helper.shape[2]):
        row, col = divmod(z_index, helper_layout["cols"])
        tile = helper[:, :, z_index].T
        _write_padded_tile(
            atlas,
            tile,
            x0=helper_origin_x + col * helper_stride_x,
            y0=helper_origin_y + row * helper_stride_y,
            gutter=helper_layout["gutter"],
        )
    return atlas


def _build_sparse_atlas(
    density: np.ndarray,
    helper: np.ndarray,
    *,
    active_bricks: Sequence[tuple[int, int, int]],
    brick_size: tuple[int, int, int],
    main_layout: dict[str, Any],
    helper_layout: dict[str, Any],
    atlas_size: tuple[int, int],
) -> np.ndarray:
    """Pack sparse density brick slices and the unchanged dense helper atlas."""

    atlas_width, atlas_height = atlas_size
    atlas = np.zeros((atlas_height, atlas_width), dtype=np.uint8)
    _write_sparse_density_tiles(
        atlas,
        density,
        active_bricks=active_bricks,
        brick_size=brick_size,
        main_layout=main_layout,
    )

    helper_origin_x, helper_origin_y = helper_layout["origin"]
    helper_stride_x, helper_stride_y = helper_layout["tile_stride"]
    for z_index in range(helper.shape[2]):
        row, col = divmod(z_index, helper_layout["cols"])
        _write_padded_tile(
            atlas,
            helper[:, :, z_index].T,
            x0=helper_origin_x + col * helper_stride_x,
            y0=helper_origin_y + row * helper_stride_y,
            gutter=helper_layout["gutter"],
        )
    return atlas


def _relative_asset_path(asset: Path, config: Path) -> str:
    return Path(os.path.relpath(asset.resolve(), config.parent.resolve())).as_posix()


def bake_volume_frames(
    frames: FrameList,
    *,
    output: str | os.PathLike[str] | None = "smoke_scalar.webm",
    config_output: str | os.PathLike[str] = "volume_config.json",
    transfer_output: str | os.PathLike[str] = "transfer.png",
    preintegrated_output: str | os.PathLike[str] = "transfer_preintegrated.png",
    indirection_output: str | os.PathLike[str] = "brick_indirection.png",
    cmap: str = "jet",
    opacity: str | Sequence[float] | None = "linear",
    clim: Sequence[float] | None = None,
    log_scale: bool = False,
    scalar_name: str = "density",
    show_scalar_bar: bool = True,
    samples_per_voxel: float = 0.9,
    preintegration_samples: int = 64,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    fps: int = 30,
    gutter: int | Sequence[int] = 2,
    helper_block_size: str | int | Sequence[int] = "auto",
    helper_gutter: int | Sequence[int] = 1,
    sparse_bricks: bool = False,
    brick_size: str | int | Sequence[int] = "auto",
    backend: str = "cuda",
    workers: int | None = None,
    auto_crop: bool = True,
    crop_padding: int | Sequence[int] = 3,
    crop_align_to_helper: bool = True,
    light_direction: Sequence[float] = (0.55, 0.8, 0.9),
    shadow_steps: int = 12,
    shadow_step_voxels: float = 1.5,
    shadow_strength: float = 0.9,
    guard_cells: int = 1,
    max_skip_voxels: float = 16.0,
    skip_safety: float = 0.8,
    crf: int = 14,
    lossless: bool = True,
    encoder_speed: int = 0,
    keyframe_interval: int = 5,
    frame_images_directory: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Bake scalar ``(X,Y,Z)`` frames into VP9 or individual atlas PNG files.

    ``cmap``, ``opacity``, and ``clim`` mirror the commonly used PyVista
    ``add_volume`` arguments.  ``clim`` is always expressed in physical scalar
    units.  Set ``log_scale=True`` to apply the signed transform
    ``sign(x) * log10(1 + abs(x))`` before normalising against the transformed
    physical ``clim``.  This preserves high-dynamic-range detail while also
    supporting negative values, zero, and ranges that cross zero.

    ``backend='cuda'`` (the default) moves lighting, self-shadowing, block
    reduction, morphology, and distance transforms to CuPy.  ``backend='cpu'``
    uses a bounded thread pool across frames when ``workers`` is greater than 1.

    With ``sparse_bricks=True``, occupancy is unioned across every cropped
    frame and only active ``brick_size`` regions are stored.  The resulting
    schema-v5 bundle adds a static RGB24 indirection PNG; the default remains
    the fully backward-compatible schema-v4 dense atlas.
    """

    x_size, y_size, z_size, data_min, data_max = validate_frames(frames)
    source_dimensions = (x_size, y_size, z_size)
    spacing_xyz = _validate_spacing(spacing)
    main_gutter = _normalise_int_tuple(gutter, 2, "gutter", minimum=0)
    helper_block = _resolve_block_size(
        helper_block_size,
        source_dimensions,
        name="helper_block_size",
        minimum=1,
        target_cells_short_axis=92,
        candidates=(1, 2, 4, 8, 12, 16),
    )
    helper_gutter_xy = _normalise_int_tuple(
        helper_gutter, 2, "helper_gutter", minimum=0
    )
    brick_size_xyz = _resolve_block_size(
        brick_size,
        source_dimensions,
        name="brick_size",
        minimum=1,
        target_cells_short_axis=24,
        candidates=(2, 4, 6, 8, 12, 16, 24, 32, 48, 64),
    )
    crop_padding_xyz = _normalise_int_tuple(
        crop_padding, 3, "crop_padding", minimum=0
    )
    light_direction_xyz = _validate_direction(light_direction)

    if not isinstance(backend, str):
        raise TypeError(f"backend must be 'cuda' or 'cpu', got {type(backend).__name__}")
    backend_name = backend.strip().lower()
    if backend_name not in {"cuda", "cpu"}:
        raise ValueError(f"backend must be 'cuda' or 'cpu', got {backend!r}")
    if workers is not None and (
        isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0
    ):
        raise ValueError(f"workers must be a positive integer or None, got {workers!r}")
    if backend_name == "cuda":
        if workers is not None:
            raise ValueError("workers applies only to backend='cpu'; CUDA uses one GPU stream")
        worker_count = 1
        cp, cuda_ndimage = _cuda_modules()
        cuda_device_name = cp.cuda.runtime.getDeviceProperties(0)["name"]
        bake_device = (
            cuda_device_name.decode("utf-8", errors="replace")
            if isinstance(cuda_device_name, bytes)
            else str(cuda_device_name)
        )
    else:
        available_cpus = os.cpu_count() or 1
        worker_count = workers or min(4, max(1, available_cpus // 2))
        cp = cuda_ndimage = None
        bake_device = f"{worker_count} CPU worker thread(s)"

    if not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"fps must be a positive integer, got {fps!r}")
    if not isinstance(crf, int) or not 0 <= crf <= 63:
        raise ValueError(f"crf must be an integer in [0,63], got {crf!r}")
    if not isinstance(lossless, bool):
        raise TypeError(f"lossless must be bool, got {type(lossless).__name__}")
    if (
        isinstance(encoder_speed, bool)
        or not isinstance(encoder_speed, int)
        or not 0 <= encoder_speed <= 8
    ):
        raise ValueError("encoder_speed must be an integer in [0,8]")
    if (
        isinstance(keyframe_interval, bool)
        or not isinstance(keyframe_interval, int)
        or keyframe_interval < 1
    ):
        raise ValueError("keyframe_interval must be a positive integer")
    if not isinstance(sparse_bricks, bool):
        raise TypeError(
            f"sparse_bricks must be bool, got {type(sparse_bricks).__name__}"
        )
    if sparse_bricks and any(value < 1 for value in main_gutter):
        raise ValueError(
            "sparse_bricks=True requires at least one XY gutter pixel so "
            "bilinear sampling can cross brick boundaries"
        )
    if not isinstance(log_scale, bool):
        raise TypeError(f"log_scale must be bool, got {type(log_scale).__name__}")
    if not isinstance(show_scalar_bar, bool):
        raise TypeError(
            f"show_scalar_bar must be bool, got {type(show_scalar_bar).__name__}"
        )
    if not math.isfinite(samples_per_voxel) or not 0.25 <= samples_per_voxel <= 2.0:
        raise ValueError("samples_per_voxel must be finite and in [0.25, 2.0]")
    if not isinstance(scalar_name, str) or not scalar_name.strip():
        raise ValueError("scalar_name must be a non-empty string")
    if not isinstance(cmap, str) or not cmap.strip():
        raise ValueError("cmap must be a non-empty PyVista colormap name")
    if (
        isinstance(preintegration_samples, bool)
        or not isinstance(preintegration_samples, int)
        or preintegration_samples <= 0
    ):
        raise ValueError("preintegration_samples must be a positive integer")
    if not isinstance(auto_crop, bool):
        raise TypeError(f"auto_crop must be bool, got {type(auto_crop).__name__}")
    if not isinstance(crop_align_to_helper, bool):
        raise TypeError(
            "crop_align_to_helper must be bool, "
            f"got {type(crop_align_to_helper).__name__}"
        )
    if not isinstance(shadow_steps, int) or shadow_steps < 0:
        raise ValueError("shadow_steps must be a non-negative integer")
    if not isinstance(guard_cells, int) or guard_cells < 0:
        raise ValueError("guard_cells must be a non-negative integer")
    for value, name in (
        (shadow_step_voxels, "shadow_step_voxels"),
        (shadow_strength, "shadow_strength"),
        (max_skip_voxels, "max_skip_voxels"),
        (skip_safety, "skip_safety"),
    ):
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if skip_safety > 1.0:
        raise ValueError("skip_safety must be <= 1")

    if clim is None:
        vmin, vmax = data_min, data_max
    else:
        if len(clim) != 2:
            raise ValueError("clim must be (vmin, vmax)")
        vmin, vmax = float(clim[0]), float(clim[1])
    if not math.isfinite(vmin) or not math.isfinite(vmax) or vmax <= vmin:
        raise ValueError(f"clim must contain finite increasing values, got {(vmin, vmax)}")
    ffmpeg = shutil.which("ffmpeg") if frame_images_directory is None else None
    if frame_images_directory is None and ffmpeg is None:
        raise RuntimeError("ffmpeg was not found on PATH")

    output_path = (
        None
        if frame_images_directory is not None or output is None
        else Path(output)
    )
    if output_path is None and frame_images_directory is None:
        raise ValueError("output is required unless frame_images_directory is set")
    config_path = Path(config_output)
    transfer_path = Path(transfer_output)
    preintegrated_path = Path(preintegrated_output)
    indirection_path = Path(indirection_output)
    frame_images_path = None if frame_images_directory is None else Path(frame_images_directory)
    if output_path is not None and output_path.suffix.lower() != ".webm":
        raise ValueError(f"output must use a .webm suffix, got {output_path}")
    if transfer_path.suffix.lower() != ".png":
        raise ValueError(f"transfer_output must use a .png suffix, got {transfer_path}")
    if preintegrated_path.suffix.lower() != ".png":
        raise ValueError(
            "preintegrated_output must use a .png suffix, "
            f"got {preintegrated_path}"
        )
    if frame_images_path is not None and (
        frame_images_path.exists() or frame_images_path.is_symlink()
    ):
        raise FileExistsError(f"choose a new frame image directory: {frame_images_path}")
    if sparse_bricks and indirection_path.suffix.lower() != ".png":
        raise ValueError(
            f"indirection_output must use a .png suffix, got {indirection_path}"
        )
    final_assets = {
        "config_output": config_path.resolve(),
        "transfer_output": transfer_path.resolve(),
        "preintegrated_output": preintegrated_path.resolve(),
    }
    if output_path is not None:
        final_assets["output"] = output_path.resolve()
    if sparse_bricks:
        final_assets["indirection_output"] = indirection_path.resolve()
    if frame_images_path is not None:
        final_assets["frame_images_directory"] = frame_images_path.resolve()
    if len(set(final_assets.values())) != len(final_assets):
        collisions = [
            name
            for name, path in final_assets.items()
            if sum(candidate == path for candidate in final_assets.values()) > 1
        ]
        raise ValueError(
            "all bundle output paths must be different files; "
            f"collisions: {', '.join(collisions)}"
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    transfer_path.parent.mkdir(parents=True, exist_ok=True)
    preintegrated_path.parent.mkdir(parents=True, exist_ok=True)
    if sparse_bricks:
        indirection_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_frame_images: Path | None = None
    if frame_images_path is not None:
        temporary_frame_images = frame_images_path.with_name(
            f".{frame_images_path.name}.tmp-{uuid.uuid4().hex}"
        )

    temporary_video = (
        output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
        if output_path is not None else None
    )
    temporary_transfer = transfer_path.with_name(
        f".{transfer_path.stem}.tmp{transfer_path.suffix}"
    )
    temporary_preintegrated = preintegrated_path.with_name(
        f".{preintegrated_path.stem}.tmp{preintegrated_path.suffix}"
    )
    temporary_config = config_path.with_name(f".{config_path.name}.tmp")
    temporary_indirection = indirection_path.with_name(
        f".{indirection_path.stem}.tmp{indirection_path.suffix}"
    )
    temporary_paths = (
        *((temporary_video,) if temporary_video is not None else ()),
        temporary_transfer,
        temporary_preintegrated,
        temporary_config,
        *((temporary_indirection,) if sparse_bricks else ()),
    )
    for path in temporary_paths:
        path.unlink(missing_ok=True)

    try:
        transfer_rgba = _write_transfer_function(temporary_transfer, cmap, opacity)
        _write_preintegrated_transfer_function(
            temporary_preintegrated,
            transfer_rgba,
            preintegration_samples,
        )
    except BaseException:
        temporary_transfer.unlink(missing_ok=True)
        temporary_preintegrated.unlink(missing_ok=True)
        raise
    alpha_cutoff = 0.002
    visible_indices = np.flatnonzero(transfer_rgba[:, 3].astype(np.float32) / 255.0 > alpha_cutoff)
    if visible_indices.size == 0:
        temporary_transfer.unlink(missing_ok=True)
        temporary_preintegrated.unlink(missing_ok=True)
        raise ValueError("the opacity transfer function is completely invisible")
    # Half a quantisation bin below the first visible LUT entry is conservative
    # without classifying exact zero as occupied for a linear opacity curve.
    visible_threshold = max(float(visible_indices[0]) - 0.5, 0.0) / 255.0

    if auto_crop:
        try:
            crop_slices, crop_metadata = _visible_union_crop(
                frames,
                source_dimensions=source_dimensions,
                vmin=vmin,
                vmax=vmax,
                log_scale=log_scale,
                visible_threshold=visible_threshold,
                padding=crop_padding_xyz,
                align_to=helper_block if crop_align_to_helper else None,
            )
        except BaseException:
            temporary_transfer.unlink(missing_ok=True)
            temporary_preintegrated.unlink(missing_ok=True)
            raise
    else:
        crop_slices = tuple(slice(0, size) for size in source_dimensions)
        crop_metadata = {
            "visible_bounds": None,
            "bounds": [[0, size] for size in source_dimensions],
            "origin": [0, 0, 0],
        }

    crop_bounds = tuple(
        (int(axis_slice.start), int(axis_slice.stop)) for axis_slice in crop_slices
    )
    x_size, y_size, z_size = tuple(stop - start for start, stop in crop_bounds)
    crop_metadata.update(
        {
            "enabled": auto_crop,
            "applied": (x_size, y_size, z_size) != source_dimensions,
            "padding": list(crop_padding_xyz),
            "align_to_helper": crop_align_to_helper,
            "alignment": list(helper_block if crop_align_to_helper else (1, 1, 1)),
            "visible_threshold": visible_threshold,
            "bounds_convention": "XYZ half-open [start, stop)",
        }
    )

    brick_grid_dimensions: tuple[int, int, int] | None = None
    active_bricks: list[tuple[int, int, int]] = []
    if sparse_bricks:
        try:
            occupied_union, active_bricks = _sparse_brick_union(
                frames,
                crop_slices=crop_slices,  # type: ignore[arg-type]
                cropped_dimensions=(x_size, y_size, z_size),
                brick_size=brick_size_xyz,  # type: ignore[arg-type]
                vmin=vmin,
                vmax=vmax,
                log_scale=log_scale,
                visible_threshold=visible_threshold,
            )
            brick_grid_dimensions = tuple(
                int(size) for size in occupied_union.shape
            )
            if not active_bricks:
                raise ValueError(
                    "all frames are empty at the current transfer-function "
                    "visibility threshold; sparse brick atlas has no active slots"
                )
            indirection_rgb = _sparse_indirection_image(
                brick_grid_dimensions, active_bricks
            )
            Image.fromarray(indirection_rgb, "RGB").save(temporary_indirection)
        except BaseException:
            temporary_transfer.unlink(missing_ok=True)
            temporary_preintegrated.unlink(missing_ok=True)
            temporary_indirection.unlink(missing_ok=True)
            raise

    if sparse_bricks:
        main_tile_size = brick_size_xyz[:2]
        main_depth = len(active_bricks) * brick_size_xyz[2]
    else:
        main_tile_size = (x_size, y_size)
        main_depth = z_size
    main_stride = (
        main_tile_size[0] + 2 * main_gutter[0],
        main_tile_size[1] + 2 * main_gutter[1],
    )
    helper_dimensions = tuple(
        math.ceil(size / block) for size, block in zip((x_size, y_size, z_size), helper_block)
    )
    helper_stride = (
        helper_dimensions[0] + 2 * helper_gutter_xy[0],
        helper_dimensions[1] + 2 * helper_gutter_xy[1],
    )
    main_cols, main_rows, packed_helper = _optimise_combined_layout(
        main_depth=main_depth,
        main_stride=main_stride,
        helper_depth=helper_dimensions[2],
        helper_stride=helper_stride,
    )
    content_width, content_height = packed_helper["atlas_content_size"]
    atlas_width = content_width + content_width % 2
    atlas_height = content_height + content_height % 2
    playback_budget = _playback_budget((atlas_width, atlas_height), fps)
    for message in playback_budget["warnings"]:
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    main_layout: dict[str, Any] = {
        "origin": (0, 0),
        "cols": main_cols,
        "rows": main_rows,
        "dimensions": (x_size, y_size, z_size),
        "tile_size": main_tile_size,
        "tile_stride": main_stride,
        "gutter": main_gutter,
    }
    if sparse_bricks:
        assert brick_grid_dimensions is not None
        total_bricks = math.prod(brick_grid_dimensions)
        dense_density_voxels = x_size * y_size * z_size
        stored_density_voxels = len(active_bricks) * math.prod(brick_size_xyz)
        dense_stride = (
            x_size + 2 * main_gutter[0],
            y_size + 2 * main_gutter[1],
        )
        _, _, dense_packed_helper = _optimise_combined_layout(
            main_depth=z_size,
            main_stride=dense_stride,
            helper_depth=helper_dimensions[2],
            helper_stride=helper_stride,
        )
        dense_width, dense_height = dense_packed_helper["atlas_content_size"]
        dense_width += dense_width % 2
        dense_height += dense_height % 2
        dense_atlas_pixels = dense_width * dense_height
        sparse_atlas_pixels = atlas_width * atlas_height
        main_layout.update(
            {
                "encoding": "sparse_brick_slices",
                "brick_size": brick_size_xyz,
                "brick_grid_dimensions": brick_grid_dimensions,
                "active_bricks": len(active_bricks),
                "total_bricks": total_bricks,
                "active_fraction": len(active_bricks) / total_bricks,
                "union_across_frames": True,
                "slice_count": main_depth,
                "indirection_size": (
                    brick_grid_dimensions[0],
                    brick_grid_dimensions[1] * brick_grid_dimensions[2],
                ),
                "indirection_layout": "x_by_y_plus_z_times_y",
                "slot_encoding": "rgb24_slot_plus_one",
                "compression": {
                    "dense_density_voxels": dense_density_voxels,
                    "stored_density_voxels": stored_density_voxels,
                    "reduction": 1.0
                    - stored_density_voxels / dense_density_voxels,
                    "dense_equivalent_atlas_size": [dense_width, dense_height],
                    "dense_equivalent_atlas_pixels": dense_atlas_pixels,
                    "sparse_atlas_pixels": sparse_atlas_pixels,
                    "atlas_pixel_reduction": 1.0
                    - sparse_atlas_pixels / dense_atlas_pixels,
                },
            }
        )
    helper_layout: dict[str, Any] = {
        "origin": tuple(packed_helper["origin"]),
        "cols": int(packed_helper["cols"]),
        "rows": int(packed_helper["rows"]),
        "dimensions": helper_dimensions,
        "tile_size": helper_dimensions[:2],
        "tile_stride": helper_stride,
        "gutter": helper_gutter_xy,
        "placement": packed_helper["placement"],
    }

    encoder_threads = min(
        8,
        max(
            1,
            (os.cpu_count() or 1) - (worker_count if backend_name == "cpu" else 0),
        ),
    )
    bundle_id = uuid.uuid4().hex
    command = [
        ffmpeg or "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-video_size",
        f"{atlas_width}x{atlas_height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-metadata",
        f"volume_bundle_id={bundle_id}",
        "-vf",
        "scale=in_range=pc:out_range=pc,format=yuv420p",
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "pc",
        "-deadline",
        "good",
        "-cpu-used",
        str(encoder_speed),
        "-row-mt",
        "1",
        "-threads",
        str(encoder_threads),
        "-g",
        str(keyframe_interval),
        "-keyint_min",
        str(keyframe_interval),
    ]
    if lossless:
        command.extend(["-lossless", "1"])
    else:
        command.extend(["-crf", str(crf), "-b:v", "0"])
    command.extend(["-f", "webm", str(temporary_video or "unused.webm")])

    light_range = (0.45, 1.20)
    encoded_frame_count = (
        len(frames) if frame_images_path is not None else max(2, len(frames))
    )
    helper_stats: list[dict[str, float]] = []

    def bake_one(source_index: int) -> tuple[np.ndarray, dict[str, float]]:
        density = _normalise_density(
            frames[source_index][crop_slices],
            vmin,
            vmax,
            log_scale=log_scale,
        )
        helper_arguments = {
            "spacing": spacing_xyz,
            "block_size": helper_block,
            "visible_threshold": visible_threshold,
            "light_direction": light_direction_xyz,
            "shadow_steps": shadow_steps,
            "shadow_step_voxels": float(shadow_step_voxels),
            "shadow_strength": float(shadow_strength),
            "guard_cells": guard_cells,
            "max_skip_voxels": float(max_skip_voxels),
            "light_range": light_range,
        }
        if backend_name == "cuda":
            helper, stats = _bake_helper_volume_cuda(
                density,
                **helper_arguments,
                cp=cp,
                cuda_ndimage=cuda_ndimage,
            )
        else:
            helper, stats = _bake_helper_volume(density, **helper_arguments)
        if sparse_bricks:
            atlas = _build_sparse_atlas(
                density,
                helper,
                active_bricks=active_bricks,
                brick_size=brick_size_xyz,  # type: ignore[arg-type]
                main_layout=main_layout,
                helper_layout=helper_layout,
                atlas_size=(atlas_width, atlas_height),
            )
        else:
            atlas = _build_atlas(
                density,
                helper,
                main_layout=main_layout,
                helper_layout=helper_layout,
                atlas_size=(atlas_width, atlas_height),
            )
        return atlas, stats

    try:
        if frame_images_path is not None:
            assert temporary_frame_images is not None
            frame_images_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_frame_images.mkdir()
            try:
                for source_index in range(len(frames)):
                    atlas, stats = bake_one(source_index)
                    helper_stats.append(stats)
                    frame_path = temporary_frame_images / f"frame-{source_index:04d}.png"
                    Image.fromarray(atlas, mode="L").save(frame_path, format="PNG")
                    print(
                        f"\rprebaking atlas PNG {source_index + 1}/{len(frames)}",
                        end="",
                        flush=True,
                    )
                print()
            except BaseException:
                shutil.rmtree(temporary_frame_images, ignore_errors=True)
                raise
        else:
            with tempfile.TemporaryFile(mode="w+b") as error_log:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=error_log)
                assert process.stdin is not None

                def encode_results(
                    results: Iterable[tuple[np.ndarray, dict[str, float]]],
                ) -> None:
                    last_atlas: np.ndarray | None = None
                    for source_index, (atlas, stats) in enumerate(results):
                        helper_stats.append(stats)
                        process.stdin.write(atlas.tobytes())
                        last_atlas = atlas
                        print(
                            f"\rprebaking + encoding {source_index + 1}/{len(frames)}",
                            end="",
                            flush=True,
                        )
                    if len(frames) == 1:
                        assert last_atlas is not None
                        process.stdin.write(last_atlas.tobytes())

                try:
                    source_indices = range(len(frames))
                    if backend_name == "cpu" and worker_count > 1:
                        with ThreadPoolExecutor(
                            max_workers=worker_count, thread_name_prefix="volume-bake"
                        ) as executor:
                            pending = {
                                index: executor.submit(bake_one, index)
                                for index in range(min(worker_count, len(frames)))
                            }

                            def bounded_results() -> Iterator[
                                tuple[np.ndarray, dict[str, float]]
                            ]:
                                next_submit = len(pending)
                                for source_index in source_indices:
                                    future = pending.pop(source_index)
                                    yield future.result()
                                    if next_submit < len(frames):
                                        pending[next_submit] = executor.submit(
                                            bake_one, next_submit
                                        )
                                        next_submit += 1

                            encode_results(bounded_results())
                    else:
                        encode_results(map(bake_one, source_indices))
                    process.stdin.close()
                    return_code = process.wait()
                except (BrokenPipeError, OSError):
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                    process.wait()
                    return_code = process.returncode
                except BaseException:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass
                    if process.poll() is None:
                        process.terminate()
                    process.wait()
                    raise

                error_log.seek(0)
                stderr = error_log.read().decode("utf-8", errors="replace")
            print()
            if return_code != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {return_code}:\n{stderr}")

            assert temporary_video is not None and output_path is not None
            temporary_video.replace(output_path)
        temporary_transfer.replace(transfer_path)
        temporary_preintegrated.replace(preintegrated_path)
        if sparse_bricks:
            temporary_indirection.replace(indirection_path)
        if temporary_frame_images is not None:
            temporary_frame_images.replace(frame_images_path)
    except BaseException:
        if temporary_video is not None:
            temporary_video.unlink(missing_ok=True)
        if temporary_frame_images is not None:
            shutil.rmtree(temporary_frame_images, ignore_errors=True)
        temporary_transfer.unlink(missing_ok=True)
        temporary_preintegrated.unlink(missing_ok=True)
        if sparse_bricks:
            temporary_indirection.unlink(missing_ok=True)
        temporary_config.unlink(missing_ok=True)
        raise

    average_stats = {
        key: float(np.mean([stats[key] for stats in helper_stats]))
        for key in ("guard_fraction", "skippable_fraction", "mean_light")
    }
    metadata: dict[str, Any] = {
        "schema_version": 5 if sparse_bricks else 4,
        "bundle_id": bundle_id,
        "video": (
            None
            if frame_images_path is not None
            else _relative_asset_path(output_path, config_path)
        ),
        "video_bytes": (
            None if frame_images_path is not None else output_path.stat().st_size
        ),
        "transfer": _relative_asset_path(transfer_path, config_path),
        "preintegrated_transfer": _relative_asset_path(
            preintegrated_path, config_path
        ),
        "frames": len(frames),
        "encoded_frames": encoded_frame_count,
        "is_static": len(frames) == 1,
        "fps": fps,
        "keyframe_interval": keyframe_interval,
        "bake_backend": backend_name,
        "bake_device": bake_device,
        "bake_workers": worker_count,
        "encoder_threads": encoder_threads,
        "dimensions": [x_size, y_size, z_size],
        "source_dimensions": list(source_dimensions),
        "crop_origin": list(crop_metadata["origin"]),
        "crop_bounds": list(crop_metadata["bounds"]),
        "crop": crop_metadata,
        "spacing": list(spacing_xyz),
        "grid_location": "point",
        "physical_extent": [
            (x_size - 1) * spacing_xyz[0],
            (y_size - 1) * spacing_xyz[1],
            (z_size - 1) * spacing_xyz[2],
        ],
        "source_physical_extent": [
            (source_dimensions[0] - 1) * spacing_xyz[0],
            (source_dimensions[1] - 1) * spacing_xyz[1],
            (source_dimensions[2] - 1) * spacing_xyz[2],
        ],
        "crop_physical_origin": [
            crop_metadata["origin"][0] * spacing_xyz[0],
            crop_metadata["origin"][1] * spacing_xyz[1],
            crop_metadata["origin"][2] * spacing_xyz[2],
        ],
        "axis_order": "XYZ",
        "atlas_size": [atlas_width, atlas_height],
        "atlas_content_size": [content_width, content_height],
        "playback_budget": playback_budget,
        "main_atlas": {key: list(value) if isinstance(value, tuple) else value for key, value in main_layout.items()},
        "helper_atlas": {
            **{
                key: list(value) if isinstance(value, tuple) else value
                for key, value in helper_layout.items()
            },
            "encoding": "tagged_illumination_or_empty_distance",
            "tag_split": 0.5,
            "empty_code_range": [0.0, _EMPTY_CODE_MAX],
            "light_code_range": [_LIGHT_CODE_MIN, 1.0],
            "visible_threshold": visible_threshold,
            "alpha_cutoff": alpha_cutoff,
            "block_size": list(helper_block),
            "guard_cells": guard_cells,
            "max_skip_voxels": float(max_skip_voxels),
            "skip_safety": float(skip_safety),
            "light_range": list(light_range),
            "light_direction": list(light_direction_xyz),
            "shadow_steps": shadow_steps,
            "shadow_step_voxels": float(shadow_step_voxels),
            "shadow_strength": float(shadow_strength),
            "statistics": average_stats,
        },
        "scalar_name": scalar_name.strip(),
        "show_scalar_bar": show_scalar_bar,
        "clim": [vmin, vmax],
        "source_data_range": [data_min, data_max],
        "log_scale": log_scale,
        "scalar_mapping": {
            "type": "signed_log10_1p" if log_scale else "linear",
            "formula": (
                "f(x) = sign(x) * log10(1 + abs(x)); "
                "normalised = clip((f(x) - f(cmin)) / "
                "(f(cmax) - f(cmin)), 0, 1)"
                if log_scale
                else "normalised = clip((x - cmin) / (cmax - cmin), 0, 1)"
            ),
            "input_range": [vmin, vmax],
            "input_units": "physical_scalar",
            "output_range": [0.0, 1.0],
            "inverse_formula": (
                "x = sign(y) * (10 ** abs(y) - 1), where y is the "
                "interpolated signed-log value"
                if log_scale
                else "x = cmin + normalised * (cmax - cmin)"
            ),
            "clip": True,
        },
        "scalar_bits": 8,
        "color_range": "pc",
        "lossless": lossless,
        "encoder_speed": encoder_speed,
        "cmap": cmap,
        "transfer_function": {
            "cmap": cmap,
            "opacity": (
                "linear"
                if opacity is None
                else opacity
                if isinstance(opacity, str)
                else [float(value) for value in opacity]
            ),
            "size": 256,
            "preintegrated_size": [256, 256],
            "preintegration_samples": preintegration_samples,
            "encoding": "linear_rgb_unassociated_unit_extinction",
            "row": "start_density",
            "column": "end_density",
        },
        "samples_per_voxel": float(samples_per_voxel),
        "adaptive_threshold": 0.04,
        "density_scale": 1.0,
        "max_pixel_ratio": 2.0,
        "max_render_pixels": 2_073_600,
        "target_frame_ms": 120.0,
        # Legacy aliases ease inspection but refer only to the main density atlas.
        "cols": main_cols,
        "rows": main_rows,
        "depth": z_size,
        "tile_size": list(main_tile_size),
        "tile_stride": list(main_stride),
        "gutter": list(main_gutter),
    }
    if frame_images_path is not None:
        metadata["frame_images"] = [
            _relative_asset_path(frame_images_path / f"frame-{index:04d}.png", config_path)
            for index in range(len(frames))
        ]
        metadata["frame_image_format"] = "png"
    if sparse_bricks:
        metadata["indirection"] = _relative_asset_path(
            indirection_path, config_path
        )
        metadata["indirection_size"] = list(main_layout["indirection_size"])
        metadata["compression"] = main_layout["compression"]
    temporary_config.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary_config.replace(config_path)

    print(
        f"✓ {frame_images_path or output_path}  {len(frames)}f@{fps}fps  "
        f"volume={source_dimensions[0]}×{source_dimensions[1]}×{source_dimensions[2]}"
        f"→{x_size}×{y_size}×{z_size}  "
        f"atlas={atlas_width}×{atlas_height}"
    )
    print(
        f"✓ helper={helper_dimensions[0]}×{helper_dimensions[1]}×{helper_dimensions[2]} "
        f"placement={helper_layout['placement']}  skippable≈{average_stats['skippable_fraction']:.1%}"
    )
    if sparse_bricks:
        compression = main_layout["compression"]
        print(
            f"✓ sparse bricks={main_layout['active_bricks']}/{main_layout['total_bricks']} "
            f"stored-density reduction={compression['reduction']:.1%}  "
            f"atlas-pixel reduction={compression['atlas_pixel_reduction']:.1%}  "
            f"indirection={indirection_path}"
        )
    print(
        f"✓ baking={backend_name} ({bake_device})  "
        f"encoder_threads={encoder_threads}  encoder_speed={encoder_speed}"
    )
    print(f"✓ {transfer_path} + {preintegrated_path} + {config_path}")
    return metadata
