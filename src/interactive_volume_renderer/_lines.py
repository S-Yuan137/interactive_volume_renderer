"""Time-coherent magnetic field-line tracking for the MHD volume viewer.

Every displayed polyline is integrated directly in the instantaneous magnetic
field.  Temporal coherence is obtained with a lightweight predict-and-project
step: advect the previous line with the plasma velocity, then search a small
cross-section in the next frame for the magnetic field line closest to that
prediction.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np


KM_S_MYR_TO_PC = 1.0227121650537077


@dataclass(frozen=True)
class FrameSource:
    """One core or a group of cores in an unwrapped simulation frame."""

    snapshot: int
    path: Path | str
    refpoint: tuple[int, int, int]
    unwrapped_refpoint: tuple[int, int, int]
    shape: tuple[int, int, int]
    time_myr: float
    pixel_size_pc: float
    original_shape: tuple[int, int, int]
    components: tuple[FrameSource, ...] = ()


@dataclass(frozen=True)
class TrackingConfig:
    """Numerical and visual policy for the first-pass field-line tracker."""

    threshold: int = -2
    velocity_to_pc_per_myr: float = KM_S_MYR_TO_PC
    line_count: int = 12
    points_per_line: int = 257
    matching_points_per_line: int = 65
    integration_step_voxels: float = 0.75
    half_length_voxels: float = 24.0
    maximum_integration_steps: int = 2048
    replacement_fade_frames: int = 4
    search_radius_voxels: float = 2.5
    search_directions: int = 8
    refinement_scale: float = 0.4
    beta_physical: float = 0.9
    seed_density_quantile: float = 0.995
    seed_candidate_limit: int = 200_000
    minimum_field_magnitude: float = 1.0e-8
    position_weight: float = 1.0
    tangent_weight: float = 0.18
    curvature_weight: float = 0.025
    anchor_weight: float = 0.06
    visual_weight: float = 0.12
    termination_weight: float = 0.2

    def validate(self) -> None:
        if self.line_count < 1:
            raise ValueError("line_count must be positive")
        if self.points_per_line < 5 or self.points_per_line % 2 == 0:
            raise ValueError("points_per_line must be an odd integer >= 5")
        if self.matching_points_per_line < 5 or self.matching_points_per_line % 2 == 0:
            raise ValueError("matching_points_per_line must be an odd integer >= 5")
        if not math.isfinite(self.integration_step_voxels) or self.integration_step_voxels <= 0:
            raise ValueError("integration_step_voxels must be finite and positive")
        if not math.isfinite(self.half_length_voxels) or self.half_length_voxels <= 0:
            raise ValueError("half_length_voxels must be finite and positive")
        if not math.isfinite(self.velocity_to_pc_per_myr) or self.velocity_to_pc_per_myr <= 0:
            raise ValueError("velocity_to_pc_per_myr must be finite and positive")
        if self.search_directions < 4:
            raise ValueError("search_directions must be at least 4")
        if self.maximum_integration_steps < self.points_per_line // 2:
            raise ValueError("maximum_integration_steps is too small for points_per_line")
        if self.replacement_fade_frames < 1:
            raise ValueError("replacement_fade_frames must be positive")
        if not 0.0 <= self.beta_physical <= 1.0:
            raise ValueError("beta_physical must be in [0, 1]")
        if not 0.0 <= self.seed_density_quantile < 1.0:
            raise ValueError("seed_density_quantile must be in [0, 1)")


@dataclass
class StreamlineResult:
    """Compact in-memory result before NPZ/JSON serialisation."""

    points: np.ndarray
    valid: np.ndarray
    confidence: np.ndarray
    objective: np.ndarray
    visibility: np.ndarray
    seed_valid: np.ndarray
    field_strength: np.ndarray
    snapshots: np.ndarray
    times_myr: np.ndarray
    core_bounds: np.ndarray
    source_dimensions: np.ndarray
    canvas_origin: np.ndarray
    spacing_pc: np.ndarray
    config: TrackingConfig
    core_component_bounds: np.ndarray | None = None


def _validated_frame_box(frame: FrameSource) -> tuple[np.ndarray, np.ndarray]:
    for name in ("refpoint", "unwrapped_refpoint", "shape", "original_shape"):
        values = np.asarray(getattr(frame, name), dtype=np.float64)
        if (
            values.shape != (3,)
            or not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all()
            or (np.abs(values) >= np.iinfo(np.int64).max).any()
        ):
            raise ValueError(f"{frame.path}: {name} must contain three finite integers")
        if name in ("shape", "original_shape") and (values <= 0).any():
            raise ValueError(f"{frame.path}: {name} must be positive")
    if not math.isfinite(frame.time_myr):
        raise ValueError(f"{frame.path}: time_myr must be finite")
    if not math.isfinite(frame.pixel_size_pc) or frame.pixel_size_pc <= 0.0:
        raise ValueError(f"{frame.path}: pixel_size_pc must be finite and positive")
    if not math.isfinite(frame.snapshot) or frame.snapshot != int(frame.snapshot):
        raise ValueError(f"{frame.path}: snapshot must be a finite integer")
    return (
        np.asarray(frame.unwrapped_refpoint, dtype=np.int64),
        np.asarray(frame.shape, dtype=np.int64),
    )


def _copy_component_core(
    core: Any,
    component: FrameSource,
    region: tuple[slice, ...],
    density: np.ndarray,
    mask: np.ndarray,
    fields: dict[str, np.ndarray],
) -> None:
    component_density = np.asarray(core.rho, dtype=np.float32)
    component_mask = np.asarray(core.mask)
    if component_density.shape != component.shape or component_mask.shape != component.shape:
        raise ValueError(f"{component.path}: density and mask must match component shape")
    if not np.isfinite(component_mask).all():
        raise ValueError(f"{component.path}: threshold mask must be finite")
    component_mask = component_mask.astype(bool)
    if not np.isfinite(component_density[component_mask]).all():
        raise ValueError(f"{component.path}: masked density must be finite")
    overlap = mask[region].astype(bool) & component_mask
    if not np.allclose(density[region][overlap], component_density[overlap], rtol=1.0e-5, atol=1.0e-6):
        raise ValueError(f"{component.path}: inconsistent overlapping densities")
    np.copyto(density[region], component_density, where=component_mask)
    mask[region][component_mask] = 1.0
    for name, destination in fields.items():
        try:
            values = np.asarray(_core_vector(core, name), dtype=np.float32)
        except AttributeError as error:
            raise ValueError(f"{component.path}: missing vector component {name}") from error
        if values.shape != component.shape:
            raise ValueError(f"{component.path}: {name} must match component shape")
        target = destination[region]
        available = np.isfinite(values)
        occupied = np.isfinite(target)
        overlap = available & occupied
        if not np.allclose(target[overlap], values[overlap], rtol=1.0e-5, atol=1.0e-7):
            raise ValueError(f"{component.path}: inconsistent overlapping vector component {name}")
        np.copyto(target, values, where=available & ~occupied)


def load_frame_core(frame: FrameSource, threshold: float, *, source_loader) -> Any:
    """Load one core, or merge component pickles sequentially into a virtual core."""

    if not frame.components:
        return source_loader(frame.path)

    origin, shape = _validated_frame_box(frame)
    regions = []
    for component in frame.components:
        if component.components:
            raise ValueError("composite frame components must be ordinary frames")
        component_origin, component_shape = _validated_frame_box(component)
        if (
            component.snapshot != frame.snapshot
            or component.original_shape != frame.original_shape
            or not math.isclose(component.time_myr, frame.time_myr, rel_tol=1.0e-6, abs_tol=1.0e-8)
            or not math.isclose(
                component.pixel_size_pc, frame.pixel_size_pc, rel_tol=1.0e-6, abs_tol=1.0e-8
            )
        ):
            raise ValueError(f"{component.path}: component metadata differs from composite frame")
        start = component_origin - origin
        stop = start + component_shape
        if (start < 0).any() or (stop > shape).any():
            raise ValueError(f"{component.path}: component box lies outside composite frame")
        regions.append(tuple(slice(int(low), int(high)) for low, high in zip(start, stop)))

    density = np.zeros(tuple(shape), dtype=np.float32)
    mask = np.zeros(tuple(shape), dtype=np.float32)
    fields = {
        name: np.full(tuple(shape), np.nan, dtype=np.float32)
        for name in ("Bx", "By", "Bz", "Vx", "Vy", "Vz")
    }
    for component, region in zip(frame.components, regions):
        core = source_loader(component.path)
        _copy_component_core(core, component, region, density, mask, fields)
        del core
    return SimpleNamespace(
        rho=density,
        mask=mask.astype(bool),
        vx=fields["Vx"],
        vy=fields["Vy"],
        vz=fields["Vz"],
        Bx=fields["Bx"],
        By=fields["By"],
        Bz=fields["Bz"],
    )


def _core_vector(core: Any, name: str) -> np.ndarray:
    attribute = {"Vx": "vx", "Vy": "vy", "Vz": "vz"}.get(name, name)
    return getattr(core, attribute)


def _as_vector_field(core: Any, names: Sequence[str]) -> tuple[np.ndarray, ...]:
    try:
        fields = tuple(np.asarray(_core_vector(core, name)) for name in names)
    except AttributeError as error:
        raise ValueError(f"{core!r} does not contain vector components {tuple(names)!r}") from error
    if any(field.shape != fields[0].shape for field in fields[1:]):
        raise ValueError(f"vector components {tuple(names)!r} do not share one shape")
    return fields


def trilinear_sample(
    field: np.ndarray,
    points: np.ndarray,
    *,
    fill_value: float = np.nan,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample an XYZ scalar field at one or more floating voxel positions."""

    values = np.asarray(field)
    locations = np.asarray(points, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"field must be 3-D XYZ, got {values.shape}")
    if locations.shape[-1] != 3:
        raise ValueError("points must end in an XYZ axis")

    original_shape = locations.shape[:-1]
    flat = locations.reshape(-1, 3)
    size = np.asarray(values.shape, dtype=np.int64)
    valid = np.isfinite(flat).all(axis=1) & (flat >= 0.0).all(axis=1)
    valid &= (flat <= (size - 1)).all(axis=1)
    output = np.full(flat.shape[0], fill_value, dtype=np.float64)
    if not valid.any():
        return output.reshape(original_shape), valid.reshape(original_shape)

    selected = flat[valid]
    lower = np.floor(selected).astype(np.int64)
    lower = np.minimum(lower, np.maximum(size - 2, 0))
    upper = np.minimum(lower + 1, size - 1)
    fraction = selected - lower

    x0, y0, z0 = lower.T
    x1, y1, z1 = upper.T
    fx, fy, fz = fraction.T
    c000 = values[x0, y0, z0]
    c100 = values[x1, y0, z0]
    c010 = values[x0, y1, z0]
    c110 = values[x1, y1, z0]
    c001 = values[x0, y0, z1]
    c101 = values[x1, y0, z1]
    c011 = values[x0, y1, z1]
    c111 = values[x1, y1, z1]
    corners = (c000, c100, c010, c110, c001, c101, c011, c111)
    finite = np.isfinite(corners)
    supported = np.ones(selected.shape[0], dtype=bool)
    if not finite.all():
        weights = np.asarray(
            (
                (1.0 - fx) * (1.0 - fy) * (1.0 - fz),
                fx * (1.0 - fy) * (1.0 - fz),
                (1.0 - fx) * fy * (1.0 - fz),
                fx * fy * (1.0 - fz),
                (1.0 - fx) * (1.0 - fy) * fz,
                fx * (1.0 - fy) * fz,
                (1.0 - fx) * fy * fz,
                fx * fy * fz,
            )
        )
        supported = (finite | (weights == 0.0)).all(axis=0)
        c000, c100, c010, c110, c001, c101, c011, c111 = (
            np.where(available, corner, 0.0) for corner, available in zip(corners, finite)
        )
    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    sampled = c0 * (1.0 - fz) + c1 * fz
    supported &= np.isfinite(sampled)
    indices = np.flatnonzero(valid)
    output[indices[supported]] = sampled[supported]
    valid[indices] = supported
    return output.reshape(original_shape), valid.reshape(original_shape)


def sample_vector(
    fields: Sequence[np.ndarray], points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sample three scalar component arrays as one vector field."""

    if len(fields) != 3:
        raise ValueError("a vector field needs exactly three components")
    components = []
    validity = None
    for field in fields:
        component, valid = trilinear_sample(field, points)
        components.append(component)
        validity = valid if validity is None else validity & valid
    vectors = np.stack(components, axis=-1)
    assert validity is not None
    validity &= np.isfinite(vectors).all(axis=-1)
    vectors[~validity] = np.nan
    return vectors, validity


def _unit_vectors(vectors: np.ndarray, minimum_magnitude: float) -> tuple[np.ndarray, np.ndarray]:
    magnitude = np.linalg.norm(vectors, axis=-1)
    valid = np.isfinite(magnitude) & (magnitude >= minimum_magnitude)
    result = np.zeros_like(vectors, dtype=np.float64)
    np.divide(vectors, magnitude[..., None], out=result, where=valid[..., None])
    return result, valid


def _rk2_field_step(
    fields: Sequence[np.ndarray],
    position: np.ndarray,
    signed_step: float,
    minimum_magnitude: float,
) -> tuple[np.ndarray, bool]:
    first, first_inside = sample_vector(fields, position[None, :])
    first_unit, first_valid = _unit_vectors(first, minimum_magnitude)
    if not bool(first_inside[0] and first_valid[0]):
        return position, False
    midpoint = position + 0.5 * signed_step * first_unit[0]
    second, second_inside = sample_vector(fields, midpoint[None, :])
    second_unit, second_valid = _unit_vectors(second, minimum_magnitude)
    if not bool(second_inside[0] and second_valid[0]):
        return position, False
    target = position + signed_step * second_unit[0]
    bounds = np.asarray(fields[0].shape, dtype=np.float64) - 1.0
    if not np.isfinite(target).all() or (target < 0.0).any() or (target > bounds).any():
        return position, False
    crossings = [np.array([0.0, 1.0])]
    for start, stop in zip(position, target):
        if start != stop:
            planes = np.arange(math.floor(min(start, stop)) + 1, math.ceil(max(start, stop)))
            crossings.append((planes - start) / (stop - start))
    fractions = np.unique(np.concatenate(crossings))
    midpoints = 0.5 * (fractions[:-1] + fractions[1:])
    samples = np.concatenate(
        (position + midpoints[:, None] * (target - position), target[None, :]), axis=0
    )
    _, segment_valid = sample_vector(fields, samples)
    if not segment_valid.all():
        return position, False
    return target, True


def integrate_streamline(
    fields: Sequence[np.ndarray],
    seed: np.ndarray,
    config: TrackingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate one finite, instantaneous magnetic field line in both directions."""

    point_count = config.points_per_line
    center = point_count // 2
    requested_step = config.half_length_voxels / center
    step = min(config.integration_step_voxels, requested_step)
    points = np.repeat(np.asarray(seed, dtype=np.float64)[None, :], point_count, axis=0)
    valid = np.zeros(point_count, dtype=bool)
    valid[center] = True

    for direction in (-1, 1):
        position = points[center].copy()
        for offset in range(1, center + 1):
            index = center + direction * offset
            position, succeeded = _rk2_field_step(
                fields,
                position,
                direction * step,
                config.minimum_field_magnitude,
            )
            points[index] = position
            valid[index] = succeeded
            if not succeeded:
                remaining = range(offset + 1, center + 1)
                for remaining_offset in remaining:
                    points[center + direction * remaining_offset] = position
                break
    return points.astype(np.float32), valid


def _resample_branch(points: list[np.ndarray], count: int) -> np.ndarray:
    """Resample a seed-to-boundary branch without changing its geometry."""

    if count < 1:
        return np.empty((0, 3), dtype=np.float32)
    polyline = np.asarray(points, dtype=np.float64)
    if polyline.shape[0] == 1:
        return np.repeat(polyline.astype(np.float32), count, axis=0)
    lengths = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    if cumulative[-1] <= 1.0e-12:
        return np.repeat(polyline[:1].astype(np.float32), count, axis=0)
    samples = np.linspace(0.0, cumulative[-1], count)
    output = np.empty((count, 3), dtype=np.float64)
    for axis in range(3):
        output[:, axis] = np.interp(samples, cumulative, polyline[:, axis])
    return output.astype(np.float32)


def integrate_streamline_to_bounds(
    fields: Sequence[np.ndarray],
    seed: np.ndarray,
    config: TrackingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace both directions until the instantaneous CoreCube field boundary."""

    seed_array = np.asarray(seed, dtype=np.float64)
    branches: dict[int, list[np.ndarray]] = {-1: [seed_array.copy()], 1: [seed_array.copy()]}
    for direction in (-1, 1):
        position = seed_array.copy()
        for _ in range(config.maximum_integration_steps):
            position, succeeded = _rk2_field_step(
                fields,
                position,
                direction * config.integration_step_voxels,
                config.minimum_field_magnitude,
            )
            if not succeeded:
                break
            branches[direction].append(position.copy())

    center = config.points_per_line // 2
    negative = _resample_branch(branches[-1], center + 1)[::-1]
    positive = _resample_branch(branches[1], center + 1)
    points = np.concatenate((negative[:-1], positive), axis=0)
    valid = np.ones(config.points_per_line, dtype=bool)
    if len(branches[-1]) == 1:
        valid[:center] = False
    if len(branches[1]) == 1:
        valid[center + 1 :] = False
    return points.astype(np.float32, copy=False), valid


def _center_window(
    points: np.ndarray,
    valid: np.ndarray,
    *,
    half_length: float,
    output_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a fixed physical window around a stored line's seed point."""

    center = points.shape[0] // 2
    output_center = output_count // 2
    output = np.repeat(points[center][None, :], output_count, axis=0).astype(np.float32)
    output_valid = np.zeros(output_count, dtype=bool)
    output_valid[output_center] = bool(valid[center])

    for direction in (-1, 1):
        indices = range(center, -1, -1) if direction < 0 else range(center, points.shape[0])
        branch_points: list[np.ndarray] = []
        for index in indices:
            if not valid[index]:
                break
            branch_points.append(np.asarray(points[index], dtype=np.float64))
        if not branch_points:
            continue
        polyline = np.asarray(branch_points)
        cumulative = np.concatenate(
            ([0.0], np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1)))
        )
        target = np.linspace(0.0, half_length, output_center + 1)
        inside = target <= cumulative[-1] + 1.0e-8
        target = np.minimum(target, cumulative[-1])
        sampled = np.empty((output_center + 1, 3), dtype=np.float64)
        for axis in range(3):
            sampled[:, axis] = np.interp(target, cumulative, polyline[:, axis])
        for offset in range(1, output_center + 1):
            output[output_center + direction * offset] = sampled[offset]
            output_valid[output_center + direction * offset] = inside[offset]
    return output, output_valid


def _line_tangents(points: np.ndarray) -> np.ndarray:
    differences = np.gradient(points.astype(np.float64), axis=0)
    magnitude = np.linalg.norm(differences, axis=1)
    tangents = np.zeros_like(differences)
    np.divide(differences, magnitude[:, None], out=tangents, where=magnitude[:, None] > 1.0e-10)
    return tangents


def _line_objective(
    candidate: np.ndarray,
    candidate_valid: np.ndarray,
    predicted: np.ndarray,
    predicted_valid: np.ndarray,
    previous: np.ndarray,
    previous_valid: np.ndarray,
    candidate_anchor: np.ndarray,
    predicted_anchor: np.ndarray,
    config: TrackingConfig,
) -> float:
    point_count = candidate.shape[0]
    coordinate = np.linspace(-1.0, 1.0, point_count)
    weights = np.exp(-0.5 * (coordinate / 0.48) ** 2)
    common = candidate_valid & predicted_valid
    if common.sum() < max(5, point_count // 4):
        return float("inf")
    weights = weights * common
    weight_sum = float(weights.sum())
    length_scale = max(config.half_length_voxels, 1.0)

    position = float(
        np.sum(weights * np.sum((candidate - predicted) ** 2, axis=1))
        / (length_scale * length_scale * weight_sum)
    )
    candidate_tangent = _line_tangents(candidate)
    predicted_tangent = _line_tangents(predicted)
    tangent_dot = np.sum(candidate_tangent * predicted_tangent, axis=1)
    tangent = float(np.sum(weights * (1.0 - np.clip(tangent_dot, -1.0, 1.0)) ** 2) / weight_sum)

    candidate_curvature = np.gradient(candidate_tangent, axis=0)
    predicted_curvature = np.gradient(predicted_tangent, axis=0)
    curvature = float(
        length_scale
        * length_scale
        * np.sum(weights * np.sum((candidate_curvature - predicted_curvature) ** 2, axis=1))
        / weight_sum
    )

    previous_common = candidate_valid & previous_valid
    if previous_common.any():
        previous_weights = np.exp(-0.5 * (coordinate / 0.48) ** 2) * previous_common
        visual = float(
            np.sum(previous_weights * np.sum((candidate - previous) ** 2, axis=1))
            / (length_scale * length_scale * max(float(previous_weights.sum()), 1.0))
        )
    else:
        visual = position

    anchor = float(
        np.sum((candidate_anchor - predicted_anchor) ** 2)
        / max(config.search_radius_voxels**2, 1.0e-6)
    )
    termination = 1.0 - float(candidate_valid.mean())
    physical = (
        config.position_weight * position
        + config.tangent_weight * tangent
        + config.curvature_weight * curvature
        + config.anchor_weight * anchor
        + config.termination_weight * termination
    )
    return (
        config.beta_physical * physical
        + (1.0 - config.beta_physical) * config.visual_weight * visual
    )


def _cross_section_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unit, valid = _unit_vectors(np.asarray(direction, dtype=np.float64)[None, :], 1.0e-12)
    if not valid[0]:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    normal = unit[0]
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(normal, reference))) > 0.85:
        reference = np.array([0.0, 1.0, 0.0])
    first = np.cross(normal, reference)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    second /= np.linalg.norm(second)
    return first, second


def _candidate_offsets(config: TrackingConfig, radius: float) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, config.search_directions, endpoint=False)
    ring = np.column_stack((np.cos(angles), np.sin(angles))) * radius
    return np.vstack((np.zeros((1, 2)), ring))


def _advect_prediction(
    velocity_fields: Sequence[np.ndarray],
    previous_local_points: np.ndarray,
    previous_valid: np.ndarray,
    dt_myr: float,
    pixel_size_pc: float,
    velocity_to_pc_per_myr: float,
) -> tuple[np.ndarray, np.ndarray]:
    velocity, inside = sample_vector(velocity_fields, previous_local_points)
    valid = previous_valid & inside & np.isfinite(velocity).all(axis=1)
    displacement = np.zeros_like(previous_local_points, dtype=np.float64)
    displacement[valid] = (
        velocity[valid] * dt_myr * velocity_to_pc_per_myr / pixel_size_pc
    )
    return displacement, valid


def _local_to_source(points: np.ndarray, frame: FrameSource, canvas_origin: np.ndarray) -> np.ndarray:
    offset = np.asarray(frame.unwrapped_refpoint, dtype=np.float64) - canvas_origin
    return np.asarray(points, dtype=np.float64) + offset


def _source_to_local(points: np.ndarray, frame: FrameSource, canvas_origin: np.ndarray) -> np.ndarray:
    offset = np.asarray(frame.unwrapped_refpoint, dtype=np.float64) - canvas_origin
    return np.asarray(points, dtype=np.float64) - offset


def _seed_candidates(core: Any, config: TrackingConfig) -> tuple[np.ndarray, np.ndarray]:
    density = np.asarray(core.rho)
    mask = np.asarray(core.mask, dtype=bool)
    if density.shape != mask.shape:
        raise ValueError("density and threshold mask have different shapes")

    fields = _as_vector_field(core, ("Bx", "By", "Bz"))
    available = mask & np.isfinite(density)
    for field in fields:
        available &= np.isfinite(field)
    available &= sum(np.square(field) for field in fields) > config.minimum_field_magnitude**2
    indices = np.flatnonzero(available)
    if not len(indices):
        return np.empty((0, 3)), np.empty(0)
    if len(indices) > config.seed_candidate_limit:
        indices = indices[np.linspace(0, len(indices) - 1, config.seed_candidate_limit, dtype=int)]
    candidate_coordinates = np.column_stack(np.unravel_index(indices, density.shape)).astype(np.float64)
    candidate_values = density.ravel()[indices].astype(np.float64)
    cutoff = float(np.quantile(candidate_values, config.seed_density_quantile))
    keep = candidate_values >= cutoff
    if keep.sum() < min(config.line_count, len(candidate_values)):
        keep[np.argsort(candidate_values)[-config.line_count:]] = True
    candidate_coordinates = candidate_coordinates[keep]
    candidate_values = candidate_values[keep]
    margin = max(config.integration_step_voxels, 0.5)
    interior = (candidate_coordinates >= margin).all(axis=1)
    interior &= (
        candidate_coordinates
        <= np.asarray(density.shape, dtype=np.float64) - 1.0 - margin
    ).all(axis=1)
    if interior.sum() >= min(config.line_count, len(candidate_coordinates)):
        candidate_coordinates = candidate_coordinates[interior]
        candidate_values = candidate_values[interior]
    return candidate_coordinates, candidate_values


def _select_spaced_seeds(
    candidate_coordinates: np.ndarray,
    candidate_values: np.ndarray,
    count: int,
    *,
    occupied: np.ndarray | None = None,
) -> np.ndarray:
    if candidate_coordinates.shape[0] < count:
        raise ValueError("not enough seed candidates")

    value_min = float(candidate_values.min(initial=0.0))
    value_span = max(float(candidate_values.max(initial=1.0)) - value_min, 1.0e-12)
    importance = 0.25 + 0.75 * (candidate_values - value_min) / value_span
    selected_indices: list[int] = []
    if occupied is not None and occupied.size:
        minimum_distance_sq = np.min(
            np.sum(
                (candidate_coordinates[:, None, :] - np.asarray(occupied)[None, :, :]) ** 2,
                axis=2,
            ),
            axis=1,
        )
    else:
        first = int(np.argmax(candidate_values))
        selected_indices.append(first)
        minimum_distance_sq = np.sum(
            (candidate_coordinates - candidate_coordinates[first]) ** 2,
            axis=1,
        )
    while len(selected_indices) < count:
        score = minimum_distance_sq * importance
        score[selected_indices] = -1.0
        next_index = int(np.argmax(score))
        if score[next_index] < 0.0:
            next_index = int(np.argmax(candidate_values))
        selected_indices.append(next_index)
        distance_sq = np.sum(
            (candidate_coordinates - candidate_coordinates[next_index]) ** 2,
            axis=1,
        )
        minimum_distance_sq = np.minimum(minimum_distance_sq, distance_sq)
    return candidate_coordinates[selected_indices]


def _initial_seeds(core: Any, config: TrackingConfig) -> np.ndarray:
    candidates, values = _seed_candidates(core, config)
    if not len(candidates):
        return candidates
    return _select_spaced_seeds(candidates, values, min(config.line_count, len(candidates)))


def _replacement_seed(
    candidates: tuple[np.ndarray, np.ndarray],
    occupied_seeds: np.ndarray,
) -> np.ndarray:
    coordinates, values = candidates
    return _select_spaced_seeds(
        coordinates,
        values,
        1,
        occupied=occupied_seeds,
    )[0]


def _project_one_line(
    magnetic_fields: Sequence[np.ndarray],
    predicted_source: np.ndarray,
    predicted_valid: np.ndarray,
    previous_source: np.ndarray,
    previous_valid: np.ndarray,
    current_frame: FrameSource,
    canvas_origin: np.ndarray,
    config: TrackingConfig,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    center = config.matching_points_per_line // 2
    predicted_anchor_source = predicted_source[center]
    predicted_anchor_local = _source_to_local(
        predicted_anchor_source[None, :], current_frame, canvas_origin
    )[0]
    bounds = np.asarray(current_frame.shape, dtype=np.float64) - 1.001
    if (
        not predicted_valid[center]
        or not np.isfinite(predicted_anchor_local).all()
        or (predicted_anchor_local < 0.001).any()
        or (predicted_anchor_local > bounds).any()
    ):
        return None

    field_at_anchor, field_valid = sample_vector(
        magnetic_fields, predicted_anchor_local[None, :]
    )
    if not field_valid[0]:
        direction = np.array([0.0, 0.0, 1.0])
    else:
        direction = field_at_anchor[0]
    first_basis, second_basis = _cross_section_basis(direction)
    matching_config = TrackingConfig(
        **{
            **asdict(config),
            "points_per_line": config.matching_points_per_line,
        }
    )

    evaluated: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

    def evaluate(center_seed: np.ndarray, radius: float) -> None:
        for offset in _candidate_offsets(config, radius):
            seed = center_seed + offset[0] * first_basis + offset[1] * second_basis
            if (seed < 0.0).any() or (seed > bounds).any():
                continue
            local_line, valid = integrate_streamline(magnetic_fields, seed, matching_config)
            source_line = _local_to_source(local_line, current_frame, canvas_origin)
            objective = _line_objective(
                source_line,
                valid,
                predicted_source,
                predicted_valid,
                previous_source,
                previous_valid,
                _local_to_source(seed[None, :], current_frame, canvas_origin)[0],
                predicted_anchor_source,
                config,
            )
            if math.isfinite(objective):
                evaluated.append((objective, seed.copy(), source_line, valid.copy()))

    evaluate(predicted_anchor_local, config.search_radius_voxels)
    if not evaluated:
        return None

    evaluated.sort(key=lambda item: item[0])
    coarse_best = evaluated[0][1]
    evaluate(coarse_best, config.search_radius_voxels * config.refinement_scale)
    evaluated.sort(key=lambda item: item[0])
    best = evaluated[0]
    second_value = evaluated[1][0] if len(evaluated) > 1 else best[0] * 2.0 + 1.0e-6
    best_value = best[0]
    fit = math.exp(-best_value / 0.35) if math.isfinite(best_value) else 0.0
    relative_gap = max(second_value - best_value, 0.0) / max(abs(second_value), 1.0e-6)
    separation = 1.0 - math.exp(-relative_gap / 0.08)
    confidence = fit * (0.45 + 0.55 * separation)
    confidence *= 0.35 + 0.65 * float(best[3].mean())
    full_local, full_valid = integrate_streamline_to_bounds(
        magnetic_fields,
        best[1],
        config,
    )
    full_source = _local_to_source(full_local, current_frame, canvas_origin)
    return (
        full_source.astype(np.float32),
        full_valid,
        float(np.clip(confidence, 0.0, 1.0)),
        float(best_value),
    )


def _line_field_strength(
    magnetic_fields: Sequence[np.ndarray],
    local_points: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    vectors, inside = sample_vector(magnetic_fields, local_points)
    strength = np.linalg.norm(vectors, axis=1).astype(np.float32)
    strength[~(inside & valid & np.isfinite(strength))] = np.nan
    return strength


def _frame_core_cell_bounds(
    frame: FrameSource,
    canvas_origin: np.ndarray,
) -> np.ndarray:
    start = np.asarray(frame.unwrapped_refpoint, dtype=np.float64) - canvas_origin
    return np.stack(
        (
            start - 0.5,
            start + np.asarray(frame.shape, dtype=np.float64) - 0.5,
        )
    ).astype(np.float32)


def track_streamlines(
    frames: Sequence[FrameSource],
    *,
    source_dimensions: Sequence[int],
    canvas_origin: Sequence[int],
    config: TrackingConfig,
    source_loader,
) -> StreamlineResult:
    """Track a small set of field lines across an ordered MHD core sequence."""

    config.validate()
    if not frames:
        raise ValueError("at least one frame is required")
    source_dimensions_array = np.asarray(source_dimensions, dtype=np.int32)
    canvas_origin_array = np.asarray(canvas_origin, dtype=np.float64)
    frame_count = len(frames)
    rendered_line_count = config.line_count * 2
    points = np.zeros(
        (frame_count, rendered_line_count, config.points_per_line, 3), dtype=np.float32
    )
    valid = np.zeros(
        (frame_count, rendered_line_count, config.points_per_line), dtype=bool
    )
    confidence = np.zeros((frame_count, rendered_line_count), dtype=np.float32)
    objective = np.full((frame_count, rendered_line_count), np.inf, dtype=np.float32)
    visibility = np.zeros((frame_count, rendered_line_count), dtype=np.float32)
    seed_valid = np.zeros((frame_count, rendered_line_count), dtype=bool)
    field_strength = np.full(
        (frame_count, rendered_line_count, config.points_per_line),
        np.nan,
        dtype=np.float32,
    )
    core_bounds = np.stack(
        [_frame_core_cell_bounds(frame, canvas_origin_array) for frame in frames]
    )
    maximum_components = max(len(frame.components) or 1 for frame in frames)
    core_component_bounds = np.full(
        (frame_count, maximum_components, 2, 3), np.nan, dtype=np.float32
    )
    for frame_index, frame in enumerate(frames):
        for component_index, component in enumerate(frame.components or (frame,)):
            core_component_bounds[frame_index, component_index] = _frame_core_cell_bounds(
                component, canvas_origin_array
            )

    previous_core = load_frame_core(frames[0], config.threshold, source_loader=source_loader)
    previous_magnetic = _as_vector_field(previous_core, ("Bx", "By", "Bz"))
    initial_seeds = _initial_seeds(previous_core, config)
    for line_index, seed in enumerate(initial_seeds):
        local_line, line_valid = integrate_streamline_to_bounds(
            previous_magnetic, seed, config
        )
        if line_valid.sum() < 2:
            continue
        points[0, line_index] = _local_to_source(
            local_line, frames[0], canvas_origin_array
        )
        valid[0, line_index] = line_valid
        confidence[0, line_index] = 1.0
        objective[0, line_index] = 0.0
        visibility[0, line_index] = 1.0
        seed_valid[0, line_index] = True
        field_strength[0, line_index] = _line_field_strength(
            previous_magnetic, local_line, line_valid
        )
    del previous_magnetic
    print(
        f"streamlines frame 1/{frame_count}: snap={frames[0].snapshot} "
        f"seeds={int(seed_valid[0].sum())}"
    )

    retired_remaining = np.zeros(config.line_count, dtype=np.int32)
    for frame_index in range(1, frame_count):
        previous_frame = frames[frame_index - 1]
        current_frame = frames[frame_index]
        current_core = load_frame_core(current_frame, config.threshold, source_loader=source_loader)
        current_magnetic = _as_vector_field(current_core, ("Bx", "By", "Bz"))
        previous_velocity = _as_vector_field(previous_core, ("Vx", "Vy", "Vz"))
        replacement_candidates = _seed_candidates(current_core, config)
        dt_myr = max(current_frame.time_myr - previous_frame.time_myr, 0.0)

        for line_index in range(config.line_count):
            retired_index = config.line_count + line_index
            if retired_remaining[line_index] <= 0:
                continue
            points[frame_index, retired_index] = points[frame_index - 1, retired_index]
            valid[frame_index, retired_index] = valid[frame_index - 1, retired_index]
            confidence[frame_index, retired_index] = confidence[
                frame_index - 1, retired_index
            ]
            field_strength[frame_index, retired_index] = field_strength[
                frame_index - 1, retired_index
            ]
            visibility[frame_index, retired_index] = (
                retired_remaining[line_index] / config.replacement_fade_frames
            )
            retired_remaining[line_index] -= 1

        predicted_lines: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        occupied_seeds: list[np.ndarray] = []
        current_bounds = np.asarray(current_frame.shape, dtype=np.float64) - 1.0
        for line_index in range(config.line_count):
            previous_source = points[frame_index - 1, line_index].astype(np.float64)
            previous_line_valid = valid[frame_index - 1, line_index]
            previous_local = _source_to_local(
                previous_source, previous_frame, canvas_origin_array
            )
            displacement, advected_valid = _advect_prediction(
                previous_velocity,
                previous_local,
                previous_line_valid,
                dt_myr,
                previous_frame.pixel_size_pc,
                config.velocity_to_pc_per_myr,
            )
            predicted_source = previous_source + displacement
            predicted_valid = previous_line_valid & advected_valid
            predicted_local = _source_to_local(
                predicted_source, current_frame, canvas_origin_array
            )
            predicted_lines.append((predicted_source, predicted_valid, previous_source))
            center = config.points_per_line // 2
            anchor = predicted_local[center]
            if (
                predicted_valid[center]
                and np.isfinite(anchor).all()
                and (anchor >= 0.0).all()
                and (anchor <= current_bounds).all()
            ):
                occupied_seeds.append(anchor)

        for line_index in range(config.line_count):
            predicted_source, predicted_valid, previous_source = predicted_lines[line_index]
            previous_line_valid = valid[frame_index - 1, line_index]
            predicted_window, predicted_window_valid = _center_window(
                predicted_source,
                predicted_valid,
                half_length=config.half_length_voxels,
                output_count=config.matching_points_per_line,
            )
            previous_window, previous_window_valid = _center_window(
                previous_source,
                previous_line_valid,
                half_length=config.half_length_voxels,
                output_count=config.matching_points_per_line,
            )
            projected = _project_one_line(
                current_magnetic,
                predicted_window,
                predicted_window_valid,
                previous_window,
                previous_window_valid,
                current_frame,
                canvas_origin_array,
                config,
            )
            if projected is None:
                retired_index = config.line_count + line_index
                points[frame_index, retired_index] = points[frame_index - 1, line_index]
                valid[frame_index, retired_index] = valid[frame_index - 1, line_index]
                confidence[frame_index, retired_index] = confidence[
                    frame_index - 1, line_index
                ]
                field_strength[frame_index, retired_index] = field_strength[
                    frame_index - 1, line_index
                ]
                visibility[frame_index, retired_index] = visibility[
                    frame_index - 1, line_index
                ]
                retired_remaining[line_index] = config.replacement_fade_frames - 1

                occupied = (
                    np.asarray(occupied_seeds, dtype=np.float64)
                    if occupied_seeds
                    else np.empty((0, 3), dtype=np.float64)
                )
                if not len(replacement_candidates[0]):
                    continue
                seed = _replacement_seed(replacement_candidates, occupied)
                local_line, line_valid = integrate_streamline_to_bounds(
                    current_magnetic, seed, config
                )
                if line_valid.sum() < 2:
                    continue
                line = _local_to_source(local_line, current_frame, canvas_origin_array)
                line_confidence = 1.0
                line_objective = 0.0
                line_visibility = 1.0 / config.replacement_fade_frames
                occupied_seeds.append(seed)
            else:
                line, line_valid, line_confidence, line_objective = projected
                local_line = _source_to_local(line, current_frame, canvas_origin_array)
                line_visibility = min(
                    1.0,
                    visibility[frame_index - 1, line_index]
                    + 1.0 / config.replacement_fade_frames,
                )
            points[frame_index, line_index] = line
            valid[frame_index, line_index] = line_valid
            confidence[frame_index, line_index] = line_confidence
            objective[frame_index, line_index] = line_objective
            visibility[frame_index, line_index] = line_visibility
            seed_valid[frame_index, line_index] = True
            field_strength[frame_index, line_index] = _line_field_strength(
                current_magnetic, local_line, line_valid
            )

        mean_confidence = float(np.mean(confidence[frame_index, : config.line_count]))
        print(
            f"streamlines frame {frame_index + 1}/{frame_count}: "
            f"snap={current_frame.snapshot} mean_confidence={mean_confidence:.3f}"
        )
        del previous_core
        previous_core = current_core

    return StreamlineResult(
        points=points,
        valid=valid,
        confidence=confidence,
        objective=objective,
        visibility=visibility,
        seed_valid=seed_valid,
        field_strength=field_strength,
        snapshots=np.asarray([frame.snapshot for frame in frames], dtype=np.int32),
        times_myr=np.asarray([frame.time_myr for frame in frames], dtype=np.float64),
        core_bounds=core_bounds,
        source_dimensions=source_dimensions_array,
        canvas_origin=np.asarray(canvas_origin, dtype=np.int32),
        spacing_pc=np.asarray([frames[0].pixel_size_pc] * 3, dtype=np.float32),
        config=config,
        core_component_bounds=core_component_bounds,
    )


def write_streamline_npz(path: Path, result: StreamlineResult) -> None:
    """Write the lossless scientific form of a streamline result."""

    path.parent.mkdir(parents=True, exist_ok=True)
    component_bounds = (
        result.core_bounds[:, None, :, :]
        if result.core_component_bounds is None
        else result.core_component_bounds
    )
    temporary = path.with_name(f".{path.name}.tmp")
    arrays = dict(
        points=result.points,
        valid=result.valid,
        confidence=result.confidence,
        objective=result.objective,
        visibility=result.visibility,
        seed_valid=result.seed_valid,
        field_strength=result.field_strength,
        snapshots=result.snapshots,
        times_myr=result.times_myr,
        core_bounds=result.core_bounds,
        core_cell_bounds=result.core_bounds,
        core_component_bounds=component_bounds,
        core_component_cell_bounds=component_bounds,
        source_dimensions=result.source_dimensions,
        canvas_origin=result.canvas_origin,
        spacing_pc=result.spacing_pc,
        line_ids=np.arange(result.points.shape[1], dtype=np.int32),
        tracking_config=np.asarray(json.dumps(asdict(result.config))),
    )
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _base64_bytes(payload: bytes) -> str:
    return base64.b64encode(payload).decode("ascii")


def write_streamline_json(path: Path, result: StreamlineResult, *, magnetic_units: str = "code units") -> dict[str, Any]:
    """Write a browser-friendly, quantised streamline asset."""

    dimensions = result.source_dimensions.astype(np.float64)
    denominator = np.maximum(dimensions - 1.0, 1.0)
    quantised = np.rint(
        np.clip(result.points / denominator[None, None, None, :], 0.0, 1.0)
        * 65535.0
    ).astype("<u2")
    confidence_u8 = np.rint(np.clip(result.confidence, 0.0, 1.0) * 255.0).astype(np.uint8)
    visibility_u8 = np.rint(np.clip(result.visibility, 0.0, 1.0) * 255.0).astype(np.uint8)
    valid_bits = np.packbits(result.valid.reshape(-1), bitorder="little")
    seed_valid_bits = np.packbits(result.seed_valid.reshape(-1), bitorder="little")
    finite_strength = result.field_strength[
        np.isfinite(result.field_strength) & result.valid & (result.visibility[..., None] > 0.0)
    ]
    if finite_strength.size:
        strength_min = float(finite_strength.min())
        strength_max = float(finite_strength.max())
        strength_display_min, strength_display_max = (
            float(value) for value in np.percentile(finite_strength, (1.0, 99.5))
        )
    else:
        strength_min, strength_max = 0.0, 1.0
        strength_display_min, strength_display_max = strength_min, strength_max
    strength_span = max(strength_max - strength_min, 1.0e-20)
    strength_u16 = np.rint(
        np.clip((result.field_strength - strength_min) / strength_span, 0.0, 1.0)
        * 65535.0
    )
    strength_u16 = np.nan_to_num(strength_u16, nan=0.0).astype("<u2")
    payload: dict[str, Any] = {
        "schema_version": 2,
        "encoding": "uint16_xyz_base64",
        "frames": int(result.points.shape[0]),
        "lines": int(result.points.shape[1]),
        "active_lines": int(result.config.line_count),
        "points_per_line": int(result.points.shape[2]),
        "axis_order": "XYZ",
        "source_dimensions": result.source_dimensions.tolist(),
        "canvas_origin_simulation_pixels": result.canvas_origin.tolist(),
        "spacing_pc": result.spacing_pc.tolist(),
        "snapshots": result.snapshots.tolist(),
        "times_myr": [float(value) for value in result.times_myr],
        "line_ids": list(range(result.points.shape[1])),
        "line_roles": [
            "active" if index < result.config.line_count else "retiring"
            for index in range(result.points.shape[1])
        ],
        "canvas_cell_bounds": [
            [-0.5, -0.5, -0.5],
            (result.source_dimensions.astype(np.float64) - 0.5).tolist(),
        ],
        "core_cell_bounds": result.core_bounds.tolist(),
        "core_component_cell_bounds": [
            [bounds.tolist() for bounds in components if np.isfinite(bounds).all()]
            for components in (
                result.core_bounds[:, None, :, :]
                if result.core_component_bounds is None
                else result.core_component_bounds
            )
        ],
        "points_u16_base64": _base64_bytes(quantised.tobytes(order="C")),
        "valid_bits_base64": _base64_bytes(valid_bits.tobytes()),
        "confidence_u8_base64": _base64_bytes(confidence_u8.tobytes(order="C")),
        "visibility_u8_base64": _base64_bytes(visibility_u8.tobytes(order="C")),
        "seed_valid_bits_base64": _base64_bytes(seed_valid_bits.tobytes()),
        "field_strength_u16_base64": _base64_bytes(strength_u16.tobytes(order="C")),
        "field_strength_range": [strength_min, strength_max],
        "field_strength_display_range": [strength_display_min, strength_display_max],
        "field_strength_display_percentiles": [1.0, 99.5],
        "field_strength_mapping": "linear",
        "field_strength_units": magnetic_units,
        "tracking": {
            "method": "predict-and-project instantaneous magnetic field lines",
            "hard_constraint": "d_gamma/ds parallel to B(x,t) in every frame",
            **asdict(result.config),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)
    return payload


def streamline_manifest_entry(asset_path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Return the small metadata block stored in ``volume_config.json``."""

    return {
        "asset": asset_path,
        "schema_version": payload["schema_version"],
        "encoding": payload["encoding"],
        "frames": payload["frames"],
        "lines": payload["lines"],
        "points_per_line": payload["points_per_line"],
        "active_lines": payload.get("active_lines", payload["lines"]),
        "method": payload["tracking"]["method"],
        "field_strength_units": payload.get("field_strength_units", "simulation code units"),
    }


__all__ = [
    "FrameSource",
    "KM_S_MYR_TO_PC",
    "StreamlineResult",
    "TrackingConfig",
    "integrate_streamline",
    "load_frame_core",
    "sample_vector",
    "streamline_manifest_entry",
    "track_streamlines",
    "trilinear_sample",
    "write_streamline_json",
    "write_streamline_npz",
]
