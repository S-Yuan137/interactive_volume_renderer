"""Add instantaneous field lines to underrepresented simultaneous targets.

Supplemental lines use the union vector field, component-local density
candidates and velocity prediction.
"""

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from . import _lines as ms


def component_candidates(core, config):
    """Per-object quantile; never replace a missing mask by background voxels."""
    density = np.asarray(core._data)
    valid = np.asarray(core.masks[config.threshold], bool) & np.isfinite(density)
    for name in ("Bx", "By", "Bz"):
        valid &= np.isfinite(core._extra_data[name])
    magnitude2 = sum(np.square(core._extra_data[name]) for name in ("Bx", "By", "Bz"))
    valid &= magnitude2 > config.minimum_field_magnitude**2
    indices = np.flatnonzero(valid)
    if len(indices) > config.seed_candidate_limit:
        indices = indices[np.linspace(0, len(indices) - 1, config.seed_candidate_limit, dtype=int)]
    if not len(indices):
        return np.empty((0, 3)), np.empty(0)
    points = np.column_stack(np.unravel_index(indices, density.shape)).astype(float)
    values = density.ravel()[indices].astype(float)
    interior = ((points >= 0.5) & (points <= np.asarray(density.shape) - 1.5)).all(axis=1)
    if interior.any():
        points, values = points[interior], values[interior]
    keep = values >= np.quantile(values, config.seed_density_quantile)
    if keep.sum() < min(config.line_count, len(values)):
        keep[np.argsort(values)[-config.line_count:]] = True
    return points[keep], values[keep]


def supplement_branches(base, frames, source_loader):
    if list(base.snapshots) != [f.snapshot for f in frames]:
        raise ValueError("existing lines and selected snapshots disagree")
    if not np.allclose(base.times_myr, [f.time_myr for f in frames], rtol=0, atol=1e-6):
        raise ValueError("existing lines and selected times disagree")
    bounds = np.stack([ms._frame_core_cell_bounds(f, base.canvas_origin) for f in frames])
    if not np.allclose(bounds, base.core_bounds, rtol=0, atol=1e-5):
        raise ValueError("existing lines and component coordinates disagree")
    maximum_components = max(len(f.components) or 1 for f in frames)
    if maximum_components == 1:
        return None, {"policy": "reuse existing lines", "supplemental_slots": 0}
    old_count = base.config.line_count
    if base.points.shape[1] != 2 * old_count:
        raise ValueError("expected existing active/retiring line slots")
    extra_count = max(old_count, maximum_components)
    new_count = old_count + extra_count
    values = {}
    for name in ("points", "valid", "confidence", "objective", "visibility", "seed_valid", "field_strength"):
        old = getattr(base, name)
        fill = np.nan if name == "field_strength" else np.inf if name == "objective" else 0
        value = np.full((len(frames), 2 * new_count, *old.shape[2:]), fill, dtype=old.dtype)
        value[:, :old_count] = old[:, :old_count]
        value[:, new_count:new_count + old_count] = old[:, old_count:]
        values[name] = value
    result = replace(base, config=replace(base.config, line_count=new_count), **values)
    config, origin = base.config, base.canvas_origin.astype(float)
    extra = range(old_count, new_count)
    center = config.points_per_line // 2
    previous_core = None
    audit = []
    for fi, frame in enumerate(frames):
        components = frame.components or (frame,)
        if len(components) == 1 and (fi == 0 or not result.visibility[fi - 1, old_count:new_count].any()):
            previous_core = None
            continue
        candidates = {}
        def capture(path):
            core = source_loader(path)
            candidates[path] = component_candidates(core, config)
            return core
        current = ms.load_frame_core(frame, config.threshold, source_loader=capture)
        magnetic = ms._as_vector_field(current, ("Bx", "By", "Bz"))
        pools, trees = [], []
        for component in components:
            coords, density = candidates[component.path]
            coords = coords + np.asarray(component.unwrapped_refpoint) - frame.unwrapped_refpoint
            pools.append((coords, density))
            trees.append(cKDTree(coords) if len(coords) else None)
        def owner(point):
            scores = []
            for ci, (component, tree) in enumerate(zip(components, trees)):
                lower = np.asarray(component.unwrapped_refpoint) - frame.unwrapped_refpoint
                upper = lower + component.shape - np.ones(3)
                if tree is not None and np.isfinite(point).all() and (point >= lower).all() and (point <= upper).all():
                    scores.append((float(tree.query(point)[0]), ci))
            return min(scores)[1] if scores else None
        # Keep the already computed lines. Count each seed once, including when boxes overlap.
        occupied, covered = [], np.zeros(len(components), dtype=int)
        for li in range(old_count):
            if base.seed_valid[fi, li] and base.valid[fi, li, center] and base.visibility[fi, li] > 0:
                point = ms._source_to_local(base.points[fi, li, center], frame, origin)
                ci = owner(point)
                if ci is not None:
                    covered[ci] += 1
                    occupied.append(point)
        quota = max(1, old_count // len(components)) if len(components) > 1 else 0
        desired = np.array([min(quota, len(pool[0])) for pool in pools])
        deficits = np.maximum(desired - covered, 0)
        before = covered.copy()
        projections = {}
        if previous_core is not None:
            previous = frames[fi - 1]
            velocity = ms._as_vector_field(previous_core, ("Vx", "Vy", "Vz"))
            for li in extra:
                if result.visibility[fi - 1, li] <= 0:
                    continue
                old_line, old_valid = result.points[fi - 1, li].astype(float), result.valid[fi - 1, li]
                local = ms._source_to_local(old_line, previous, origin)
                displacement, supported = ms._advect_prediction(velocity, local, old_valid,
                    frame.time_myr - previous.time_myr, previous.pixel_size_pc, config.velocity_to_pc_per_myr)
                predicted, pred_valid = ms._center_window(old_line + displacement, old_valid & supported,
                    half_length=config.half_length_voxels, output_count=config.matching_points_per_line)
                old_window, window_valid = ms._center_window(old_line, old_valid,
                    half_length=config.half_length_voxels, output_count=config.matching_points_per_line)
                projected = ms._project_one_line(magnetic, predicted, pred_valid, old_window, window_valid, frame, origin, config)
                if projected is not None:
                    ci = owner(ms._source_to_local(projected[0][center], frame, origin))
                    if ci is not None:
                        projections[li] = (ci, projected)
        used = set()
        def save(li, line, valid, confidence, objective, visibility):
            result.points[fi, li] = line
            result.valid[fi, li] = valid
            result.confidence[fi, li] = confidence
            result.objective[fi, li] = objective
            result.visibility[fi, li] = visibility
            result.seed_valid[fi, li] = bool(valid[center])
            result.field_strength[fi, li] = ms._line_field_strength(magnetic, ms._source_to_local(line, frame, origin), valid)
            occupied.append(ms._source_to_local(line[center], frame, origin))
            used.add(li)
        for li, (ci, projected) in projections.items():
            if deficits[ci] > 0:
                save(li, *projected, min(1., result.visibility[fi - 1, li] + 1 / config.replacement_fade_frames))
                deficits[ci] -= 1
                covered[ci] += 1
        for li in extra:
            if li in used or not deficits.any():
                continue
            ci = int(np.argmax(deficits))
            coordinates, density = pools[ci]
            traced = False
            # A grid point with nonzero B may still lack an admissible RK step.
            # Bound retries when very thin objects contain many such points.
            for _ in range(min(16, len(coordinates))):
                seed = ms._select_spaced_seeds(coordinates, density, 1,
                                               occupied=np.asarray(occupied).reshape(-1, 3))[0]
                remaining = (coordinates != seed).any(axis=1)
                coordinates, density = coordinates[remaining], density[remaining]
                points, valid = ms.integrate_streamline_to_bounds(magnetic, seed, config)
                if valid[center] and valid.sum() >= 2:
                    traced = True
                    break
            pools[ci] = coordinates, density
            if not traced:
                deficits[ci] = 0
                continue
            save(li, ms._local_to_source(points, frame, origin), valid, 1., 0., 1 / config.replacement_fade_frames)
            deficits[ci] -= 1
            covered[ci] += 1
        # Surplus supplemental lines fade only while they can still be integrated in current B.
        for li, (_, projected) in projections.items():
            if li not in used:
                fade = max(0., result.visibility[fi - 1, li] - 1 / config.replacement_fade_frames)
                if fade > 0:
                    save(li, *projected, fade)
        audit.append({"snapshot": frame.snapshot, "component_paths": [str(c.path) for c in components],
                      "existing_seed_counts": before.tolist(), "minimum_target_counts": desired.tolist(),
                      "covered_seed_counts": covered.tolist(),
                      "unfilled_target_counts": np.maximum(desired - covered, 0).tolist(),
                      "no_valid_B_candidates": [i for i, tree in enumerate(trees) if tree is None]})
        print(f"branch coverage snap={frame.snapshot}: {before.tolist()} -> {covered.tolist()}", flush=True)
        previous_core = current
    return result, {"policy": "retain original lines; supplement each component using its own density quantile and current union B",
                    "original_active_lines": old_count, "supplemental_slots": extra_count,
                    "original_retiring_slot_offset": new_count, "frames": audit}
