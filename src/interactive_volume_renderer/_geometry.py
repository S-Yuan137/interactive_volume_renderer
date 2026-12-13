"""Assemble subcubes in one evolution grid, with optional periodic unwrapping."""

from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math

import numpy as np

from ._lines import FrameSource
from .inputs import FIELDS, Series, Subcube, integers


class Evolution:
    def __init__(self, series: Series):
        self.series = series
        self.spacing = float(series.spacing_pc)
        if not math.isfinite(self.spacing) or self.spacing <= 0:
            raise ValueError("spacing_pc must be finite and positive")
        domain = integers(series.periodic_shape, "periodic_shape", 3) if series.periodic_shape is not None else None
        if domain is not None and min(domain) <= 0:
            raise ValueError("periodic_shape must be positive")
        self.paths = {}
        self._fingerprint = hashlib.sha256()
        groups = defaultdict(list)
        for index, entry in enumerate(series.subcubes):
            # FrameSource only needs an opaque identity for invoking the loader.
            key = f"subcube {index}"
            self.paths[key] = entry
            cube = self.read(key)
            self._fingerprint_cube(cube)
            snapshot, = integers((cube.snapshot,), "snapshot", 1)
            time = float(cube.time_myr)
            origin = integers(cube.origin, "origin", 3)
            if not math.isfinite(time):
                raise ValueError(f"{key}: time_myr must be finite")
            if domain is not None and any(size > period for size, period in zip(cube.rho.shape, domain)):
                raise ValueError(f"{key}: subcube exceeds the periodic domain")
            groups[snapshot].append(FrameSource(snapshot, key, origin, origin, cube.rho.shape, time,
                                               self.spacing, domain or (1, 1, 1)))
            del cube
        if not groups:
            raise ValueError("provide at least one subcube")

        self.frames = []
        self.components = {}
        previous = None
        for snapshot, group in sorted(groups.items()):
            time = group[0].time_myr
            if any(not math.isclose(c.time_myr, time, abs_tol=1e-8, rel_tol=0) for c in group):
                raise ValueError(f"snapshot {snapshot}: components have different times")
            if self.frames and time <= self.frames[-1].time_myr:
                raise ValueError("time_myr must increase with snapshot number")
            positions = _place_group(group, domain, previous)
            objects = tuple(replace(c, unwrapped_refpoint=tuple(p)) for c, p in zip(group, positions))
            self.components.update((c.path, c) for c in objects)
            low = positions.min(axis=0)
            high = np.max(positions + np.asarray([c.shape for c in objects]), axis=0)
            frame = objects[0] if len(objects) == 1 else replace(
                objects[0], unwrapped_refpoint=tuple(low), shape=tuple(high - low), components=objects)
            self.frames.append(frame)
            previous = low

        self.origin = np.min([f.unwrapped_refpoint for f in self.frames], axis=0)
        end = np.max([np.asarray(f.unwrapped_refpoint) + f.shape for f in self.frames], axis=0)
        self.dimensions = tuple(int(size) for size in end - self.origin)
        if min(self.dimensions) < 2:
            raise ValueError("the evolution canvas must contain at least two voxel centers on every axis")
        self.content_fingerprint = self._fingerprint.hexdigest()

    def _fingerprint_cube(self, cube):
        metadata = (
            cube.snapshot,
            float(cube.time_myr),
            tuple(int(value) for value in cube.origin),
            tuple(cube.rho.shape),
        )
        self._fingerprint.update(json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        for name in FIELDS:
            array = np.ascontiguousarray(getattr(cube, name))
            self._fingerprint.update(name.encode("ascii"))
            self._fingerprint.update(str(array.dtype).encode("ascii"))
            self._fingerprint.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            self._fingerprint.update(memoryview(array).cast("B"))

    def read(self, key):
        entry = self.paths[key]
        cube = entry() if callable(entry) else entry
        if not isinstance(cube, Subcube):
            raise TypeError(f"{key}: expected a Subcube")
        shape = np.shape(cube.rho)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError(f"{key}: rho must be a nonempty XYZ array")
        values = {}
        for name in FIELDS:
            array = np.asarray(getattr(cube, name))
            if array.shape != shape or array.dtype.kind not in "buif":
                raise ValueError(f"{key}: {name} must be a real XYZ array of shape {shape}")
            if name == "mask":
                if not ((array == 0) | (array == 1)).all():
                    raise ValueError(f"{key}: mask must contain only True/False or 0/1")
                values[name] = array.astype(bool, copy=False)
            else:
                array = array.astype(np.float32, copy=False)
                if not np.isfinite(array).all():
                    raise ValueError(f"{key}: {name} must contain finite float32 values")
                values[name] = array
        if (values["rho"] < 0).any():
            raise ValueError(f"{key}: rho must be nonnegative")
        return replace(cube, **values)

    def load_fields(self, key):
        cube = self.read(key)
        component = self.components[key]
        if (cube.rho.shape != component.shape or tuple(cube.origin) != component.refpoint
                or cube.snapshot != component.snapshot or float(cube.time_myr) != component.time_myr):
            raise ValueError(f"{key}: metadata changed between reads")
        return cube

    def density(self, frame):
        canvas = np.zeros(self.dimensions, dtype=np.float32)
        components = frame.components or (frame,)
        occupied = np.zeros(self.dimensions, dtype=bool) if len(components) > 1 else None
        for component in components:
            cube = self.load_fields(component.path)
            start = np.asarray(component.unwrapped_refpoint) - self.origin
            region = tuple(slice(i, i + n) for i, n in zip(start, component.shape))
            mask = cube.mask
            if occupied is not None:
                overlap = occupied[region] & mask
                if not np.allclose(canvas[region][overlap], cube.rho[overlap], rtol=1e-5, atol=1e-6):
                    raise ValueError(f"snapshot {frame.snapshot}: conflicting densities in overlapping masks")
                occupied[region] |= mask
            np.copyto(canvas[region], cube.rho, where=mask)
        return canvas


def _place_group(group, domain, previous):
    positions = np.asarray([c.refpoint for c in group], dtype=np.int64)
    if domain is None:
        return positions
    shapes = np.asarray([c.shape for c in group])
    for axis, period in enumerate(domain):
        coordinates = positions[:, axis].copy()
        if len(group) > 1:
            def span(start):
                return (np.max((coordinates - start) % period + shapes[:, axis]), start)
            start = min(set(coordinates % period), key=span)
            coordinates = start + (coordinates - start) % period
        if previous is not None:
            low = coordinates.min()
            nearest = previous[axis] + (low - previous[axis] + period // 2) % period - period // 2
            coordinates += nearest - low
        positions[:, axis] = coordinates
    return positions
