"""Common XYZ subcube contract for arrays and trusted CoreFinder pickles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import pickle

import numpy as np

FIELDS = ("rho", "vx", "vy", "vz", "Bx", "By", "Bz", "mask")


def integers(values, label, length):
    if len(values) != length or any(isinstance(v, (bool, np.bool_)) or int(v) != v for v in values):
        raise ValueError(f"{label} must contain {length} integers")
    result = tuple(int(v) for v in values)
    if any(abs(v) >= 2**30 for v in result):
        raise ValueError(f"{label} contains an index outside the supported range")
    return result


@dataclass(frozen=True)
class Subcube:
    """One component at a snapshot. Origin indexes the first XYZ voxel center."""

    snapshot: int
    time_myr: float
    origin: tuple[int, int, int]
    rho: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    vz: np.ndarray
    Bx: np.ndarray
    By: np.ndarray
    Bz: np.ndarray
    mask: np.ndarray


@dataclass(frozen=True)
class Series:
    """A repeatable collection of subcubes with a common isotropic voxel size.

    Entries can be in any order. Repeated snapshots are simultaneous components.
    Callables can read the same subcube from disk on each invocation.
    """

    subcubes: Sequence[Subcube | Callable[[], Subcube]]
    spacing_pc: float
    periodic_shape: tuple[int, int, int] | None = None
    velocity_to_pc_per_myr: float = 1.0227121650537077
    density_units: str = "code units"
    magnetic_units: str = "code units"


def numpy_series(manifest: str | Path) -> Series:
    """Read a JSON manifest of per-component NPZ inputs without loading arrays yet."""
    manifest = Path(manifest).resolve()
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    if doc.get("schema_version") != 1 or not isinstance(doc.get("frames"), list):
        raise ValueError("NumPy manifest requires schema_version 1 and a frames list")

    def loader(path, snapshot, time_myr, origin):
        def read():
            with np.load(path, allow_pickle=False) as archive:
                missing = set(FIELDS) - set(archive.files)
                if missing:
                    raise ValueError(f"{path}: missing arrays {', '.join(sorted(missing))}")
                return Subcube(snapshot, time_myr, origin, **{name: archive[name] for name in FIELDS})
        return read

    records = tuple(loader(manifest.parent / row["path"], row["snapshot"], row["time_myr"], row["origin"])
                    for row in doc["frames"])
    options = {key: doc[key] for key in ("periodic_shape", "velocity_to_pc_per_myr", "density_units", "magnetic_units")
               if key in doc}
    return Series(records, doc["spacing_pc"], **options)


def _read_corefinder(path, threshold):
    try:
        import corefinder as cf
    except ModuleNotFoundError as error:
        if error.name != "corefinder":
            raise
        raise ValueError("CoreFinder input requires pip install '.[corefinder]' (import corefinder)") from error
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        core = pickle.load(stream)
    if not isinstance(core, cf.CoreCube):
        raise ValueError(f"{path}: expected a CoreCube with density, velocity and magnetic arrays")
    if threshold not in core.refpoints or threshold not in core.masks:
        raise ValueError(f"{path}: threshold {threshold} is missing")
    rho, roi, mask = core.data(threshold, return_data_type="subcube_roi_mask")
    missing = set(("Vx", "Vy", "Vz", "Bx", "By", "Bz")) - set(core._extra_data)
    if missing:
        raise ValueError(f"{path}: missing vector fields {', '.join(sorted(missing))}")
    vectors = [core.data(threshold, dataset_name=name, return_data_type="subcube")
               for name in ("Vx", "Vy", "Vz", "Bx", "By", "Bz")]
    frame = Subcube(core.snapshot, core.phyinfo["time"], core.refpoints[threshold], rho, *vectors,
                    np.asarray(roi, dtype=bool) & np.asarray(mask, dtype=bool))
    return frame, float(core.phyinfo["pixel_size"]), integers(core.original_shape, "CoreFinder original_shape", 3)


def corefinder_series(paths: Sequence[str | Path], *, threshold: float = -2,
                      velocity_to_pc_per_myr: float = 1.0227121650537077,
                      density_units: str = "code units", magnetic_units: str = "code units") -> Series:
    """Adapt trusted CoreFinder CoreCube pickles. Unpickling can execute code."""
    files = tuple(Path(path).resolve() for path in paths)
    if not files or len(set(files)) != len(files):
        raise ValueError("provide one or more unique CoreFinder pickle paths")
    first, spacing, domain = _read_corefinder(files[0], threshold)
    del first

    def loader(path):
        def read():
            record, actual_spacing, actual_domain = _read_corefinder(path, threshold)
            if actual_domain != domain or not math.isclose(actual_spacing, spacing, rel_tol=1e-9):
                raise ValueError(f"{path}: CoreFinder spacing or periodic domain differs from the first file")
            return record
        return read

    return Series(tuple(loader(path) for path in files), spacing, domain, velocity_to_pc_per_myr,
                  density_units, magnetic_units)
