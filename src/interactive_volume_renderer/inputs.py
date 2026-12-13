"""Common XYZ subcube contract for arrays and trusted CoreFinder pickles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import pickle
import tempfile

import numpy as np

from ._cache import ArtifactCache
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
        raise ValueError("CoreFinder is a required project dependency; reinstall IVR with 'python -m pip install -e .'") from error
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        core = pickle.load(stream)
    if not isinstance(core, cf.CoreCube):
        raise ValueError(f"{path}: expected a CoreCube with density, velocity and magnetic arrays")
    if threshold not in core.refpoints or threshold not in core.masks:
        raise ValueError(f"{path}: threshold {threshold} is missing")
    rho, roi, mask = core.data(threshold, return_data_type="subcube_roi_mask")
    vectors = []
    for name in ("Vx", "Vy", "Vz", "Bx", "By", "Bz"):
        try:
            vector = core.data(threshold, dataset_name=name, return_data_type="subcube")
        except (AttributeError, KeyError, ValueError) as error:
            raise ValueError(f"{path}: CoreFinder CoreCube is missing required vector field {name!r}: {error}") from error
        vectors.append(vector)
    frame = Subcube(core.snapshot, core.phyinfo["time"], core.refpoints[threshold], rho, *vectors,
                    np.asarray(roi, dtype=bool) & np.asarray(mask, dtype=bool))
    return frame, float(core.phyinfo["pixel_size"]), integers(core.original_shape, "CoreFinder original_shape", 3)


def _read_corefinder_cached(path, threshold, cache, source_fingerprint, force_recompute):
    key = cache.make_key("corefinder-subcube-v1", [source_fingerprint], {"threshold": threshold})
    required = ("subcube.npz",)
    with cache.lock(key):
        entry = None if force_recompute else cache.valid_entry(key, required)
        if entry is None:
            frame, spacing, domain = _read_corefinder(path, threshold)
            with tempfile.TemporaryDirectory(prefix=".ivr-corefinder-cache-", dir=cache.root) as temporary:
                archive_path = Path(temporary) / "subcube.npz"
                np.savez_compressed(
                    archive_path,
                    rho=frame.rho, vx=frame.vx, vy=frame.vy, vz=frame.vz,
                    Bx=frame.Bx, By=frame.By, Bz=frame.Bz, mask=frame.mask,
                    snapshot=frame.snapshot, time_myr=frame.time_myr, origin=frame.origin,
                    spacing_pc=spacing, periodic_shape=domain,
                )
                cache.publish(key, temporary, required)
            entry = cache.valid_entry(key, required)
        if entry is None:
            raise RuntimeError(f"CoreFinder intermediate cache could not be validated for {path}")

    with np.load(entry / "subcube.npz", allow_pickle=False) as archive:
        frame = Subcube(
            int(archive["snapshot"]), float(archive["time_myr"]),
            tuple(int(value) for value in archive["origin"]),
            *(archive[name] for name in ("rho", "vx", "vy", "vz", "Bx", "By", "Bz")),
            archive["mask"],
        )
        spacing = float(archive["spacing_pc"])
        domain = integers(archive["periodic_shape"], "CoreFinder original_shape", 3)
    return frame, spacing, domain


def corefinder_series(paths: Sequence[str | Path], *, threshold: float = -2,
                      velocity_to_pc_per_myr: float = 1.0227121650537077,
                      density_units: str = "code units", magnetic_units: str = "code units",
                      cache_dir: str | Path | None = None, force_recompute: bool = False) -> Series:
    """Adapt trusted CoreFinder CoreCube pickles. Unpickling can execute code."""
    files = tuple(Path(path).resolve() for path in paths)
    if not files or len(set(files)) != len(files):
        raise ValueError("provide one or more unique CoreFinder pickle paths")
    cache = ArtifactCache(cache_dir) if cache_dir is not None else None
    fingerprints = {path: cache.fingerprint_file(path) for path in files} if cache is not None else {}
    force_pending = set(files) if force_recompute else set()

    def read(path):
        force = path in force_pending
        force_pending.discard(path)
        if cache is None:
            return _read_corefinder(path, threshold)
        return _read_corefinder_cached(path, threshold, cache, fingerprints[path], force)

    first, spacing, domain = read(files[0])
    del first

    def loader(path):
        def load_record():
            record, actual_spacing, actual_domain = read(path)
            if actual_domain != domain or not math.isclose(actual_spacing, spacing, rel_tol=1e-9):
                raise ValueError(f"{path}: CoreFinder spacing or periodic domain differs from the first file")
            return record
        return load_record

    return Series(tuple(loader(path) for path in files), spacing, domain, velocity_to_pc_per_myr,
                  density_units, magnetic_units)
