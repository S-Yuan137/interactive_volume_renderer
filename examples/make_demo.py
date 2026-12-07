"""Generate a small moving, branching MHD subcube sequence for the CLI example."""

import argparse
import json
from pathlib import Path

import numpy as np


def make_demo(output: Path):
    output.mkdir(parents=True)
    metadata = {"schema_version": 1, "spacing_pc": 0.02, "periodic_shape": [64, 48, 48], "frames": []}
    for snapshot in range(6):
        components = [(59 + snapshot, 12, 12, 16, 1200)]
        if snapshot >= 2:
            components.append((78 + snapshot, 16, 13, 12, 350))
        for index, (x0, y0, z0, width, peak) in enumerate(components):
            shape = (width, 16, 18)
            xyz = np.indices(shape, dtype=np.float32)
            radius = sum(((axis - (size - 1) / 2) / (size * 0.36)) ** 2 for axis, size in zip(xyz, shape))
            rho = (20 + peak * np.exp(-2 * radius)).astype(np.float32)
            vx = np.full(shape, 0.98, dtype=np.float32)
            zero = np.zeros(shape, dtype=np.float32)
            bx = (-0.02 * (xyz[1] + y0 - 20)).astype(np.float32)
            by = (0.02 * (xyz[0] + x0 - 64)).astype(np.float32)
            bz = np.full(shape, 2, dtype=np.float32)
            filename = f"frame-{snapshot:03d}-{index}.npz"
            np.savez_compressed(output / filename, rho=rho, vx=vx, vy=zero, vz=zero, Bx=bx, By=by, Bz=bz, mask=radius < 1)
            metadata["frames"].append({"path": filename, "snapshot": snapshot, "time_myr": snapshot * 0.02,
                                       "origin": [x0 % 64, y0, z0]})
    manifest = output / "series.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("demo-input"))
    print(make_demo(parser.parse_args().output))
