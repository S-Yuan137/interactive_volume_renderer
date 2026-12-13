"""Tests for validated persistent preprocessing caches."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from interactive_volume_renderer import cli
from interactive_volume_renderer._cache import ArtifactCache
from interactive_volume_renderer import inputs


class CacheTests(unittest.TestCase):
    def test_mhd_to_ppv_conversion_is_reused_and_force_recomputes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "snapshot.npz"
            cache_dir = root / "cache"
            rho = np.ones((2, 2, 3), dtype=np.float32)
            vz = np.zeros_like(rho)
            np.savez(source, rho=rho, vz=vz)
            options = {
                "source_kind": "mhd-npz",
                "threshold": -2,
                "velocity_min_kms": -1.0,
                "bin_width_kms": 0.5,
                "bins": 5,
                "systemic_velocity_kms": None,
                "velocity_scale_to_kms": 1.0,
                "los_spacing": 0.25,
                "velocity_to_pc_per_myr": 1.0227121650537077,
                "cache_dir": cache_dir,
            }
            convert = cli.mhd_to_ppv
            with patch("interactive_volume_renderer.cli.mhd_to_ppv", wraps=convert) as conversion:
                first = cli._cached_mhd_ppv(source, force_recompute=False, **options)
                second = cli._cached_mhd_ppv(source, force_recompute=False, **options)
                self.assertEqual(conversion.call_count, 1)
                np.testing.assert_array_equal(first.intensity, second.intensity)

                third = cli._cached_mhd_ppv(source, force_recompute=True, **options)
                self.assertEqual(conversion.call_count, 2)
                np.testing.assert_array_equal(first.intensity, third.intensity)

    def test_cache_rejects_corrupted_artifact_and_wrong_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = ArtifactCache(root / "cache")
            source = root / "source"
            source.mkdir()
            (source / "volume.bin").write_bytes(b"first")
            key = cache.make_key("test", ["input-fingerprint"], {"width": 2})
            cache.publish(key, source, ("volume.bin",))
            self.assertIsNotNone(cache.valid_entry(key, ("volume.bin",)))
            self.assertIsNone(cache.valid_entry(key, ("missing.bin",)))

            (cache.root / key / "volume.bin").write_bytes(b"corrupted")
            self.assertIsNone(cache.valid_entry(key, ("volume.bin",)))

    def test_corefinder_subcube_decode_is_reused_and_force_recomputes(self):
        fixture = Path(__file__).resolve().parents[1] / "examples/corefinder/core_snap083id007.pickle.gz"
        if not fixture.is_file():
            self.skipTest("CoreFinder fixture is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = Path(directory) / "cache"
            read = inputs._read_corefinder
            with patch("interactive_volume_renderer.inputs._read_corefinder", wraps=read) as decode:
                first = inputs.corefinder_series([fixture], cache_dir=cache_dir).subcubes[0]()
                self.assertEqual(decode.call_count, 1)
                second = inputs.corefinder_series([fixture], cache_dir=cache_dir).subcubes[0]()
                self.assertEqual(decode.call_count, 1)
                self.assertEqual(first.snapshot, second.snapshot)
                np.testing.assert_array_equal(first.rho, second.rho)

                inputs.corefinder_series(
                    [fixture], cache_dir=cache_dir, force_recompute=True,
                ).subcubes[0]()
                self.assertEqual(decode.call_count, 2)


if __name__ == "__main__":
    unittest.main()
