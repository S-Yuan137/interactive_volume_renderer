"""Tests for PPV cube input and MHD-to-PPV conversion."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from astropy.io import fits
except ImportError:
    fits = None

from interactive_volume_renderer.ppv import PPVCube, load_ppv_fits, load_ppv_npz, mhd_to_ppv
from interactive_volume_renderer.pipeline import _PPVResolutionFrames, _resample_ppv_grid


class PPVTests(unittest.TestCase):
    def test_load_npz_cube_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cube.npz"
            np.savez(path, intensity=np.ones((2, 3, 4)), v_start_kms=-2.5, bin_width_kms=0.25)

            cube = load_ppv_npz(path)

        self.assertIsInstance(cube, PPVCube)
        self.assertEqual(cube.intensity.shape, (2, 3, 4))
        self.assertEqual(cube.intensity.dtype, np.float32)
        self.assertEqual(cube.v_start_kms, -2.5)
        self.assertEqual(cube.bin_width_kms, 0.25)
        self.assertEqual(cube.source_kind, "observed")

    def test_load_npz_reports_missing_velocity_scalars(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cube.npz"
            np.savez(path, intensity=np.ones((2, 2, 2)))

            with self.assertRaisesRegex(ValueError, "missing required PPV.*v_start_kms, bin_width_kms"):
                load_ppv_npz(path)

    def test_mhd_to_ppv_linearly_deposits_density_along_velocity_axis(self):
        rho = np.array([[[2.0, 4.0]]], dtype=np.float32)
        vz = np.array([[[0.25, 1.5]]], dtype=np.float32)

        cube = mhd_to_ppv(rho, vz, velocity_min_kms=0, bin_width_kms=1,
                          bins=3, los_spacing=0.5)

        np.testing.assert_allclose(cube.intensity, [[[0.75, 1.25, 1.0]]])
        self.assertEqual(cube.v_start_kms, 0)
        self.assertEqual(cube.bin_width_kms, 1)
        self.assertEqual(cube.bin_quantity, "integrated")
        self.assertEqual(cube.source_kind, "mhd")

    def test_mhd_to_ppv_applies_velocity_scale_and_mask(self):
        rho = np.ones((1, 1, 2), dtype=np.float32)
        vz = np.array([[[0.0, 1.0]]], dtype=np.float32)
        mask = np.array([[[1, 0]]], dtype=np.uint8)

        cube = mhd_to_ppv(rho, vz, velocity_min_kms=0, bin_width_kms=1,
                          bins=3, mask=mask, velocity_scale_to_kms=2)

        np.testing.assert_array_equal(cube.intensity, [[[1.0, 0.0, 0.0]]])

    def test_mhd_to_ppv_clips_only_the_outside_fraction(self):
        rho = np.ones((1, 1, 2), dtype=np.float32)
        vz = np.array([[[-0.25, 2.25]]], dtype=np.float32)

        cube = mhd_to_ppv(rho, vz, velocity_min_kms=0, bin_width_kms=1, bins=3)

        np.testing.assert_allclose(cube.intensity, [[[0.75, 0.0, 0.75]]])

    def test_mhd_to_ppv_validates_shapes_values_and_parameters(self):
        density = np.ones((2, 2, 2), dtype=np.float32)
        velocity = np.zeros((2, 2, 2), dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "same XYZ shape"):
            mhd_to_ppv(density, velocity[:1], 0, 1, 2)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            mhd_to_ppv(-density, velocity, 0, 1, 2)
        with self.assertRaisesRegex(ValueError, "finite"):
            mhd_to_ppv(density, velocity + np.nan, 0, 1, 2)
        with self.assertRaisesRegex(ValueError, "mask must contain"):
            mhd_to_ppv(density, velocity, 0, 1, 2, mask=np.full(density.shape, 2))
        with self.assertRaisesRegex(ValueError, "bin_width_kms"):
            mhd_to_ppv(density, velocity, 0, 0, 2)
        with self.assertRaisesRegex(ValueError, "bins"):
            mhd_to_ppv(density, velocity, 0, 1, 0)
        with self.assertRaisesRegex(ValueError, "los_spacing"):
            mhd_to_ppv(density, velocity, 0, 1, 2, los_spacing=-1)

    def test_ppv_cube_validates_metadata_and_finite_intensity(self):
        with self.assertRaisesRegex(ValueError, "bin_width_kms"):
            PPVCube(np.ones((1, 1, 1)), 0, 0)
        with self.assertRaisesRegex(ValueError, "finite"):
            PPVCube(np.full((1, 1, 1), np.inf), 0, 1)

    def test_resolution_frames_average_adjacent_bins_from_coarse_to_fine(self):
        cube = PPVCube(np.array([[[1, 3, 5, 7, 9]]], dtype=np.float32), 0, 0.02,
                       source_kind="mhd")
        frames = _PPVResolutionFrames(cube, (0.08, 0.04, 0.02), 0.02)

        np.testing.assert_array_equal(frames[0], [[[4, 4, 4, 4, 9]]])
        np.testing.assert_array_equal(frames[1], [[[2, 2, 6, 6, 9]]])
        np.testing.assert_array_equal(frames[2], cube.intensity)

    def test_observed_resolution_uses_gaussian_convolution_and_exact_rebin_counts(self):
        cube = PPVCube(np.full((2, 2, 8), 7.0, dtype=np.float32), 0, 0.1)
        frames = _PPVResolutionFrames(cube, (0.1, 0.2), 0.1,
                                      native_resolution_kms=0.1, bin_counts=(8, 4))

        np.testing.assert_allclose(frames[0], 7.0)
        np.testing.assert_allclose(frames[1], 7.0, atol=1e-6)
        self.assertEqual(frames[1].shape, (2, 2, 8))

    def test_observed_resolution_renormalizes_convolution_around_invalid_samples(self):
        intensity = np.full((1, 1, 8), 3.0, dtype=np.float32)
        valid = np.ones(intensity.shape, dtype=bool)
        valid[:, :, 3] = False
        intensity[:, :, 3] = 0
        cube = PPVCube(intensity, 0, 0.1, valid_mask=valid)
        frames = _PPVResolutionFrames(cube, (0.1, 0.2), 0.1,
                                      native_resolution_kms=0.1, bin_counts=(8, 4))

        np.testing.assert_allclose(frames[0][valid], 3.0)
        np.testing.assert_allclose(frames[1], 3.0, atol=1e-5)

    def test_observed_integrated_bin_values_conserve_total_through_rebinning(self):
        cube = PPVCube(np.ones((1, 1, 8), dtype=np.float32), 0, 0.1,
                       bin_quantity="integrated")
        frames = _PPVResolutionFrames(cube, (0.1, 0.2), 0.1,
                                      native_resolution_kms=0.1, bin_counts=(8, 4))

        self.assertAlmostEqual(float(frames[1].sum()), 8.0, places=5)

    def test_ppv_grid_resampling_to_requested_bin_width(self):
        cube = PPVCube(np.array([[[0.0, 1.0, 2.0]]], dtype=np.float32), -0.05, 0.05)

        resampled = _resample_ppv_grid(cube, 0.02)

        self.assertEqual(resampled.bin_width_kms, 0.02)
        self.assertEqual(resampled.intensity.shape, (1, 1, 6))
        np.testing.assert_allclose(resampled.intensity[0, 0], [0.0, 0.4, 0.8, 1.2, 1.6, 2.0])

    @unittest.skipIf(fits is None, "Astropy is required for FITS tests")
    def test_load_fits_uses_wcs_and_transposes_to_xyv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cube.fits"
            data = np.arange(5 * 3 * 4, dtype=np.float32).reshape(5, 3, 4)
            header = _fits_header(spectral_ctype="VELO", spectral_unit="m/s",
                                  spectral_start=1000, spectral_step=500)
            header["BUNIT"] = "K (T_MB)"
            header["LINE"] = "12CO(1-0)"
            header["RESTFRQ"] = 115271202000.0
            header["BMAJ"] = 0.015
            fits.writeto(path, data, header)

            cube = load_ppv_fits(path)

        self.assertEqual(cube.intensity.shape, (4, 3, 5))
        np.testing.assert_array_equal(cube.intensity[0, 0], data[:, 0, 0])
        self.assertEqual(cube.v_start_kms, 1.0)
        self.assertEqual(cube.bin_width_kms, 0.5)
        self.assertEqual(cube.scalar_units, "K (T_MB)")
        self.assertEqual(cube.source_kind, "observed")
        self.assertEqual(cube.observation["line"], "12CO(1-0)")
        self.assertEqual(cube.observation["instrumental_resolution_fwhm_kms"], None)

    @unittest.skipIf(fits is None, "Astropy is required for FITS tests")
    def test_sample_fits_cube_has_inferred_axis_metadata(self):
        sample_path = Path(__file__).parents[1] / "examples" / "NGC2264_L_acorns_idx_32463_maksed_cube.fits"

        cube = load_ppv_fits(sample_path)

        self.assertEqual(cube.intensity.shape, (83, 77, 57))
        self.assertAlmostEqual(cube.v_start_kms, -6.641616821288, places=7)
        self.assertAlmostEqual(cube.bin_width_kms, 0.1660404205322, places=9)
        self.assertEqual(cube.scalar_units, "input units")
        self.assertIsNone(cube.observation["line"])
        self.assertEqual(cube.observation["rest_frequency_hz"], 110201353000)
        self.assertEqual(cube.observation["invalid_voxel_count"], 332577)
        self.assertEqual(np.count_nonzero(cube.valid_mask), 31710)
        self.assertIsNone(cube.observation["instrumental_resolution_fwhm_kms"])

    @unittest.skipIf(fits is None, "Astropy is required for FITS tests")
    def test_load_fits_flips_descending_spectral_axis_and_masks_invalid_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "descending.fits"
            data = np.arange(4 * 3 * 2, dtype=np.float32).reshape(4, 3, 2)
            data[1, 1, 0] = np.nan
            header = _fits_header(spectral_ctype="VELO", spectral_unit="km/s",
                                  spectral_start=3, spectral_step=-0.25, x_size=2, y_size=3, v_size=4)
            fits.writeto(path, data, header)

            cube = load_ppv_fits(path)

        self.assertEqual(cube.intensity.shape, (2, 3, 4))
        np.testing.assert_array_equal(cube.intensity[0, 0], data[::-1, 0, 0])
        self.assertEqual(cube.v_start_kms, 2.25)
        self.assertEqual(cube.bin_width_kms, 0.25)
        self.assertEqual(cube.intensity[0, 1, 2], 0)
        self.assertFalse(cube.valid_mask[0, 1, 2])
        self.assertEqual(cube.observation["invalid_voxel_count"], 1)

    @unittest.skipIf(fits is None, "Astropy is required for FITS tests")
    def test_load_fits_converts_frequency_axis_with_radio_convention(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frequency.fits"
            data = np.ones((3, 2, 2), dtype=np.float32)
            header = _fits_header(spectral_ctype="FREQ", spectral_unit="Hz",
                                  spectral_start=1e9, spectral_step=-1000)
            header["RESTFRQ"] = 1e9
            fits.writeto(path, data, header)

            cube = load_ppv_fits(path, doppler_convention="radio")

        self.assertAlmostEqual(cube.v_start_kms, 0.0, places=10)
        self.assertAlmostEqual(cube.bin_width_kms, 1000 / 1e9 * 299792.458, places=10)
        self.assertEqual(cube.observation["spectral_coordinate_kind"], "frequency")

    @unittest.skipIf(fits is None, "Astropy is required for FITS tests")
    def test_load_fits_rejects_spectral_axis_mixed_with_spatial_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coupled.fits"
            header = _fits_header(spectral_ctype="VELO", spectral_unit="km/s",
                                  spectral_start=0, spectral_step=0.2)
            header["PC3_1"] = 0.1
            fits.writeto(path, np.ones((5, 3, 4), dtype=np.float32), header)

            with self.assertRaisesRegex(ValueError, "exactly one FITS pixel axis"):
                load_ppv_fits(path)


def _fits_header(*, spectral_ctype, spectral_unit, spectral_start, spectral_step,
                 x_size=4, y_size=3, v_size=5):
    header = fits.Header()
    header["CTYPE1"] = "GLON-CAR"
    header["CTYPE2"] = "GLAT-CAR"
    header["CTYPE3"] = spectral_ctype
    header["CUNIT1"] = "deg"
    header["CUNIT2"] = "deg"
    header["CUNIT3"] = spectral_unit
    header["CRPIX1"] = 1.0
    header["CRPIX2"] = 1.0
    header["CRPIX3"] = 1.0
    header["CRVAL1"] = 0.0
    header["CRVAL2"] = 0.0
    header["CRVAL3"] = spectral_start
    header["CDELT1"] = -0.1
    header["CDELT2"] = 0.1
    header["CDELT3"] = spectral_step
    header["NAXIS"] = 3
    header["NAXIS1"] = x_size
    header["NAXIS2"] = y_size
    header["NAXIS3"] = v_size
    return header


if __name__ == "__main__":
    unittest.main()
