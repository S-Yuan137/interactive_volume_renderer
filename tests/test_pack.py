"""Tests for packing the package viewer with a data-only bundle."""

import base64
import json
from pathlib import Path
import tempfile
import unittest

from interactive_volume_renderer.pipeline import build_fits_viewer, pack


class PackTests(unittest.TestCase):
    def test_reusable_fits_viewer_has_an_offline_renderer_and_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dist" / "fits-viewer.html"
            build_fits_viewer(output)
            html = output.read_text(encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "new output"):
                build_fits_viewer(output)

        marker = '<script type="application/json" id="resources">'
        resources = json.loads(html.split(marker, 1)[1].split("</script>", 1)[0])
        self.assertNotIn("NGC2264_L_acorns_idx_32463_maksed_cube.fits", html)
        self.assertNotIn('href="../favicon.svg"', html)
        self.assertIn("data:text/javascript;base64,", resources["before"])
        self.assertIn("third-party-licenses", resources["before"])
        self.assertTrue(resources["after"].startswith('<script type="module">'))
        self.assertIn("window.ivrViewer", resources["after"])
        for function in ("readFits", "resolutionNodes", "bakeFits"):
            self.assertIn("function " + function + "(", resources["worker"])
        self.assertEqual(set(resources["assets"]), {"transfer.png", "transfer_preintegrated.png"})
        for asset in resources["assets"].values():
            self.assertTrue(asset.startswith("data:image/png;base64,"))
        self.assertNotIn("example", resources)

    def test_fits_viewer_embeds_the_example_and_its_exported_settings(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        fits_path = examples / "NGC2264_L_acorns_idx_32463_maksed_cube.fits"
        settings_path = examples / "NGC2264_L_acorns_idx_32463_viewer_settings.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "PPV.html"
            build_fits_viewer(output, example_fits=fits_path, example_settings=settings_path)
            html = output.read_text(encoding="utf-8")
        marker = '<script type="application/json" id="resources">'
        example = json.loads(html.split(marker, 1)[1].split("</script>", 1)[0])["example"]
        self.assertEqual(example["name"], fits_path.name)
        self.assertEqual(base64.b64decode(example["data"]), fits_path.read_bytes())
        self.assertEqual(example["settings"], json.loads(settings_path.read_text(encoding="utf-8"))["settings"])

    def test_pack_uses_package_viewer_and_embeds_language_switcher(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            bundle.mkdir()
            for asset in ("volume.webm", "transfer.png", "preintegrated.png"):
                (bundle / asset).write_bytes(b"asset")
            config = {
                "schema_version": 4,
                "video": "volume.webm",
                "transfer": "transfer.png",
                "preintegrated_transfer": "preintegrated.png",
            }
            (bundle / "volume_config.json").write_text(json.dumps(config), encoding="utf-8")
            output = root / "viewer.html"

            pack(bundle, output)

            html = output.read_text(encoding="utf-8")
        self.assertIn("volvis.language", html)
        self.assertNotIn('<script src="language.js"></script>', html)
        self.assertIn("embedded-volume-bundle", html)

    def test_pack_embeds_png_frame_resolution_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            (bundle / "frames").mkdir(parents=True)
            (bundle / "frames" / "frame-0000.png").write_bytes(b"frame")
            for asset in ("transfer.png", "preintegrated.png"):
                (bundle / asset).write_bytes(b"asset")
            config = {
                "schema_version": 7,
                "frame_images": ["frames/frame-0000.png"],
                "transfer": "transfer.png",
                "preintegrated_transfer": "preintegrated.png",
            }
            (bundle / "volume_config.json").write_text(json.dumps(config), encoding="utf-8")
            output = root / "viewer.html"

            pack(bundle, output)

            html = output.read_text(encoding="utf-8")
        self.assertIn("data:image/png;base64", html)


if __name__ == "__main__":
    unittest.main()
