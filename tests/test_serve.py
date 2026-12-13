"""Tests for serving the package viewer separately from a data bundle."""

from functools import partial
from http.client import HTTPConnection
from pathlib import Path
import tempfile
import threading
import unittest

from interactive_volume_renderer._serve import VolumeHTTPServer, VolumeRequestHandler
from interactive_volume_renderer.pipeline import WEB


class ViewerServingTests(unittest.TestCase):
    def test_viewer_assets_fall_back_to_the_installed_package(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            (bundle / "volume_config.json").write_text("{}", encoding="utf-8")
            handler = partial(
                VolumeRequestHandler,
                directory=str(bundle),
                viewer_path=WEB / "index.html",
            )
            server = VolumeHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                for path, expected in (
                    ("/", b"volume_config.json"),
                    ("/volume_config.json", b"{}"),
                    ("/language.js", b"volvis.language"),
                    ("/vendor/three.module.min.js", b"REVISION"),
                ):
                    with self.subTest(path=path):
                        connection.request("GET", path)
                        response = connection.getresponse()
                        payload = response.read()
                        self.assertEqual(response.status, 200)
                        self.assertIn(expected, payload)
                connection.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)
                server.server_close()


if __name__ == "__main__":
    unittest.main()
