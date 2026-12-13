"""Smoke tests for the public command-line help entry points."""

import os
from pathlib import Path
import subprocess
import sys
import unittest


class CommandLineTests(unittest.TestCase):
    def test_help_commands_run_from_a_source_checkout(self):
        repository = Path(__file__).resolve().parents[1]
        source = repository / "src"
        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = str(source) + (
            os.pathsep + existing_pythonpath if existing_pythonpath else ""
        )

        for command in (
            ("--help", "bake-ppv"),
            ("bake", "--help", "--numpy"),
            ("bake-ppv", "--help", "--ppv-npz"),
            ("fits-viewer", "--help", "--output"),
        ):
            with self.subTest(command=command):
                result = subprocess.run(
                    [sys.executable, "-m", "interactive_volume_renderer", *command],
                    cwd=repository,
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
