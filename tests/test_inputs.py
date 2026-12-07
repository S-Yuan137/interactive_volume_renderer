"""Regression checks for unpadded placement and the public CoreFinder fixtures."""

from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np

from interactive_volume_renderer import Series, Subcube, corefinder_series
from interactive_volume_renderer._geometry import Evolution


def component(snapshot, origin, shape, density):
    zero = np.zeros(shape, dtype=np.float32)
    mask = np.ones(shape, dtype=bool)
    mask[0, 0, 0] = False
    return Subcube(snapshot, snapshot * 0.02, origin, np.full(shape, density, np.float32),
                   zero, zero, zero, zero, zero, np.ones(shape, np.float32), mask)


class InputTests(unittest.TestCase):
    def test_variable_size_and_multiple_targets_across_periodic_edge(self):
        first = component(0, (14, 2, 3), (3, 2, 2), 1)
        wrapped = component(1, (0, 2, 3), (4, 2, 2), 2)
        second = component(1, (6, 2, 3), (2, 2, 2), 3)
        evolution = Evolution(Series([wrapped, second, first], .02, (16, 16, 16)))
        np.testing.assert_array_equal(evolution.origin, (14, 2, 3))
        self.assertEqual(evolution.dimensions, (10, 2, 2))
        self.assertEqual(len(evolution.frames), 2)
        density = evolution.density(evolution.frames[1])
        self.assertEqual(density[2, 0, 0], 0)
        self.assertEqual(density[3, 0, 0], 2)
        self.assertEqual(density[6:8].sum(), 0)
        self.assertEqual(density[9, 0, 0], 3)

    @unittest.skipUnless(find_spec("corefinder"), "install the corefinder extra")
    def test_corefinder_fixtures_need_only_the_pickles(self):
        fixtures = Path(__file__).resolve().parents[1] / "examples/corefinder"
        series = corefinder_series(sorted(fixtures.glob("*.pickle.gz")))
        evolution = Evolution(series)
        self.assertEqual([f.snapshot for f in evolution.frames], [83, 84, 85])
        np.testing.assert_array_equal(evolution.origin, (267, 141, 282))
        self.assertEqual(evolution.dimensions, (36, 63, 54))
        self.assertGreater(evolution.density(evolution.frames[1]).max(), 0)


if __name__ == "__main__":
    unittest.main()
