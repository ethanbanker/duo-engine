"""Unit tests for check-cm's dispatch-proof gate and shape choice (no GPU).

Run: python3 -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engine  # noqa: E402

SHAPES = {("q4_K", 5120, 17408): 52, ("q6_K", 202048, 6656): 1}
CNS = [2, 5, 13, 16]


def log(dispatch=True, drop=None, fail=False):
    lines = []
    if dispatch:
        lines.append("duo vk: matrix-core check dispatched on AMD Radeon RX 7800 XT (q4_K, 5 positions)")
    for (t, m, k) in SHAPES:
        for n in CNS:
            if (t, m, n, k) == drop:
                continue
            lines.append(f"MUL_MAT(type_a={t},type_b=f32,m={m},n={n},k={k},bs=[1,1],nr=[1,1]): OK")
    if fail:
        lines.append("MUL_MAT(type_a=q4_K,type_b=f32,m=5120,n=5,k=17408,bs=[1,1],nr=[1,1]): FAIL")
    return "\n".join(lines)


class CmShapeOkTest(unittest.TestCase):
    def test_full_dispatch_passes(self):
        self.assertTrue(engine.cm_shape_ok(0, log(), SHAPES, CNS))

    def test_no_dispatch_line_fails_even_when_cpu_matches(self):
        # stock kernels also match the CPU; without dispatch proof the timing would be mislabelled
        self.assertFalse(engine.cm_shape_ok(0, log(dispatch=False), SHAPES, CNS))

    def test_crash_fails(self):
        self.assertFalse(engine.cm_shape_ok(1, log(), SHAPES, CNS))

    def test_missing_shape_fails(self):
        self.assertFalse(engine.cm_shape_ok(0, log(drop=("q6_K", 202048, 13, 6656)), SHAPES, CNS))

    def test_fail_line_fails(self):
        self.assertFalse(engine.cm_shape_ok(0, log(fail=True), SHAPES, CNS))


class CmBestShapeTest(unittest.TestCase):
    def test_weights_plan_depths_not_every_width(self):
        table = {
            ("7800 XT", "today"): {n: 10.0 for n in range(1, 17)},
            # slow at drafting 4/8 check sizes, very fast at 16: summed over 5..16 it would win
            ("7800 XT", "cm-4x32"): {**{n: 1.0 for n in range(5, 17)}, 5: 30.0, 9: 30.0},
            ("7800 XT", "cm-2x32"): {n: 8.0 for n in range(5, 17)},
        }
        self.assertEqual(engine.cm_best_shape(table), "cm-2x32")

    def test_incomplete_shape_ignored(self):
        table = {("7800 XT", "cm-4x32"): {5: 1.0, 9: 1.0}}
        self.assertIsNone(engine.cm_best_shape(table))


if __name__ == "__main__":
    unittest.main()
