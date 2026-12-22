"""Unit tests for kv-tune's probe plan (no GPU). Run: python3 -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engine  # noqa: E402

BASE = ["--device", "Vulkan0,CUDA0", "-c", "262144", "--fit", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--spec-type", "draft-dflash", "-md", "/models/draft.gguf", "-devd", "Vulkan0"]


def val(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


class KvTunePlanTest(unittest.TestCase):
    def test_plan(self):
        plan = engine.kv_tune_plan(BASE)
        self.assertEqual([n for n, _, _ in plan],
                         ["share-77", "share-81", "kv-vq4-77", "kv-q4-77", "kv-q4-81", "kv-q4-85"])
        for _, _, argv in plan:
            self.assertNotIn("--fit", argv)
            self.assertNotIn("-devd", argv)          # drafter follows --device, as start-glimmer.sh has it
            self.assertEqual(val(argv, "-ngld"), "999")
            self.assertEqual(val(argv, "-md"), "/models/draft.gguf")
        by = {n: a for n, _, a in plan}
        self.assertEqual(val(by["share-77"], "-ts"), "77,23")
        self.assertEqual(val(by["share-77"], "-ctk"), "q8_0")   # share rows leave KV alone
        self.assertEqual((val(by["kv-vq4-77"], "-ctk"), val(by["kv-vq4-77"], "-ctv")), ("q8_0", "q4_0"))
        self.assertEqual((val(by["kv-q4-85"], "-ts"), val(by["kv-q4-85"], "-ctk")), ("85,15", "q4_0"))


if __name__ == "__main__":
    unittest.main()
