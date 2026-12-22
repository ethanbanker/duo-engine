import importlib.util
import sys
import unittest
from pathlib import Path

sys.argv = ["engine.py"]
spec = importlib.util.spec_from_file_location("engine", Path(__file__).resolve().parent.parent / "engine.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


class LayerShareArgv(unittest.TestCase):
    def test_only_the_split_changes(self):
        cur = ["-m", "g.gguf", "--device", "Vulkan0,CUDA0", "-ngl", "999", "-sm", "layer", "-ts", "73,27",
               "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-dflash", "-md", "d.gguf",
               "--spec-draft-n-max", "4", "-c", "262144"]
        a = E.layer_share_argv(cur, 85)
        self.assertEqual(E.opt_val(a, "-ts"), "85,15")
        for flag in ("-ctk", "-ctv", "--spec-draft-n-max", "-c", "-md", "--device"):
            self.assertEqual(E.opt_val(a, flag), E.opt_val(cur, flag))
        self.assertNotIn("--fit", a)
        self.assertNotIn("-devd", a)
        self.assertEqual(a.count("-ts"), 1)


if __name__ == "__main__":
    unittest.main()
