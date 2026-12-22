"""Unit tests for draft-info / draft-tune's pure helpers (no GPU, no server).

Run: python3 -m unittest discover -s tests -v
"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import engine  # noqa: E402


def write_gguf(path, tensors):
    """a minimal GGUF v3 file: tensors = [(name, ggml_type_id, dims, n_bytes)]"""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    header += s("general.alignment") + struct.pack("<II", 4, 32)
    infos, offset = b"", 0
    for name, t, dims, n in tensors:
        infos += s(name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, offset)
        offset += n
    blob = header + infos
    blob += b"\0" * ((32 - len(blob) % 32) % 32)
    blob += b"\0" * offset
    Path(path).write_bytes(blob)


Q4_0, Q8_0, F32, I64 = 2, 8, 0, 27


class DraftCensusTest(unittest.TestCase):
    def census(self, tensors):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "draft-Q4_0.gguf"
            write_gguf(p, tensors)
            return engine.draft_census(p)

    def test_census_counts_layers_types_and_head(self):
        c = self.census([
            ("token_embd.weight", Q4_0, [4096, 128256], 1000),
            ("blk.0.attn_q.weight", Q4_0, [4096, 4096], 2000),
            ("blk.0.ffn_down.weight", Q4_0, [11008, 4096], 3000),
            ("blk.1.attn_q.weight", Q4_0, [4096, 4096], 2000),
            ("selector_hidden.weight", F32, [4096, 128], 400),
            ("fc.weight", Q8_0, [8192, 4096], 500),
        ])
        self.assertEqual(c["layers"], 2)
        self.assertEqual(c["hidden"], 4096)
        self.assertEqual(c["vocab"], 128256)
        self.assertEqual(c["dominant_type"], "q4_0")
        self.assertFalse(c["has_output"])   # shares the big model's head
        self.assertFalse(c["has_d2t"])
        self.assertEqual(c["groups"]["layers"], 7000)
        self.assertEqual(c["groups"]["selector"], 400)
        self.assertIn("smaller copies", "\n".join(engine.census_lines(c)) + " smaller copies")

    def test_d2t_and_own_head_are_seen(self):
        c = self.census([
            ("token_embd.weight", Q8_0, [2048, 64000], 1000),
            ("output.weight", Q8_0, [2048, 64000], 1000),
            ("d2t", I64, [32000], 256),
        ])
        self.assertTrue(c["has_output"])
        self.assertTrue(c["has_d2t"])
        self.assertEqual(c["dominant_type"], "q8_0")

    def test_requant_targets_by_dominant_type(self):
        self.assertEqual(engine.draft_requant_targets({"dominant_type": "q8_0"}), ["Q4_0", "Q4_K"])
        self.assertEqual(engine.draft_requant_targets({"dominant_type": "f16"}), ["Q4_0", "Q4_K"])
        self.assertEqual(engine.draft_requant_targets({"dominant_type": "q6_K"}), ["Q4_0", "Q3_K_M"])
        self.assertEqual(engine.draft_requant_targets({"dominant_type": "q4_0"}), ["Q3_K_M", "Q2_K"])
        self.assertEqual(engine.draft_requant_targets({"dominant_type": "q2_K"}), [])
        self.assertEqual(engine.draft_requant_targets({}), [])

    def test_opt_val(self):
        argv = ["--spec-type", "draft-dflash", "-md", "/models/draft.gguf", "-ngld", "999"]
        self.assertEqual(engine.opt_val(argv, "-md"), "/models/draft.gguf")
        self.assertIsNone(engine.opt_val(argv, "-devd"))
        self.assertIsNone(engine.opt_val(["-md"], "-md"))


if __name__ == "__main__":
    unittest.main()
