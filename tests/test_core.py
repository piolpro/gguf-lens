import struct
import tempfile
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gguf_lens.core import estimate_tensor_bytes, inspect_bytes, summarize

class GgufTests(unittest.TestCase):
    def minimal(self):
        return struct.pack("<4sIQQ", b"GGUF", 3, 0, 0)

    def test_empty_gguf(self):
        report = inspect_bytes(self.minimal())
        self.assertEqual(report["version"], 3)
        self.assertEqual(report["tensor_count"], 0)
        self.assertEqual(summarize(report)["estimated_weight_gib"], 0)

    def test_rejects_non_gguf(self):
        with self.assertRaises(ValueError):
            inspect_bytes(b"bad")

    def test_tensor_estimate(self):
        self.assertEqual(estimate_tensor_bytes([1024], 0), 4096)
        self.assertGreater(estimate_tensor_bytes([1024], 12), 0)

    def test_file_backed_inspection(self):
        from gguf_lens.core import inspect_gguf
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "model.gguf")
            path.write_bytes(b"")
            with self.assertRaises(ValueError):
                inspect_gguf(path)
            path.write_bytes(self.minimal() + bytes(8192))
            self.assertEqual(inspect_gguf(path), inspect_bytes(self.minimal()))

if __name__ == "__main__":
    unittest.main()
