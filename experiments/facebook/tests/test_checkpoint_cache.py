"""Small-file staging tests; no Drive, network, model loading or GPU required."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from experiments.facebook.checkpoint_cache import copy_resumable


class CheckpointCacheTests(unittest.TestCase):
    def test_resumes_partial_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source.bin", root / "local.bin"
            content = b"synthetic checkpoint content" * 8
            source.write_bytes(content)
            destination.with_name("local.bin.partial").write_bytes(content[:13])
            copy_resumable(source, destination, len(content), hashlib.sha256(content).hexdigest())
            self.assertEqual(destination.read_bytes(), content)
            self.assertEqual(source.read_bytes(), content)
            self.assertFalse(destination.with_name("local.bin.partial").exists())

    def test_corrupt_partial_is_never_accepted_or_deleted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source.bin", root / "local.bin"
            content = b"correct pinned content"
            source.write_bytes(content)
            partial = destination.with_name("local.bin.partial")
            partial.write_bytes(b"WRONG")
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                copy_resumable(source, destination, len(content), hashlib.sha256(content).hexdigest())
            self.assertFalse(destination.exists())
            self.assertTrue(partial.exists())
            self.assertEqual(source.read_bytes(), content)

    def test_verified_destination_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source.bin", root / "local.bin"
            content = b"verified local checkpoint"
            source.write_bytes(content)
            destination.write_bytes(content)
            previous_stat = destination.stat().st_mtime_ns
            copy_resumable(source, destination, len(content), hashlib.sha256(content).hexdigest())
            self.assertEqual(destination.stat().st_mtime_ns, previous_stat)


if __name__ == "__main__":
    unittest.main()
