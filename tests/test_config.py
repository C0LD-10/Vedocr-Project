import os
import unittest

from src.config import PROJECT_ROOT, load_config


class ConfigResolutionTest(unittest.TestCase):
    def test_load_config_resolves_existing_dataset_paths(self):
        cfg = load_config()
        expected_root = os.path.normpath(os.path.join(PROJECT_ROOT, "data", "VedOCR"))

        self.assertEqual(os.path.normpath(cfg["data"]["root"]), expected_root)
        self.assertEqual(
            os.path.normpath(cfg["data"]["vocab_path"]),
            os.path.normpath(os.path.join(expected_root, "vocab", "char_vocab.txt")),
        )
        self.assertTrue(os.path.isdir(cfg["data"]["root"]))


if __name__ == "__main__":
    unittest.main()
