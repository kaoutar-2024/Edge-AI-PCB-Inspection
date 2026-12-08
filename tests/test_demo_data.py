import unittest
from pathlib import Path
import tempfile
import os
from generate_demo_data import generate

class DemoDataTests(unittest.TestCase):
    def test_counts(self):
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                generate()
                self.assertEqual(len(list(Path("data/train").glob("*/*.png"))), 200)
                self.assertEqual(len(list(Path("data/val").glob("*/*.png"))), 60)
            finally:
                os.chdir(previous)
