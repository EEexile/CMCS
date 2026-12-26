import tempfile
import unittest
from pathlib import Path

import numpy as np

from cmcs.data import read_scores, write_scores
from evaluate import run


class TestScores(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.z = np.eye(7)
        self.params = {
            name: dict(inverse_temperature=1.0, text=1.0, speech=1.0)
            for name in ("meld1", "meld2", "iemocap")
        }

    def save_meld(self, unit, labels=None):
        write_scores(
            self.root / f"meld{unit}_test.npz", [f"u{i}" for i in range(7)], self.z, self.z, labels
        )

    def test_unlabeled(self):
        self.save_meld(1)
        self.save_meld(2)
        rows = run("meld", self.root, self.params, 0.2, self.out)
        self.assertFalse(rows)
        with np.load(self.out / "meld1.npz") as data:
            np.testing.assert_array_equal(data["labels"], np.arange(7))
        self.assertFalse(list(self.out.glob("*.csv")))

    def test_check_before_writing(self):
        self.save_meld(1, np.arange(7))
        self.save_meld(2, np.zeros(7, dtype=int))
        with self.assertRaises(ValueError):
            run("meld", self.root, self.params, 0.2, self.out)
        self.assertFalse(self.out.exists())

    def test_session_identity(self):
        write_scores(
            self.root / "fold1_test.npz", ["Ses02F_impro01_F000"], self.z[:1, :4], self.z[:1, :4]
        )
        with self.assertRaises(ValueError):
            run("iemocap", self.root, self.params, 0.2, self.out)

    def test_duplicate_ids(self):
        path = self.root / "bad.npz"
        write_scores(path, ["same"] * 7, self.z, self.z)
        with self.assertRaises(ValueError):
            read_scores(path, "meld")
