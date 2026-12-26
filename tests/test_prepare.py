import tempfile
import unittest
from pathlib import Path

from prepare import combine, iemocap_history, meld_targets


class TestPreparation(unittest.TestCase):
    def test_time_alignment(self):
        source = [
            {"file": "meld_test_dia0_utt0", "text": "Context"},
            {"file": "meld_test_dia0_utt1", "text": "Current"},
        ]
        targets = [({"file": source[1]["file"], "emotion": "joy"}, "wavs")]
        current, context = combine(source, targets)
        self.assertEqual(current["audio_path"], "wavs/meld_test_dia0_utt1.wav")
        self.assertEqual(current["text"], "Current")
        self.assertNotIn("emotion", context)

    def test_audio_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aligned = root / "aligned"
            for split in ("train", "dev", "test"):
                (root / split).mkdir()
                (aligned / split).mkdir(parents=True)
                names = [f"meld_{split}_dia{d}_utt0" for d in (1, 2, 111, 446)]
                (root / split / f"meld_{split}.csv").write_text(
                    "file\n" + "\n".join(names), encoding="utf-8"
                )
                for name in names[1:]:
                    (aligned / split / (name + ".wav")).touch()
            paths = [Path(folder) for _, folder in meld_targets(root, aligned)]
            self.assertEqual(paths[0], Path("train/wavs"))
            self.assertEqual(paths[1], Path("aligned/train"))
            self.assertEqual(paths[2:4], [Path("train/wavs")] * 2)
            self.assertEqual(paths[6], Path("aligned/dev"))

    def test_context_and_target_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "Session1/dialog/transcriptions"
            folder.mkdir(parents=True)
            (folder / "Ses01F_impro01.txt").write_text(
                "Ses01F_impro01_F000 [0.1 - 1.0]: Original\n"
                "Ses01F_impro01_MXX0 [1.0 - 1.5]: Extra\n"
                "Ses01F_impro01_MXX0 [1.6 - 2.0]: Extra\n",
                encoding="utf-8",
            )
            target = dict(file="Ses01F_impro01_F000", text="Target", emotion="ang")
            current, a, b = combine(iemocap_history(root), [(target, "wav")])
            self.assertEqual(current["text"], "Target")
            self.assertEqual(current["context_text"], "Original")
            self.assertNotEqual(a["file"], b["file"])

    def test_missing_target(self):
        with self.assertRaises(ValueError):
            list(combine([], [({"file": "missing"}, "wav")]))
