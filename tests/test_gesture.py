"""Run with python -m unittest discover -s tests."""

import csv
from pathlib import Path
import tempfile
import unittest
import numpy as np
from apps.monitor import Stream
from apps.recorder import Capture, decode
from export import generate, HEADER, ROOT
import train


class GestureTests(unittest.TestCase):
    def test_fragmented_predictions(self):
        stream = Stream()
        self.assertEqual(list(stream.feed(b"PRED,100,L")), [])
        rows = list(
            stream.feed(
                b"EFT,0.8,0.1,0.1,GESTURE\r\nPRED,200,NONE,0.1,0.2,0.7,GESTURE\n"
            )
        )
        self.assertEqual([(t, c) for t, _, c in rows], [(100, 0), (200, 2)])
        self.assertFalse(list(stream.feed(b"PRED,300,RIGHT,0.8,0.1,0.1,GESTURE\n")))
        with self.assertRaises(RuntimeError):
            list(stream.feed(b"ERR,IMU\n"))

    def test_recording_and_pause(self):
        with tempfile.TemporaryDirectory() as d:
            capture = Capture(Path(d))
            try:
                for i, key in enumerate("NAAPDN"):
                    capture.append(*decode(f"IMU,{20*i},1,{key},0,0,1,1,2,3".encode()))
                self.assertEqual((capture.left, capture.right), (1, 1))
            finally:
                capture.file.close()
            with capture.path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(
                [r["label"] for r in rows], ["NONE", "LEFT", "LEFT", "RIGHT", "NONE"]
            )
            self.assertEqual([r["segment"] for r in rows], list("11122"))

    def test_firmware_checkpoint(self):
        self.assertEqual(HEADER.read_text(), generate(ROOT / "models/FedAvg.npz"))
        with np.load(ROOT / "models/FedAvg.npz") as weights:
            self.assertEqual(sum(a.size for a in weights.values()), 2707)

    def test_input_and_evaluation(self):
        x = train.inputs(3, "Test", "1.0xp", 40, 2)
        self.assertEqual(x.shape, (3449, 20, 9))
        np.testing.assert_allclose(x[:, :, 6:].mean(axis=1), 0, atol=1e-6)
        with np.load(ROOT / "models/FedAvg.npz") as weights:
            m = train.evaluate(list(weights.values()), "1.0xp", 40, 2, 3, "Test")
        self.assertAlmostEqual(m["macro"], 0.9554178964266077, places=6)


if __name__ == "__main__":
    unittest.main()
