import unittest

import numpy as np
from scipy.special import softmax

from cmcs import Weights, cmcs, fit_weights, predict
from cmcs.metrics import classification, evaluate, risk, screening
from cmcs.scoring import select


class TestFusion(unittest.TestCase):
    def setUp(self):
        self.text = np.array([[3.0, 1.0, 0.0], [3.0, 0.0, 2.0], [2.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
        self.speech = np.array([[0.0, 4.0, 1.0], [0.0, 3.0, 2.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.0]])
        self.weights = Weights(0.8, 1.0, 1.0)

    def test_cmcs(self):
        labels, confidence, selected = cmcs(self.text, self.speech, 1.0, 1.0, fraction=0.5)
        np.testing.assert_array_equal(selected, [True, True, False, False])
        np.testing.assert_array_equal(labels, [1, 2, 0, 1])
        self.assertAlmostEqual(confidence[0], softmax([3.0, 5.0, 1.0])[0])

    def test_keep_all_text_labels(self):
        labels, _, selected = cmcs(self.text, self.speech, 0.5, 0.3, fraction=0)
        self.assertFalse(selected.any())
        np.testing.assert_array_equal(labels, self.text.argmax(1))

    def test_score_tracks_original_label(self):
        p = predict(self.text, self.speech, self.weights, 0.5)
        self.assertEqual(p.text[0], 0)
        self.assertEqual(p.fused[0], 1)
        self.assertAlmostEqual(p.confidence[0], softmax([3.0, 5.0, 1.0])[0])
        self.assertAlmostEqual(p.text_confidence[0], softmax([2.4, 0.8, 0.0])[0])
        np.testing.assert_array_equal(p.labels[~p.selected], p.text[~p.selected])
        np.testing.assert_array_equal(p.labels[p.selected], p.fused[p.selected])

    def test_fusion_can_select_a_third_class(self):
        p = predict(self.text, self.speech, Weights(1.0, 1.0, 0.0), 1.0)
        self.assertEqual((p.text[1], p.speech[1], p.labels[1]), (0, 1, 2))
        np.testing.assert_array_equal(p.text_confidence, p.confidence)
        np.testing.assert_array_equal(p.labels, p.fused)

    def test_rounding_and_ties(self):
        self.assertEqual(select(np.ones(1023), 0.2).sum(), 204)
        np.testing.assert_array_equal(select(np.ones(5), 0.4), [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(select(np.ones(5), 0), np.zeros(5))
        self.assertEqual(select(np.ones(100), 0.29).sum(), 29)
        for f in [-0.1, 1.1]:
            with self.assertRaises(ValueError):
                select(np.ones(5), f)

    def test_calibration(self):
        z = np.tile([1.0, 0.0], (4, 1))
        fitted = fit_weights(z, np.zeros_like(z), np.array([0, 0, 0, 1]))
        self.assertAlmostEqual(fitted.inverse_temperature, np.log(3), places=6)
        self.assertAlmostEqual(fitted.text, np.log(3), places=6)
        self.assertEqual(fitted.speech, 0.0)

    def test_metrics(self):
        y = np.array([1, 2, 0, 1])
        p = predict(self.text, self.speech, self.weights, 1.0)
        rows = {r["method"]: r for r in evaluate(y, p, 3)}
        self.assertEqual(rows["cmcs_select"]["fixed"], 2)
        self.assertEqual(rows["cmcs_select"]["new_errors"], 1)
        self.assertEqual(rows["cmcs_select"]["net"], 1)
        self.assertEqual(rows["cmcs_select"]["accuracy"], 75.0)
        self.assertEqual(rows["full_fusion"]["accuracy"], 75.0)
        self.assertIsNone(list(screening(y, p))[1]["retained_error"])
        np.testing.assert_allclose(risk(np.array([1, 0, 1]), np.array([0.5, 1.0, 0.0])), [0.0, 0.5, 2 / 3])
        metrics = classification(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 1]), 2)
        self.assertAlmostEqual(metrics["ua"], 100 * (2 / 3 + 1) / 2)
        self.assertAlmostEqual(metrics["wf1"], 100 * (3 * 4 / 5 + 2 / 3) / 4)

    def test_input_checks(self):
        for bad in [self.speech[:, :2], self.speech.astype(int), self.speech * np.nan]:
            with self.assertRaises(ValueError):
                predict(self.text, bad, self.weights)
        with self.assertRaises(ValueError):
            fit_weights(self.text, self.speech, [0, 3, 0, 1])
        with self.assertRaises(ValueError):
            Weights(1.0, 1.0, -1.0)
