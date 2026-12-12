"""Smoke tests: training learns, prediction validates its input.

Run with either:  python -m pytest   or   python -m unittest discover
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from image_classifier.model import (  # noqa: E402
    load_model,
    predict_pixels,
    sample_image,
    train,
)


class ClassifierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model_path = os.path.join(cls.tmp.name, "model.pkl")
        cls.model, cls.metrics, _report = train(cls.model_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_training_accuracy_is_high(self):
        # Digits + SVC is a well-behaved problem; anything under 0.90
        # would mean the pipeline is broken, not that the task is hard.
        self.assertGreaterEqual(self.metrics["accuracy"], 0.90)
        self.assertEqual(self.metrics["features_per_image"], 64)
        self.assertEqual(self.metrics["classes"], list(range(10)))

    def test_saved_model_loads_and_predicts(self):
        model = load_model(self.model_path)
        pixels, true_label = sample_image(0)
        prediction = predict_pixels(model, pixels)
        self.assertIn(prediction, range(10))
        self.assertEqual(prediction, true_label)  # sample 0 is classified correctly

    def test_predict_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            predict_pixels(self.model, [0] * 10)          # wrong length
        with self.assertRaises(ValueError):
            predict_pixels(self.model, [99] * 64)         # out of range
        with self.assertRaises(FileNotFoundError):
            load_model(os.path.join(self.tmp.name, "missing.pkl"))


if __name__ == "__main__":
    unittest.main()
