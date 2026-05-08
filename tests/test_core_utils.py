from __future__ import annotations

import unittest

import numpy as np
import torch

from mi_ssl.data import compute_downsample_factor, stratified_label_indices
from mi_ssl.metrics import classification_metrics
from mi_ssl.models import build_encoder


class DataUtilityTests(unittest.TestCase):
    def test_compute_downsample_factor(self) -> None:
        self.assertEqual(compute_downsample_factor(200, 100), 2)
        self.assertEqual(compute_downsample_factor(200, 200), 1)
        with self.assertRaises(ValueError):
            compute_downsample_factor(200, 128)

    def test_stratified_label_indices_keeps_both_classes(self) -> None:
        labels = np.array([0] * 20 + [1] * 20)
        indices = stratified_label_indices(labels, fraction=0.1, seed=42)
        kept = labels[indices]
        self.assertEqual(set(kept.tolist()), {0, 1})
        self.assertEqual(len(indices), 4)


class ModelAndMetricTests(unittest.TestCase):
    def test_cnn_encoder_output_shape(self) -> None:
        encoder = build_encoder(
            name="cnn",
            in_channels=9,
            trial_len=600,
            embed_dim=32,
            patch_size=25,
            transformer_heads=4,
            transformer_layers=1,
            dropout=0.1,
        )
        output = encoder(torch.randn(2, 9, 600))
        self.assertEqual(tuple(output.shape), (2, 32))

    def test_classification_metrics(self) -> None:
        metrics = classification_metrics(
            y_true=np.array([0, 0, 1, 1]),
            y_pred=np.array([0, 1, 1, 1]),
            num_classes=2,
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertIn("cohen_kappa", metrics)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [0, 2]])


if __name__ == "__main__":
    unittest.main()
