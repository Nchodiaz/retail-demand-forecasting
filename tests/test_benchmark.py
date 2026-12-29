"""Audit the recorded aggregates without requiring competition files."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as a


class BenchmarkTests(unittest.TestCase):
    def test_calendar_counts_and_common_errors(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "rolling-origin.tsv"
        scores = pd.read_csv(path, sep="\t")
        windows = {str(w) if w else "all" for w in a.WINDOWS}
        self.assertEqual(set(scores.window), windows)
        self.assertEqual(set(scores.block), set(a.VALIDATION_BLOCKS))
        self.assertFalse(scores.duplicated(["window", "block"]).any())
        for _, group in scores.groupby("block"):
            self.assertEqual(len(group), len(windows))
            for col in ("n_common", "total", "new_rows"):
                self.assertEqual(group[col].nunique(), 1)
            np.testing.assert_allclose(group.naive_common_rmse, group.naive_common_rmse.iloc[0])
            self.assertTrue((group.n <= group.n_common).all())
            self.assertTrue((group.units <= group.total).all())
            self.assertTrue((group.excluded_sse >= 0).all())
            for model in ("naive", "lr", "rf"):
                sse = group.n * group[f"{model}_rmse"] ** 2 + group.excluded_sse
                np.testing.assert_allclose(group[f"{model}_common_rmse"], np.sqrt(sse / group.n_common))
        chosen = scores[scores.window == str(a.ACTIVE_MONTHS)]
        self.assertEqual(chosen.n.sum(), 664576)
        self.assertEqual(chosen.n_common.sum(), 2424981)
        self.assertEqual(round(chosen.units.sum() / chosen.total.sum(), 3), 0.754)
        for col, expected in (("rf_common_rmse", 0.50148), ("naive_common_rmse", 0.64954)):
            pooled = np.sqrt(np.average(chosen[col] ** 2, weights=chosen.n_common))
            self.assertAlmostEqual(pooled, expected, places=5)
