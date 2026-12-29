"""Small synthetic fixtures only. No competition metrics are asserted here."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import analysis as a


def monthly(rows):
    return pd.DataFrame(rows, columns=[*a.KEYS, "item_category_id", a.TARGET])


def sample():
    # A continuous series, an intermittent one and a new pair in month 15.
    return monthly(
        [(t, 0, 0, 3, 1 + t % 7) for t in range(17)]
        + [(t, 0, 1, 3, 4) for t in (0, 11, 13, 16)]
        + [(t, 1, 0, 3, 6) for t in (10, 11, 12, 14)]
        + [(15, 2, 2, 5, 10)]
    )


class CalendarTests(unittest.TestCase):
    def test_exact_months_gaps_and_pair_isolation(self):
        df = monthly([
            (12, 1, 8, 2, 19), (0, 1, 8, 2, 7), (6, 1, 8, 2, 8),
            (9, 1, 8, 2, 9), (10, 1, 8, 2, 10),
            (11, 9, 8, 2, 13), (11, 1, 9, 2, 5), (11, 1, 7, 1, 3),
        ])
        frame, columns = a.generar_features(df)
        row = frame.set_index(a.KEYS).loc[(12, 1, 8)]
        self.assertEqual([row[f"{a.TARGET}_lag_{k}"] for k in (1, 2, 3, 6, 12)],
                         [0, 10, 9, 8, 7])
        self.assertEqual(row["item_cnt_month_avg_item_lag1"], 13)
        self.assertEqual(row["item_cnt_month_avg_cat_lag1"], 9)
        self.assertEqual(row["item_cnt_month_avg_shop_lag1"], 4)
        self.assertEqual(row["item_cnt_month_avg_shop_cat_lag1"], 5)
        self.assertNotIn(a.TARGET, columns)
        self.assertNotIn("item_price_mean", columns)
        self.assertEqual(len(frame), len(df))

    def test_past_eligibility_and_zero_sales(self):
        frame, _ = a.generar_features(sample(), bloques=range(14, 17))
        keyed = frame.set_index(a.KEYS)
        self.assertEqual(keyed.loc[(14, 0, 1), a.TARGET], 0)
        self.assertEqual(keyed.loc[(14, 0, 1), "item_cnt_month_lag_1"], 4)
        self.assertEqual(keyed.loc[(15, 0, 1), "item_cnt_month_lag_1"], 0)
        self.assertEqual(keyed.loc[(15, 0, 1), "item_cnt_month_lag_2"], 4)
        self.assertNotIn((15, 2, 2), keyed.index)
        self.assertIn((16, 2, 2), keyed.index)
        self.assertTrue(keyed.index.is_unique)

    def test_inactive_pairs_expire_even_if_they_return(self):
        df = pd.concat([sample(), monthly([(9, 7, 7, 1, 6), (16, 7, 7, 1, 4)])])
        frame, _ = a.generar_features(df, bloques=range(15, 17))
        self.assertEqual(frame.loc[frame.shop_id == 7, a.BLOCK].tolist(), [15])

    def test_missing_month_is_not_a_zero_sales_month(self):
        df = sample()
        with self.assertRaisesRegex(ValueError, "bloques completos"):
            a.validar_rolling_origin(df[df[a.BLOCK] != 10], range(14, 17))
        with self.assertRaisesRegex(ValueError, "única"):
            a.generar_features(pd.concat([df, df.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "no finitas"):
            a.generar_features(df.assign(item_cnt_month=np.inf))


class LeakageTests(unittest.TestCase):
    def test_current_and_future_cannot_change_training_or_predictions(self):
        source = sample()
        changed = source.copy()
        changed.loc[changed[a.BLOCK] >= 14, a.TARGET] += 1000
        changed.loc[changed[a.BLOCK] >= 14, "item_category_id"] = 99
        changed = pd.concat([changed, monthly([(14, 5, 5, 3, 11)])])
        changed = changed.sample(frac=1, random_state=9)

        def at_origin(df):
            panel, cols = a.generar_features(df, bloques=range(12, 17))
            return a.dividir_datos(panel, a.TARGET, cols, 14)

        train, y, valid, actual = at_origin(source)
        train2, y2, valid2, actual2 = at_origin(changed)
        pd.testing.assert_frame_equal(train, train2)
        pd.testing.assert_series_equal(y, y2)
        pd.testing.assert_frame_equal(valid, valid2)
        self.assertFalse(actual.equals(actual2))
        left = a.entrenar_modelos(train, y)
        right = a.entrenar_modelos(train2, y2)
        for name in left:
            np.testing.assert_allclose(left[name].predict(valid), right[name].predict(valid2))

    def test_future_prices_cannot_fill_historical_gaps(self):
        raw = pd.DataFrame({
            a.BLOCK: [2, 0, 1], "shop_id": 1, "item_id": 2, "item_category_id": 3,
            "item_cnt_day": 1, "item_price": [400.0, 5.0, np.nan],
        })
        prefix = a.preprocesar_datos(raw[raw[a.BLOCK] < 2])
        full = a.preprocesar_datos(raw)
        pd.testing.assert_frame_equal(prefix, full.iloc[:2])
        self.assertEqual(full.item_price_mean.tolist(), [5, 5, 400])

    def test_forbidden_features_and_empty_windows_fail(self):
        panel, cols = a.generar_features(sample(), bloques=range(12, 17))
        for forbidden in (a.TARGET, "item_price_mean", "future_count"):
            with self.assertRaisesRegex(ValueError, "predictores"):
                a.dividir_datos(panel, a.TARGET, cols + [forbidden], 14)
        for t in (12, 17):
            with self.assertRaisesRegex(ValueError, "no rows"):
                a.dividir_datos(panel, a.TARGET, cols, t)


class RollingTests(unittest.TestCase):
    def test_default_run_against_independent_pair_lookup(self):
        # Independent oracle using a dictionary, without feature generation or joins.
        counts = {
            (t, shop, item): (t * 3 + shop + item) % 25 - 2
            for t in range(34) for shop in range(3) for item in range(5)
            if (t + shop + item) % 9 < 3
        }
        pairs = {
            t: {(s, i) for b, s, i in counts if t - 6 <= b < t}
            for t in range(12, 34)
        }

        def units(t, shop, item):
            return min(20, max(0, counts.get((t, shop, item), 0)))

        source = monthly([(t, s, i, i % 2, n) for (t, s, i), n in counts.items()])
        scores = a.validar_rolling_origin(source)
        self.assertEqual(len(scores), 18)
        for t in range(28, 34):
            fold = scores[scores.validation_block == t]
            self.assertEqual(set(fold.n_valid), {len(pairs[t])})
            self.assertEqual(set(fold.n_train), {sum(len(pairs[b]) for b in range(12, t))})
            errors = [units(t, s, i) - units(t - 1, s, i) for s, i in pairs[t]]
            expected = np.sqrt(np.mean(np.square(errors)))
            self.assertAlmostEqual(fold.loc[fold.model == a.NAIVE, "rmse"].item(), expected)

    def test_baseline_and_target_use_identical_clipping(self):
        X = pd.DataFrame({"item_cnt_month_lag_1": [-2, 40, 0, 2]})
        y = pd.Series([-1, 35, 4, 5])
        errors, best = a.evaluar_modelos({}, X, y, None, list(X))
        self.assertEqual(best, a.NAIVE)
        self.assertAlmostEqual(errors[best], 2.5)

    def test_pooled_rmse_uses_squared_errors_and_row_counts(self):
        data = pd.DataFrame({"model": ["m", "m"], "n_valid": [1, 3], "rmse": [1, 3]})
        row = a.resumir_rmse(data).iloc[0]
        self.assertAlmostEqual(row.mean_monthly_rmse, 2)
        self.assertAlmostEqual(row.pooled_rmse, np.sqrt(7))

    def test_refits_on_expanding_prefix_and_writes_consistent_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with patch.object(a, "entrenar_modelos", wraps=a.entrenar_modelos) as fit:
                scores = a.validar_rolling_origin(sample(), range(14, 17), path)
            self.assertEqual(fit.call_count, 3)
            for t, call in enumerate(fit.call_args_list, start=14):
                train, target = call.args
                self.assertEqual(set(train[a.BLOCK]), set(range(12, t)))
                self.assertTrue(train.index.equals(target.index))
                fold = scores[scores.validation_block == t]
                self.assertEqual(set(fold.model), {a.NAIVE, "linear_regression", "random_forest"})
                self.assertEqual(len(fold), 3)
                self.assertEqual(set(fold.train_end), {t - 1})
                self.assertEqual(set(fold.n_train), {len(train)})
                self.assertEqual(fold.n_valid.nunique(), 1)
            # At 14: (7 -> 1), (4 -> 0), (0 -> 6), including a zero-sale pair.
            first = scores[(scores.validation_block == 14) & (scores.model == a.NAIVE)].iloc[0]
            self.assertEqual(first.n_valid, 3)
            self.assertAlmostEqual(first.rmse, np.sqrt((36 + 16 + 36) / 3))
            pd.testing.assert_frame_equal(pd.read_csv(path / "rolling_origin.csv"), scores)
            pd.testing.assert_frame_equal(pd.read_csv(path / "resumen_rmse.csv"),
                                          a.resumir_rmse(scores))
            report = (path / "informe_prediccion_ventas.md").read_text(encoding="utf-8")
            self.assertIn("rolling-origin", report)
            self.assertIn(a.NAIVE, report)
            self.assertIn("12–15", report)
            self.assertNotIn("2.0710", report)


class ActivityWindows(unittest.TestCase):
    def test_six_month_default_and_all_boundaries(self):
        # At block 15 these pairs were last seen 1, 3, 6, 12 and 15 months ago.
        df = monthly([(t, 0, 0, 3, 2) for t in range(16)] + [
            (15 - age, 1, age, 3, 1) for age in (1, 3, 6, 12, 15)
        ] + [(15, 1, 99, 3, 12)])
        self.assertEqual(a.ACTIVE_MONTHS, 6)
        for width, ids in [(1, [1]), (3, [1, 3]), (6, [1, 3, 6]),
                           (12, [1, 3, 6, 12]), (None, [1, 3, 6, 12, 15])]:
            frame, _ = a.generar_features(df, bloques=range(15, 16), active_months=width)
            self.assertEqual(frame.item_id.tolist(), [0] + ids)
            if width == 6:
                default, _ = a.generar_features(df, bloques=range(15, 16))
                pd.testing.assert_frame_equal(default, frame)
        with self.assertRaises(ValueError):
            a.generar_features(df, bloques=range(15, 16), active_months=0)

    def test_common_grid_penalizes_returning_pairs_and_separates_new_pairs(self):
        # A stays active, B returns after 13 months, C makes its first appearance.
        df = monthly([(t, 0, 0, 3, 2) for t in range(14)] + [
            (0, 1, 1, 3, 7), (13, 1, 1, 3, 5), (13, 2, 2, 3, 40)
        ])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            out = a.comparar_ventanas(df, path, range(13, 14))
            self.assertEqual(len(out), 15)
            self.assertTrue((path / "sensitivity.csv").is_file())
            baseline = out[out.model == a.NAIVE].set_index("window")
            self.assertEqual(set(baseline.index), {"1", "3", "6", "12", "all"})
            self.assertEqual(baseline.loc["6", "pooled_rmse"], 0)
            self.assertEqual(baseline.loc["6", "n_valid"], 1)
            self.assertEqual(baseline.loc["all", "n_valid"], 2)
            self.assertTrue((baseline.n_common == 2).all())
            self.assertTrue((baseline.new_pairs == 1).all())
            self.assertTrue((baseline.new_units == 20).all())
            np.testing.assert_allclose(baseline.common_rmse, np.sqrt(25 / 2))
            self.assertAlmostEqual(baseline.loc["6", "unit_coverage"], 2 / 27)
            self.assertAlmostEqual(baseline.loc["all", "unit_coverage"], 7 / 27)

    def test_no_division_by_zero_when_there_are_no_positive_units(self):
        df = monthly([(t, 0, 0, 3, -1) for t in range(14)])
        scores = a.validar_rolling_origin(df, range(13, 14))
        self.assertTrue(a.resumir_rmse(scores).unit_coverage.isna().all())
        self.assertTrue((scores.common_rmse == 0).all())


if __name__ == "__main__":
    unittest.main()
