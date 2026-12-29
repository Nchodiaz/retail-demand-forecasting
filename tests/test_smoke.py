"""Synthetic end-to-end regression test; no Kaggle account or real data needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import analysis


class ForecastSmokeTest(unittest.TestCase):
    def test_sparse_transactions_run_end_to_end(self):
        rows = []
        for block in range(34):
            date = pd.Timestamp(2013 + block // 12, block % 12 + 1, 1)
            for shop, item in [(0, 0), (0, 1), (1, 1)]:
                if (block + shop + item) % 4 == 0 and block != 33:
                    continue
                rows.append({
                    "date": date.strftime("%d.%m.%Y"), "date_block_num": block,
                    "shop_id": shop, "item_id": item,
                    "item_price": np.nan if block == 5 else 10.0 + item,
                    "item_cnt_day": 1 + (block + shop + item) % 7,
                })
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            pd.DataFrame(rows).to_csv(path / "sales_train.csv", index=False)
            pd.DataFrame({"item_id": [0, 1], "item_category_id": [0, 1]}).to_csv(
                path / "items.csv", index=False
            )
            monthly = analysis.preprocesar_datos(analysis.cargar_datos(path))
            self.assertTrue(monthly["item_price_mean"].notna().all())
            features, columns = analysis.generar_features(monthly)
            self.assertTrue(np.isfinite(features[columns].to_numpy(dtype=float)).all())
            X_train, y_train, X_valid, y_valid = analysis.dividir_datos(
                features, analysis.TARGET, columns
            )
            self.assertEqual(set(X_valid["date_block_num"]), {33})
            self.assertLess(X_train["date_block_num"].max(), 33)
            models = analysis.entrenar_modelos(X_train, y_train)
            errors, best = analysis.evaluar_modelos(models, X_valid, y_valid, path, columns)
            self.assertTrue(all(np.isfinite(v) for v in errors.values()))
            analysis.generar_informe(errors, best, columns, path, models)
            report = (path / "informe_prediccion_ventas.md").read_text(encoding="utf-8")
            params = models["random_forest"].get_params()
            self.assertIn(f"max_depth={params['max_depth']}", report)
            self.assertIn(f"n_estimators={params['n_estimators']}", report)
            self.assertTrue((path / "predicciones_vs_reales.png").is_file())
            self.assertTrue((path / "importancia_features_rf.png").is_file())


if __name__ == "__main__":
    unittest.main()
