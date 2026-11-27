import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from data_loader import DataLoader
from model_trainer import SoilStrengthModel


class DataLoaderTests(unittest.TestCase):
    """Tests for DataLoader loading, validation, and outlier detection."""

    def _make_csv(self, df: pd.DataFrame) -> str:
        temp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        df.to_csv(temp.name, index=False)
        temp.close()
        return temp.name

    def test_csv_loading_and_feature_split(self) -> None:
        frame = pd.DataFrame({
            "Normality_N": [0.3, 0.6],
            "Curing_Days": [1, 21],
            "Mixture_Percent": [5, 25],
            "UCS_kg_cm2": [100.0, 400.0],
        })
        path = self._make_csv(frame)
        try:
            loader = DataLoader(path)
            loaded = loader.load_data()
            X, y = loader.prepare_features_and_target(loaded, "UCS_kg_cm2")
            self.assertEqual(list(X.columns), [
                "Normality_N", "Curing_Days", "Mixture_Percent",
            ])
            self.assertEqual(len(y), 2)
        finally:
            os.unlink(path)

    def test_validate_data_detects_duplicates(self) -> None:
        df = pd.DataFrame({
            "A": [1, 1, 2],
            "B": [10, 10, 20],
        })
        loader = DataLoader("")
        summary = loader.validate_data(df)
        self.assertEqual(summary["duplicate_rows"], 1)
        self.assertFalse(summary["passed"])

    def test_validate_data_detects_missing(self) -> None:
        df = pd.DataFrame({
            "A": [1, None, 3],
            "B": [10, 20, 30],
        })
        loader = DataLoader("")
        summary = loader.validate_data(df)
        self.assertEqual(summary["missing_values"], 1)

    def test_outlier_detection(self) -> None:
        df = pd.DataFrame({
            "value": [10, 11, 12, 13, 14, 100],  # 100 is an outlier
        })
        loader = DataLoader("")
        outliers = loader.detect_outliers(df, threshold=1.5)
        self.assertIn("value", outliers)
        self.assertIn(5, outliers["value"])

    def test_flag_outliers_report_adds_column(self) -> None:
        df = pd.DataFrame({
            "Normality_N": [0.3] * 6,
            "Curing_Days": [1] * 6,
            "Mixture_Percent": [5] * 6,
            "UCS_kg_cm2": [100, 110, 105, 108, 112, 1000],
        })
        loader = DataLoader("")
        flagged = loader.flag_outliers_report(df, "UCS_kg_cm2")
        self.assertIn("is_outlier", flagged.columns)
        self.assertTrue(flagged.iloc[-1]["is_outlier"])

    def test_eda_summary(self) -> None:
        df = pd.DataFrame({
            "A": [1.0, 2.0, 3.0],
            "B": [10.0, 20.0, 30.0],
        })
        loader = DataLoader("")
        summary = loader.get_eda_summary(df)
        self.assertAlmostEqual(summary["A"]["mean"], 2.0)
        self.assertAlmostEqual(summary["B"]["median"], 20.0)

    def test_prepare_features_drops_outlier_column(self) -> None:
        df = pd.DataFrame({
            "Normality_N": [0.3, 0.6],
            "UCS_kg_cm2": [100.0, 400.0],
            "is_outlier": [False, True],
        })
        loader = DataLoader("")
        X, y = loader.prepare_features_and_target(df, "UCS_kg_cm2")
        self.assertNotIn("is_outlier", X.columns)
        self.assertNotIn("UCS_kg_cm2", X.columns)


class ModelTrainerTests(unittest.TestCase):
    """Tests for SoilStrengthModel training, evaluation, and new features."""

    def _sample_data(self, n: int = 10) -> tuple[pd.DataFrame, pd.Series]:
        rng = np.random.RandomState(42)
        X = pd.DataFrame({
            "Normality_N": rng.choice([0.3, 0.6], n),
            "Curing_Days": rng.choice([1, 7, 21], n),
            "Mixture_Percent": rng.choice([5, 10, 15, 20, 25], n),
        })
        y = pd.Series(rng.uniform(100, 1000, n))
        return X, y

    def test_model_save_load_and_predict(self) -> None:
        X = pd.DataFrame({
            "Normality_N": [0.3, 0.3, 0.6, 0.6],
            "Curing_Days": [1, 21, 7, 21],
            "Mixture_Percent": [5, 25, 10, 25],
        })
        y = pd.Series([100.0, 300.0, 500.0, 900.0])
        predictor = SoilStrengthModel()
        predictor.train(X, y)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as temp:
            temp_name = temp.name

        try:
            predictor.save(temp_name)
            restored = SoilStrengthModel()
            restored.load(temp_name)
            prediction = restored.predict(X.iloc[[0]])
            self.assertEqual(len(prediction), 1)
            self.assertIsInstance(prediction[0], float)
        finally:
            os.unlink(temp_name)

    def test_compare_models_includes_baselines(self) -> None:
        X, y = self._sample_data(20)
        predictor = SoilStrengthModel()
        results = predictor.compare_models(X, y, cv=3, use_loocv=False)
        # Should contain at least Ridge and XGBoost
        self.assertIn("Ridge", results)
        self.assertIn("XGBoost", results)
        self.assertIn("Random Forest", results)
        # Best model should be selected
        self.assertTrue(predictor.best_model_name)
        self.assertTrue(predictor.is_trained)

    def test_evaluate_returns_all_metrics(self) -> None:
        X, y = self._sample_data(20)
        predictor = SoilStrengthModel()
        predictor.train(X, y)
        metrics = predictor.evaluate(X, y)
        for key in ["Mean Absolute Error", "Root Mean Squared Error", "R-Squared",
                     "Max Error", "Mean Squared Error"]:
            self.assertIn(key, metrics)

    def test_loo_predictions_shape(self) -> None:
        X, y = self._sample_data(10)
        predictor = SoilStrengthModel()
        predictor.train(X, y)
        y_true, y_pred = predictor.loo_predictions(X, y)
        self.assertEqual(len(y_true), len(X))
        self.assertEqual(len(y_pred), len(X))

    def test_predict_with_interval(self) -> None:
        X, y = self._sample_data(20)
        predictor = SoilStrengthModel()
        predictor.train(X, y)
        X_new = X.iloc[[0]]
        result = predictor.predict_with_interval(X_new, X, y, n_bootstraps=10)
        self.assertIn("prediction", result)
        self.assertIn("lower", result)
        self.assertIn("upper", result)
        # Lower bound should be <= prediction <= upper bound
        self.assertLessEqual(result["lower"][0], result["upper"][0])

    def test_feature_importance(self) -> None:
        X, y = self._sample_data(20)
        predictor = SoilStrengthModel()
        predictor.train(X, y)
        importance = predictor.get_feature_importance(X, y, n_repeats=3)
        self.assertEqual(set(importance.keys()), set(X.columns))

    def test_get_residuals(self) -> None:
        X, y = self._sample_data(10)
        predictor = SoilStrengthModel()
        predictor.train(X, y)
        residuals = predictor.get_residuals(X, y)
        self.assertEqual(len(residuals["predictions"]), len(X))
        self.assertEqual(len(residuals["residuals"]), len(X))

    def test_cross_validate(self) -> None:
        X, y = self._sample_data(20)
        predictor = SoilStrengthModel()
        predictor.train(X, y)
        cv_result = predictor.cross_validate(X, y, cv=3)
        self.assertIn("mae_mean", cv_result)
        self.assertIn("r2_mean", cv_result)

    def test_untrained_model_raises(self) -> None:
        predictor = SoilStrengthModel()
        with self.assertRaises(RuntimeError):
            predictor.predict(pd.DataFrame({"A": [1]}))
        with self.assertRaises(RuntimeError):
            predictor.save("test.joblib")
        with self.assertRaises(RuntimeError):
            predictor.get_feature_importance(
                pd.DataFrame({"A": [1]}), pd.Series([1])
            )


class ConfigTests(unittest.TestCase):
    """Tests for the centralized config module."""

    def test_config_defaults(self) -> None:
        from config import SoilSenseConfig
        cfg = SoilSenseConfig()
        self.assertEqual(cfg.data.target_column, "UCS_kg_cm2")
        self.assertTrue(cfg.training.use_loocv)
        self.assertTrue(cfg.training.log_transform_target)

    def test_xgb_grid_as_param_grid(self) -> None:
        from config import XGBoostGrid
        grid = XGBoostGrid()
        pg = grid.as_param_grid()
        self.assertIn("n_estimators", pg)
        self.assertIn("max_depth", pg)
        self.assertIsInstance(pg["n_estimators"], list)


if __name__ == "__main__":
    unittest.main()
