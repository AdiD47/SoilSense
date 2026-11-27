from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    LeaveOneOut,
    RepeatedKFold,
    cross_val_score,
    cross_val_predict,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)


class SoilStrengthModel:
    """A predictive model for soil strength with research-grade evaluation."""

    def __init__(self) -> None:
        self.model: Any = XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            min_child_weight=3,
            random_state=42,
            n_jobs=-1,
        )
        self.is_trained = False
        self.feature_names: list[str] = []
        self.best_model_name: str = ""
        self._fold_scores: dict[str, list[float]] = {}  # for box plots

    # ------------------------------------------------------------------
    # Model comparison — now with linear & GP baselines
    # ------------------------------------------------------------------

    def compare_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        cv: int = 5,
        use_loocv: bool = False,
    ) -> dict[str, dict[str, float]]:
        """Compare regression baselines and select the lowest-CV MAE model.

        Now includes Ridge, Lasso, SVR, KNN, and Gaussian Process alongside
        the original tree ensembles.  Stores per-fold MAE scores in
        ``self._fold_scores`` for downstream box-plot visualisation.
        """
        candidates: dict[str, Any] = {
            "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
            "Lasso": Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.1, max_iter=10000))]),
            "SVR (RBF)": Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf", C=100, epsilon=0.1))]),
            "KNN": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=min(5, len(y) - 1)))]),
            "Gaussian Process": Pipeline([
                ("scaler", StandardScaler()),
                ("model", GaussianProcessRegressor(
                    kernel=ConstantKernel() * Matern(nu=2.5) + WhiteKernel(),
                    n_restarts_optimizer=5,
                    random_state=42,
                )),
            ]),
            "XGBoost": XGBRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                min_child_weight=3,
                random_state=42,
                n_jobs=-1,
            ),
            "Extra Trees": ExtraTreesRegressor(
                n_estimators=200,
                random_state=42,
                min_samples_leaf=2,
                n_jobs=-1,
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                min_samples_leaf=2,
                n_jobs=-1,
            ),
        }

        if use_loocv:
            splitter: Any = LeaveOneOut()
            logger.info("Using Leave-One-Out CV (%d folds)", len(y))
        else:
            n_splits = min(cv, max(2, len(y)))
            splitter = RepeatedKFold(
                n_splits=n_splits, n_repeats=5, random_state=42
            )
            logger.info("Using %d-fold Repeated CV (5 repeats)", n_splits)

        results: dict[str, dict[str, float]] = {}
        self._fold_scores = {}

        for name, candidate in candidates.items():
            try:
                mae = -cross_val_score(
                    candidate, X, y, cv=splitter, scoring="neg_mean_absolute_error"
                )
                r2 = cross_val_score(
                    candidate, X, y, cv=splitter, scoring="r2"
                )
                results[name] = {
                    "mae_mean": float(mae.mean()),
                    "mae_std": float(mae.std()),
                    "r2_mean": float(r2.mean()),
                    "r2_std": float(r2.std()),
                }
                self._fold_scores[name] = mae.tolist()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s: %s", name, exc)

        best_name = min(results, key=lambda n: results[n]["mae_mean"])
        self.best_model_name = best_name
        self.model = candidates[best_name]
        self.feature_names = list(X.columns)
        self.train(X, y)
        logger.info("Selected %s as the strongest model (MAE=%.3f)", best_name, results[best_name]["mae_mean"])
        return dict(sorted(results.items(), key=lambda item: item[1]["mae_mean"]))

    # ------------------------------------------------------------------
    # Hyperparameter tuning (nested CV)
    # ------------------------------------------------------------------

    def tune_xgboost(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        param_grid: dict[str, list] | None = None,
        cv: int = 5,
    ) -> dict[str, Any]:
        """Tune XGBoost via GridSearchCV (inner CV) and return best params.

        For unbiased evaluation, wrap this inside an outer CV loop.
        """
        if param_grid is None:
            param_grid = {
                "n_estimators": [50, 100, 200],
                "max_depth": [2, 3],
                "learning_rate": [0.01, 0.05, 0.1],
                "min_child_weight": [1, 3, 5],
                "reg_alpha": [0.0, 1.0],
                "reg_lambda": [1.0, 5.0],
            }

        base = XGBRegressor(
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
        inner_cv = KFold(
            n_splits=min(cv, max(2, len(y))), shuffle=True, random_state=42
        )
        search = GridSearchCV(
            base,
            param_grid,
            cv=inner_cv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X, y)

        self.model = search.best_estimator_
        self.feature_names = list(X.columns)
        self.is_trained = True

        logger.info(
            "XGBoost tuning complete — best MAE=%.3f, params=%s",
            -search.best_score_,
            search.best_params_,
        )
        return {
            "best_params": search.best_params_,
            "best_mae": float(-search.best_score_),
        }

    # ------------------------------------------------------------------
    # LOO cross-validated predictions (for actual-vs-predicted plots)
    # ------------------------------------------------------------------

    def loo_predictions(
        self, X: pd.DataFrame, y: pd.Series
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return LOO cross-validated predictions for every sample.

        This avoids data leakage and gives one prediction per data point,
        perfect for the actual-vs-predicted scatter plot in papers.
        """
        from sklearn.base import clone

        preds = cross_val_predict(
            clone(self.model), X, y, cv=LeaveOneOut()
        )
        return np.array(y), np.array(preds)

    # ------------------------------------------------------------------
    # Prediction intervals
    # ------------------------------------------------------------------

    def predict_with_interval(
        self,
        X_new: pd.DataFrame,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_bootstraps: int = 100,
        confidence: float = 0.90,
    ) -> dict[str, list[float]]:
        """Bootstrap prediction intervals around point predictions.

        Trains ``n_bootstraps`` models on resampled training data and returns
        the point prediction plus lower/upper bounds at the given confidence
        level.
        """
        from sklearn.base import clone
        from sklearn.utils import resample

        boot_preds: list[np.ndarray] = []
        for i in range(n_bootstraps):
            X_b, y_b = resample(X_train, y_train, random_state=i)
            m = clone(self.model)
            m.fit(X_b, y_b)
            boot_preds.append(m.predict(X_new))

        boot_matrix = np.array(boot_preds)  # shape (n_bootstraps, n_samples)
        alpha = (1 - confidence) / 2

        return {
            "prediction": np.mean(boot_matrix, axis=0).tolist(),
            "lower": np.quantile(boot_matrix, alpha, axis=0).tolist(),
            "upper": np.quantile(boot_matrix, 1 - alpha, axis=0).tolist(),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, filepath: str) -> None:
        """Persist the trained model and feature schema."""
        if not self.is_trained:
            raise RuntimeError("The model must be trained before it can be saved.")
        dump(
            {
                "model": self.model,
                "feature_names": self.feature_names,
                "best_model_name": self.best_model_name,
            },
            filepath,
        )

    def load(self, filepath: str) -> None:
        """Load a previously persisted model."""
        bundle = load(filepath)
        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.best_model_name = bundle.get("best_model_name", "")
        self.is_trained = True

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Trains the model on the provided data.

        Args:
            X_train (pd.DataFrame): Training features.
            y_train (pd.Series): Training target values.
        """
        logger.info("Training %s model...", type(self.model).__name__)
        self.feature_names = list(X_train.columns)
        # Drop rows where the target is NaN
        mask = y_train.notna()
        self.model.fit(X_train[mask], y_train[mask])
        self.is_trained = True
        logger.info("Model training complete.")

    def predict(self, X_test: pd.DataFrame) -> list[float]:
        """
        Generates predictions for new soil mixtures.

        Args:
            X_test (pd.DataFrame): The new data to predict on.

        Returns:
            list: The predicted UCS values.
        """
        if not self.is_trained:
            raise RuntimeError("The model must be trained before making predictions.")
        return [float(value) for value in self.model.predict(X_test)]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, X_eval: pd.DataFrame, y_eval: pd.Series) -> dict[str, float]:
        """
        Evaluates the model's accuracy on a given dataset using a comprehensive
        set of regression metrics.
        """
        predictions = self.predict(X_eval)
        y_true = np.array(y_eval)
        y_pred = np.array(predictions)

        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_true, y_pred)
        evs = explained_variance_score(y_true, y_pred)
        max_err = max_error(y_true, y_pred)

        # MAPE — guard against zero-valued actuals
        nonzero_mask = y_true != 0
        if nonzero_mask.any():
            mape = float(
                np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask])
                               / y_true[nonzero_mask])) * 100
            )
        else:
            logger.warning(
                "All actual values are zero; MAPE is undefined and set to NaN."
            )
            mape = float("nan")

        return {
            "Mean Absolute Error": mae,
            "Root Mean Squared Error": rmse,
            "R-Squared": r2,
            "Mean Absolute Percentage Error": mape,
            "Explained Variance Score": evs,
            "Max Error": max_err,
            "Mean Squared Error": mse,
        }

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series, cv: int = 5
    ) -> dict[str, float]:
        """
        Performs k-fold cross-validation and returns mean +/- std of key metrics.
        """
        kf = KFold(n_splits=cv, shuffle=True, random_state=42)

        neg_mae_scores = cross_val_score(
            self.model, X, y, cv=kf, scoring="neg_mean_absolute_error"
        )
        neg_mse_scores = cross_val_score(
            self.model, X, y, cv=kf, scoring="neg_mean_squared_error"
        )
        r2_scores = cross_val_score(
            self.model, X, y, cv=kf, scoring="r2"
        )

        mae_scores = -neg_mae_scores  # type: ignore[operator]
        rmse_scores = np.sqrt(-neg_mse_scores)  # type: ignore[operator]

        logger.info(
            "Cross-validation complete (%d folds): "
            "MAE=%.4f+/-%.4f  RMSE=%.4f+/-%.4f  R2=%.4f+/-%.4f",
            cv,
            mae_scores.mean(), mae_scores.std(),
            rmse_scores.mean(), rmse_scores.std(),
            r2_scores.mean(), r2_scores.std(),
        )

        return {
            "mae_mean": float(mae_scores.mean()),
            "mae_std": float(mae_scores.std()),
            "rmse_mean": float(rmse_scores.mean()),
            "rmse_std": float(rmse_scores.std()),
            "r2_mean": float(r2_scores.mean()),
            "r2_std": float(r2_scores.std()),
        }

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(
        self,
        X_eval: pd.DataFrame,
        y_eval: pd.Series,
        n_repeats: int = 10,
        random_state: int = 42,
    ) -> dict[str, float]:
        """
        Computes permutation-based feature importances on an evaluation set.
        """
        if not self.is_trained:
            raise RuntimeError(
                "The model must be trained before computing feature importance."
            )

        result = permutation_importance(
            self.model,
            X_eval,
            y_eval,
            n_repeats=n_repeats,
            random_state=random_state,
            scoring="neg_mean_absolute_error",
        )

        feature_names = (
            list(X_eval.columns) if hasattr(X_eval, "columns") else self.feature_names
        )

        importances_mean = getattr(result, "importances_mean", [])
        importance_dict = {
            name: float(score)
            for name, score in zip(feature_names, importances_mean)
        }

        # Sort descending by importance score
        importance_dict = dict(
            sorted(importance_dict.items(), key=lambda item: item[1], reverse=True)
        )

        logger.info("Feature importances computed: %s", importance_dict)
        return importance_dict

    # ------------------------------------------------------------------
    # Residual analysis
    # ------------------------------------------------------------------

    def get_residuals(
        self, X_eval: pd.DataFrame, y_eval: pd.Series
    ) -> dict[str, list[float]]:
        """
        Computes residuals and relative errors for a given evaluation set.
        """
        y_true = np.array(y_eval, dtype=float)
        y_pred = np.array(self.predict(X_eval), dtype=float)

        residuals = y_true - y_pred

        with np.errstate(divide="ignore", invalid="ignore"):
            relative_errors = np.where(
                y_true != 0,
                np.abs(residuals / y_true) * 100,
                np.nan,
            )

        return {
            "predictions": y_pred.tolist(),
            "actuals": y_true.tolist(),
            "residuals": residuals.tolist(),
            "relative_errors_percent": relative_errors.tolist(),
        }
