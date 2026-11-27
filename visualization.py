"""Research-quality visualization module for SoilSense.

Generates publication-ready figures: actual-vs-predicted, residual analysis,
SHAP explanations, learning curves, and model comparison plots.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_DPI = 300
DEFAULT_FIGSIZE = (8, 6)


def _save(fig: plt.Figure, path: str, dpi: int = DEFAULT_DPI) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot → %s", path)


# ---------------------------------------------------------------------------
# 1. Actual vs Predicted scatter
# ---------------------------------------------------------------------------
def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str = "outputs/plots/actual_vs_predicted.png",
    title: str = "Actual vs Predicted UCS",
    unit: str = "kg/cm²",
) -> str:
    """Scatter plot with 1:1 reference line and R² annotation."""
    from sklearn.metrics import r2_score

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    ax.scatter(y_true, y_pred, alpha=0.7, edgecolors="k", linewidths=0.5, s=60, zorder=3)

    lo = min(y_true.min(), y_pred.min()) * 0.9
    hi = max(y_true.max(), y_pred.max()) * 1.1
    ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5, label="1:1 line")

    r2 = r2_score(y_true, y_pred)
    ax.annotate(
        f"R² = {r2:.4f}",
        xy=(0.05, 0.92),
        xycoords="axes fraction",
        fontsize=12,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "wheat", "alpha": 0.8},
    )

    ax.set_xlabel(f"Actual UCS ({unit})", fontsize=12)
    ax.set_ylabel(f"Predicted UCS ({unit})", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 2. Residual plots
# ---------------------------------------------------------------------------
def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str = "outputs/plots/residuals.png",
    unit: str = "kg/cm²",
) -> str:
    """Two-panel figure: residual scatter + histogram."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residual scatter
    ax = axes[0]
    ax.scatter(y_pred, residuals, alpha=0.7, edgecolors="k", linewidths=0.5, s=60)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel(f"Predicted UCS ({unit})", fontsize=11)
    ax.set_ylabel(f"Residual ({unit})", fontsize=11)
    ax.set_title("Residuals vs Predicted", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Residual histogram
    ax = axes[1]
    ax.hist(residuals, bins=max(5, len(residuals) // 3), edgecolor="black", alpha=0.7)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel(f"Residual ({unit})", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("Residual Distribution", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    _save(fig, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 3. Feature importance bar chart
# ---------------------------------------------------------------------------
def plot_feature_importance(
    importance_dict: dict[str, float],
    output_path: str = "outputs/plots/feature_importance.png",
    title: str = "Permutation Feature Importance",
) -> str:
    """Horizontal bar chart of feature importances."""
    names = list(importance_dict.keys())
    scores = list(importance_dict.values())

    fig, ax = plt.subplots(figsize=(8, max(3, len(names) * 0.6)))
    bars = ax.barh(names, scores, color="steelblue", edgecolor="black", alpha=0.8)
    ax.set_xlabel("Mean Importance Score", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + max(scores) * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    _save(fig, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 4. SHAP summary plot
# ---------------------------------------------------------------------------
def plot_shap_summary(
    model: Any,
    X: pd.DataFrame,
    output_path: str = "outputs/plots/shap_summary.png",
) -> str:
    """SHAP beeswarm summary plot for tree-based models."""
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed — skipping SHAP plot.")
        return ""

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    shap.summary_plot(shap_values, X, show=False)
    fig = plt.gcf()
    _save(fig, output_path)
    return output_path


def plot_shap_dependence(
    model: Any,
    X: pd.DataFrame,
    feature: str,
    output_path: str = "outputs/plots/shap_dependence_{feature}.png",
) -> str:
    """SHAP dependence plot for a single feature."""
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed — skipping SHAP dependence plot.")
        return ""

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    shap.dependence_plot(feature, shap_values, X, show=False, ax=ax)
    resolved_path = output_path.format(feature=feature)
    _save(fig, resolved_path)
    return resolved_path


# ---------------------------------------------------------------------------
# 5. Learning curve
# ---------------------------------------------------------------------------
def plot_learning_curve(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    output_path: str = "outputs/plots/learning_curve.png",
    cv: int = 5,
    scoring: str = "neg_mean_absolute_error",
) -> str:
    """Train vs validation error as a function of training set size."""
    train_sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        cv=min(cv, len(y)),
        scoring=scoring,
        train_sizes=np.linspace(0.2, 1.0, min(8, len(y))),
        n_jobs=-1,
        random_state=42,
    )

    train_mean = -train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = -val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="blue")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color="orange")
    ax.plot(train_sizes, train_mean, "o-", color="blue", label="Training MAE")
    ax.plot(train_sizes, val_mean, "o-", color="orange", label="Validation MAE")

    ax.set_xlabel("Training Set Size", fontsize=11)
    ax.set_ylabel("Mean Absolute Error", fontsize=11)
    ax.set_title("Learning Curve", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 6. Cross-validation model comparison box plot
# ---------------------------------------------------------------------------
def plot_model_comparison_boxplot(
    cv_results: dict[str, list[float]],
    output_path: str = "outputs/plots/model_comparison.png",
    metric_name: str = "MAE",
) -> str:
    """Box plot comparing fold-level scores across candidate models."""
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(cv_results.keys())
    data = [cv_results[n] for n in names]

    bp = ax.boxplot(data, labels=names, patch_artist=True, widths=0.5)
    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))  # type: ignore[attr-defined]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel(metric_name, fontsize=11)
    ax.set_title(f"Model Comparison — {metric_name} Across Folds", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, output_path)
    return output_path


# ---------------------------------------------------------------------------
# 7. Partial dependence plots
# ---------------------------------------------------------------------------
def plot_partial_dependence(
    model: Any,
    X: pd.DataFrame,
    features: list[str],
    output_path: str = "outputs/plots/partial_dependence.png",
) -> str:
    """Partial dependence plots for specified features."""
    from sklearn.inspection import PartialDependenceDisplay

    fig, axes = plt.subplots(1, len(features), figsize=(6 * len(features), 5))
    if len(features) == 1:
        axes = [axes]

    PartialDependenceDisplay.from_estimator(
        model,
        X,
        features=features,
        ax=axes,
        grid_resolution=50,
    )

    fig.suptitle("Partial Dependence Plots", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, output_path)
    return output_path
