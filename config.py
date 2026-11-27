"""Centralized configuration for SoilSense.

All hyperparameters, paths, and random seeds live here so that every module
draws from a single source of truth.  Override at runtime via the CLI or by
editing this file — no more scattered magic numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    source_dir: str = "data"
    output_csv: str = "data/raw_soil_data.csv"
    target_column: str = "UCS_kg_cm2"
    audit_csv: str = "data/_audit.csv"


@dataclass
class TrainingConfig:
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    use_loocv: bool = True  # leave-one-out for tiny datasets
    log_transform_target: bool = True  # log1p the target before training
    nested_cv: bool = True  # nested CV for hyperparameter tuning


@dataclass
class XGBoostGrid:
    """Small grid suitable for nested CV on tiny datasets."""

    n_estimators: list[int] = field(default_factory=lambda: [50, 100, 200])
    max_depth: list[int] = field(default_factory=lambda: [2, 3, 4])
    learning_rate: list[float] = field(default_factory=lambda: [0.01, 0.05, 0.1])
    min_child_weight: list[int] = field(default_factory=lambda: [1, 3, 5])
    reg_alpha: list[float] = field(default_factory=lambda: [0.0, 1.0])
    reg_lambda: list[float] = field(default_factory=lambda: [1.0, 5.0])
    subsample: list[float] = field(default_factory=lambda: [0.8, 1.0])
    colsample_bytree: list[float] = field(default_factory=lambda: [0.8, 1.0])

    def as_param_grid(self) -> dict[str, list]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "min_child_weight": self.min_child_weight,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
        }


@dataclass
class PlotConfig:
    output_dir: str = "outputs/plots"
    dpi: int = 300
    figsize: tuple[int, int] = (8, 6)
    style: str = "seaborn-v0_8-whitegrid"


@dataclass
class SoilSenseConfig:
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    xgb_grid: XGBoostGrid = field(default_factory=XGBoostGrid)
    plots: PlotConfig = field(default_factory=PlotConfig)
    model_output: str = "data/soil_strength_model.joblib"

    def ensure_dirs(self) -> None:
        """Create output directories if they don't exist."""
        Path(self.plots.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.data.source_dir).mkdir(parents=True, exist_ok=True)
