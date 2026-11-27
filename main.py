import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from sklearn.model_selection import train_test_split

from config import SoilSenseConfig
from data_loader import DataLoader
from model_trainer import SoilStrengthModel

logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)
console = Console()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SoilSense experimental soil-strength prediction pipeline"
    )
    parser.add_argument("--data", default="data/raw_soil_data.csv")
    parser.add_argument("--target", default="UCS_kg_cm2")
    parser.add_argument("--normality", type=float, default=0.6)
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--mixture", type=float, default=25.0)
    parser.add_argument("--consolidate", action="store_true")
    parser.add_argument("--model-out", default="data/soil_strength_model.joblib")
    # New flags
    parser.add_argument(
        "--tune", action="store_true",
        help="Run nested-CV hyperparameter tuning for XGBoost",
    )
    parser.add_argument(
        "--plots", action="store_true",
        help="Generate research plots (actual-vs-predicted, residuals, SHAP, etc.)",
    )
    parser.add_argument(
        "--loocv", action="store_true", default=True,
        help="Use Leave-One-Out CV instead of k-fold (default: True for small data)",
    )
    parser.add_argument(
        "--no-loocv", dest="loocv", action="store_false",
        help="Disable Leave-One-Out CV and use repeated k-fold instead",
    )
    parser.add_argument(
        "--log-transform", action="store_true", default=True,
        help="Log-transform the target variable before training (default: True)",
    )
    parser.add_argument(
        "--no-log-transform", dest="log_transform", action="store_false",
        help="Disable log-transform of the target",
    )
    parser.add_argument(
        "--flag-outliers", action="store_true", default=True,
        help="Flag IQR outliers in the target (default: True)",
    )
    parser.add_argument(
        "--no-flag-outliers", dest="flag_outliers", action="store_false",
    )
    parser.add_argument(
        "--prediction-intervals", action="store_true",
        help="Compute bootstrap prediction intervals for the prediction",
    )
    return parser


def print_table(title: str, rows: list[tuple[str, str]], columns: tuple[str, str]) -> None:
    table = Table(title=title, header_style="bold cyan", show_lines=True)
    table.add_column(columns[0], style="dim")
    table.add_column(columns[1], justify="right")
    for row in rows:
        table.add_row(*row)
    console.print(table)


def _dataset_hash(path: str) -> str:
    """SHA-256 of the dataset file for reproducibility logging."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> None:
    args = build_parser().parse_args()
    cfg = SoilSenseConfig()
    cfg.ensure_dirs()

    console.print(
        Panel.fit(
            "[bold cyan]SoilSense[/bold cyan]\n"
            "[dim]Experimental UCS Prediction Pipeline (Research Mode)[/dim]",
            border_style="cyan",
        )
    )

    # ------------------------------------------------------------------
    # 1. Consolidation
    # ------------------------------------------------------------------
    if args.consolidate:
        with console.status("[bold yellow]Consolidating Excel experiments...[/bold yellow]"):
            df = DataLoader.consolidate_experimental_workbooks(
                cfg.data.source_dir,
                args.data,
                audit_filepath=cfg.data.audit_csv,
            )
        console.print(
            f"[green]OK[/green] Consolidated [bold]{len(df)}[/bold] unique experimental rows."
        )
        console.print(f"[dim]Audit log: {cfg.data.audit_csv}[/dim]")

    # ------------------------------------------------------------------
    # 2. Load & validate
    # ------------------------------------------------------------------
    loader = DataLoader(args.data)
    try:
        df = loader.load_data()
    except (FileNotFoundError, ValueError) as error:
        console.print(f"[bold red]Data error:[/bold red] {error}")
        console.print(
            "[yellow]Run with --consolidate if the current files are Excel workbooks.[/yellow]"
        )
        return

    if args.target not in df.columns:
        console.print(
            f"[bold red]Target '{args.target}' was not found.[/bold red] "
            f"Available columns: {', '.join(df.columns)}"
        )
        return

    # ------------------------------------------------------------------
    # 3. Outlier flagging
    # ------------------------------------------------------------------
    if args.flag_outliers:
        df = loader.flag_outliers_report(df, target_column=args.target)
        n_outliers = int(df["is_outlier"].sum())
        if n_outliers > 0:
            console.print(
                f"[yellow]WARNING: {n_outliers} outlier(s) flagged in '{args.target}' "
                f"(kept for training - review recommended):[/yellow]"
            )
            outlier_rows = df[df["is_outlier"]]
            for idx, row in outlier_rows.iterrows():
                console.print(
                    f"  [dim]Row {idx}:[/dim] "
                    f"Normality={row.get('Normality_N', '?')}, "
                    f"Days={row.get('Curing_Days', '?')}, "
                    f"Mix={row.get('Mixture_Percent', '?')}%, "
                    f"UCS=[bold]{row[args.target]:.2f}[/bold]"
                )

    X, y = loader.prepare_features_and_target(df, args.target)
    if len(df) < 4:
        console.print("[bold red]At least 4 data rows are required for training.[/bold red]")
        return

    # ------------------------------------------------------------------
    # 4. Log-transform target
    # ------------------------------------------------------------------
    y_original = y.copy()
    if args.log_transform:
        y = np.log1p(y)
        console.print("[green]OK[/green] Applied log1p transform to target.")

    console.print(Rule("[bold]Dataset Overview[/bold]"))
    console.print(f"[green]OK[/green] Rows: [bold]{len(df)}[/bold]")
    console.print(f"[green]OK[/green] Features: [bold]{', '.join(X.columns)}[/bold]")
    console.print(f"[green]OK[/green] Target: [bold]{args.target}[/bold]")
    try:
        console.print(f"[dim]Dataset hash: {_dataset_hash(args.data)}[/dim]")
    except FileNotFoundError:
        pass

    # ------------------------------------------------------------------
    # 5. EDA summary
    # ------------------------------------------------------------------
    eda = loader.get_eda_summary(df.drop(columns=["is_outlier"], errors="ignore"))
    eda_rows = []
    for col, stats in eda.items():
        eda_rows.append((
            col,
            f"mean={stats['mean']:.2f}  std={stats['std']:.2f}  "
            f"[{stats['min']:.2f}, {stats['max']:.2f}]",
        ))
    print_table("Descriptive Statistics", eda_rows, ("Column", "Summary"))

    # ------------------------------------------------------------------
    # 6. Train/test split
    # ------------------------------------------------------------------
    test_size = 0.2 if len(df) >= 10 else 0.25
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42,
    )

    # ------------------------------------------------------------------
    # 7. Model comparison (with baselines)
    # ------------------------------------------------------------------
    predictor = SoilStrengthModel()
    console.print(Rule("[bold]Model Benchmark[/bold]"))
    with console.status("[bold yellow]Comparing regressors (including linear & GP baselines)...[/bold yellow]"):
        comparison = predictor.compare_models(X, y, cv=min(5, len(df)), use_loocv=args.loocv)

    benchmark_rows = [
        (
            name,
            f"{metrics['mae_mean']:.3f} +/- {metrics['mae_std']:.3f} MAE | "
            f"{metrics['r2_mean']:.3f} +/- {metrics['r2_std']:.3f} R2",
        )
        for name, metrics in comparison.items()
    ]
    print_table(
        "Cross-Validation Benchmark (sorted by MAE)",
        benchmark_rows,
        ("Model", "Result"),
    )
    console.print(f"[green]OK[/green] Best model: [bold]{predictor.best_model_name}[/bold]")

    # ------------------------------------------------------------------
    # 8. Optional XGBoost tuning
    # ------------------------------------------------------------------
    if args.tune:
        console.print(Rule("[bold]Hyperparameter Tuning[/bold]"))
        with console.status("[bold yellow]Running nested-CV grid search for XGBoost...[/bold yellow]"):
            tune_result = predictor.tune_xgboost(X, y, param_grid=cfg.xgb_grid.as_param_grid())
        console.print(f"[green]OK[/green] Best XGBoost MAE: {tune_result['best_mae']:.3f}")
        for k, v in tune_result["best_params"].items():
            console.print(f"  [dim]{k}:[/dim] {v}")

    # ------------------------------------------------------------------
    # 9. Evaluation on held-out test set
    # ------------------------------------------------------------------
    metrics = predictor.evaluate(X_test, y_test)
    metric_rows = [
        ("MAE", f"{metrics['Mean Absolute Error']:.3f}"),
        ("RMSE", f"{metrics['Root Mean Squared Error']:.3f}"),
        ("R2", f"{metrics['R-Squared']:.4f}"),
        ("Max Error", f"{metrics['Max Error']:.3f}"),
        ("MAPE", f"{metrics['Mean Absolute Percentage Error']:.1f}%"),
    ]
    label = "(log-space)" if args.log_transform else f"({args.target})"
    print_table(f"Held-Out Test Metrics {label}", metric_rows, ("Metric", "Value"))

    # ------------------------------------------------------------------
    # 10. Feature importance
    # ------------------------------------------------------------------
    importance = predictor.get_feature_importance(X_test, y_test)
    importance_rows = [(name, f"{score:.5f}") for name, score in importance.items()]
    print_table("Permutation Feature Importance", importance_rows, ("Feature", "Impact"))

    # ------------------------------------------------------------------
    # 11. Prediction
    # ------------------------------------------------------------------
    console.print(Rule("[bold]UCS Prediction[/bold]"))
    unseen = pd.DataFrame(
        [{
            "Normality_N": args.normality,
            "Curing_Days": args.days,
            "Mixture_Percent": args.mixture,
        }]
    )
    unseen = unseen.reindex(columns=X.columns)
    raw_pred = float(predictor.predict(unseen)[0])

    if args.log_transform:
        predicted = float(np.expm1(raw_pred))
    else:
        predicted = raw_pred

    pred_panel_text = f"[bold green]{predicted:.2f} kg/cm2[/bold green]"

    # ------------------------------------------------------------------
    # 12. Optional prediction intervals
    # ------------------------------------------------------------------
    if args.prediction_intervals:
        with console.status("[bold yellow]Computing bootstrap prediction intervals...[/bold yellow]"):
            intervals = predictor.predict_with_interval(unseen, X_train, y_train, n_bootstraps=200)
        lower = float(np.expm1(intervals["lower"][0])) if args.log_transform else intervals["lower"][0]
        upper = float(np.expm1(intervals["upper"][0])) if args.log_transform else intervals["upper"][0]
        pred_panel_text += f"\n[dim]90% CI: [{lower:.2f}, {upper:.2f}] kg/cm2[/dim]"

    console.print(
        Panel(
            f"{pred_panel_text}\n"
            f"Normality: {args.normality:g} N  |  "
            f"Curing: {args.days} days  |  "
            f"Mixture: {args.mixture:g}%",
            title="Predicted Unconfined Compressive Strength",
            border_style="green",
        )
    )

    # ------------------------------------------------------------------
    # 13. Research plots
    # ------------------------------------------------------------------
    if args.plots:
        console.print(Rule("[bold]Generating Research Plots[/bold]"))
        from visualization import (
            plot_actual_vs_predicted,
            plot_feature_importance,
            plot_learning_curve,
            plot_model_comparison_boxplot,
            plot_partial_dependence,
            plot_residuals,
            plot_shap_summary,
        )

        plot_dir = cfg.plots.output_dir

        # LOO actual vs predicted (no data leakage)
        with console.status("[bold yellow]LOO actual-vs-predicted...[/bold yellow]"):
            y_loo_true, y_loo_pred = predictor.loo_predictions(X, y)
            if args.log_transform:
                y_loo_true_orig = np.expm1(y_loo_true)
                y_loo_pred_orig = np.expm1(y_loo_pred)
            else:
                y_loo_true_orig = y_loo_true
                y_loo_pred_orig = y_loo_pred

        p = plot_actual_vs_predicted(
            y_loo_true_orig, y_loo_pred_orig,
            output_path=f"{plot_dir}/actual_vs_predicted.png",
        )
        console.print(f"  [green]OK[/green] {p}")

        p = plot_residuals(
            y_loo_true_orig, y_loo_pred_orig,
            output_path=f"{plot_dir}/residuals.png",
        )
        console.print(f"  [green]OK[/green] {p}")

        p = plot_feature_importance(
            importance, output_path=f"{plot_dir}/feature_importance.png",
        )
        console.print(f"  [green]OK[/green] {p}")

        # Model comparison box plot
        if predictor._fold_scores:
            p = plot_model_comparison_boxplot(
                predictor._fold_scores,
                output_path=f"{plot_dir}/model_comparison.png",
            )
            console.print(f"  [green]OK[/green] {p}")

        # SHAP (only for tree-based models)
        underlying = predictor.model
        if hasattr(underlying, "feature_importances_"):
            try:
                p = plot_shap_summary(
                    underlying, X, output_path=f"{plot_dir}/shap_summary.png",
                )
                if p:
                    console.print(f"  [green]OK[/green] {p}")
            except Exception as exc:
                console.print(f"  [yellow]SHAP skipped:[/yellow] {exc}")

        # Learning curve
        try:
            from sklearn.base import clone
            p = plot_learning_curve(
                clone(predictor.model), X, y,
                output_path=f"{plot_dir}/learning_curve.png",
                cv=min(5, len(y)),
            )
            console.print(f"  [green]OK[/green] {p}")
        except Exception as exc:
            console.print(f"  [yellow]Learning curve skipped:[/yellow] {exc}")

        # Partial dependence
        if hasattr(predictor.model, "predict"):
            try:
                p = plot_partial_dependence(
                    predictor.model, X, features=list(X.columns),
                    output_path=f"{plot_dir}/partial_dependence.png",
                )
                console.print(f"  [green]OK[/green] {p}")
            except Exception as exc:
                console.print(f"  [yellow]Partial dependence skipped:[/yellow] {exc}")

    # ------------------------------------------------------------------
    # 14. Save model
    # ------------------------------------------------------------------
    predictor.save(args.model_out)
    console.print(f"[green]OK[/green] Model saved to [bold]{args.model_out}[/bold]")
    console.print(Panel.fit("[bold green]Pipeline Complete[/bold green]", border_style="green"))


if __name__ == "__main__":
    main()
