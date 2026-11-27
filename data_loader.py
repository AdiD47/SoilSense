from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles the loading and preparation of geotechnical soil data."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.df: pd.DataFrame | None = None

    def load_data(self) -> pd.DataFrame:
        """
        Loads the CSV data into a Pandas DataFrame, automatically validates it,
        and stores it as self.df.

        Returns:
            pd.DataFrame: The loaded soil dataset.
        """
        try:
            path = Path(self.filepath)
            if not path.exists():
                raise FileNotFoundError

            if path.is_dir():
                csv_files = sorted(path.glob("*.csv"))
                xlsx_files = sorted(path.glob("*.xlsx"))
                frames: list[pd.DataFrame] = []
                for file in csv_files:
                    frames.append(pd.read_csv(file))
                for file in xlsx_files:
                    frames.extend(pd.read_excel(file, sheet_name=None).values())
                if not frames:
                    raise ValueError(f"No CSV or Excel datasets found in {path}")
                df = pd.concat(frames, ignore_index=True)
            elif path.suffix.lower() == ".csv":
                df = pd.read_csv(path)
            elif path.suffix.lower() in {".xlsx", ".xls"}:
                frames = list(pd.read_excel(path, sheet_name=None).values())
                df = pd.concat(frames, ignore_index=True)
            else:
                raise ValueError(f"Unsupported data format: {path.suffix}")

            # Coerce all columns to numeric, turning stray text into NaN,
            # then drop rows that are entirely NaN (e.g. embedded commentary).
            df = df.apply(pd.to_numeric, errors="coerce")
            df = df.dropna(how="all").reset_index(drop=True)
            logger.info(f"Successfully loaded {len(df)} records from {self.filepath}")
        except FileNotFoundError:
            logger.error(f"Dataset not found: {self.filepath}")
            raise FileNotFoundError(f"Could not find the dataset at {self.filepath}")

        # Auto-validate after loading (no expected_columns check); never raises on warnings
        summary = self.validate_data(df)
        if summary["missing_values"] > 0:
            logger.warning(
                f"Validation: {summary['missing_values']} missing value(s) detected across the dataset."
            )
        if summary["duplicate_rows"] > 0:
            logger.warning(
                f"Validation: {summary['duplicate_rows']} duplicate row(s) detected in the dataset."
            )
        if summary["passed"]:
            logger.info("Validation passed with no issues detected.")

        self.df = df
        return df

    def validate_data(
        self,
        df: pd.DataFrame,
        expected_columns: list[str] | None = None,
    ) -> dict:
        """
        Validates the DataFrame for common data quality issues.

        Args:
            df (pd.DataFrame): The dataset to validate.
            expected_columns (list[str], optional): Column names that must be present.

        Returns:
            dict: Summary with keys "rows", "columns", "missing_values",
                  "duplicate_rows", and "passed" (bool).

        Raises:
            ValueError: If any expected columns are missing from the DataFrame.
        """
        # --- Missing values ---
        missing_per_column: pd.Series = df.isnull().sum()  # type: ignore[assignment]
        total_missing = int(missing_per_column.sum())
        if total_missing > 0:
            missing_detail: dict = missing_per_column[missing_per_column > 0].to_dict()  # type: ignore[union-attr]
            logger.warning(
                f"Missing values found in {len(missing_detail)} column(s): {missing_detail}"
            )

        # --- Duplicate rows ---
        duplicate_count = int(df.duplicated().sum())
        if duplicate_count > 0:
            logger.warning(f"Found {duplicate_count} duplicate row(s) in the dataset.")

        # --- Expected columns ---
        if expected_columns is not None:
            missing_cols = [col for col in expected_columns if col not in df.columns]
            if missing_cols:
                raise ValueError(
                    f"Expected column(s) not found in dataset: {missing_cols}"
                )

        passed = total_missing == 0 and duplicate_count == 0

        return {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": total_missing,
            "duplicate_rows": duplicate_count,
            "passed": passed,
        }

    def get_eda_summary(self, df: pd.DataFrame) -> dict[str, dict[str, float]]:
        """
        Computes descriptive statistics for every numeric column.

        Args:
            df (pd.DataFrame): The dataset to summarise.

        Returns:
            dict: Mapping of column name to a dict of
                  {"mean", "std", "min", "max", "median"} for numeric columns only.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        summary: dict[str, dict[str, float]] = {}

        for col in numeric_df.columns:
            series: pd.Series = numeric_df[col].dropna()  # type: ignore[assignment]
            summary[col] = {
                "mean": series.mean().item(),  # type: ignore[union-attr]
                "std": series.std().item(),  # type: ignore[union-attr]
                "min": series.min().item(),  # type: ignore[union-attr]
                "max": series.max().item(),  # type: ignore[union-attr]
                "median": series.median().item(),  # type: ignore[union-attr]
            }

        return summary

    def detect_outliers(
        self,
        df: pd.DataFrame,
        threshold: float = 1.5,
    ) -> dict[str, list[int]]:
        """
        Detects outliers in numeric columns using the IQR method.

        A value is considered an outlier if it is below Q1 - threshold*IQR
        or above Q3 + threshold*IQR.

        Args:
            df (pd.DataFrame): The dataset to inspect.
            threshold (float): IQR multiplier used to define the outlier fence.
                               Defaults to 1.5 (Tukey's standard fence).

        Returns:
            dict: Mapping of column name to a list of integer row indices that
                  contain outliers. Only columns that have at least one outlier
                  are included.
        """
        numeric_df = df.select_dtypes(include=[np.number])
        outlier_indices: dict[str, list[int]] = {}

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1

            lower_fence = q1 - threshold * iqr
            upper_fence = q3 + threshold * iqr

            mask = (df[col] < lower_fence) | (df[col] > upper_fence)
            indices = df.index[mask].tolist()

            if indices:
                outlier_indices[col] = indices
                logger.debug(
                    f"Column '{col}': {len(indices)} outlier(s) detected "
                    f"(fence: [{lower_fence:.4f}, {upper_fence:.4f}])."
                )

        return outlier_indices

    def flag_outliers_report(
        self,
        df: pd.DataFrame,
        target_column: str = "UCS_kg_cm2",
        threshold: float = 1.5,
    ) -> pd.DataFrame:
        """Return a copy of ``df`` with an ``is_outlier`` boolean column.

        Also logs the flagged rows with their values so the researcher can
        make an informed keep-or-drop decision.
        """
        outlier_map = self.detect_outliers(df, threshold=threshold)
        target_outlier_indices = set(outlier_map.get(target_column, []))

        flagged = df.copy()
        flagged["is_outlier"] = flagged.index.isin(target_outlier_indices)

        if target_outlier_indices:
            logger.warning(
                "Flagged %d row(s) as outliers in '%s' (IQR x %.1f):",
                len(target_outlier_indices),
                target_column,
                threshold,
            )
            for idx in sorted(target_outlier_indices):
                row = df.iloc[idx]
                logger.warning("  Row %d: %s", idx, row.to_dict())

        return flagged

    def prepare_features_and_target(
        self,
        df: pd.DataFrame,
        target_column: str,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Splits the dataset into features (X) and target variable (y).

        Args:
            df (pd.DataFrame): The full dataset.
            target_column (str): The name of the column to predict.

        Returns:
            Tuple[pd.DataFrame, pd.Series]: The feature matrix (X) and target vector (y).

        Raises:
            ValueError: If target_column is not present in df.
        """
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")

        # Drop helper columns that aren't features
        drop_cols = [target_column]
        if "is_outlier" in df.columns:
            drop_cols.append("is_outlier")

        X = df.drop(columns=drop_cols)  # type: ignore[assignment]
        y = df[target_column]  # type: ignore[assignment]
        return X, y  # type: ignore[return-value]

    @staticmethod
    def consolidate_experimental_workbooks(
        directory: str,
        output_filepath: str,
        audit_filepath: str | None = None,
    ) -> pd.DataFrame:
        """Consolidate unconfined-compression workbooks into a model-ready CSV.

        Now writes an audit log to ``audit_filepath`` recording which files
        were processed, skipped, and why.
        """
        import re

        source_dir = Path(directory)
        rows: list[dict[str, float | int]] = []
        audit_rows: list[dict[str, str]] = []

        for workbook in sorted(source_dir.glob("*.xlsx")):
            name = workbook.name

            # Skip duplicate copies and liquid-limit files
            if "(1)" in name:
                audit_rows.append({"file": name, "status": "skipped", "reason": "duplicate copy (1)"})
                continue
            if "L.L" in name:
                audit_rows.append({"file": name, "status": "skipped", "reason": "liquid limit file"})
                continue

            dimensions = re.match(
                r"\(?\s*([0-9.]+)\)?\s+(\d+)\s+Days?",
                name,
                flags=re.IGNORECASE,
            )
            if dimensions is None:
                audit_rows.append({"file": name, "status": "skipped", "reason": "filename pattern not recognised"})
                continue

            normality = float(dimensions.group(1))
            curing_days = int(dimensions.group(2))
            sheets_parsed = 0

            for sheet_name in pd.ExcelFile(workbook).sheet_names:
                raw = pd.read_excel(workbook, sheet_name=sheet_name, header=None)
                title = str(raw.iloc[1, 1]) if raw.shape[0] > 1 and raw.shape[1] > 1 else ""
                mixture = re.search(r"5\+(\d+)%", title)
                if mixture is None:
                    mixture = re.search(r"(\d+)\+(\d+)%", sheet_name)
                    if mixture is not None:
                        mixture_percent = int(mixture.group(2))
                    else:
                        continue
                else:
                    mixture_percent = int(mixture.group(1))

                measurements = pd.read_excel(workbook, sheet_name=sheet_name, header=3)
                if measurements.shape[1] < 10:
                    continue
                stress = pd.to_numeric(measurements.iloc[:, 9], errors="coerce").dropna()
                if stress.empty:
                    continue

                rows.append({
                    "Normality_N": normality,
                    "Curing_Days": curing_days,
                    "Mixture_Percent": mixture_percent,
                    "UCS_kg_cm2": float(stress.max()),
                })
                sheets_parsed += 1

            audit_rows.append({
                "file": name,
                "status": "parsed",
                "reason": f"{sheets_parsed} sheet(s) extracted",
            })

        # Write audit log
        if audit_filepath:
            audit_df = pd.DataFrame(audit_rows)
            audit_path = Path(audit_filepath)
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_df.to_csv(audit_path, index=False)
            logger.info("Consolidation audit written to %s", audit_filepath)

        df = (
            pd.DataFrame(rows)
            .drop_duplicates()
            .sort_values(["Normality_N", "Curing_Days", "Mixture_Percent"])
            .reset_index(drop=True)
        )
        if df.empty:
            raise ValueError("No experimental UCS workbooks could be consolidated.")

        output = Path(output_filepath)
        output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output, index=False)
        return df
