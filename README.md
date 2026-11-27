# SoilSense

SoilSense is a Python research pipeline for predicting unconfined compressive strength (UCS) from soil-mixture experiments. It can consolidate experimental Excel workbooks, compare several regression models, train the strongest model, and save the result for later use.

The prediction inputs are:

- Normality (`Normality_N`)
- Curing time in days (`Curing_Days`)
- Mixture percentage (`Mixture_Percent`)

The target value is `UCS_kg_cm2`.

## Features

- Consolidates supported Excel workbooks into `data/raw_soil_data.csv`
- Compares Ridge, Lasso, SVR, KNN, Gaussian Process, XGBoost, Extra Trees, and Random Forest
- Uses Leave-One-Out cross-validation by default for the small experimental dataset
- Applies a log transformation to the target by default
- Flags IQR outliers without removing them from training
- Reports held-out MAE, RMSE, R2, maximum error, MAPE, and permutation feature importance
- Supports optional XGBoost tuning, bootstrap prediction intervals, and research plots
- Saves the trained model with `joblib`
- Includes optional Hugging Face LLM and vision-model modules in `llm_reporter.py`

## Project Structure

```text
.
├── main.py                  # Main prediction pipeline
├── config.py                # Paths, training defaults, and XGBoost tuning grid
├── data_loader.py           # CSV/Excel loading and workbook consolidation
├── model_trainer.py         # Model comparison, training, evaluation, and intervals
├── visualization.py         # Plot generation
├── llm_reporter.py          # Optional expert LLM and soil VLM integrations
├── test_soilsense.py        # Unit tests
├── requirements.txt         # Python dependencies
├── data/
│   ├── *.xlsx               # Experimental workbooks
│   ├── raw_soil_data.csv    # Consolidated training data
│   └── soil_strength_model.joblib
└── outputs/
    └── plots/               # Generated research plots
```

## Requirements

- Python 3.10 or newer
- A virtual environment is recommended

Core dependencies include pandas, NumPy, scikit-learn, XGBoost, Rich, OpenPyXL, Matplotlib, Seaborn, SHAP, and joblib. The optional Hugging Face modules additionally use PyTorch, Transformers, Accelerate, BitsAndBytes, Pillow, and Torchvision.

## Installation

From the project directory on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation scripts, use Command Prompt instead:

```bat
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## Prepare the Dataset

The source workbooks should follow this filename pattern:

```text
<normality> <curing-days> Days.xlsx
```

For example:

```text--
0.6 21 Days.xlsx
```--

Consolidate the workbooks and run the pipeline:

```powershell
python main.py --consolidate
```

This reads supported Excel files from `data/`, writes `data/raw_soil_data.csv`, and creates an audit file describing parsed and skipped workbooks.

To use an existing consolidated CSV without reconsolidating the workbooks:

```powershell
python main.py
```

## Run a Prediction

The defaults are normality `0.6`, curing time `21` days, and mixture percentage `25`.

```powershell
python main.py --normality 0.6 --days 21 --mixture 25
```

The pipeline prints the dataset summary, model benchmark, held-out test metrics, feature importance, and predicted UCS. It also saves the selected model to `data/soil_strength_model.joblib`.

## Common Options

```text
--data PATH                  Input CSV or Excel file
--target NAME                Target column name
--normality VALUE            Normality for the prediction
--days VALUE                 Curing time in days
--mixture VALUE              Mixture percentage
--consolidate                Consolidate experimental Excel workbooks
--model-out PATH             Trained model output path
--tune                       Run XGBoost hyperparameter tuning
--plots                      Generate research plots
--prediction-intervals       Add bootstrap prediction interval
--no-loocv                   Use repeated k-fold instead of Leave-One-Out
--no-log-transform           Disable log1p target transformation
--no-flag-outliers           Disable IQR outlier flagging
```

Show all options with:

```powershell
python main.py --help
```

## Research Run Examples

Hyperparameter tuning and plots:

```powershell
python main.py --consolidate --tune --plots
```

Prediction with a bootstrap interval:

```powershell
python main.py --normality 0.3 --days 7 --mixture 15 --prediction-intervals
```

Disable default transformations or validation behavior:

```powershell
python main.py --no-loocv --no-log-transform --no-flag-outliers
```

Generated plots are written to `outputs/plots/`, including:

- `actual_vs_predicted.png`
- `residuals.png`
- `feature_importance.png`
- `model_comparison.png`
- `shap_summary.png`
- `learning_curve.png`
- `partial_dependence.png`

## Tests

Run the unit test suite:

```powershell
python -m unittest test_soilsense.py
```

## Optional Large-Model Integration

`llm_reporter.py` contains `SoilExpertLLM` and `SoilVisualVLM` classes that can load Hugging Face foundation models. These classes are not invoked by `main.py` and require substantially more memory and GPU storage than the standard prediction pipeline. Loading and running them may require authentication, compatible CUDA libraries, and enough VRAM for the selected model.
