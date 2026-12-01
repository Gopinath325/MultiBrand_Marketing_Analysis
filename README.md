# Multi-Brand Marketing Campaign Performance Analysis

## Project Overview

This project analyzes marketing campaign performance
across three beauty and cosmetics brands:

- Nykaa
- Purplle
- Tira

The project uses Python, Data Analytics, Machine Learning,
and Streamlit to study campaign performance and predict revenue.

## Project Objectives

- Analyze multi-brand campaign performance.
- Perform data cleaning and preprocessing.
- Identify missing values and duplicate records.
- Perform Exploratory Data Analysis (EDA).
- Compare campaign performance across brands.
- Study numerical feature correlations.
- Train a Machine Learning regression model.
- Evaluate revenue prediction performance.
- Build an interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Project Structure

```text
MultiBrand_Marketing_Analysis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
│   └── figures/
│
├── src/
│   └── run_project.py
│
├── app.py
├── data_inspection.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

The project uses three raw campaign CSV datasets:

- nykaa_campaign_data_with_nulls.csv
- purplle_campaign_data_with_nulls.csv
- tira_campaign_data_with_nulls.csv

Place these files inside data/raw before running the pipeline.

## Data Processing

- Load three brand datasets.
- Combine datasets into one DataFrame.
- Remove duplicate records.
- Handle missing numerical values.
- Handle missing categorical values.
- Generate cleaned campaign data.

## Exploratory Data Analysis

- Brand-wise campaign comparison.
- Numerical feature analysis.
- Correlation heatmap.
- Statistical summaries.
- Missing value analysis.

## Machine Learning

Algorithm:
Random Forest Regressor

Prediction Target:
Revenue

Task:
Regression

Initial test evaluation results:

- R2 Score: 0.9139
- MAE: 53882.0446
- RMSE: 139651.172

These are the initial holdout evaluation results
from the current project execution.

## Dashboard

The Streamlit dashboard provides:

- Campaign record overview.
- Brand selection filters.
- Brand-wise comparison.
- Numerical analysis.
- Correlation analysis.
- Machine Learning model evaluation.
- Processed dataset preview.
- CSV download option.

## How to Run

### 1. Create virtual environment

```bash
python -m venv .venv
```

### 2. Activate environment (Windows PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install libraries

```bash
pip install -r requirements.txt
```

### 4. Run project pipeline

```bash
python src/run_project.py
```

### 5. Launch dashboard

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## Outputs

- Cleaned campaign dataset.
- Brand summary.
- Missing value report.
- EDA report.
- Correlation heatmap.
- Campaign comparison chart.
- Trained Machine Learning model.
- Model evaluation report.
- Interactive dashboard.

## Conclusion

This project demonstrates an end-to-end marketing
campaign analytics workflow using Python, Machine Learning,
and interactive visualization.

It helps compare campaign performance across brands
and explores revenue prediction using historical campaign data.

## Author

Multi-Brand Marketing Campaign Analysis Project
