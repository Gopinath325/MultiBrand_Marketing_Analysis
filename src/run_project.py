import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, classification_report
)

warnings.filterwarnings("ignore")

ROOT = os.getcwd()
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
REPORTS = os.path.join(ROOT, "reports")
FIGURES = os.path.join(REPORTS, "figures")
MODELS = os.path.join(ROOT, "models")

for folder in [OUT, REPORTS, FIGURES, MODELS]:
    os.makedirs(folder, exist_ok=True)

FILES = {
    "Nykaa": "nykaa_campaign_data_with_nulls.csv",
    "Purplle": "purplle_campaign_data_with_nulls.csv",
    "Tira": "tira_campaign_data_with_nulls.csv"
}

print("\n" + "=" * 65)
print("MULTI-BRAND MARKETING CAMPAIGN PERFORMANCE ANALYSIS")
print("=" * 65)

# 3. Load datasets
frames = []

for brand, filename in FILES.items():
    path = os.path.join(RAW, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset missing: {path}")

    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin1")

    df.columns = (
        df.columns.astype(str).str.strip().str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    df["brand"] = brand
    print(f"\n{brand}: {df.shape[0]} rows, {df.shape[1]} columns")

    frames.append(df)

# 4. Combine datasets
combined = pd.concat(frames, ignore_index=True, sort=False)

initial_rows = len(combined)
combined = combined.drop_duplicates().copy()
duplicates_removed = initial_rows - len(combined)

# Remove completely empty columns
combined = combined.dropna(axis=1, how="all")

print("\nCombined dataset:", combined.shape)
print("Duplicate rows removed:", duplicates_removed)

# 5. Missing value report
missing = combined.isnull().sum().reset_index()
missing.columns = ["Column", "Missing_Count"]
missing["Missing_Percentage"] = (
    missing["Missing_Count"] / len(combined) * 100
).round(2)

missing.to_csv(
    os.path.join(REPORTS, "missing_values_report.csv"), index=False
)

# 6. Save cleaned dataset
cleaned = combined.copy()

for col in cleaned.select_dtypes(include="number").columns:
    cleaned[col] = cleaned[col].fillna(cleaned[col].median())

for col in cleaned.select_dtypes(include=["object", "category"]).columns:
    cleaned[col] = cleaned[col].fillna("Unknown")

cleaned.to_csv(
    os.path.join(OUT, "combined_cleaned_campaign_data.csv"),
    index=False
)

# 7. Dataset summary
summary = cleaned.groupby("brand").agg(
    Campaign_Records=("brand", "size")
).reset_index()

summary.to_csv(
    os.path.join(REPORTS, "brand_summary.csv"), index=False
)

with open(os.path.join(REPORTS, "eda_report.txt"), "w", encoding="utf-8") as f:
    f.write("MULTI-BRAND MARKETING CAMPAIGN EDA REPORT\n")
    f.write("=" * 60 + "\n")
    f.write(f"Total Records: {len(cleaned)}\n")
    f.write(f"Total Columns: {len(cleaned.columns)}\n")
    f.write(f"Duplicates Removed: {duplicates_removed}\n\n")
    f.write("DATASET INFORMATION\n")
    f.write(cleaned.info.__doc__ or "")
    f.write("\n\nBRAND SUMMARY\n")
    f.write(summary.to_string(index=False))
    f.write("\n\nMISSING VALUE REPORT\n")
    f.write(missing.to_string(index=False))
    f.write("\n\nSTATISTICAL SUMMARY\n")
    f.write(cleaned.describe(include="all").to_string())

# 8. Visualizations
sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))
sns.countplot(data=cleaned, x="brand")
plt.title("Campaign Records by Brand")
plt.xlabel("Brand")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES, "brand_campaign_comparison.png"))
plt.close()

numeric = cleaned.select_dtypes(include=np.number)

if len(numeric.columns) >= 2:
    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm",
                fmt=".2f", linewidths=0.4)
    plt.title("Marketing Campaign Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "correlation_heatmap.png"))
    plt.close()

# 9. Automatic target selection
target_candidates = [
    "revenue", "sales", "conversions", "conversion",
    "roas", "roi", "engagement_rate", "clicks",
    "impressions", "ctr"
]

target = next(
    (c for c in target_candidates if c in cleaned.columns),
    None
)

metrics = {
    "records": int(len(cleaned)),
    "columns": int(len(cleaned.columns)),
    "brands": list(cleaned["brand"].unique()),
    "duplicates_removed": int(duplicates_removed),
    "target": target,
    "model_status": "Not trained"
}

# 10. Machine Learning
if target:
    model_data = cleaned.copy()

    if pd.api.types.is_numeric_dtype(model_data[target]):
        model_data[target] = pd.to_numeric(
            model_data[target], errors="coerce"
        )

    model_data = model_data.dropna(subset=[target])

    if len(model_data) >= 20 and model_data[target].nunique() > 1:

        y = model_data[target]

        # Detect regression or classification
        classification = (
            not pd.api.types.is_numeric_dtype(y)
            or (
                y.nunique() <= 10
                and pd.api.types.is_integer_dtype(y)
            )
        )

        X = model_data.drop(columns=[target])

        # Exclude identifier and high-cardinality text columns
        drop_cols = []

        for col in X.columns:
            if col in ["campaign_id", "id", "brand_id"]:
                drop_cols.append(col)
            elif X[col].dtype == "object":
                if X[col].nunique() > min(100, len(X) * 0.5):
                    drop_cols.append(col)

        X = X.drop(columns=drop_cols)

        # Remove remaining unsupported columns
        X = X.loc[:, X.nunique(dropna=False) > 1]

        numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if len(X.columns) > 0 and len(X) >= 20:

            numeric_transformer = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])

            categorical_transformer = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ])

            transformers = []

            if numeric_cols:
                transformers.append(
                    ("num", numeric_transformer, numeric_cols)
                )

            if categorical_cols:
                transformers.append(
                    ("cat", categorical_transformer, categorical_cols)
                )

            preprocessor = ColumnTransformer(transformers)

            if classification:
                estimator = RandomForestClassifier(
                    n_estimators=150,
                    random_state=42,
                    class_weight="balanced"
                )
            else:
                estimator = RandomForestRegressor(
                    n_estimators=150,
                    random_state=42,
                    n_jobs=-1
                )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", estimator)
            ])

            stratify = None

            if classification:
                counts = y.value_counts()
                if counts.min() >= 2 and len(counts) >= 2:
                    stratify = y

            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=0.20,
                random_state=42,
                stratify=stratify
            )

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            joblib.dump(
                pipeline,
                os.path.join(MODELS, "marketing_campaign_model.pkl")
            )

            if classification:
                metrics.update({
                    "task": "Classification",
                    "accuracy": round(float(
                        accuracy_score(y_test, predictions)
                    ), 4),
                    "f1_score": round(float(
                        f1_score(y_test, predictions, average="weighted")
                    ), 4),
                    "classification_report": classification_report(
                        y_test, predictions, zero_division=0
                    ),
                    "model_status": "Successfully trained"
                })
            else:
                metrics.update({
                    "task": "Regression",
                    "mae": round(float(
                        mean_absolute_error(y_test, predictions)
                    ), 4),
                    "rmse": round(float(
                        np.sqrt(mean_squared_error(y_test, predictions))
                    ), 4),
                    "r2_score": round(float(
                        r2_score(y_test, predictions)
                    ), 4),
                    "model_status": "Successfully trained"
                })

            print("\nMODEL TRAINING COMPLETED")
            print(metrics)

            with open(
                os.path.join(REPORTS, "model_evaluation.txt"),
                "w", encoding="utf-8"
            ) as f:
                f.write(json.dumps(metrics, indent=4, default=str))

        else:
            metrics["model_status"] = "Insufficient usable features"
    else:
        metrics["model_status"] = "Insufficient target data"
else:
    metrics["model_status"] = (
        "No recognized prediction target. EDA completed; "
        "target needs to be selected from actual dataset columns."
    )

with open(os.path.join(REPORTS, "project_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4, default=str)

# 11. Save final output
print("\n" + "=" * 65)
print("PROJECT EXECUTION SUMMARY")
print("=" * 65)
print("Total Records:", len(cleaned))
print("Total Columns:", len(cleaned.columns))
print("Brands:", ", ".join(cleaned["brand"].unique()))
print("Target:", target)
print("Model Status:", metrics["model_status"])
print("\nGenerated files:")
print("data/processed/combined_cleaned_campaign_data.csv")
print("reports/eda_report.txt")
print("reports/missing_values_report.csv")
print("reports/brand_summary.csv")
print("reports/project_metrics.json")
print("reports/figures/")
print("models/marketing_campaign_model.pkl (if trained)")
print("\nPIPELINE EXECUTION FINISHED!")
