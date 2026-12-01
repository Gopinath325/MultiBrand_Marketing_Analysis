
import pandas as pd
import os

DATA_PATH = "data/raw"

datasets = {
    "Nykaa": "nykaa_campaign_data_with_nulls.csv",
    "Purplle": "purplle_campaign_data_with_nulls.csv",
    "Tira": "tira_campaign_data_with_nulls.csv"
}

dataframes = {}

print("=" * 60)
print("MULTI-BRAND MARKETING CAMPAIGN ANALYSIS")
print("=" * 60)

for brand, filename in datasets.items():

    file_path = os.path.join(DATA_PATH, filename)

    print(f"\nLoading {brand} Dataset...")

    if os.path.exists(file_path):

        df = pd.read_csv(file_path)
        dataframes[brand] = df

        print(f"\n{brand} Loaded Successfully!")

        print("\nDataset Shape:")
        print(df.shape)

        print("\nFirst 5 Records:")
        print(df.head())

        print("\nDataset Information:")
        df.info()

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nDuplicate Records:")
        print(df.duplicated().sum())

        print("\nStatistical Summary:")
        print(df.describe(include="all").to_string())

        print("\n" + "-" * 60)

    else:
        print(f"File Not Found: {file_path}")

print("\nFINAL DATASET SUMMARY")
print("=" * 60)

for brand, df in dataframes.items():
    print(f"{brand}: {df.shape[0]} Rows, {df.shape[1]} Columns")

print("\nDATASET INSPECTION COMPLETED!")
