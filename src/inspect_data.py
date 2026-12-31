from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "raw" / "online_retail_II.xlsx"
)


def load_raw_data():

    sheets = pd.read_excel(
        DATA_PATH,
        sheet_name=None,
        engine="openpyxl"
    )

    print("\nAVAILABLE SHEETS")

    for name, sheet in sheets.items():
        print(f"{name}: {len(sheet):,} rows")

    df = pd.concat(
        sheets.values(),
        ignore_index=True
    )

    return df


def inspect_data(df):

    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head().to_string())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nMissing value percentages:")
    print(
        (df.isnull().mean() * 100).round(2)
    )

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nNumerical summary:")
    print(df.describe().to_string())

    print("\nDate range:")
    print("Start:", df["InvoiceDate"].min())
    print("End:", df["InvoiceDate"].max())

    print("\nUnique customers:")
    print(df["Customer ID"].nunique())

    print("\nNumber of countries:")
    print(df["Country"].nunique())

    print("\nTop 10 countries:")
    print(df["Country"].value_counts().head(10))

    print("\nNegative quantity rows:")
    print((df["Quantity"] < 0).sum())

    print("\nCancelled invoice rows:")
    print(
        df["Invoice"]
        .astype(str)
        .str.upper()
        .str.startswith("C")
        .sum()
    )

    print("\nZero-price rows:")
    print((df["Price"] == 0).sum())

    print("\nNegative-price rows:")
    print((df["Price"] < 0).sum())

    print("\nRaw signed revenue:")
    revenue = (df["Quantity"] * df["Price"]).sum()

    print(f"{revenue:,.2f} GBP")


if __name__ == "__main__":

    df = load_raw_data()
    inspect_data(df)