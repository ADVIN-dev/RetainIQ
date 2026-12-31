
from pathlib import Path

import numpy as np
import pandas as pd

from src.inspect_data import load_raw_data


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "outputs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_transactions(raw):

    df = raw.copy()
    report = []

    # Calculate signed revenue before cleaning
    df["Revenue"] = df["Quantity"] * df["Price"]

    raw_rows = len(df)
    raw_revenue = df["Revenue"].sum()

    def remove_rows(mask, reason):

        nonlocal df

        removed = df.loc[mask]

        report.append({
            "Reason": reason,
            "Rows_Removed": len(removed),
            "Revenue_Removed_GBP": removed["Revenue"].sum()
        })

        df = df.loc[~mask].copy()

    # 1. Remove missing customer IDs
    remove_rows(
        df["Customer ID"].isna(),
        "Missing customer ID"
    )

    # 2. Remove exact duplicate rows
    remove_rows(
        df.duplicated(),
        "Exact duplicate"
    )

    # 3. Remove invalid dates
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        errors="coerce"
    )

    remove_rows(
        df["InvoiceDate"].isna(),
        "Invalid invoice date"
    )

    # 4. Remove negative prices
    remove_rows(
        df["Price"] < 0,
        "Negative price"
    )

    # 5. Remove zero prices
    remove_rows(
        df["Price"] == 0,
        "Zero price"
    )

    # 6. Remove zero quantities
    remove_rows(
        df["Quantity"] == 0,
        "Zero quantity"
    )

    # 7. Standardize data types
    df["Customer ID"] = df["Customer ID"].astype(int)

    df["Invoice"] = (
        df["Invoice"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["StockCode"] = (
        df["StockCode"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df["Country"] = (
        df["Country"]
        .astype(str)
        .str.strip()
    )

    # 8. Handle missing descriptions
    df["Description"] = (
        df["Description"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    # 9. Identify cancelled invoices
    df["IsCancellation"] = (
        df["Invoice"].str.startswith("C")
    )

    # Positive quantities on cancellation invoices
    # are inconsistent and excluded separately.
    remove_rows(
        df["IsCancellation"] & (df["Quantity"] > 0),
        "Positive quantity on cancellation invoice"
    )

    # 10. Identify returns and valid purchases
    df["IsReturn"] = df["Quantity"] < 0

    df["IsPurchase"] = (
        (df["Quantity"] > 0)
        & (~df["IsCancellation"])
    )

    # Preserve original transaction timestamps.
    # Do not retroactively cancel earlier purchases.

    df["GrossSales"] = np.where(
        df["IsPurchase"],
        df["Revenue"],
        0.0
    )

    df["ReturnValue"] = np.where(
        df["IsReturn"],
        -df["Revenue"],
        0.0
    )

    # 11. Add calendar information
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["Quarter"] = df["InvoiceDate"].dt.quarter

    df["IsQ4"] = df["Quarter"] == 4

    df = df.sort_values(
        "InvoiceDate",
        kind="stable"
    ).reset_index(drop=True)

    # 12. Revenue reconciliation
    quality_report = pd.DataFrame(report)

    removed_rows = quality_report[
        "Rows_Removed"
    ].sum()

    removed_revenue = quality_report[
        "Revenue_Removed_GBP"
    ].sum()

    clean_rows = len(df)
    clean_revenue = df["Revenue"].sum()

    row_difference = (
        raw_rows - removed_rows - clean_rows
    )

    revenue_difference = (
        raw_revenue
        - removed_revenue
        - clean_revenue
    )

    assert row_difference == 0, (
        "Row reconciliation failed."
    )

    assert abs(revenue_difference) < 0.01, (
        "Revenue reconciliation failed."
    )

    assert abs(
        df["GrossSales"].sum()
        - df["ReturnValue"].sum()
        - clean_revenue
    ) < 0.01, "Sales and returns do not reconcile."

    assert df["Customer ID"].notna().all()

    assert (df["Price"] > 0).all()

    assert (
        df["IsPurchase"] | df["IsReturn"]
    ).all()

    summary = pd.DataFrame([
        {
            "Stage": "Raw dataset",
            "Rows": raw_rows,
            "Revenue_GBP": raw_revenue
        },
        {
            "Stage": "Excluded records",
            "Rows": removed_rows,
            "Revenue_GBP": removed_revenue
        },
        {
            "Stage": "Clean dataset",
            "Rows": clean_rows,
            "Revenue_GBP": clean_revenue
        },
        {
            "Stage": "Reconciliation difference",
            "Rows": row_difference,
            "Revenue_GBP": revenue_difference
        }
    ])

    quality_report.to_csv(
        OUTPUT_DIR / "data_quality_report.csv",
        index=False,
        float_format="%.4f"
    )

    summary.to_csv(
        OUTPUT_DIR / "reconciliation_summary.csv",
        index=False,
        float_format="%.4f"
    )

    print("\nDATA QUALITY REPORT")
    print(quality_report.to_string(index=False))

    print("\nRECONCILIATION SUMMARY")
    print(summary.to_string(index=False))

    print("\nGross sales:",
          round(df["GrossSales"].sum(), 2))

    print("Total return value:",
          round(df["ReturnValue"].sum(), 2))

    print("Net revenue:",
          round(clean_revenue, 2))

    print("\nRevenue reconciliation: PASSED")
    print("Row reconciliation: PASSED")

    return df


def build_customer_table(df):

    purchases = df.loc[df["IsPurchase"]].copy()

    # Financial information from all transactions
    customers = df.groupby("Customer ID").agg(
        NetRevenue=("Revenue", "sum"),
        GrossRevenue=("GrossSales", "sum"),
        TotalReturns=("ReturnValue", "sum"),
        TransactionRows=("Invoice", "size"),
        CountryCount=("Country", "nunique")
    )

    # Purchase information only
    purchase_summary = purchases.groupby(
        "Customer ID"
    ).agg(
        FirstPurchase=("InvoiceDate", "min"),
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        TotalUnits=("Quantity", "sum")
    )

    customers = customers.join(purchase_summary)

    customers["Frequency"] = (
        customers["Frequency"].fillna(0).astype(int)
    )

    customers["TotalUnits"] = (
        customers["TotalUnits"].fillna(0).astype(int)
    )

    # Most recent purchase country
    latest_country = (
        purchases
        .sort_values("InvoiceDate", kind="stable")
        .drop_duplicates("Customer ID", keep="last")
        .set_index("Customer ID")["Country"]
    )

    customers["Country"] = (
        latest_country.reindex(customers.index)
        .fillna("Unknown")
    )

    # Whether customer has any international transactions
    international = (
        df["Country"].ne("United Kingdom")
        .groupby(df["Customer ID"])
        .any()
    )

    customers["InternationalFlag"] = (
        international.astype(int)
    )

    customers["MultiCountryFlag"] = (
        customers["CountryCount"] > 1
    ).astype(int)

    # Descriptive reference date
    reference_date = (
        df["InvoiceDate"].max().normalize()
        + pd.Timedelta(days=1)
    )

    customers["Recency"] = (
        reference_date - customers["LastPurchase"]
    ).dt.days

    customers["Tenure"] = (
        reference_date - customers["FirstPurchase"]
    ).dt.days

    customers["RepeatCustomer"] = (
        customers["Frequency"] > 1
    ).astype(int)

    customers["AverageOrderValue"] = (
        customers["GrossRevenue"]
        / customers["Frequency"].replace(0, np.nan)
    ).fillna(0)

    customers["ReturnRate"] = (
        customers["TotalReturns"]
        / customers["GrossRevenue"].replace(0, np.nan)
    ).fillna(0)

    # Identify high-spend customers using the 99th percentile.
    # This is a wholesale proxy, not a verified business label.
    buyers = customers.loc[
        customers["Frequency"] > 0
    ]

    wholesale_threshold = (
        buyers["GrossRevenue"].quantile(0.99)
    )

    customers["WholesaleFlag"] = (
        (customers["Frequency"] > 0)
        & (
            customers["GrossRevenue"]
            >= wholesale_threshold
        )
    ).astype(int)

    customers = customers.reset_index()

    assert customers["Customer ID"].is_unique

    assert len(customers) == df["Customer ID"].nunique()

    assert abs(
        customers["NetRevenue"].sum()
        - df["Revenue"].sum()
    ) < 0.01

    customers.to_csv(
        OUTPUT_DIR / "customer_table.csv",
        index=False,
        float_format="%.4f"
    )

    print("\nCUSTOMER TABLE SUMMARY")

    print("Unique customers:", len(customers))

    print(
        "Wholesale threshold:",
        round(wholesale_threshold, 2),
        "GBP"
    )

    print(
        "Wholesale proxy customers:",
        customers["WholesaleFlag"].sum()
    )

    print(
        "Multiple-country customers:",
        customers["MultiCountryFlag"].sum()
    )

    print(
        "International customers:",
        customers["InternationalFlag"].sum()
    )

    print(
        "Repeat customers:",
        customers["RepeatCustomer"].sum()
    )

    print(
        "Single-order customers:",
        (customers["Frequency"] == 1).sum()
    )

    print(
        "Customers without valid purchases:",
        (customers["Frequency"] == 0).sum()
    )

    print("Customer table reconciliation: PASSED")

    return customers


def analyze_seasonality(df):

    monthly = (
        df.assign(
            Period=df["InvoiceDate"].dt.to_period("M")
        )
        .groupby("Period")
        .agg(
            NetRevenue=("Revenue", "sum"),
            GrossSales=("GrossSales", "sum"),
            Returns=("ReturnValue", "sum"),
            TransactionRows=("Invoice", "size"),
            Customers=("Customer ID", "nunique")
        )
        .reset_index()
    )

    monthly["IsQ4"] = (
        monthly["Period"].dt.quarter == 4
    )

    # Exclude incomplete boundary months
    # from seasonal comparisons.
    monthly["CompleteMonth"] = (
        monthly["Period"].astype(str) != "2011-12"
    )

    monthly.to_csv(
        OUTPUT_DIR / "monthly_seasonality.csv",
        index=False,
        float_format="%.4f"
    )

    complete_months = monthly.loc[
        monthly["CompleteMonth"]
    ]

    seasonal_summary = (
        complete_months.groupby("IsQ4")
        .agg(
            Months=("Period", "size"),
            AverageMonthlyRevenue=("NetRevenue", "mean"),
            AverageMonthlyCustomers=("Customers", "mean")
        )
        .reset_index()
    )

    seasonal_summary.to_csv(
        OUTPUT_DIR / "seasonal_summary.csv",
        index=False,
        float_format="%.4f"
    )

    print("\nSEASONALITY SUMMARY")
    print(seasonal_summary.to_string(index=False))

    return monthly


def main():

    print("Loading raw dataset...")

    raw = load_raw_data()

    print("\nCleaning transactions...")

    clean = clean_transactions(raw)

    clean.to_csv(
        PROCESSED_DIR / "clean_transactions.csv",
        index=False
    )

    print("\nBuilding customer table...")

    build_customer_table(clean)

    print("\nAnalyzing seasonality...")

    analyze_seasonality(clean)

    print("\n" + "=" * 60)
    print("PART A COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
