
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "clean_transactions.csv"
)

OUTPUT_DIR = ROOT / "outputs"

HORIZON_DAYS = 90
ACTIVE_DAYS = 180

CUTOFFS = [
    "2010-12-01",
    "2011-03-01",
    "2011-06-01",
    "2011-09-01"
]

FEATURE_COLUMNS = [
    "Recency",
    "Frequency",
    "Monetary",
    "GrossRevenue",
    "Spend90",
    "Orders90",
    "Tenure",
    "AverageOrderValue",
    "ReturnRate",
    "RepeatCustomer",
    "WholesaleFlag",
    "InternationalFlag",
    "MultiCountryFlag",
    "CountryCount",
    "Q4SpendShare"
]


def load_clean_data():

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["InvoiceDate"],
        dtype={
            "Invoice": str,
            "StockCode": str
        }
    )

    return df.sort_values(
        "InvoiceDate",
        kind="stable"
    ).reset_index(drop=True)


def build_features(df, cutoff):

    cutoff = pd.Timestamp(cutoff)

    # Strict point-in-time filtering
    history = df.loc[
        df["InvoiceDate"] < cutoff
    ].copy()

    purchases = history.loc[
        history["IsPurchase"]
    ].copy()

    assert not history.empty
    assert not purchases.empty

    assert history["InvoiceDate"].max() < cutoff

    # Active customers: purchased in last 180 days
    active_start = (
        cutoff - pd.Timedelta(days=ACTIVE_DAYS)
    )

    active_ids = purchases.loc[
        purchases["InvoiceDate"] >= active_start,
        "Customer ID"
    ].unique()

    # Wholesale threshold calculated using only
    # historical information available at cutoff.
    historical_gross = purchases.groupby(
        "Customer ID"
    )["GrossSales"].sum()

    wholesale_threshold = historical_gross.quantile(
        0.99
    )

    history = history.loc[
        history["Customer ID"].isin(active_ids)
    ].copy()

    purchases = history.loc[
        history["IsPurchase"]
    ].copy()

    # Customer-level financial features
    features = history.groupby("Customer ID").agg(
        Monetary=("Revenue", "sum"),
        GrossRevenue=("GrossSales", "sum"),
        TotalReturns=("ReturnValue", "sum"),
        CountryCount=("Country", "nunique"),
        FeatureMaxDate=("InvoiceDate", "max")
    )

    # Customer-level purchase features
    purchase_features = purchases.groupby(
        "Customer ID"
    ).agg(
        FirstPurchase=("InvoiceDate", "min"),
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique")
    )

    features = features.join(purchase_features)

    features["Recency"] = (
        cutoff - features["LastPurchase"]
    ).dt.total_seconds() / 86400

    features["Tenure"] = (
        cutoff - features["FirstPurchase"]
    ).dt.total_seconds() / 86400

    # Last 90 days
    recent_start = (
        cutoff - pd.Timedelta(days=90)
    )

    recent = history.loc[
        history["InvoiceDate"] >= recent_start
    ]

    recent_purchases = recent.loc[
        recent["IsPurchase"]
    ]

    spend90 = recent.groupby(
        "Customer ID"
    )["Revenue"].sum()

    orders90 = recent_purchases.groupby(
        "Customer ID"
    )["Invoice"].nunique()

    features["Spend90"] = (
        spend90.reindex(features.index)
        .fillna(0)
    )

    features["Orders90"] = (
        orders90.reindex(features.index)
        .fillna(0)
        .astype(int)
    )

    features["AverageOrderValue"] = (
        features["GrossRevenue"]
        / features["Frequency"]
    )

    features["ReturnRate"] = (
        features["TotalReturns"]
        / features["GrossRevenue"]
    )

    features["RepeatCustomer"] = (
        features["Frequency"] > 1
    ).astype(int)

    features["WholesaleFlag"] = (
        features["GrossRevenue"]
        >= wholesale_threshold
    ).astype(int)

    features["MultiCountryFlag"] = (
        features["CountryCount"] > 1
    ).astype(int)

    international = (
        history["Country"]
        .ne("United Kingdom")
        .groupby(history["Customer ID"])
        .any()
    )

    features["InternationalFlag"] = (
        international.astype(int)
    )

    # Most recent purchase country
    latest_country = (
        purchases
        .sort_values("InvoiceDate", kind="stable")
        .drop_duplicates(
            "Customer ID",
            keep="last"
        )
        .set_index("Customer ID")["Country"]
    )

    features["Country"] = latest_country

    # Historical Q4 spending proportion
    q4_sales = purchases.loc[
        purchases["InvoiceDate"].dt.quarter == 4
    ].groupby("Customer ID")["GrossSales"].sum()

    features["Q4SpendShare"] = (
        q4_sales.reindex(features.index)
        .fillna(0)
        / features["GrossRevenue"]
    )

    features["Cutoff"] = cutoff

    features = features.reset_index()

    # Leakage and quality assertions
    assert features["Customer ID"].is_unique

    assert (
        features["FeatureMaxDate"] < cutoff
    ).all()

    assert (
        features["Recency"] <= ACTIVE_DAYS
    ).all()

    assert (features["Recency"] >= 0).all()

    assert np.isfinite(
        features[FEATURE_COLUMNS].to_numpy(
            dtype=float
        )
    ).all()

    return features


def build_snapshot(df, cutoff):

    cutoff = pd.Timestamp(cutoff)

    horizon_end = (
        cutoff + pd.Timedelta(days=HORIZON_DAYS)
    )

    # Verify that the complete label window
    # is observable in the dataset.
    assert df["InvoiceDate"].max() >= horizon_end, (
        "Incomplete prediction horizon."
    )

    features = build_features(df, cutoff)

    # Future data is used ONLY for target labels.
    future = df.loc[
        (df["InvoiceDate"] >= cutoff)
        & (df["InvoiceDate"] < horizon_end)
        & df["IsPurchase"]
    ]

    future_buyers = future["Customer ID"].unique()

    features["Churn"] = (
        ~features["Customer ID"].isin(
            future_buyers
        )
    ).astype(int)

    features["HorizonEnd"] = horizon_end

    assert (
        features["FeatureMaxDate"]
        < features["Cutoff"]
    ).all()

    return features


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_clean_data()

    snapshots = []
    summary = []

    previous_end = None

    for cutoff in CUTOFFS:

        cutoff = pd.Timestamp(cutoff)

        if previous_end is not None:

            assert cutoff >= previous_end, (
                "Overlapping prediction horizons."
            )

        snapshot = build_snapshot(df, cutoff)

        previous_end = (
            cutoff + pd.Timedelta(days=90)
        )

        snapshots.append(snapshot)

        summary.append({
            "Cutoff": cutoff,
            "HorizonEnd": previous_end,
            "Customers": len(snapshot),
            "Churners": snapshot["Churn"].sum(),
            "NonChurners": (
                snapshot["Churn"] == 0
            ).sum(),
            "ChurnRate": snapshot["Churn"].mean(),
            "FeatureMaxDate": (
                snapshot["FeatureMaxDate"].max()
            ),
            "SingleOrderCustomers": (
                snapshot["Frequency"] == 1
            ).sum(),
            "RepeatCustomers": (
                snapshot["RepeatCustomer"].sum()
            )
        })

        print(
            f"\nCutoff: {cutoff.date()}"
        )

        print(
            f"Eligible customers: {len(snapshot):,}"
        )

        print(
            f"Churn rate: "
            f"{snapshot['Churn'].mean():.2%}"
        )

        print("Feature leakage check: PASSED")

    all_snapshots = pd.concat(
        snapshots,
        ignore_index=True
    )

    assert not all_snapshots.duplicated(
        ["Customer ID", "Cutoff"]
    ).any()

    all_snapshots.to_csv(
        OUTPUT_DIR / "customer_snapshots.csv",
        index=False
    )

    summary = pd.DataFrame(summary)

    summary.to_csv(
        OUTPUT_DIR / "snapshot_summary.csv",
        index=False
    )

    print("\nSNAPSHOT SUMMARY")
    print(summary.to_string(index=False))

    print("\nAll prediction horizons are non-overlapping.")

    print("\nFEATURE ENGINEERING COMPLETED")


if __name__ == "__main__":
    main()
