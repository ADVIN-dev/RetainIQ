
import numpy as np
import pandas as pd

from src.build_features import (
    build_features,
    build_snapshot,
    FEATURE_COLUMNS,
    CUTOFFS
)

from src.backtest import temporal_splits


def make_transactions():

    df = pd.DataFrame({
        "Customer ID": [10001, 10001, 10001, 10002, 10003],
        "Invoice": ["A1", "C1", "A2", "B1", "Z1"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-15",
            "2011-01-15",
            "2011-02-01",
            "2010-12-20",
            "2011-04-02"
        ]),
        "Quantity": [10, -10, 2, 5, 1],
        "Price": [10.0, 10.0, 10.0, 10.0, 10.0],
        "Country": ["United Kingdom"] * 5
    })

    df["Revenue"] = (
        df["Quantity"] * df["Price"]
    )

    df["IsPurchase"] = df["Quantity"] > 0

    df["IsReturn"] = df["Quantity"] < 0

    df["GrossSales"] = np.where(
        df["IsPurchase"],
        df["Revenue"],
        0
    )

    df["ReturnValue"] = np.where(
        df["IsReturn"],
        -df["Revenue"],
        0
    )

    return df


def test_future_transactions_do_not_change_features():

    df = make_transactions()

    cutoff = pd.Timestamp("2011-01-01")

    historical = df.loc[
        df["InvoiceDate"] < cutoff
    ].copy()

    features_before = build_features(
        historical,
        cutoff
    )

    features_after = build_features(
        df,
        cutoff
    )

    pd.testing.assert_frame_equal(
        features_before,
        features_after
    )


def test_late_cancellation_not_used_before_cutoff():

    df = make_transactions()

    cutoff = pd.Timestamp("2011-01-01")

    features = build_features(df, cutoff)

    customer = features.loc[
        features["Customer ID"] == 10001
    ].iloc[0]

    # December purchase is known.
    # January cancellation is not yet known.
    assert customer["Monetary"] == 100.0

    assert customer["TotalReturns"] == 0.0

    # After the cancellation becomes observable,
    # the historical net revenue must change.
    later = build_features(
        df,
        "2011-01-20"
    )

    customer_later = later.loc[
        later["Customer ID"] == 10001
    ].iloc[0]

    assert customer_later["Monetary"] == 0.0

    assert customer_later["TotalReturns"] == 100.0


def test_churn_labels():

    df = make_transactions()

    snapshot = build_snapshot(
        df,
        "2011-01-01"
    )

    labels = snapshot.set_index(
        "Customer ID"
    )["Churn"]

    # Customer 10001 purchases again.
    assert labels.loc[10001] == 0

    # Customer 10002 does not purchase again.
    assert labels.loc[10002] == 1

    # Future-only customer is not eligible.
    assert 10003 not in labels.index


def test_feature_timestamps():

    df = make_transactions()

    cutoff = pd.Timestamp("2011-01-01")

    features = build_features(df, cutoff)

    assert (
        features["FeatureMaxDate"] < cutoff
    ).all()


def test_non_overlapping_horizons():

    cutoffs = pd.to_datetime(CUTOFFS)

    for previous, current in zip(
        cutoffs[:-1],
        cutoffs[1:]
    ):

        assert (
            previous + pd.Timedelta(days=90)
            <= current
        )


def test_temporal_train_test_splits():

    cutoffs = pd.to_datetime(CUTOFFS)

    snapshots = pd.DataFrame({
        "Customer ID": [1, 1, 1, 1],
        "Cutoff": cutoffs,
        "HorizonEnd": (
            cutoffs + pd.Timedelta(days=90)
        ),
        "FeatureMaxDate": (
            cutoffs - pd.Timedelta(days=1)
        ),
        "Churn": [0, 1, 0, 1]
    })

    splits = list(
        temporal_splits(snapshots)
    )

    assert len(splits) == 3

    for fold, train, test in splits:

        assert (
            train["HorizonEnd"].max()
            <= test["Cutoff"].min()
        )

        assert (
            train["Cutoff"].max()
            < test["Cutoff"].min()
        )


def test_no_target_or_identifier_in_features():

    forbidden = {
        "Customer ID",
        "Churn",
        "Cutoff",
        "HorizonEnd",
        "FeatureMaxDate",
        "LastPurchase",
        "FirstPurchase"
    }

    assert not forbidden.intersection(
        FEATURE_COLUMNS
    )


def test_cutoff_and_horizon_boundaries():

    df = make_transactions()

    extra = df.iloc[[3, 3]].copy()

    extra["Invoice"] = ["BOUNDARY1", "BOUNDARY2"]

    extra["InvoiceDate"] = pd.to_datetime([
        "2011-01-01",
        "2011-04-01"
    ])

    df = pd.concat(
        [df, extra],
        ignore_index=True
    )

    snapshot = build_snapshot(
        df,
        "2011-01-01"
    )

    customer = snapshot.loc[
        snapshot["Customer ID"] == 10002
    ].iloc[0]

    # Purchase at cutoff is excluded from features
    # but included in the prediction horizon.
    assert customer["Frequency"] == 1
    assert customer["Churn"] == 0

    # Purchase exactly at horizon end is excluded.
    df = df.loc[df["Invoice"] != "BOUNDARY1"]

    snapshot = build_snapshot(
        df,
        "2011-01-01"
    )

    customer = snapshot.loc[
        snapshot["Customer ID"] == 10002
    ].iloc[0]

    assert customer["Churn"] == 1
