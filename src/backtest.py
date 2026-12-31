
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"

SNAPSHOT_PATH = (
    OUTPUT_DIR / "customer_snapshots.csv"
)


def load_snapshots():

    return pd.read_csv(
        SNAPSHOT_PATH,
        parse_dates=[
            "Cutoff",
            "HorizonEnd",
            "FeatureMaxDate",
            "FirstPurchase",
            "LastPurchase"
        ]
    )


def temporal_splits(snapshots):

    cutoffs = sorted(
        snapshots["Cutoff"].unique()
    )

    for fold, test_cutoff in enumerate(
        cutoffs[1:],
        start=1
    ):

        test_cutoff = pd.Timestamp(test_cutoff)

        # Only completed historical label windows
        # are permitted in training.
        train = snapshots.loc[
            (snapshots["Cutoff"] < test_cutoff)
            & (
                snapshots["HorizonEnd"]
                <= test_cutoff
            )
        ].copy()

        test = snapshots.loc[
            snapshots["Cutoff"] == test_cutoff
        ].copy()

        assert not train.empty
        assert not test.empty

        assert (
            train["HorizonEnd"].max()
            <= test_cutoff
        )

        assert (
            train["Cutoff"].max()
            < test["Cutoff"].min()
        )

        assert (
            train["FeatureMaxDate"]
            < train["Cutoff"]
        ).all()

        assert (
            test["FeatureMaxDate"]
            < test["Cutoff"]
        ).all()

        assert test["Customer ID"].is_unique

        yield fold, train, test


def main():

    snapshots = load_snapshots()

    report = []

    for fold, train, test in temporal_splits(
        snapshots
    ):

        test_cutoff = test["Cutoff"].iloc[0]

        row = {
            "Fold": fold,
            "TrainFirstCutoff": (
                train["Cutoff"].min()
            ),
            "TrainLastCutoff": (
                train["Cutoff"].max()
            ),
            "TrainLabelsEnd": (
                train["HorizonEnd"].max()
            ),
            "TestCutoff": test_cutoff,
            "TestHorizonEnd": (
                test["HorizonEnd"].iloc[0]
            ),
            "TrainRows": len(train),
            "TestRows": len(test),
            "TrainChurnRate": (
                train["Churn"].mean()
            ),
            "TestChurnRate": (
                test["Churn"].mean()
            ),
            "LeakageCheck": "PASSED"
        }

        report.append(row)

        print(f"\nBACKTEST FOLD {fold}")

        print(
            "Training cutoffs:",
            train["Cutoff"].unique()
        )

        print(
            "Latest training label end:",
            train["HorizonEnd"].max()
        )

        print("Test cutoff:", test_cutoff)

        print("Training rows:", len(train))
        print("Testing rows:", len(test))

        print("Temporal leakage check: PASSED")

    report = pd.DataFrame(report)

    report.to_csv(
        OUTPUT_DIR / "backtest_summary.csv",
        index=False
    )

    print("\nBACKTEST SUMMARY")
    print(report.to_string(index=False))

    print("\nBACKTEST SPLITS COMPLETED")


if __name__ == "__main__":
    main()
