
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    auc,
    roc_auc_score,
    brier_score_loss,
    roc_curve
)

from sklearn.calibration import calibration_curve

from src.build_features import FEATURE_COLUMNS

from src.backtest import (
    load_snapshots,
    temporal_splits
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Fixed recency groups
RECENCY_BINS = [
    -np.inf,
    30,
    60,
    90,
    120,
    np.inf
]


def recency_groups(recency):

    return pd.cut(
        recency,
        bins=RECENCY_BINS,
        labels=False
    )


def fit_recency_baseline(train):

    data = train[
        ["Recency", "Churn"]
    ].copy()

    data["RecencyGroup"] = recency_groups(
        data["Recency"]
    )

    stats = data.groupby(
        "RecencyGroup"
    )["Churn"].agg(["sum", "count"])

    # Laplace smoothing
    probabilities = (
        (stats["sum"] + 1)
        / (stats["count"] + 2)
    )

    return {
        "probabilities": probabilities.to_dict(),
        "fallback": float(train["Churn"].mean())
    }


def predict_recency_baseline(test, baseline):

    groups = recency_groups(
        test["Recency"]
    )

    probabilities = groups.map(
        baseline["probabilities"]
    ).fillna(
        baseline["fallback"]
    )

    return probabilities.to_numpy(dtype=float)


def create_model():

    return Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="lbfgs",
                max_iter=2000,
                random_state=42
            )
        )
    ])


def evaluate_model(y_true, probabilities):

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    return {
        "PR_AUC": auc(recall, precision),

        "AveragePrecision": (
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),

        "BrierScore": brier_score_loss(
            y_true,
            probabilities
        )
    }


def save_evaluation_charts(predictions):

    y_true = predictions["Churn"]

    models = {
        "Recency baseline": (
            predictions["BaselineProbability"]
        ),
        "Logistic Regression": (
            predictions["ChurnProbability"]
        )
    }

    # 1. Precision-recall curve

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, probabilities in models.items():

        precision, recall, _ = (
            precision_recall_curve(
                y_true,
                probabilities
            )
        )

        score = auc(recall, precision)

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{name} ({score:.3f})"
        )

    ax.axhline(
        y_true.mean(),
        linestyle="--",
        color="gray",
        label="No-skill reference"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "precision_recall_curve.png",
        dpi=200
    )

    plt.close(fig)

    # 2. ROC curve

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, probabilities in models.items():

        fpr, tpr, _ = roc_curve(
            y_true,
            probabilities
        )

        score = roc_auc_score(
            y_true,
            probabilities
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{name} ({score:.3f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "roc_curve.png",
        dpi=200
    )

    plt.close(fig)

    # 3. Reliability chart

    fig, ax = plt.subplots(figsize=(8, 6))

    calibration_rows = []

    for name, probabilities in models.items():

        observed, predicted = calibration_curve(
            y_true,
            probabilities,
            n_bins=10,
            strategy="uniform"
        )

        ax.plot(
            predicted,
            observed,
            marker="o",
            linewidth=2,
            label=name
        )

        for p, o in zip(predicted, observed):

            calibration_rows.append({
                "Model": name,
                "MeanPredictedProbability": p,
                "ObservedChurnRate": o
            })

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect calibration"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Reliability Diagram - Final Test Window")

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "reliability_chart.png",
        dpi=200
    )

    plt.close(fig)

    pd.DataFrame(calibration_rows).to_csv(
        OUTPUT_DIR / "calibration_results.csv",
        index=False
    )


def main():

    snapshots = load_snapshots()

    metrics = []
    all_predictions = []

    final_model = None
    final_baseline = None
    final_predictions = None

    forbidden = {
        "Customer ID",
        "Churn",
        "Cutoff",
        "HorizonEnd",
        "FeatureMaxDate",
        "FirstPurchase",
        "LastPurchase"
    }

    assert not forbidden.intersection(
        FEATURE_COLUMNS
    )

    for fold, train, test in temporal_splits(
        snapshots
    ):

        print("\n" + "=" * 60)
        print(f"TRAINING FOLD {fold}")
        print("=" * 60)

        cutoff = test["Cutoff"].iloc[0]

        X_train = train[FEATURE_COLUMNS]
        y_train = train["Churn"]

        X_test = test[FEATURE_COLUMNS]
        y_test = test["Churn"]

        assert np.isfinite(
            X_train.to_numpy(dtype=float)
        ).all()

        assert np.isfinite(
            X_test.to_numpy(dtype=float)
        ).all()

        assert y_train.nunique() == 2
        assert y_test.nunique() == 2

        # Train recency baseline
        baseline = fit_recency_baseline(train)

        baseline_prob = (
            predict_recency_baseline(
                test,
                baseline
            )
        )

        # Train logistic regression
        model = create_model()

        model.fit(X_train, y_train)

        model_prob = model.predict_proba(
            X_test
        )[:, 1]

        assert np.all(
            (model_prob >= 0)
            & (model_prob <= 1)
        )

        assert np.all(
            (baseline_prob >= 0)
            & (baseline_prob <= 1)
        )

        # Evaluate both approaches
        for name, probabilities in [
            ("Recency Baseline", baseline_prob),
            ("Logistic Regression", model_prob)
        ]:

            scores = evaluate_model(
                y_test,
                probabilities
            )

            metrics.append({
                "Fold": fold,
                "TestCutoff": cutoff,
                "Model": name,
                "TrainRows": len(train),
                "TestRows": len(test),
                "TestChurnRate": y_test.mean(),
                **scores
            })

            print(f"\n{name}")

            for metric, value in scores.items():

                print(
                    f"{metric}: {value:.4f}"
                )

        # Store out-of-time predictions
        predictions = test.copy()

        predictions["Fold"] = fold

        predictions["BaselineProbability"] = (
            baseline_prob
        )

        predictions["ChurnProbability"] = (
            model_prob
        )

        all_predictions.append(predictions)

        final_model = model
        final_baseline = baseline
        final_predictions = predictions

    # Save evaluation results
    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        OUTPUT_DIR / "model_metrics.csv",
        index=False,
        float_format="%.6f"
    )

    # Unweighted mean across all three folds
    comparison = metrics_df.groupby(
        "Model"
    )[
        [
            "PR_AUC",
            "AveragePrecision",
            "ROC_AUC",
            "BrierScore"
        ]
    ].mean().reset_index()

    comparison.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False,
        float_format="%.6f"
    )

    all_predictions = pd.concat(
        all_predictions,
        ignore_index=True
    )

    assert not all_predictions.duplicated(
        ["Customer ID", "Cutoff"]
    ).any()

    all_predictions.to_csv(
        OUTPUT_DIR / "all_backtest_predictions.csv",
        index=False
    )

    # Latest out-of-time test for Part D
    final_predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    # Save model trained before final test cutoff
    joblib.dump(
        final_model,
        MODEL_DIR / "logistic_regression.joblib"
    )

    joblib.dump(
        final_baseline,
        MODEL_DIR / "recency_baseline.joblib"
    )

    # Standardised logistic regression coefficients
    coefficients = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Coefficient": (
            final_model.named_steps[
                "model"
            ].coef_[0]
        )
    })

    coefficients["AbsoluteCoefficient"] = (
        coefficients["Coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "AbsoluteCoefficient",
        ascending=False
    )

    coefficients.to_csv(
        OUTPUT_DIR / "feature_coefficients.csv",
        index=False
    )

    save_evaluation_charts(
        final_predictions
    )

    print("\n" + "=" * 60)
    print("ALL BACKTEST RESULTS")
    print("=" * 60)

    print(metrics_df.to_string(index=False))

    print("\nAVERAGE MODEL PERFORMANCE")
    print(comparison.to_string(index=False))

    print("\nFINAL TEST WINDOW")

    print(
        "Cutoff:",
        final_predictions["Cutoff"].iloc[0]
    )

    print(
        "Test customers:",
        len(final_predictions)
    )

    print("\nTOP MODEL COEFFICIENTS")

    print(
        coefficients.head(10).to_string(
            index=False
        )
    )

    print("\n" + "=" * 60)
    print("PART C COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
