
from pathlib import Path
import math

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Default business assumptions
DEFAULT_BUDGET = 0.10
DEFAULT_COST = 15.0
DEFAULT_MARGIN = 0.30
DEFAULT_SAVE_RATE = 0.25

# Illustrative currency conversion assumption
DEFAULT_GBP_TO_USD = 1.60


POLICIES = {
    "A": "Heuristic",
    "B": "Churn-only",
    "C": "Expected value"
}


def load_predictions(path=None):

    if path is None:
        path = OUTPUT_DIR / "test_predictions.csv"

    df = pd.read_csv(path)

    required_columns = [
        "Customer ID",
        "Cutoff",
        "Recency",
        "Spend90",
        "Churn",
        "ChurnProbability"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


def prepare_customers(
    df,
    cost=DEFAULT_COST,
    margin=DEFAULT_MARGIN,
    save_rate=DEFAULT_SAVE_RATE,
    gbp_to_usd=DEFAULT_GBP_TO_USD
):

    if cost < 0:
        raise ValueError("Cost cannot be negative.")

    if not 0 <= margin <= 1:
        raise ValueError("Margin must be between 0 and 1.")

    if not 0 <= save_rate <= 1:
        raise ValueError("Save rate must be between 0 and 1.")

    if gbp_to_usd <= 0:
        raise ValueError("Exchange rate must be positive.")

    customers = df.copy()

    assert customers["Cutoff"].nunique() == 1

    assert not customers[
        "Customer ID"
    ].duplicated().any()

    numeric_columns = [
        "Recency",
        "Spend90",
        "Churn",
        "ChurnProbability"
    ]

    assert np.isfinite(
        customers[numeric_columns].to_numpy(
            dtype=float
        )
    ).all()

    assert customers["Churn"].isin([0, 1]).all()

    assert customers[
        "ChurnProbability"
    ].between(0, 1).all()

    # Negative historical net spend is not
    # treated as negative future demand.
    customers["ExpectedSpendGBP"] = (
        customers["Spend90"].clip(lower=0)
    )

    customers["ExpectedSpendUSD"] = (
        customers["ExpectedSpendGBP"]
        * gbp_to_usd
    )

    customers["ExpectedGrossBenefit"] = (
        customers["ChurnProbability"]
        * save_rate
        * margin
        * customers["ExpectedSpendUSD"]
    )

    customers["ExpectedNetValue"] = (
        customers["ExpectedGrossBenefit"]
        - cost
    )

    return customers


def select_customers(customers, policy, budget):

    if not 0 <= budget <= 1:
        raise ValueError(
            "Budget must be between 0 and 1."
        )

    max_targets = math.floor(
        len(customers) * budget
    )

    if policy == "A":

        ranked = customers.sort_values(
            ["Recency", "Customer ID"],
            ascending=[False, True]
        )

    elif policy == "B":

        ranked = customers.sort_values(
            ["ChurnProbability", "Customer ID"],
            ascending=[False, True]
        )

    elif policy == "C":

        ranked = customers.loc[
            customers["ExpectedNetValue"] > 0
        ].sort_values(
            ["ExpectedNetValue", "Customer ID"],
            ascending=[False, True]
        )

    else:

        raise ValueError(
            f"Unknown policy: {policy}"
        )

    selected = ranked.head(max_targets).copy()

    assert len(selected) <= max_targets

    return selected


def evaluate_policy(
    customers,
    selected,
    policy,
    budget,
    cost,
    margin,
    save_rate
):

    targeted = len(selected)

    max_targets = math.floor(
        len(customers) * budget
    )

    campaign_cost = targeted * cost

    expected_churners = (
        selected["ChurnProbability"].sum()
    )

    actual_churners = int(
        selected["Churn"].sum()
    )

    expected_saved = (
        expected_churners * save_rate
    )

    backtested_saved = (
        actual_churners * save_rate
    )

    expected_revenue_saved = (
        selected["ChurnProbability"]
        * save_rate
        * selected["ExpectedSpendUSD"]
    ).sum()

    backtested_revenue_saved = (
        selected["Churn"]
        * save_rate
        * selected["ExpectedSpendUSD"]
    ).sum()

    expected_gross_profit = (
        expected_revenue_saved * margin
    )

    backtested_gross_profit = (
        backtested_revenue_saved * margin
    )

    expected_net_profit = (
        expected_gross_profit - campaign_cost
    )

    backtested_net_profit = (
        backtested_gross_profit - campaign_cost
    )

    expected_roi = (
        expected_net_profit / campaign_cost * 100
        if campaign_cost > 0 else np.nan
    )

    backtested_roi = (
        backtested_net_profit / campaign_cost * 100
        if campaign_cost > 0 else np.nan
    )

    churn_capture = (
        actual_churners / customers["Churn"].sum()
        if customers["Churn"].sum() > 0 else 0.0
    )

    return {
        "Policy": policy,
        "PolicyName": POLICIES[policy],
        "BudgetLimit": max_targets,
        "CustomersTargeted": targeted,
        "UnusedCapacity": max_targets - targeted,
        "CampaignCostUSD": campaign_cost,
        "ExpectedChurnersTargeted": expected_churners,
        "ActualChurnersTargeted": actual_churners,
        "ExpectedCustomersSaved": expected_saved,
        "BacktestedCustomersSaved": backtested_saved,
        "ExpectedRevenueSavedUSD": expected_revenue_saved,
        "BacktestedRevenueSavedUSD": backtested_revenue_saved,
        "ExpectedGrossProfitUSD": expected_gross_profit,
        "BacktestedGrossProfitUSD": backtested_gross_profit,
        "ExpectedNetProfitUSD": expected_net_profit,
        "BacktestedNetProfitUSD": backtested_net_profit,
        "ExpectedROI": expected_roi,
        "BacktestedROI": backtested_roi,
        "TargetChurnRate": (
            actual_churners / targeted
            if targeted > 0 else np.nan
        ),
        "ChurnCaptureRate": churn_capture
    }


def compare_policies(
    df,
    budget=DEFAULT_BUDGET,
    cost=DEFAULT_COST,
    margin=DEFAULT_MARGIN,
    save_rate=DEFAULT_SAVE_RATE,
    gbp_to_usd=DEFAULT_GBP_TO_USD
):

    customers = prepare_customers(
        df,
        cost=cost,
        margin=margin,
        save_rate=save_rate,
        gbp_to_usd=gbp_to_usd
    )

    results = []
    selections = {}

    for policy in POLICIES:

        selected = select_customers(
            customers,
            policy,
            budget
        )

        selections[policy] = selected

        customers[f"Target_{policy}"] = (
            customers["Customer ID"].isin(
                selected["Customer ID"]
            )
        )

        result = evaluate_policy(
            customers,
            selected,
            policy,
            budget,
            cost,
            margin,
            save_rate
        )

        results.append(result)

    summary = pd.DataFrame(results)

    # Verify the budget is respected.
    assert (
        summary["CustomersTargeted"]
        <= summary["BudgetLimit"]
    ).all()

    # Policy C must target only positive-value customers.
    assert (
        selections["C"]["ExpectedNetValue"] > 0
    ).all()

    # Verify expected profit reconciliation.
    for _, row in summary.iterrows():

        policy = row["Policy"]

        assert np.isclose(
            row["ExpectedNetProfitUSD"],
            selections[policy]["ExpectedNetValue"].sum()
        )

        assert np.isclose(
            row["BacktestedNetProfitUSD"],
            row["BacktestedGrossProfitUSD"]
            - row["CampaignCostUSD"]
        )

    # Policy C maximises expected value under
    # equal per-customer costs and the same cap.
    c_profit = summary.loc[
        summary["Policy"] == "C",
        "ExpectedNetProfitUSD"
    ].iloc[0]

    assert c_profit >= -1e-8

    assert c_profit + 1e-8 >= (
        summary["ExpectedNetProfitUSD"].max()
    )

    return summary, customers, selections


def save_policy_chart(summary):

    x = np.arange(len(summary))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.bar(
        x - width / 2,
        summary["ExpectedNetProfitUSD"],
        width,
        label="Expected net profit"
    )

    ax.bar(
        x + width / 2,
        summary["BacktestedNetProfitUSD"],
        width,
        label="Backtested net profit"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        summary["PolicyName"]
    )

    ax.axhline(
        0,
        color="gray",
        linewidth=1
    )

    ax.set_ylabel("Net profit (USD)")
    ax.set_title("Retention Policy Comparison")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "policy_comparison.png",
        dpi=200
    )

    plt.close(fig)


def save_budget_analysis(df):

    records = []

    for budget in [
        0.01, 0.05, 0.10, 0.15,
        0.20, 0.25, 0.30
    ]:

        summary, _, _ = compare_policies(
            df,
            budget=budget
        )

        summary["BudgetPercent"] = (
            budget * 100
        )

        records.append(summary)

    sensitivity = pd.concat(
        records,
        ignore_index=True
    )

    sensitivity.to_csv(
        OUTPUT_DIR / "budget_sensitivity.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for policy, name in POLICIES.items():

        subset = sensitivity.loc[
            sensitivity["Policy"] == policy
        ]

        ax.plot(
            subset["BudgetPercent"],
            subset["BacktestedNetProfitUSD"],
            marker="o",
            linewidth=2,
            label=name
        )

    ax.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set_xlabel("Maximum targeting budget (%)")
    ax.set_ylabel("Backtested net profit (USD)")
    ax.set_title("Profit Sensitivity to Budget")

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "budget_sensitivity.png",
        dpi=200
    )

    plt.close(fig)


def evaluate_all_windows():

    path = (
        OUTPUT_DIR
        / "all_backtest_predictions.csv"
    )

    df = load_predictions(path)

    results = []

    for cutoff, group in df.groupby(
        "Cutoff",
        sort=True
    ):

        summary, _, _ = compare_policies(
            group
        )

        summary["TestCutoff"] = cutoff

        results.append(summary)

    results = pd.concat(
        results,
        ignore_index=True
    )

    results.to_csv(
        OUTPUT_DIR / "policy_backtest_results.csv",
        index=False
    )

    return results


def main():

    df = load_predictions()

    summary, customers, selections = (
        compare_policies(df)
    )

    print("\n" + "=" * 60)
    print("RETAINIQ - RETENTION POLICY ANALYSIS")
    print("=" * 60)

    print("\nBUSINESS ASSUMPTIONS")

    print("Test cutoff:", df["Cutoff"].iloc[0])
    print("Test customers:", len(df))

    print(
        "Budget:",
        f"{DEFAULT_BUDGET:.0%}"
    )

    print(
        "Retention cost:",
        f"${DEFAULT_COST:.2f}"
    )

    print(
        "Gross margin:",
        f"{DEFAULT_MARGIN:.0%}"
    )

    print(
        "Save rate:",
        f"{DEFAULT_SAVE_RATE:.0%}"
    )

    print(
        "GBP to USD assumption:",
        DEFAULT_GBP_TO_USD
    )

    print(
        "Maximum targets:",
        math.floor(len(df) * DEFAULT_BUDGET)
    )

    print(
        "Negative spend values clipped:",
        int((df["Spend90"] < 0).sum())
    )

    print(
        "Positive expected-value customers:",
        int(
            (customers["ExpectedNetValue"] > 0).sum()
        )
    )

    summary.to_csv(
        OUTPUT_DIR / "policy_comparison.csv",
        index=False,
        float_format="%.6f"
    )

    customers.to_csv(
        OUTPUT_DIR / "customer_targeting.csv",
        index=False
    )

    for policy, selected in selections.items():

        selected.to_csv(
            OUTPUT_DIR / f"policy_{policy}_targets.csv",
            index=False
        )

    print("\nPOLICY COMPARISON")

    display_columns = [
        "PolicyName",
        "CustomersTargeted",
        "ActualChurnersTargeted",
        "CampaignCostUSD",
        "ExpectedNetProfitUSD",
        "BacktestedNetProfitUSD",
        "BacktestedROI"
    ]

    print(
        summary[display_columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nALL HISTORICAL TEST WINDOWS")

    backtests = evaluate_all_windows()

    print(
        backtests[
            ["TestCutoff"] + display_columns
        ].round(2).to_string(index=False)
    )

    print("\nGenerating charts...")

    save_policy_chart(summary)
    save_budget_analysis(df)

    best = summary.loc[
        summary["BacktestedNetProfitUSD"].idxmax()
    ]

    print("\nBEST HISTORICAL POLICY")

    print("Policy:", best["PolicyName"])

    print(
        "Backtested net profit:",
        f"${best['BacktestedNetProfitUSD']:,.2f}"
    )

    print(
        "Backtested ROI:",
        f"{best['BacktestedROI']:.2f}%"
    )

    if best["BacktestedNetProfitUSD"] <= 0:

        print(
            "Warning: No tested campaign produced "
            "positive backtested profit."
        )

    print("\nVALIDATION CHECKS")

    print("Budget constraints: PASSED")
    print("Positive-value targeting: PASSED")
    print("Profit reconciliation: PASSED")
    print("Expected-value optimality: PASSED")

    print("\n" + "=" * 60)
    print("PART D COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
