
from pathlib import Path
import sys
import math

import pandas as pd
import streamlit as st


# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.targeting import (
    load_predictions,
    compare_policies,
    DEFAULT_GBP_TO_USD
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RetainIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# STYLING
# --------------------------------------------------

st.markdown("""
<style>

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    letter-spacing: -0.5px;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 1.8rem;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def get_predictions():

    return load_predictions(
        ROOT / "outputs" / "test_predictions.csv"
    )


try:

    predictions = get_predictions()

except Exception as error:

    st.error(
        f"Unable to load precomputed predictions: {error}"
    )

    st.info(
        "Run python -m src.train_model "
        "from the project root."
    )

    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("RetainIQ")

st.markdown(
    "#### Customer Retention Intelligence"
)

st.write(
    "Identify customers worth retaining and maximise "
    "expected campaign profitability under a fixed budget."
)

st.caption(
    "UCI Online Retail II | "
    "Out-of-time historical evaluation"
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Campaign settings")

    budget_percent = st.slider(
        "Targeting budget (%)",
        min_value=0,
        max_value=100,
        value=10,
        step=1,
        help="Maximum percentage of eligible customers."
    )

    cost = st.slider(
        "Retention cost per customer ($)",
        min_value=1,
        max_value=100,
        value=15,
        step=1
    )

    margin_percent = st.slider(
        "Gross margin (%)",
        min_value=0,
        max_value=100,
        value=30,
        step=5
    )

    save_percent = st.slider(
        "Retention save rate (%)",
        min_value=0,
        max_value=100,
        value=25,
        step=5
    )

    st.divider()

    st.subheader("Currency assumption")

    gbp_to_usd = st.number_input(
        "USD per GBP",
        min_value=0.01,
        max_value=5.0,
        value=float(DEFAULT_GBP_TO_USD),
        step=0.05,
        format="%.2f"
    )

    st.caption(
        "Illustrative exchange rate, not a verified "
        "historical conversion."
    )

    st.divider()

    st.subheader("About the model")

    st.write("Model: Logistic Regression")
    st.write("Prediction horizon: 90 days")
    st.write("Validation: Temporal backtesting")

    st.caption(
        "The application uses precomputed "
        "out-of-time predictions."
    )


# --------------------------------------------------
# LIVE POLICY CALCULATIONS
# --------------------------------------------------

budget = budget_percent / 100
margin = margin_percent / 100
save_rate = save_percent / 100

summary, customers, selections = compare_policies(
    predictions,
    budget=budget,
    cost=float(cost),
    margin=margin,
    save_rate=save_rate,
    gbp_to_usd=gbp_to_usd
)

policy_c = summary.loc[
    summary["Policy"] == "C"
].iloc[0]

best_historical = summary.loc[
    summary["BacktestedNetProfitUSD"].idxmax()
]

max_targets = math.floor(
    len(customers) * budget
)


# --------------------------------------------------
# SUMMARY METRICS
# --------------------------------------------------

st.divider()

st.subheader("Campaign overview")

st.caption(
    f"Test cutoff: {predictions['Cutoff'].iloc[0]} | "
    "Policy C financial metrics"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Eligible customers",
    f"{len(customers):,}"
)

col2.metric(
    "Target capacity",
    f"{max_targets:,}"
)

col3.metric(
    "Backtested net profit",
    f"${policy_c['BacktestedNetProfitUSD']:,.2f}"
)

roi = policy_c["BacktestedROI"]

col4.metric(
    "Backtested ROI",
    f"{roi:.2f}%" if pd.notna(roi) else "N/A"
)

col5, col6, col7, col8 = st.columns(4)

col5.metric(
    "Customers targeted",
    f"{int(policy_c['CustomersTargeted']):,}"
)

col6.metric(
    "Campaign cost",
    f"${policy_c['CampaignCostUSD']:,.2f}"
)

col7.metric(
    "Expected net profit",
    f"${policy_c['ExpectedNetProfitUSD']:,.2f}"
)

col8.metric(
    "Profitable candidates",
    f"{(customers['ExpectedNetValue'] > 0).sum():,}"
)


# --------------------------------------------------
# POLICY COMPARISON
# --------------------------------------------------

st.divider()

st.subheader("Retention policy comparison")

st.write(
    "Compare inactivity-based, churn-based and "
    "financially optimised customer targeting."
)

comparison = summary[[
    "PolicyName",
    "CustomersTargeted",
    "ActualChurnersTargeted",
    "CampaignCostUSD",
    "ExpectedNetProfitUSD",
    "BacktestedNetProfitUSD",
    "BacktestedROI"
]].copy()

comparison.columns = [
    "Policy",
    "Targeted",
    "Actual churners",
    "Cost ($)",
    "Expected profit ($)",
    "Backtested profit ($)",
    "ROI (%)"
]

st.dataframe(
    comparison.style.format({
        "Cost ($)": "${:,.2f}",
        "Expected profit ($)": "${:,.2f}",
        "Backtested profit ($)": "${:,.2f}",
        "ROI (%)": "{:.2f}%"
    }, na_rep="N/A"),
    hide_index=True,
    use_container_width=True
)


# --------------------------------------------------
# LIVE CHARTS
# --------------------------------------------------

left, right = st.columns(2)

with left:

    st.markdown("**Net profit comparison**")

    profit_chart = summary.set_index(
        "PolicyName"
    )[[
        "ExpectedNetProfitUSD",
        "BacktestedNetProfitUSD"
    ]]

    profit_chart.columns = [
        "Expected profit",
        "Backtested profit"
    ]

    st.bar_chart(
    profit_chart,
    stack=False,
    color=["#16836B", "#2563EB"]
)


with right:

    st.markdown("**Backtested return on investment**")

    roi_chart = summary.set_index(
        "PolicyName"
    )[["BacktestedROI"]]

    roi_chart.columns = ["ROI (%)"]

    st.bar_chart(
    roi_chart,
    color="#16836B"
)


# --------------------------------------------------
# BUSINESS RECOMMENDATION
# --------------------------------------------------

st.subheader("Business recommendation")

if policy_c["ExpectedNetProfitUSD"] > 0:

    st.success(
        "Policy C maximises expected campaign profit "
        "under the selected assumptions. "
        f"It targets "
        f"{int(policy_c['CustomersTargeted']):,} "
        "customers and estimates net profit of "
        f"${policy_c['ExpectedNetProfitUSD']:,.2f}."
    )

else:

    st.warning(
        "No profitable campaign is available under "
        "the current assumptions. Consider reducing "
        "offer cost or revisiting the campaign economics."
    )

if best_historical["BacktestedNetProfitUSD"] > 0:

    st.write(
        "Best policy in the historical simulation: "
        f"**{best_historical['PolicyName']}**, "
        "with simulated net profit of "
        f"**${best_historical['BacktestedNetProfitUSD']:,.2f}**."
    )

else:

    st.write(
        "No tested policy produced positive "
        "backtested net profit."
    )

st.caption(
    "Historical outcomes are used only for evaluation, "
    "not customer selection."
)


# --------------------------------------------------
# CUSTOMER LOOKUP
# --------------------------------------------------

st.divider()

st.subheader("Customer intelligence")

st.write(
    "Inspect an individual customer's predicted risk, "
    "financial value and targeting decisions."
)

customer_ids = sorted(
    customers["Customer ID"].unique().tolist()
)

selected_id = st.selectbox(
    "Search or select customer ID",
    options=customer_ids,
    format_func=lambda x: str(int(float(x)))
)

customer = customers.loc[
    customers["Customer ID"] == selected_id
].iloc[0]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Churn probability",
    f"{customer['ChurnProbability']:.1%}"
)

c2.metric(
    "Expected spending",
    f"${customer['ExpectedSpendUSD']:,.2f}"
)

c3.metric(
    "Expected net value",
    f"${customer['ExpectedNetValue']:,.2f}"
)

c4.metric(
    "Policy C decision",
    "TARGET" if customer["Target_C"] else "SKIP"
)

st.markdown("**Customer profile**")

profile = pd.DataFrame({
    "Metric": [
        "Customer ID",
        "Days since last purchase",
        "Last 90-day spend (GBP)",
        "Expected spending (USD)",
        "Expected gross benefit (USD)",
        "Retention cost (USD)"
    ],
    "Value": [
        str(int(float(selected_id))),
        f"{customer['Recency']:.0f}",
        f"£{customer['Spend90']:,.2f}",
        f"${customer['ExpectedSpendUSD']:,.2f}",
        f"${customer['ExpectedGrossBenefit']:,.2f}",
        f"${cost:,.2f}"
    ]
})

st.dataframe(
    profile,
    hide_index=True,
    use_container_width=True
)


# --------------------------------------------------
# INDIVIDUAL POLICY DECISIONS
# --------------------------------------------------

st.markdown("**Targeting decisions by policy**")

p1, p2, p3 = st.columns(3)

for column, policy, name in [
    (p1, "A", "Heuristic"),
    (p2, "B", "Churn-only"),
    (p3, "C", "Expected value")
]:

    with column:

        st.write(f"**{name}**")

        if customer[f"Target_{policy}"]:
            st.success("TARGET")
        else:
            st.info("SKIP")


if customer["Target_C"]:

    st.success(
        "This customer has positive expected net value "
        "and ranks within the available targeting budget."
    )

elif customer["ExpectedNetValue"] <= 0:

    st.warning(
        "Expected financial benefit does not exceed "
        "the retention cost."
    )

else:

    st.info(
        "This customer has positive expected value, "
        "but higher-value customers exhaust the budget."
    )


# --------------------------------------------------
# CAMPAIGN EXPORT
# --------------------------------------------------

st.divider()

st.subheader("Export campaign targets")

export_policy = st.selectbox(
    "Select targeting policy",
    options=["A", "B", "C"],
    index=2,
    format_func=lambda x: {
        "A": "A — Heuristic",
        "B": "B — Churn-only",
        "C": "C — Expected value"
    }[x]
)

export_columns = [
    "Customer ID",
    "Recency",
    "ChurnProbability",
    "ExpectedSpendUSD",
    "ExpectedNetValue"
]

export_data = selections[
    export_policy
][export_columns]

st.caption(
    f"{len(export_data):,} selected customers. "
    "Actual future churn labels are excluded "
    "from the campaign export."
)

st.download_button(
    label="Download campaign CSV",
    data=export_data.to_csv(index=False),
    file_name=f"retainiq_policy_{export_policy}.csv",
    mime="text/csv",
    use_container_width=True
)


# --------------------------------------------------
# METHODOLOGY AND LIMITATIONS
# --------------------------------------------------

st.divider()

with st.expander("Methodology and limitations"):

    st.markdown("""
    **Dataset:** UCI Online Retail II.

    **Churn model:** Logistic Regression evaluated
    using chronological backtesting.

    **Expected spend:** Non-negative last-90-day
    historical net spending, converted from GBP to USD.

    **Expected net value:**

    Churn probability × save rate × gross margin
    × expected spend − retention cost.

    **Backtested profit:** Uses observed churn labels
    instead of predicted probabilities after the
    campaign targets have been selected.

    **Limitations:**

    - Campaign profitability is simulated.
    - The save rate is assumed, not experimentally measured.
    - Historical spending is a proxy for future spending.
    - The exchange rate is illustrative.
    - Churn probabilities may be imperfectly calibrated.
    - Real deployment requires controlled campaign testing.
    """)

st.caption(
    "RetainIQ | Data Scientist Internship Assignment | "
    "Developed by Aditya Raj"
)
