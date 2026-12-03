"""Streamlit presentation for portfolio analytics and customer explanations."""
import altair as alt
import pandas as pd
import streamlit as st
from business_analytics import RISK_ORDER, RISK_COLORS, portfolio_summary


def render_explanation(result):
    a, b = st.columns(2)
    a.metric("SHAP baseline probability", f"{result['baseline']:.1%}")
    b.metric("Customer probability", f"{result['probability']:.1%}")
    table = result["contributions"]
    chart = alt.Chart(table).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Feature:N", sort=table.Feature.tolist(), title=None),
        x=alt.X("Contribution_pp:Q", title="Contribution (percentage points)"),
        color=alt.Color("Direction:N", scale=alt.Scale(
            domain=["Raises churn probability", "Lowers churn probability"], range=["#DC2626", "#16A34A"]), title=None),
        tooltip=["Feature:N", "Value:N", alt.Tooltip("Contribution_pp:Q", format="+.2f", title="Percentage points")],
    ).properties(height=340)
    st.altair_chart(chart, width="stretch")
    st.caption(f"Baseline + all contributions = customer probability. Approximate permutation SHAP uses {result['background_rows']} original training records and {result['permutations']} permutations. Features describe model associations, not causes.")
    st.download_button("Download SHAP contributions", table.to_csv(index=False).encode(),
                       "customer_shap.csv", "text/csv", key="shap_download")


def render_business_dashboard(portfolio, threshold, source_label="Source dataset"):
    st.subheader("Business analytics")
    if portfolio is None:
        st.info("Dashboard data is not available yet.")
        return
    st.caption(f"{source_label} · High ≥ {threshold:.0%}; medium ≥ {threshold/2:.1%} and < {threshold:.0%}; low < {threshold/2:.1%}.")
    filters, records = st.columns(2)
    with filters:
        geographies = st.multiselect("Filter geography", sorted(portfolio.Geography.unique()),
                                     default=sorted(portfolio.Geography.unique()), key="business_geography")
    selection = portfolio.loc[portfolio.Geography.isin(geographies)].copy()
    if "IsSynthetic" in portfolio and portfolio.IsSynthetic.isin([0, 1]).all():
        with records:
            origin = st.selectbox("Record origin", ["All records", "Original only", "Synthetic only"], key="business_origin")
        if origin != "All records":
            selection = selection.loc[selection.IsSynthetic.eq(int(origin == "Synthetic only"))]
        st.caption(f"Portfolio contains {int(portfolio.IsSynthetic.sum()):,} synthetic rows. Origin and geography filters apply to every dashboard metric and download.")
    scored, risks, geography = portfolio_summary(selection, threshold)
    if scored.empty:
        st.info("No customers match the filters. Select a geography or change record origin.")
        return
    counts = risks.set_index("Risk").Customers
    columns = st.columns(4)
    for col, (label, value) in zip(columns, [("Total customers", len(scored)), ("High-risk customers", counts.High),
                                            ("Medium-risk customers", counts.Medium), ("Low-risk customers", counts.Low)]):
        col.metric(label, f"{value:,}")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Customer risk segmentation**")
        arc = alt.Chart(risks).mark_arc(innerRadius=65, outerRadius=105).encode(
            theta=alt.Theta("Customers:Q"), color=alt.Color("Risk:N", sort=RISK_ORDER,
                scale=alt.Scale(domain=RISK_ORDER, range=RISK_COLORS)),
            order=alt.Order("Risk:N", sort="ascending"),
            tooltip=["Risk:N", "Customers:Q", alt.Tooltip("Share:Q", format=".1%")],
        )
        center = alt.Chart(pd.DataFrame({"Label": [f"{len(scored):,}"]})).mark_text(fontSize=22, fontWeight="bold").encode(text="Label:N")
        st.altair_chart((arc + center).properties(height=250), width="stretch")
        st.dataframe(risks.style.format({"Share": "{:.1%}"}), hide_index=True, width="stretch")
    with right:
        st.markdown("**Predicted churn by geography**")
        st.altair_chart(alt.Chart(geography).mark_bar(color="#52657E", cornerRadiusEnd=4).encode(
            y=alt.Y("Geography:N", sort="-x", title=None),
            x=alt.X("MeanProbability:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1]), title="Mean predicted churn probability"),
            tooltip=["Geography:N", "Customers:Q", alt.Tooltip("MeanProbability:Q", format=".1%"), alt.Tooltip("AlertShare:Q", format=".1%")],
        ).properties(height=250), width="stretch")
        st.dataframe(geography.rename(columns={"MeanProbability": "Mean probability", "AlertShare": "Alert share"}).style.format(
            {"Mean probability": "{:.1%}", "Alert share": "{:.1%}"}), hide_index=True, width="stretch")
        st.caption("Mean probability averages model scores; alert share counts customers above the threshold. Neither is an observed churn rate.")
    st.markdown("**Customer review list**")
    risk_filter = st.multiselect("Risk segments", RISK_ORDER, default=RISK_ORDER, key="business_risk")
    review = scored.loc[scored.RiskSegment.isin(risk_filter)].sort_values("Prediction_ChurnProbability", ascending=False)
    st.dataframe(review.head(100), hide_index=True, width="stretch")
    st.caption(f"{len(review):,} matching customers; showing up to 100. Sorted by predicted churn probability.")
    st.download_button("Download dashboard customer list", review.to_csv(index=False).encode(),
                       "portfolio_review.csv", "text/csv", key="portfolio_download")
