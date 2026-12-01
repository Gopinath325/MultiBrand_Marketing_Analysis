import os
import json
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Multi-Brand Marketing Analytics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Multi-Brand Marketing Campaign Analysis")
st.caption("Nykaa | Purplle | Tira")

DATA = "data/processed/combined_cleaned_campaign_data.csv"
METRICS = "reports/project_metrics.json"

if not os.path.exists(DATA):
    st.error("Please run the project pipeline first.")
    st.stop()

df = pd.read_csv(DATA)

if os.path.exists(METRICS):
    with open(METRICS) as f:
        metrics = json.load(f)
else:
    metrics = {}

st.sidebar.header("Dashboard Filters")

brands = st.sidebar.multiselect(
    "Select Brand",
    options=sorted(df["brand"].dropna().unique()),
    default=sorted(df["brand"].dropna().unique())
)

filtered = df[df["brand"].isin(brands)].copy()

c1, c2, c3 = st.columns(3)

c1.metric("Total Campaign Records", f"{len(filtered):,}")
c2.metric("Total Features", len(df.columns))
c3.metric("Brands Selected", len(brands))

st.divider()

st.subheader("Brand-wise Campaign Comparison")

brand_counts = filtered.groupby("brand").size().reset_index(name="Campaigns")

fig = px.bar(
    brand_counts,
    x="brand",
    y="Campaigns",
    color="brand",
    title="Campaign Records by Brand",
    text="Campaigns"
)

st.plotly_chart(fig, use_container_width=True)

numeric_cols = filtered.select_dtypes(include="number").columns.tolist()

if numeric_cols:
    st.subheader("Numerical Analysis")

    selected_metric = st.selectbox(
        "Select a numerical metric",
        numeric_cols
    )

    metric_data = (
        filtered.groupby("brand")[selected_metric]
        .mean()
        .reset_index()
    )

    fig2 = px.bar(
        metric_data,
        x="brand",
        y=selected_metric,
        color="brand",
        title=f"Average {selected_metric} by Brand",
        text_auto=".2f"
    )

    st.plotly_chart(fig2, use_container_width=True)

    if len(numeric_cols) >= 2:
        st.subheader("Correlation Analysis")

        corr = filtered[numeric_cols].corr()

        fig3 = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Feature Correlation Heatmap"
        )

        st.plotly_chart(fig3, use_container_width=True)

st.subheader("Machine Learning Model Evaluation")

if metrics.get("model_status") == "Successfully trained":
    st.success("Model trained successfully")

    st.write("Prediction Target:", metrics.get("target"))
    st.write("Task:", metrics.get("task"))

    if metrics.get("task") == "Regression":
        a, b, c = st.columns(3)
        a.metric("MAE", metrics.get("mae"))
        b.metric("RMSE", metrics.get("rmse"))
        c.metric("R² Score", metrics.get("r2_score"))
    else:
        a, b = st.columns(2)
        a.metric("Accuracy", metrics.get("accuracy"))
        b.metric("F1 Score", metrics.get("f1_score"))

else:
    st.warning(metrics.get("model_status", "Model not trained"))

st.subheader("Campaign Dataset")
st.dataframe(filtered, use_container_width=True)

st.download_button(
    "Download Processed Dataset",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="campaign_analysis.csv",
    mime="text/csv"
)

st.caption("Multi-Brand Marketing Campaign Performance Analysis | Python, ML & Streamlit")
