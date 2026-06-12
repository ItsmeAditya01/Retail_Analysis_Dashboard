import streamlit as st
import plotly.express as px

from utils.business_metrics import *
from utils.ui_helpers import *


def render(seg_df, fc_df, tx_df):

    st.title("Business Insights")

    churn = calculate_churn_rate(tx_df)

    repeat = repeat_customer_rate(tx_df)

    aov = average_order_value(tx_df)

    frequent = frequent_customers(tx_df)



    st.subheader("Business KPIs")

    col1, col2, col3 = st.columns(3)

    with col1:
        kpi_card(
            "⚠️",
            "Churn Rate",
            f"{churn}%"
        )

    with col2:
        kpi_card(
            "🔁",
            "Repeat Customers",
            f"{repeat}%"
        )

    with col3:
        kpi_card(
            "💰",
            "Average Order Value",
            f"£{aov:,.2f}"
        )

    st.markdown("---")



    st.subheader("Top Frequent Customers")

    st.dataframe(
        frequent,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Revenue by Segment")

    revenue = (
        seg_df.groupby("Segment")["M"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        revenue,
        x="Segment",
        y="M",
        color="Segment"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )