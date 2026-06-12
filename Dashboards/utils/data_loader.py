import pandas as pd
import streamlit as st
from database.db_config import get_engine


@st.cache_data
def load_data():

    engine=get_engine()

    seg_df=pd.read_sql(
        "SELECT * FROM customer_segments",
        engine
    )

    fc_df=pd.read_sql(
        "SELECT * FROM sales_forecast",
        engine
    )

    tx_df=pd.read_sql(
        "SELECT * FROM sales_transactions",
        engine
    )

    fc_df["date"]=pd.to_datetime(fc_df["date"])
    tx_df["invoice_date"]=pd.to_datetime(
        tx_df["invoice_date"]
    )

    return seg_df,fc_df,tx_df