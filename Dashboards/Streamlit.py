import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os
from database.db_config import get_engine

# CONFIG

st.set_page_config(
    page_title="Retail Intelligence Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
SEGMENT_FILE = os.path.join(BASE_DIR, "data", "exports", "customer_segments_new.csv")
FORECAST_FILE = os.path.join(BASE_DIR, "data", "exports", "new.sales_forecast.csv")

# GLOBAL STYLES
st.markdown("""
<style>

/* ── Page background ── */
.stApp {
    background: linear-gradient(135deg, #16293f 0%,
        #1c3552 40%,
        #204664 75%,
        #1a324f 100%);
    color: #d6e4ff;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(10, 20, 40, 0.75) !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
    backdrop-filter: blur(20px);
}
[data-testid="stSidebar"] .stRadio label {
    color: rgba(200,220,255,0.85) !important;
    font-size: 0.9rem;
    padding: 6px 0;
    transition: color 0.2s;
}
[data-testid="stSidebar"] .stRadio label:hover {
    color: #6eb5ff !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: rgba(200,220,255,0.9) !important;
}

/* ── Top-level block padding ── */
.block-container {
    padding: 2rem 2.5rem 3rem 2.5rem !important;
    max-width: 1400px;
}

/* ── Page titles ── */
h1 {
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.3px;
    color: #ffffff !important;
    margin-bottom: 0.25rem !important;
}
h2 {
    font-size: 1.15rem !important;
    font-weight: 600 !important;
    color: rgba(200,220,255,0.85) !important;
    margin-top: 2rem !important;
    margin-bottom: 0.75rem !important;
}
h3 {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    color: rgba(180,205,255,0.75) !important;
}

/* ── KPI metric cards ── */
.kpi-card {
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, rgba(100,180,255,0.6), rgba(100,255,200,0.3));
    border-radius: 16px 16px 0 0;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.45);
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: rgba(160,195,255,0.65);
    margin-bottom: 0.45rem;
}
.kpi-icon {
    font-size: 1.1rem;
    margin-right: 6px;
    opacity: 0.85;
}
.kpi-value {
    font-size: 1.85rem;
    font-weight: 700;
    color: #ffffff;
    line-height: 1.1;
    letter-spacing: -0.5px;
}

/* ── Glass chart wrapper ── */
div[data-testid="stPlotlyChart"] {
    background: rgba(255, 255, 255, 0.055) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 18px !important;
    padding: 18px !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    box-shadow: 0 8px 40px rgba(0,0,0,0.35) !important;
    transition: box-shadow 0.2s ease !important;
}
div[data-testid="stPlotlyChart"]:hover {
    box-shadow: 0 12px 48px rgba(0,0,0,0.5) !important;
}

/* ── Section divider ── */
.section-divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.07);
    margin: 1.75rem 0 1.25rem;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border-radius: 14px !important;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,0.09) !important;
    backdrop-filter: blur(12px);
}

/* ── Alert / success / warning ── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border-left-width: 4px !important;
}

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 10px !important;
    color: white !important;
}

/* ── Sidebar nav label ── */
.sidebar-brand {
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: rgba(160,195,255,0.45);
    margin-bottom: 0.35rem;
    padding: 0 0.25rem;
}

/* ── Page subtitle ── */
.page-subtitle {
    font-size: 0.88rem;
    color: rgba(160,195,255,0.55);
    margin-top: -0.1rem;
    margin-bottom: 1.5rem;
    font-weight: 400;
}

/* ── Segment stats table ── */
.stats-glass {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px;
    padding: 1rem 1.25rem;
    backdrop-filter: blur(14px);
}

</style>
""", unsafe_allow_html=True)


# PLOTLY THEME HELPER
CHART_COLORS = ["#4da6ff", "#34d9a0", "#f98c6e", "#c47aff", "#ffd166", "#06d6a0"]

def glass_layout(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="rgba(200,220,255,0.85)", family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=12, r=12, t=28, b=12),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="rgba(255,255,255,0.1)",
            borderwidth=1,
            font=dict(size=11, color="rgba(200,220,255,0.75)")
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.05)",
            zeroline=False,
            showline=False,
            tickfont=dict(size=11)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(255,255,255,0.05)",
            zeroline=False,
            showline=False,
            tickfont=dict(size=11)
        ),
        colorway=CHART_COLORS,
    )
    return fig


# LOAD DATA

@st.cache_data
def load_data():

    try:

        engine=get_engine()

        seg=pd.read_sql(
            "SELECT * FROM customer_segments",
            engine
        )

        fc=pd.read_sql(
            "SELECT * FROM sales_forecast",
            engine
        )

        seg=seg.rename(columns={
            "customer_id":"CustomerID",
            "r":"R",
            "f":"F",
            "m":"M",
            "cluster_label":"Cluster_Label",
            "segment":"Segment"
        })

        fc=fc.rename(columns={
            "date":"Date",
            "actual_sales":"Actual_Sales",
            "predicted_sales":"Predicted_Sales"
        })

        st.sidebar.success(
            "Database connected"
        )

    except Exception:

        seg=pd.read_csv(SEGMENT_FILE)

        fc=pd.read_csv(FORECAST_FILE)

        st.sidebar.warning(
            "Using CSV fallback"
        )

    fc["Date"]=pd.to_datetime(
        fc["Date"]
    )

    fc["Actual_Sales"]=pd.to_numeric(
        fc["Actual_Sales"],
        errors="coerce"
    )

    fc["Predicted_Sales"]=pd.to_numeric(
        fc["Predicted_Sales"],
        errors="coerce"
    )

    return seg,fc

# Load datasets
seg_df, fc_df = load_data()

# Add PCA columns
# seg_df = add_pca(seg_df)



# PCA
def add_pca(df):
    features = df[["R", "F", "M"]]
    scaled = StandardScaler().fit_transform(features)
    pca = PCA(n_components=2)
    comps = pca.fit_transform(scaled)
    df["PC1"] = comps[:, 0]
    df["PC2"] = comps[:, 1]
    return df

seg_df = add_pca(seg_df)



# REVENUE LOGIC

historical_df = fc_df[fc_df["Actual_Sales"].notna()].copy()
future_df = fc_df[fc_df["Actual_Sales"].isna()].copy().tail(30)

total_revenue = historical_df["Actual_Sales"].sum()
forecast_30 = future_df["Predicted_Sales"].sum()
avg_daily = historical_df["Actual_Sales"].mean()

# SIDEBAR
with st.sidebar:
    st.markdown('<div class="sidebar-brand">Retail Intelligence</div>', unsafe_allow_html=True)
    st.markdown("## Navigation")
    page = st.radio(
        "",
        ["Overview", "Customer Segmentation", "Sales Forecast", "Business Insights"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(
        '<p style="font-size:0.75rem;color:rgba(160,195,255,0.35);text-align:center;margin-top:auto;">v1.0 · Retail Analytics</p>',
        unsafe_allow_html=True
    )



# KPI CARD HELPER

def kpi_card(icon, label, value):
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label"><span class="kpi-icon">{icon}</span>{label}</div>
        <div class="kpi-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


# PAGE: OVERVIEW

if page == "Overview":

    st.title("Executive Overview")
    st.markdown('<p class="page-subtitle">High-level performance summary and trend analysis</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        kpi_card("👥", "Total Customers", f"{seg_df['CustomerID'].nunique():,}")
    with col2:
        kpi_card("💰", "Total Revenue", f"{total_revenue:,.0f}")
    with col3:
        kpi_card("📊", "Avg Daily Sales", f"{avg_daily:,.0f}")
    with col4:
        kpi_card("📈", "30-Day Forecast", f"{forecast_30:,.0f}")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Sales Trend
    st.markdown("## Sales Trend")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=historical_df["Date"],
        y=historical_df["Actual_Sales"],
        name="Actual Sales",
        line=dict(color="#4da6ff", width=2),
        fill="tozeroy",
        fillcolor="rgba(77,166,255,0.07)"
    ))
    fig.add_trace(go.Scatter(
        x=fc_df["Date"],
        y=fc_df["Predicted_Sales"],
        name="Predicted Sales",
        line=dict(dash="dot", color="#34d9a0", width=2),
        fill="tozeroy",
        fillcolor="rgba(52,217,160,0.05)"
    ))
    forecast_start = future_df["Date"].min()
    fig.add_shape(
        type="line",
        x0=forecast_start, x1=forecast_start,
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color="rgba(255,100,100,0.6)", dash="dash", width=1.5)
    )
    fig.add_annotation(
        x=forecast_start, y=1, xref="x", yref="paper",
        text="Forecast start", showarrow=False,
        font=dict(color="rgba(255,130,130,0.8)", size=11),
        xanchor="left", yanchor="top", xshift=8
    )
    glass_layout(fig, height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Segment Distribution
    st.markdown("## Customer Segment Distribution")

    col_a, col_b = st.columns([1, 1])
    with col_a:
        fig_pie = px.pie(
            seg_df, names="Segment", hole=0.55,
            color_discrete_sequence=CHART_COLORS
        )
        fig_pie.update_traces(
            textfont_color="white",
            marker=dict(line=dict(color="rgba(0,0,0,0.3)", width=2))
        )
        glass_layout(fig_pie, height=340)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        seg_counts = seg_df["Segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        fig_bar = px.bar(
            seg_counts, x="Count", y="Segment", orientation="h",
            color="Segment", color_discrete_sequence=CHART_COLORS
        )
        fig_bar.update_traces(marker_line_width=0)
        glass_layout(fig_bar, height=340)
        fig_bar.update_layout(showlegend=False, yaxis_title="", xaxis_title="Customers")
        st.plotly_chart(fig_bar, use_container_width=True)



# PAGE: CUSTOMER SEGMENTATION

elif page == "Customer Segmentation":

    st.title("Customer Segmentation")
    st.markdown('<p class="page-subtitle">RFM-based cluster analysis and segment deep-dives</p>', unsafe_allow_html=True)

    # ── Cluster scatter
    st.markdown("## Cluster Visualization (PCA)")
    fig_cluster = px.scatter(
        seg_df, x="PC1", y="PC2", color="Segment",
        color_discrete_sequence=CHART_COLORS,
        opacity=0.75,
        hover_data=["CustomerID", "R", "F", "M"] if "CustomerID" in seg_df.columns else ["R", "F", "M"]
    )
    fig_cluster.update_traces(marker=dict(size=6, line=dict(width=0)))
    glass_layout(fig_cluster, height=400)
    st.plotly_chart(fig_cluster, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Segment filter
    st.markdown("## Segment Deep-Dive")
    col_sel, _ = st.columns([1, 2])
    with col_sel:
        segment_filter = st.selectbox("Select Segment", seg_df["Segment"].unique())

    filtered = seg_df[seg_df["Segment"] == segment_filter]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Recency vs Monetary")
        fig_rm = px.scatter(
            filtered, x="R", y="M", color="Segment",
            color_discrete_sequence=CHART_COLORS,
            opacity=0.7
        )
        fig_rm.update_traces(marker=dict(size=7, line=dict(width=0)))
        glass_layout(fig_rm, height=340)
        st.plotly_chart(fig_rm, use_container_width=True)

    with col2:
        st.markdown("### Frequency Distribution")
        fig_hist = px.histogram(
            filtered, x="F", nbins=20,
            color_discrete_sequence=["#4da6ff"]
        )
        fig_hist.update_traces(marker_line_width=0)
        glass_layout(fig_hist, height=340)
        fig_hist.update_layout(xaxis_title="Frequency", yaxis_title="Count", showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Segment stats
    st.markdown("## Segment Statistics (Mean RFM)")
    stats = seg_df.groupby("Segment")[["R", "F", "M"]].mean().round(2)
    st.dataframe(
        stats.style
            .background_gradient(cmap="Blues", subset=["M"])
            .format("{:.2f}"),
        use_container_width=True,
        height=min(250, (len(stats) + 1) * 38)
    )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Customer table
    st.markdown(f"## Customers — {segment_filter}")
    st.dataframe(filtered.head(100), use_container_width=True, height=300)



# PAGE: SALES FORECAST

elif page == "Sales Forecast":

    st.title("Sales Forecast")
    st.markdown('<p class="page-subtitle">Actual vs predicted sales and 30-day forward projection</p>', unsafe_allow_html=True)

    # ── Main forecast chart
    st.markdown("## Actual vs Forecast")
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(
        x=fc_df["Date"],
        y=fc_df["Actual_Sales"],
        name="Actual",
        line=dict(color="#4da6ff", width=2),
        fill="tozeroy",
        fillcolor="rgba(77,166,255,0.07)"
    ))
    fig_fc.add_trace(go.Scatter(
        x=fc_df["Date"],
        y=fc_df["Predicted_Sales"],
        name="Forecast",
        line=dict(color="#34d9a0", width=2, dash="dot"),
        fill="tozeroy",
        fillcolor="rgba(52,217,160,0.05)"
    ))
    glass_layout(fig_fc, height=400)
    st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Predicted Sales by Customer Segment
    st.markdown("## 30-Day Forecast by Customer Segment")
    st.markdown('<p class="page-subtitle" style="margin-top:-1rem;">Proportionally allocated from each segment\'s historical revenue share</p>', unsafe_allow_html=True)

    # Compute each segment's share of total revenue from RFM data
    if "M_actual" not in seg_df.columns:
        seg_df["M_actual"] = np.exp(seg_df["M"])

    seg_revenue_share = (
        seg_df.groupby("Segment")["M_actual"].sum()
        / seg_df["M_actual"].sum()
    )

    # Allocate future predicted sales across segments
    seg_forecast_rows = []
    for seg_name, share in seg_revenue_share.items():
        temp = future_df[["Date", "Predicted_Sales"]].copy()
        temp["Segment"]            = seg_name
        temp["Predicted_Sales"]    = temp["Predicted_Sales"] * share
        seg_forecast_rows.append(temp)
    seg_forecast_df = pd.concat(seg_forecast_rows, ignore_index=True)

    col_sf1, col_sf2 = st.columns([3, 2])

    with col_sf1:
        fig_seg_fc = px.line(
            seg_forecast_df, x="Date", y="Predicted_Sales", color="Segment",
            color_discrete_sequence=CHART_COLORS,
            markers=True
        )
        fig_seg_fc.update_traces(marker=dict(size=4), line=dict(width=2))
        glass_layout(fig_seg_fc, height=360)
        fig_seg_fc.update_layout(
            xaxis_title="", yaxis_title="Predicted Sales (£)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_seg_fc, use_container_width=True)

    with col_sf2:
        # Summary table: total 30-day forecast per segment
        seg_fc_summary = (
            seg_forecast_df.groupby("Segment")["Predicted_Sales"]
            .sum()
            .reset_index()
            .rename(columns={"Predicted_Sales": "30-Day Forecast (£)"})
            .sort_values("30-Day Forecast (£)", ascending=False)
        )
        seg_fc_summary["Share (%)"] = (
            seg_fc_summary["30-Day Forecast (£)"] / seg_fc_summary["30-Day Forecast (£)"].sum() * 100
        ).round(1)
        seg_fc_summary["30-Day Forecast (£)"] = seg_fc_summary["30-Day Forecast (£)"].round(2)

        fig_seg_bar = px.bar(
            seg_fc_summary, x="30-Day Forecast (£)", y="Segment",
            orientation="h", color="Segment",
            color_discrete_sequence=CHART_COLORS,
            text=seg_fc_summary["Share (%)"].apply(lambda v: f"{v:.1f}%")
        )
        fig_seg_bar.update_traces(marker_line_width=0, textposition="inside",
                                   textfont_color="white")
        glass_layout(fig_seg_bar, height=360)
        fig_seg_bar.update_layout(showlegend=False, xaxis_title="Forecast (£)", yaxis_title="")
        st.plotly_chart(fig_seg_bar, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)



    # ── Future table
    st.markdown("## Next 30 Days Projection")
    st.dataframe(
        future_df[["Date", "Predicted_Sales"]].rename(columns={"Predicted_Sales": "Forecast"}).reset_index(drop=True),
        use_container_width=True,
        height=300
    )



# PAGE: BUSINESS INSIGHTS

elif page == "Business Insights":

    st.title("Business Insights")
    st.markdown('<p class="page-subtitle">Revenue breakdown and strategic indicators</p>', unsafe_allow_html=True)

    # ── Derived metrics (F and M are log-transformed)
    seg_df["F_actual"] = np.exp(seg_df["F"]).round().astype(int)
    seg_df["M_actual"] = np.exp(seg_df["M"])

    total_customers  = seg_df["CustomerID"].nunique()
    churn_risk_count = (seg_df["R"] > 180).sum()
    churn_risk_pct   = churn_risk_count / total_customers * 100
    active_pct       = 100 - churn_risk_pct
    aov              = seg_df["M_actual"].sum() / seg_df["F_actual"].sum()
    top20_rev_share  = (
        seg_df[seg_df["M_actual"] >= seg_df["M_actual"].quantile(0.80)]["M_actual"].sum()
        / seg_df["M_actual"].sum() * 100
    )

    # ── KPI Row
    col_k1, col_k2, col_k3, col_k4 = st.columns(4)
    with col_k1:
        kpi_card("🛒", "Avg Order Value (AOV)", f"£{aov:,.2f}")
    with col_k2:
        kpi_card("⚠️", "Churn Risk (R > 180d)", f"{churn_risk_pct:.1f}%")
    with col_k3:
        kpi_card("✅", "Active Customers", f"{active_pct:.1f}%")
    with col_k4:
        kpi_card("🏆", "Top 20% Revenue Share", f"{top20_rev_share:.1f}%")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    seg_counts = seg_df["Segment"].value_counts(normalize=True) * 100
    revenue_by_segment = seg_df.groupby("Segment")["M_actual"].sum()
    top_segment = revenue_by_segment.idxmax()

    # ── Alerts
    col_a1, col_a2 = st.columns(2)
    with col_a1:
        if forecast_30 > total_revenue / 12:
            st.success("📈 Growth expected next month")
        else:
            st.warning("⚠️ Possible slowdown in sales")
    with col_a2:
        if seg_counts.get("Low Value", 0) > 30:
            st.warning(f"⚠️ High low-value customer share ({seg_counts.get('Low Value', 0):.1f}%)")
        else:
            st.success(f"✅ Top revenue segment: {top_segment}")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Revenue by Segment
    st.markdown("## Revenue by Segment")
    rev_df = revenue_by_segment.reset_index()
    rev_df.columns = ["Segment", "Revenue"]

    col1, col2 = st.columns([3, 2])
    with col1:
        fig_rev = px.bar(
            rev_df, x="Segment", y="Revenue",
            color="Segment", color_discrete_sequence=CHART_COLORS
        )
        fig_rev.update_traces(marker_line_width=0)
        glass_layout(fig_rev, height=360)
        fig_rev.update_layout(showlegend=False, xaxis_title="", yaxis_title="Total Revenue (£)")
        st.plotly_chart(fig_rev, use_container_width=True)

    with col2:
        fig_rev_pie = px.pie(
            rev_df, names="Segment", values="Revenue",
            hole=0.55, color_discrete_sequence=CHART_COLORS
        )
        fig_rev_pie.update_traces(
            textfont_color="white",
            marker=dict(line=dict(color="rgba(0,0,0,0.3)", width=2))
        )
        glass_layout(fig_rev_pie, height=360)
        st.plotly_chart(fig_rev_pie, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── AOV & Churn Risk by Segment
    st.markdown("## Segment Deep-Dive: AOV & Churn Risk")

    seg_detail = seg_df.groupby("Segment").apply(lambda x: pd.Series({
        "AOV (£)":            round(x["M_actual"].sum() / x["F_actual"].sum(), 2),
        "Avg Orders":         round(x["F_actual"].mean(), 1),
        "Churn Risk (R>180)": int((x["R"] > 180).sum()),
        "Churn Risk %":       round((x["R"] > 180).sum() / len(x) * 100, 1),
        "Avg Revenue (£)":    round(x["M_actual"].mean(), 2),
    })).reset_index()

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        fig_aov = px.bar(
            seg_detail, x="Segment", y="AOV (£)",
            color="Segment", color_discrete_sequence=CHART_COLORS,
            text=seg_detail["AOV (£)"].apply(lambda v: f"£{v:,.0f}")
        )
        fig_aov.update_traces(marker_line_width=0, textposition="outside",
                              textfont_color="rgba(200,220,255,0.85)")
        glass_layout(fig_aov, height=320)
        fig_aov.update_layout(showlegend=False, xaxis_title="", yaxis_title="AOV (£)",
                              title=dict(text="Average Order Value", font=dict(size=13)))
        st.plotly_chart(fig_aov, use_container_width=True)

    with col_d2:
        fig_churn = px.bar(
            seg_detail, x="Segment", y="Churn Risk %",
            color="Segment", color_discrete_sequence=["#34d9a0", "#f98c6e", "#4da6ff"],
            text=seg_detail["Churn Risk %"].apply(lambda v: f"{v:.1f}%")
        )
        fig_churn.update_traces(marker_line_width=0, textposition="outside",
                                textfont_color="rgba(200,220,255,0.85)")
        glass_layout(fig_churn, height=320)
        fig_churn.update_layout(showlegend=False, xaxis_title="", yaxis_title="Churn Risk (%)",
                                title=dict(text="Churn Risk by Segment (R > 180 days)", font=dict(size=13)))
        st.plotly_chart(fig_churn, use_container_width=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Segment Share Table
    st.markdown("## Segment Share")
    seg_share_df = seg_counts.reset_index()
    seg_share_df.columns = ["Segment", "Share (%)"]
    seg_share_df["Share (%)"] = seg_share_df["Share (%)"].round(2)
    st.dataframe(seg_share_df, use_container_width=True, hide_index=True)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Top 10 Customers by Revenue
    st.markdown("## Top 10 Customers by Revenue")
    top_customers = (
        seg_df.nlargest(10, "M_actual")[["CustomerID", "Segment", "R", "F_actual", "M_actual"]]
        .copy()
        .rename(columns={
            "CustomerID": "Customer ID",
            "R":          "Recency (days)",
            "F_actual":   "Total Orders",
            "M_actual":   "Total Revenue (£)",
        })
    )
    top_customers["Total Revenue (£)"] = top_customers["Total Revenue (£)"].round(2)
    st.dataframe(top_customers.reset_index(drop=True), use_container_width=True, hide_index=True)