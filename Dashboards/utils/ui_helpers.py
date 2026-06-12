import streamlit as st


def kpi_card(icon,label,value):

    st.markdown(
        f"""
        <div style="
            background-color:#1E1E1E;
            padding:20px;
            border-radius:12px;
            border:1px solid rgba(255,255,255,0.1);
            text-align:center;
            margin-bottom:10px;
        ">

        <div style="
            font-size:16px;
            color:#B0B0B0;
        ">
            {icon} {label}
        </div>

        <div style="
            font-size:30px;
            font-weight:bold;
            margin-top:10px;
        ">
            {value}
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )