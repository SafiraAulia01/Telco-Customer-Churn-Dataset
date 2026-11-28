
import streamlit as st


def apply_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --red: #A71945;
        --dark: #74102E;
        --pink: #F2A0BA;
        --soft: #FCE8EF;
        --white: #FFF9FB;
        --ink: #351522;
    }

    .stApp {
        background:
            radial-gradient(circle at 90% 5%, #F9DCE6 0%, transparent 28%),
            radial-gradient(circle at 5% 75%, #FCE6ED 0%, transparent 30%),
            #FFF9FB;
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #74102E, #A71945 65%, #D64C7C);
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        font-weight: 600;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #94183F !important;
        letter-spacing: -0.6px;
    }

    h1 {
        font-size: 2.4rem !important;
        font-weight: 700 !important;
    }

    p, label {
        color: #513342;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 20px;
        border: 1px solid #F1D3DE;
        border-radius: 18px;
        box-shadow: 0 5px 18px rgba(126,22,57,.06);
        transition: .25s ease;
    }

    [data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 24px rgba(126,22,57,.13);
    }

    [data-testid="stMetricLabel"] {
        color: #98546F !important;
        font-weight: 700 !important;
    }

    [data-testid="stMetricValue"] {
        color: #A71945 !important;
        font-family: 'Space Grotesk', sans-serif;
    }

    [data-testid="stTabs"] button {
        font-weight: 700;
    }

    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #A71945 !important;
        border-bottom: 3px solid #D83D73 !important;
    }

    div.stButton > button {
        background: #A71945;
        color: #FFFFFF;
        border: none;
        border-radius: 11px;
        font-weight: 700;
        transition: .2s ease;
    }

    div.stButton > button:hover {
        background: #74102E;
        color: #FFFFFF;
        transform: translateY(-2px);
    }

    [data-testid="stPlotlyChart"] {
        background: #FFFFFF;
        border: 1px solid #F1D3DE;
        border-radius: 16px;
        padding: 8px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #F1D3DE;
        border-radius: 14px;
        overflow: hidden;
    }

    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
        border-radius: 10px;
        border-color: #E8C2D0;
    }

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(115deg, #74102E, #A71945 60%, #D94F82);
        border-radius: 23px;
        padding: 32px;
        color: white;
        margin-bottom: 25px;
        min-height: 180px;
        box-shadow: 0 10px 25px rgba(126,22,57,.12);
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 36px !important;
        margin: 10px 0;
        max-width: 75%;
    }

    .hero p {
        color: #FFE4ED !important;
        margin-bottom: 0;
        max-width: 70%;
        font-size: 14px;
    }

    .hero .eyebrow {
        font-size: 10px;
        letter-spacing: 2px;
        font-weight: 800;
        color: #FFB9D0;
    }

    .signal-art {
        position: absolute;
        right: 35px;
        top: 35px;
        width: 125px;
        height: 100px;
    }

    .signal-art span {
        position: absolute;
        border: 3px solid #FFB9D0;
        border-bottom-color: transparent;
        border-left-color: transparent;
        border-radius: 50%;
        transform: rotate(-45deg);
        animation: pulse 2s infinite ease-in-out;
    }

    .signal-art span:nth-child(1) {
        width: 35px;
        height: 35px;
        right: 40px;
        top: 35px;
    }

    .signal-art span:nth-child(2) {
        width: 65px;
        height: 65px;
        right: 25px;
        top: 20px;
        animation-delay: .25s;
    }

    .signal-art span:nth-child(3) {
        width: 95px;
        height: 95px;
        right: 10px;
        top: 5px;
        animation-delay: .5s;
    }

    @keyframes pulse {
        0%, 100% { opacity: .3; }
        50% { opacity: 1; }
    }

    .section-tag {
        display: inline-block;
        background: #F9D8E4;
        color: #94183F;
        border-radius: 7px;
        padding: 5px 10px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 8px;
    }

    .info-card {
        background: white;
        border: 1px solid #F1D3DE;
        border-radius: 16px;
        padding: 18px;
        min-height: 110px;
        transition: .25s ease;
    }

    .info-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 20px rgba(126,22,57,.1);
    }

    .info-card .card-label {
        color: #98546F;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1px;
    }

    .info-card .card-value {
        color: #A71945;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 25px;
        font-weight: 700;
        margin-top: 8px;
    }

    .info-card .card-note {
        color: #987888;
        font-size: 11px;
        margin-top: 3px;
    }

    .stProgress > div > div > div {
        background: #D83D73;
    }

    hr {
        border-color: #F1D3DE;
    }

    @media (max-width: 700px) {
        .hero {
            padding: 23px;
        }

        .hero h1 {
            font-size: 27px !important;
            max-width: 100%;
        }

        .hero p {
            max-width: 100%;
        }

        .signal-art {
            opacity: .25;
            right: 0;
        }
    }
    </style>
    """, unsafe_allow_html=True)


def hero(title, subtitle, label="TELCO CUSTOMER ANALYTICS"):
    st.markdown(f"""
    <div class="hero">
        <div class="eyebrow">{label}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
        <div class="signal-art">
            <span></span>
            <span></span>
            <span></span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def section_tag(label):
    st.markdown(
        f'<div class="section-tag">{label}</div>',
        unsafe_allow_html=True
    )


def info_card(label, value, note=""):
    st.markdown(f"""
    <div class="info-card">
        <div class="card-label">{label}</div>
        <div class="card-value">{value}</div>
        <div class="card-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)
