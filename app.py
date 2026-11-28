
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
sys.path[:] = [_ROOT] + [p for p in sys.path if p != _ROOT]

"""Halaman utama dashboard Telco Customer Churn."""

import streamlit as st

from src.app_utils import require_data
from src.data import ADDON_COLS, TARGET
from src.theme import apply_theme, hero, section_tag


# PAGE CONFIG
st.set_page_config(
    page_title="Signal Lab | Telco Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# APPLY THEME
apply_theme()

# LOAD DATA
df = require_data()

churn = df[TARGET] == "Yes"

total_customers = len(df)
churn_count = int(churn.sum())
retained_count = total_customers - churn_count
churn_rate = churn.mean() * 100 if total_customers else 0

avg_tenure = df["tenure"].mean()
avg_monthly = df["MonthlyCharges"].mean()
risk_revenue = df.loc[churn, "MonthlyCharges"].sum()


# SIDEBAR
with st.sidebar:
    st.markdown(
        """
        <div style="
            padding: 12px 0 20px 0;
            border-bottom: 1px solid rgba(255,255,255,.25);
            margin-bottom: 20px;
        ">
            <div style="
                font-size: 27px;
                font-weight: 800;
                letter-spacing: 1px;
            ">SIGNAL LAB</div>
            <div style="
                font-size: 10px;
                letter-spacing: 2px;
                opacity: .8;
            ">TELCO CUSTOMER ANALYTICS</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### YOUR WORKSPACE")
    st.caption("Select a page from the navigation above.")

    st.markdown("---")

    st.markdown("### PROJECT INFO")
    st.markdown("📡 **Dataset**")
    st.caption("IBM Telco Customer Churn")

    st.markdown("📊 **Analysis**")
    st.caption("Exploration, prediction and segmentation")

    st.markdown("🧠 **Methods**")
    st.caption("Statistics and machine learning")

    st.markdown("---")

    st.markdown(
        """
        <div style="
            background: rgba(255,255,255,.12);
            border-radius: 12px;
            padding: 14px;
            font-size: 12px;
            line-height: 1.7;
        ">
            <b>DATA CONNECTION</b><br>
            <span style="color:#FFD5E3;">●</span>
            Dataset successfully loaded
            <br><br>
            <b>SIGNAL STATUS</b><br>
            Customer analytics ready
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("")
    st.caption("SIGNAL LAB | 2026")


# MAIN HERO
hero(
    "Your Network, Decoded.",
    "Get to know your customers, explore their behavior, and uncover the patterns behind customer churn.",
    "WELCOME TO SIGNAL LAB  /  CUSTOMER INTELLIGENCE"
)

# INTRODUCTION
section_tag("DASHBOARD OVERVIEW")

st.markdown("### A snapshot of your customer network")
st.caption(
    "An overview of customer activity, retention, and potential revenue at risk."
)

# METRIC CARDS
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

with c2:
    st.metric(
        "Churn Rate",
        f"{churn_rate:.1f}%"
    )

with c3:
    st.metric(
        "Average Tenure",
        f"{avg_tenure:.1f} months"
    )

with c4:
    st.metric(
        "Monthly Charges",
        f"${avg_monthly:.2f}"
    )

with c5:
    st.metric(
        "Revenue at Risk",
        f"${risk_revenue:,.0f}",
        help="Total monthly charges from customers who churned."
    )

st.markdown("")

# CUSTOMER STATUS
section_tag("CUSTOMER CONNECTION STATUS")

st.markdown("### Who is staying and who is leaving?")

left, right = st.columns([1.15, 1])

with left:
    status_data = {
        "Customer Status": ["Retained", "Churned"],
        "Number of Customers": [retained_count, churn_count]
    }

    import pandas as pd

    status_df = pd.DataFrame(status_data)

    st.bar_chart(
        status_df,
        x="Customer Status",
        y="Number of Customers",
        color="#D94F82",
        use_container_width=True
    )

with right:
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg,#8D173B,#BC2D61);
            border-radius: 18px;
            padding: 22px;
            color: white;
            margin-bottom: 12px;
        ">
            <div style="
                font-size: 11px;
                letter-spacing: 1.5px;
                color: #FFD5E3;
                font-weight: 700;
            ">CUSTOMERS RETAINED</div>
            <div style="
                font-size: 35px;
                font-weight: 800;
                margin: 8px 0;
            ">{retained_count:,}</div>
            <div style="font-size: 13px;color:#FFE7EF;">
                {100 - churn_rate:.1f}% of the customer base
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="
            background: #F5C3D4;
            border-radius: 18px;
            padding: 22px;
            color: #74102E;
        ">
            <div style="
                font-size: 11px;
                letter-spacing: 1.5px;
                font-weight: 700;
            ">CUSTOMERS CHURNED</div>
            <div style="
                font-size: 35px;
                font-weight: 800;
                margin: 8px 0;
            ">{churn_count:,}</div>
            <div style="font-size: 13px;">
                {churn_rate:.1f}% of the customer base
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("")

# DASHBOARD CONTENT
section_tag("EXPLORE THE PLATFORM")

st.markdown("### Everything in one place")
st.caption(
    "Navigate through the analysis to understand customer behavior from different perspectives."
)

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        """
        <div class="info-card">
            <div class="card-label">01 / DATA EXPLORATION</div>
            <div class="card-value">Explore the Data</div>
            <div class="card-note">
                Churn distribution, categorical and numerical analysis,
                correlation, and interactive filters.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("")

    st.markdown(
        """
        <div class="info-card">
            <div class="card-label">02 / MODEL EVALUATION</div>
            <div class="card-value">Test the Models</div>
            <div class="card-note">
                Compare machine learning algorithms, ROC curves,
                confusion matrices, and feature importance.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("")

    st.markdown(
        """
        <div class="info-card">
            <div class="card-label">03 / CUSTOMER PREDICTION</div>
            <div class="card-value">Predict Churn</div>
            <div class="card-note">
                Predict the churn probability of an individual customer
                or multiple customers through CSV upload.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        """
        <div class="info-card">
            <div class="card-label">04 / CUSTOMER SEGMENTATION</div>
            <div class="card-value">Find Customer Groups</div>
            <div class="card-note">
                Explore K-Means, K-Medoids, K-Medians, K-Modes,
                K-Prototypes, and customer segment profiles.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("")

    st.markdown(
        """
        <div class="info-card">
            <div class="card-label">05 / BUSINESS INSIGHTS</div>
            <div class="card-value">Discover the Insights</div>
            <div class="card-note">
                Review the main findings and business recommendations
                based on the analysis.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("")

# ANALYSIS WORKFLOW
section_tag("BEHIND THE ANALYSIS")

st.markdown("### How the analysis works")

workflow = [
    ("01", "Data Cleaning", "Convert TotalCharges into numeric format and remove 11 customers with zero tenure."),
    ("02", "Feature Engineering", "Create NumAddons to represent the number of additional services used by each customer."),
    ("03", "Churn Prediction", "Use preprocessing pipelines, stratified 80:20 splitting, and five fold cross validation."),
    ("04", "Customer Segmentation", "Compare five clustering algorithms to identify different customer profiles.")
]

for number, title, description in workflow:
    st.markdown(
        f"""
        <div style="
            display:flex;
            gap:16px;
            align-items:flex-start;
            background:white;
            border:1px solid #F1D3DE;
            border-radius:14px;
            padding:16px;
            margin-bottom:10px;
        ">
            <div style="
                background:#F9D8E4;
                color:#94183F;
                min-width:42px;
                height:42px;
                border-radius:12px;
                display:flex;
                align-items:center;
                justify-content:center;
                font-weight:800;
            ">{number}</div>
            <div>
                <div style="
                    color:#94183F;
                    font-weight:800;
                    font-size:15px;
                ">{title}</div>
                <div style="
                    color:#765968;
                    font-size:13px;
                    margin-top:5px;
                    line-height:1.6;
                ">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# DATA DICTIONARY
with st.expander("📖 Explore the data dictionary"):
    st.markdown(
        f"""
        **Customer information**

        • `tenure`: Length of customer subscription in months.

        • `MonthlyCharges`: Monthly service charges.

        • `TotalCharges`: Total charges accumulated by the customer.

        • `Contract`: Contract type, including Month-to-month, One year, and Two year.

        • `PaymentMethod`: Customer payment method.

        **Service information**

        • `InternetService`: DSL, Fiber optic, or No internet service.

        • `{', '.join(ADDON_COLS)}`: Additional services subscribed to by customers.

        **Customer profile**

        • `SeniorCitizen`, `Partner`, `Dependents`, and `gender`: Customer characteristics.

        • `PaperlessBilling`: Whether the customer uses paperless billing.

        **Engineered feature**

        • `NumAddons`: Number of additional services marked as Yes.

        **Target variable**

        • `{TARGET}`: Indicates whether a customer has churned.
        """
    )

# DATA PREVIEW
with st.expander("🔎 Preview the cleaned dataset"):
    st.caption(
        f"Showing up to 100 rows from {total_customers:,} cleaned customer records."
    )
    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download cleaned dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="telco_customer_churn_cleaned.csv",
        mime="text/csv"
    )

# FOOTER
st.markdown(
    """
    <div style="
        margin-top:35px;
        padding:20px 0;
        border-top:1px solid #F1D3DE;
        text-align:center;
        color:#A16B80;
        font-size:11px;
        letter-spacing:1px;
    ">
        SIGNAL LAB  |  TELCO CUSTOMER ANALYTICS  |  2026
        <br>
        Turning customer data into meaningful insights.
    </div>
    """,
    unsafe_allow_html=True
)
