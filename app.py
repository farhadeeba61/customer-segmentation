import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Customer Intelligence | Segmentation", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_customer_segmentation_model.pkl"
SCALER_PATH = BASE_DIR / "customer_segmentation_scaler.pkl"

SEGMENTS = {
    0: {"name": "Budget Browsers", "tagline": "Price-conscious customers with lower purchase activity", "color": "#3B82F6", "strategy": "Promote affordable products, entry-level bundles, limited-time discounts and clear value offers."},
    1: {"name": "Family Value Seekers", "tagline": "Households with children and value-focused spending", "color": "#8B5CF6", "strategy": "Promote family bundles, multi-buy offers, practical products and value-for-money packages."},
    2: {"name": "Premium High-Value Buyers", "tagline": "Highest average income, spending and purchase activity", "color": "#10B981", "strategy": "Offer premium collections, early access, personalized recommendations and loyalty rewards."},
    3: {"name": "Regular High-Spending Buyers", "tagline": "Higher spending with frequent purchasing behaviour", "color": "#F59E0B", "strategy": "Encourage repeat purchases through replenishment reminders, tailored recommendations and loyalty benefits."}
}

# Actual training-set cluster profiles from the same K-Means pipeline.
PROFILE_ROWS = [
    {"Cluster": 0, "Segment": "Budget Browsers", "Customers": 602, "Avg Income": 30354.17, "Avg Spending": 123.22, "Avg Purchases": 6.37, "Website Visits": 6.92},
    {"Cluster": 1, "Segment": "Family Value Seekers", "Customers": 483, "Avg Income": 41364.91, "Avg Spending": 142.95, "Avg Purchases": 6.89, "Website Visits": 6.36},
    {"Cluster": 2, "Segment": "Premium High-Value Buyers", "Customers": 523, "Avg Income": 77943.36, "Avg Spending": 1375.82, "Avg Purchases": 19.09, "Website Visits": 2.65},
    {"Cluster": 3, "Segment": "Regular High-Spending Buyers", "Customers": 632, "Avg Income": 60120.62, "Avg Spending": 781.99, "Avg Purchases": 17.31, "Website Visits": 5.20},
]
profiles = pd.DataFrame(PROFILE_ROWS)

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError("Model/scaler files are missing. Keep both .pkl files in the same folder as app.py.")
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

try:
    model, scaler = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

st.markdown("""<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(115deg,#101B36 0%,#263D70 55%,#315A8C 100%); color: white; margin-bottom: 1.2rem;}
.hero h1 {color:white; margin:0; font-size:2rem;} .hero p {color:#DCE7F7; margin:.45rem 0 0 0;}
.metric-card {padding:1rem 1.1rem; border:1px solid rgba(128,128,128,.22); border-radius:14px; background:rgba(128,128,128,.045);}
.result-card {padding:1.4rem; border-radius:16px; border:1px solid rgba(16,185,129,.35); background:rgba(16,185,129,.07);}
.small-muted {color: #8B95A7; font-size:.88rem;}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 📊 Customer IQ")
    st.caption("Customer segmentation platform")
    page = st.radio("NAVIGATION", ["Overview", "Predict Segment", "Segment Analysis", "About Project"], label_visibility="visible")
    st.divider()
    st.caption("MODEL")
    st.markdown("**K-Means · 4 segments**")
    st.caption("Trained on customer demographics and purchasing behaviour")

if page == "Overview":
    st.markdown('<div class="hero"><h1>Customer Intelligence Dashboard</h1><p>Understand customer behaviour, discover segments and make smarter marketing decisions.</p></div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col, value, label in [(c1,"2,240","Customers analysed"),(c2,"4","Customer segments"),(c3,"8","Model features"),(c4,"K-Means","Prediction model")]:
        with col: st.markdown(f'<div class="metric-card"><div class="small-muted">{label}</div><h2 style="margin:.25rem 0 0 0">{value}</h2></div>',unsafe_allow_html=True)
    st.subheader("Customer segment distribution")
    left,right=st.columns([1.25,1])
    with left:
        chart=profiles.set_index("Segment")["Customers"]
        st.bar_chart(chart, use_container_width=True)
    with right:
        st.dataframe(profiles[["Cluster","Segment","Customers"]], hide_index=True, use_container_width=True)
    st.subheader("Explore the four segments")
    cols=st.columns(2)
    for i,row in profiles.iterrows():
        with cols[i%2]:
            info=SEGMENTS[int(row.Cluster)]
            st.markdown(f'<div class="metric-card"><div class="small-muted">CLUSTER {int(row.Cluster)}</div><h3 style="margin:.3rem 0">{info["name"]}</h3><p>{info["tagline"]}</p><b>{int(row.Customers):,} customers</b></div>',unsafe_allow_html=True)

elif page == "Predict Segment":
    st.markdown('<div class="hero"><h1>Predict a Customer Segment</h1><p>Enter customer details to identify the closest learned K-Means segment.</p></div>', unsafe_allow_html=True)
    st.info("Enter the customer's information below. Use the same units and definitions as the original marketing campaign dataset.")
    with st.form("customer_form"):
        a,b=st.columns(2)
        with a:
            age=st.number_input("Age (years)",min_value=18,max_value=100,value=40,step=1)
            income=st.number_input("Annual income (dataset units)",min_value=0,value=50000,step=1000)
            recency=st.number_input("Days since last purchase (Recency)",min_value=0,max_value=100,value=30,step=1)
            kidhome=st.number_input("Children at home (Kidhome)",min_value=0,max_value=5,value=0,step=1)
        with b:
            teenhome=st.number_input("Teenagers at home (Teenhome)",min_value=0,max_value=5,value=0,step=1)
            total_spending=st.number_input("Total product spending",min_value=0,value=500,step=50)
            total_purchases=st.number_input("Total purchases across channels",min_value=0,value=10,step=1)
            web_visits=st.number_input("Website visits per month",min_value=0,max_value=30,value=5,step=1)
        submitted=st.form_submit_button("✨ Predict Customer Segment", type="primary", use_container_width=True)
    if submitted:
        # Must match the training notebook's feature order exactly.
        input_df=pd.DataFrame([[age,income,recency,kidhome,teenhome,total_spending,total_purchases,web_visits]],columns=["Age","Income","Recency","Kidhome","Teenhome","Total_Spending","Total_Purchases","NumWebVisitsMonth"])
        scaled=scaler.transform(input_df)
        cluster=int(model.predict(scaled)[0])
        info=SEGMENTS[cluster]
        st.markdown("---")
        st.markdown(f'<div class="result-card"><div class="small-muted">PREDICTED CUSTOMER SEGMENT · CLUSTER {cluster}</div><h2 style="margin:.35rem 0;color:{info["color"]}">{info["name"]}</h2><p>{info["tagline"]}</p><b>Suggested business action</b><p>{info["strategy"]}</p></div>',unsafe_allow_html=True)
        st.caption("The segment name is a business interpretation of the average training-cluster profile. K-Means predicts the numeric cluster; the app maps that ID to its descriptive name.")

elif page == "Segment Analysis":
    st.markdown('<div class="hero"><h1>Segment Analysis</h1><p>Compare the average characteristics of the four customer groups.</p></div>', unsafe_allow_html=True)
    st.dataframe(profiles,hide_index=True,use_container_width=True)
    st.caption("Income and spending values use the units recorded in the source dataset. Values are averages from the training data, not guarantees about every customer in a segment.")
    metric=st.selectbox("Compare segments by",["Avg Income","Avg Spending","Avg Purchases","Website Visits","Customers"])
    st.bar_chart(profiles.set_index("Segment")[metric],use_container_width=True)
    for _,row in profiles.iterrows():
        cluster=int(row.Cluster); info=SEGMENTS[cluster]
        with st.expander(f"Cluster {cluster} · {info['name']}"):
            st.write(info["tagline"])
            st.write("**Marketing recommendation:**",info["strategy"])

else:
    st.markdown('<div class="hero"><h1>About This Project</h1><p>Unsupervised learning for customer profiling and marketing insight.</p></div>', unsafe_allow_html=True)
    st.subheader("Project objective")
    st.write("Group customers with similar demographic and purchasing characteristics so a business can understand its customer base and plan more relevant marketing actions.")
    st.subheader("Features used by the K-Means model")
    st.write("Age, Income, Recency, Kidhome, Teenhome, Total_Spending, Total_Purchases and NumWebVisitsMonth.")
    st.subheader("Algorithms explored in the notebook")
    st.write("K-Means, Hierarchical clustering (dendrogram), DBSCAN and Agglomerative clustering. Agglomerative clustering is a type of hierarchical clustering.")
    st.warning("The live prediction page uses K-Means because it supports assigning a new customer to a learned cluster with predict(). DBSCAN and AgglomerativeClustering do not provide the same standard predict() workflow.")

st.divider()
st.caption("Customer Intelligence · Unsupervised Learning Project")
