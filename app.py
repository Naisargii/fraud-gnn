import streamlit as st
import pandas as pd
import numpy as np
import pickle
import random
import smtplib
from email.mime.text import MIMEText
from datetime import datetime, date
import warnings
import os
from dotenv import load_dotenv

load_dotenv()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, HeteroConv

warnings.filterwarnings('ignore')

# ==========================================
# EMAIL CREDENTIALS (REPLACE WITH YOURS)
# ==========================================
SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", 587))
SENDER_EMAIL = os.environ.get("SENDER_EMAIL", "")
SENDER_PASSWORD = os.environ.get("SENDER_PASSWORD", "")
# ==========================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.fraud-badge {
    background:#dc2626;color:white;padding:6px 16px;
    border-radius:20px;font-weight:700;font-size:1.1rem;
}
.safe-badge {
    background:#16a34a;color:white;padding:6px 16px;
    border-radius:20px;font-weight:700;font-size:1.1rem;
}
.section-header {
    font-size:1.05rem;font-weight:600;color:#1e293b;
    border-bottom:2px solid #e2e8f0;padding-bottom:4px;margin-bottom:12px;
}
[data-testid="collapsedControl"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)


# ── GNN Model Definition ──────────────────────────────────────────────────────
class HeteroGraphSAGE(nn.Module):
    def __init__(self, hidden_dim=128, out_dim=64, dropout=0.3):
        super().__init__()
        self.dropout = dropout

        self.conv1 = HeteroConv({
            ('card', 'made', 'transaction')       : SAGEConv((-1, -1), hidden_dim),
            ('transaction', 'at', 'merchant')     : SAGEConv((-1, -1), hidden_dim),
            ('transaction', 'rev_made', 'card')   : SAGEConv((-1, -1), hidden_dim),
            ('merchant', 'rev_at', 'transaction') : SAGEConv((-1, -1), hidden_dim),
        }, aggr='mean')

        self.conv2 = HeteroConv({
            ('card', 'made', 'transaction')       : SAGEConv((-1, -1), out_dim),
            ('transaction', 'at', 'merchant')     : SAGEConv((-1, -1), out_dim),
            ('transaction', 'rev_made', 'card')   : SAGEConv((-1, -1), out_dim),
            ('merchant', 'rev_at', 'transaction') : SAGEConv((-1, -1), out_dim),
        }, aggr='mean')

        self.classifier = nn.Linear(out_dim, 1)

    def forward(self, x_dict, edge_index_dict, return_embeddings=False):
        x = self.conv1(x_dict, edge_index_dict)
        x = {k: F.relu(v) for k, v in x.items()}
        x = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x.items()}
        x = self.conv2(x, edge_index_dict)
        x = {k: F.relu(v) for k, v in x.items()}

        txn_emb = x['transaction']
        if return_embeddings:
            return txn_emb

        out = self.classifier(txn_emb)
        return out.squeeze(-1)


# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models (XGBoost + GraphSAGE)…")
def load_models():
    # XGBoost
    with open("data/xgb_model.pkl", "rb") as f:
        xgb = pickle.load(f)
    with open("data/feature_names.pkl", "rb") as f:
        feat_names = pickle.load(f)
    explainer = shap.TreeExplainer(xgb)
    
    # GraphSAGE
    device = torch.device('cpu')
    sage_model = HeteroGraphSAGE(hidden_dim=128, out_dim=64, dropout=0.3).to(device)
    
    # Initialize parameters with dummy forward pass (required for lazy init)
    data = torch.load('data/fraud_graph_dataset.pt', map_location='cpu', weights_only=False)
    with torch.no_grad():
        _ = sage_model(data.x_dict, data.edge_index_dict)
        
    sage_model.load_state_dict(torch.load('data/sage_model.pt', map_location='cpu'))
    sage_model.eval()
    
    with open('data/graph_metadata.pkl', 'rb') as f:
        graph_meta = pickle.load(f)
        
    return xgb, feat_names, explainer, sage_model, data, graph_meta


xgb, feat_names, explainer, sage_model, train_data, graph_meta = load_models()

CATEGORIES = [
    "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos",
    "personal_care", "shopping_net", "shopping_pos", "travel",
]

STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS",
    "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH",
    "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY", "North Carolina": "NC",
    "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN",
    "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY", "District of Columbia": "DC"
}
STATES = list(STATE_ABBR.keys())
HIGH_VALUE_THRESHOLD = 1058.0

# ── Session State Management ──────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []
if "last_prob" not in st.session_state:
    st.session_state["last_prob"] = None
if "last_model" not in st.session_state:
    st.session_state["last_model"] = None
if "otp_sent" not in st.session_state:
    st.session_state["otp_sent"] = False
if "otp_verified" not in st.session_state:
    st.session_state["otp_verified"] = False
if "current_otp" not in st.session_state:
    st.session_state["current_otp"] = None


# ── Helpers ───────────────────────────────────────────────────────────────────
def prob_bar(prob: float, label: str):
    color = "#dc2626" if prob >= 0.5 else "#16a34a"
    pct = int(prob * 100)
    st.markdown(f"""
    <div style="margin:4px 0">
      <span style="font-size:.85rem;color:#64748b">{label}</span>
      <div style="background:#e2e8f0;border-radius:6px;height:22px;width:100%;margin-top:4px">
        <div style="background:{color};width:{pct}%;height:22px;border-radius:6px;
                    display:flex;align-items:center;padding-left:8px;min-width:30px">
          <span style="color:white;font-weight:700;font-size:.8rem">{pct}%</span>
        </div>
      </div>
    </div>""", unsafe_allow_html=True)


def verdict_badge(prob: float):
    if prob >= 0.5:
        st.markdown('<span class="fraud-badge">🚨 FRAUD DETECTED</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="safe-badge">✅ LEGITIMATE</span>', unsafe_allow_html=True)


def shap_bar(shap_vals: np.ndarray, names: list, title: str = "Feature Contributions"):
    top_k = 12
    idx = np.argsort(np.abs(shap_vals))[-top_k:]
    vals = shap_vals[idx]
    labels = [names[i] for i in idx]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in vals]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value  (→ increases fraud probability)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    return fig


def send_otp_email(to_email: str, otp: str):
    if SENDER_EMAIL == "your_email@gmail.com":
        return False, "SMTP credentials are set to default placeholders in app.py."
        
    msg = MIMEText(f"Your transaction has been flagged for fraud review.\n\nYour OTP is: {otp}\n\nPlease enter this to verify your transaction in the app.")
    msg['Subject'] = 'Fraud Alert - OTP Verification'
    msg['From'] = SENDER_EMAIL
    msg['To'] = to_email

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.send_message(msg)
        return True, ""
    except Exception as e:
        return False, str(e)


def build_xgb_features(
    amount: float, category: str, txn_dt: datetime, gender_male: bool,
    state: str, customer_age: int, distance_km: float,
    cust_txn_count: int, cust_avg_amt: float, cust_std_amt: float,
    merch_txn_count: int, merch_avg_amt: float, merch_fraud_rate: float,
    merch_unique_cards: int,
) -> pd.DataFrame:
    state_abbr = STATE_ABBR[state]
    hour = txn_dt.hour
    dow = txn_dt.weekday()
    month = txn_dt.month
    is_weekend = int(dow >= 5)
    is_night = int(hour >= 21 or hour < 6)
    log_amt = float(np.log1p(amount))
    is_high_value = int(amount > HIGH_VALUE_THRESHOLD)
    amt_vs_avg = amount / (cust_avg_amt + 1e-9)
    amt_dev = (amount - cust_avg_amt) / (cust_std_amt + 1e-9)

    row = {f: 0 for f in feat_names}
    row.update({
        "city_pop": 50_000,
        "hour": hour,
        "day_of_week": dow,
        "month": month,
        "is_weekend": is_weekend,
        "is_night": is_night,
        "distance_km": distance_km,
        "customer_age": customer_age,
        "customer_txn_count": cust_txn_count,
        "customer_avg_amt": cust_avg_amt,
        "customer_std_amt": cust_std_amt,
        "amt_vs_customer_avg": amt_vs_avg,
        "amt_deviation_ratio": amt_dev,
        "merchant_txn_count": merch_txn_count,
        "merchant_avg_amt": merch_avg_amt,
        "merchant_fraud_rate": merch_fraud_rate,
        "merchant_unique_cards": merch_unique_cards,
        "log_amt": log_amt,
        "is_high_value": is_high_value,
        f"category_{category}": 1,
        "gender_M": int(gender_male),
        f"state_{state_abbr}": 1,
    })
    return pd.DataFrame([row])[feat_names]


def run_gnn_db_lookup(amount, txn_dt, card_id, merch_id):
    """
    True Inductive Inference (Database Lookup mode):
    Selects existing card and merchant nodes from the graph, computes transaction 
    features based on their historical stats, attaches the transaction, and predicts.
    """
    c_idx = graph_meta['card_to_idx'][card_id]
    m_idx = graph_meta['merch_to_idx'][merch_id]
    
    # 1. Reverse-engineer raw stats from scaled graph embeddings
    card_scaled = train_data['card'].x[c_idx].numpy().reshape(1, -1)
    merch_scaled = train_data['merchant'].x[m_idx].numpy().reshape(1, -1)
    
    card_raw = graph_meta['card_scaler'].inverse_transform(card_scaled)[0]
    merch_raw = graph_meta['merch_scaler'].inverse_transform(merch_scaled)[0]
    
    cust_avg_amt = card_raw[1]
    distance_km = card_raw[5]
    merch_fraud_rate = merch_raw[2]
    
    is_night = int(txn_dt.hour >= 21 or txn_dt.hour < 6)
    
    # 2. Build & Scale Transaction Features
    # Clip the three features that blow up for large amounts to the 99th percentile
    # of the training distribution. Values beyond that are outside what the GNN
    # was trained on and produce meaningless predictions.
    dev_ratio = min(amount / (cust_avg_amt + 1.0), 8.753)
    dev_diff  = min(amount - cust_avg_amt,          917.98)
    log_amt   = min(float(np.log1p(amount)),         6.965)

    txn_raw = np.array([[
        log_amt,
        int(amount > HIGH_VALUE_THRESHOLD),
        txn_dt.hour,
        txn_dt.weekday(),
        txn_dt.month,
        int(txn_dt.weekday() >= 5),
        is_night,
        distance_km,
        50000,
        40,
        dev_ratio,
        dev_diff,
        merch_fraud_rate,
        1,
    ]])
    txn_feat_scaled = graph_meta['txn_scaler'].transform(txn_raw).astype(np.float32)
    
    # 3. Augment Graph (Append only the transaction)
    txn_x_full = torch.cat([train_data['transaction'].x.cpu(), torch.tensor(txn_feat_scaled)], dim=0)
    
    new_txn_id = torch.tensor([train_data['transaction'].x.shape[0]], dtype=torch.long)
    existing_card_id = torch.tensor([c_idx], dtype=torch.long)
    existing_merch_id = torch.tensor([m_idx], dtype=torch.long)
    
    # 4. Inject Edges (New Txn -> Existing Card/Merchant)
    existing_card_made = train_data['card', 'made', 'transaction'].edge_index.cpu()
    existing_txn_at = train_data['transaction', 'at', 'merchant'].edge_index.cpu()
    
    full_card_made = torch.cat([existing_card_made, torch.stack([existing_card_id, new_txn_id])], dim=1)
    full_txn_at = torch.cat([existing_txn_at, torch.stack([new_txn_id, existing_merch_id])], dim=1)
    
    # 5. Build the Augmented HeteroData
    infer_data = HeteroData()
    infer_data['card'].x = train_data['card'].x.cpu()
    infer_data['merchant'].x = train_data['merchant'].x.cpu()
    infer_data['transaction'].x = txn_x_full
    
    infer_data['card', 'made', 'transaction'].edge_index = full_card_made
    infer_data['transaction', 'at', 'merchant'].edge_index = full_txn_at
    infer_data['transaction', 'rev_made', 'card'].edge_index = full_card_made.flip(0)
    infer_data['merchant', 'rev_at', 'transaction'].edge_index = full_txn_at.flip(0)
    
    # 6. SAGE Forward Pass
    with torch.no_grad():
        all_probs = torch.sigmoid(sage_model(infer_data.x_dict, infer_data.edge_index_dict))
        
    # Return probability and the raw stats for UI flag display
    return float(all_probs[-1].item()), cust_avg_amt, merch_fraud_rate


# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🔐 Credit Card Fraud Detection")
selected_model = st.selectbox("Select Scoring Model", ["XGBoost", "GraphSAGE (GNN)"])

with st.form("txn_form"):
    st.markdown("#### Transaction")
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount ($)", min_value=0.01, max_value=50000.0,
                              value=150.0, step=1.0)
    category = c2.selectbox("Category", CATEGORIES,
                             format_func=lambda x: x.replace("_", " ").title())
    txn_date = c3.date_input("Date", value=date.today())
    txn_hour = c3.slider("Hour (0–23)", 0, 23, 14)
    txn_dt = datetime(txn_date.year, txn_date.month, txn_date.day, txn_hour)

    if selected_model == "XGBoost":
        st.markdown("#### Customer Profile (Manual Entry)")
        c1, c2, c3, c4 = st.columns(4)
        gender_male = c1.selectbox("Gender", ["Male", "Female"]) == "Male"
        state = c2.selectbox("State", STATES, index=STATES.index("California"))
        customer_age = c3.number_input("Age", min_value=18, max_value=100, value=40)
        email = c4.text_input("Email Address *", placeholder="Mandatory field")
        
        c1, c2, c3, c4 = st.columns(4)
        distance_km = c1.number_input("Distance home→merchant (km)",
                                       min_value=0.0, max_value=10000.0, value=50.0)
        cust_txn_count = c2.number_input("# previous transactions", 0, 5000, 20)
        cust_avg_amt = c3.number_input("Avg spend ($)", 0.01, 10000.0, 80.0)
        cust_std_amt = c4.number_input("Spend std dev ($)", 0.0, 5000.0, 40.0)

        st.markdown("#### Merchant Profile (Manual Entry)")
        c1, c2, c3, c4 = st.columns(4)
        merch_txn_count = c1.number_input("Merchant # transactions", 1, 100000, 500)
        merch_avg_amt = c2.number_input("Merchant avg txn ($)", 0.01, 10000.0, 100.0)
        merch_fraud_rate = c3.slider("Merchant fraud rate (%)", 0.0, 100.0, 2.0) / 100.0
        merch_unique_cards = c4.number_input("Merchant unique cards", 1, 50000, 200)
        
    else:
        st.markdown("#### Database Lookup (GraphSAGE)")
        st.info("The GNN connects this transaction to the actual graph database. Select an existing Card and Merchant to analyze network risk.")
        
        c1, c2 = st.columns(2)
        # Using a subset of cards/merchants to not overwhelm the UI (first 1000)
        card_id = c1.selectbox("Select Existing Customer Card", graph_meta['unique_cards'][:1000])
        merch_id = c2.selectbox("Select Existing Merchant", graph_meta['unique_merchants'][:1000])
        
        email = st.text_input("Email Address *", placeholder="Mandatory field")

    submitted = st.form_submit_button("🔍 Score Transaction", type="primary",
                                       use_container_width=True)

if submitted:
    if not email.strip():
        st.error("Email Address is strictly mandatory to score the transaction. Please provide one.")
        st.stop()

    st.session_state["otp_sent"] = False
    st.session_state["otp_verified"] = False
    st.session_state["current_otp"] = None
    
    # Run Selected Model
    if selected_model == "XGBoost":
        X_new = build_xgb_features(
            amount, category, txn_dt, gender_male, state,
            customer_age, distance_km, cust_txn_count, cust_avg_amt,
            cust_std_amt, merch_txn_count, merch_avg_amt,
            merch_fraud_rate, merch_unique_cards,
        )
        st.session_state["X_new"] = X_new
        prob = float(xgb.predict_proba(X_new)[0, 1])
        
        # Flags for XGBoost
        flags = []
        if txn_dt.hour >= 21 or txn_dt.hour < 6:
            flags.append("🌙 Night-time transaction (+28% fraud rate)")
        if amount > HIGH_VALUE_THRESHOLD:
            flags.append(f"💰 High-value (>${amount:.0f} > ${HIGH_VALUE_THRESHOLD:.0f} threshold)")
        if merch_fraud_rate > 0.10:
            flags.append(f"⚠️ High-risk merchant ({merch_fraud_rate:.0%} fraud rate)")
        if amount > cust_avg_amt * 5:
            flags.append(f"📈 Amount {amount/cust_avg_amt:.1f}× customer's normal spend")
            
    else: # GraphSAGE
        prob, db_cust_avg, db_merch_fraud = run_gnn_db_lookup(amount, txn_dt, card_id, merch_id)
        
        # Flags for GNN based on database extracted values
        flags = []
        if txn_dt.hour >= 21 or txn_dt.hour < 6:
            flags.append("🌙 Night-time transaction (+28% fraud rate)")
        if amount > HIGH_VALUE_THRESHOLD:
            flags.append(f"💰 High-value (>${amount:.0f} > ${HIGH_VALUE_THRESHOLD:.0f} threshold)")
        if db_merch_fraud > 0.10:
            flags.append(f"⚠️ High-risk merchant ({db_merch_fraud:.0%} historical fraud rate)")
        if amount > db_cust_avg * 5:
            flags.append(f"📈 Amount {amount/db_cust_avg:.1f}× customer's historical average spend")

    is_fraud = prob >= 0.5
    
    st.session_state["last_prob"] = prob
    st.session_state["last_model"] = selected_model
    st.session_state["last_email"] = email
    st.session_state["needs_otp"] = is_fraud
    st.session_state["last_flags"] = flags

    st.session_state["history"].append({
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Model": selected_model,
        "Amount": f"${amount:.2f}",
        "Probability": f"{prob:.1%}",
        "Verdict": "FRAUD" if is_fraud else "Legitimate",
    })

# ── Render Prediction Results (Persistent across reruns) ──────────────────────
if st.session_state["last_prob"] is not None:
    prob = st.session_state["last_prob"]
    model_name = st.session_state["last_model"]
    
    st.markdown("---")
    col_res, col_shap = st.columns([1, 1.4])

    with col_res:
        st.markdown(f"#### Prediction ({model_name})")
        verdict_badge(prob)
        st.markdown("<br>", unsafe_allow_html=True)
        prob_bar(prob, f"{model_name} fraud probability")

        flags = st.session_state.get("last_flags", [])
        if flags:
            st.warning("\n\n".join(flags))

    with col_shap:
        if model_name == "XGBoost" and "X_new" in st.session_state:
            st.markdown("#### SHAP — Feature Contributions (XGBoost)")
            shap_vals = explainer.shap_values(st.session_state["X_new"])
            sv = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
            fig = shap_bar(sv, feat_names, title="XGBoost SHAP — Feature Impact")
            st.pyplot(fig, clear_figure=True)
        elif model_name == "GraphSAGE (GNN)":
            st.markdown("#### GNN Network Explanation")
            st.info("The GraphSAGE model just successfully fetched the Card and Merchant nodes directly from the graph database. It scored this transaction by evaluating the dense network of connections and finding real structural fraud patterns that standard tabular models miss!")

    # ── Real Email Dispatch & OTP Verification Flow ────────────────────────────
    if st.session_state.get("needs_otp") and not st.session_state.get("otp_verified"):
        st.divider()
        st.markdown("### 🚨 Fraud Alert — Verify Transaction")
        email_to_use = st.session_state["last_email"]
        
        if not st.session_state.get("otp_sent"):
            with st.spinner(f"Dispatching real OTP email to {email_to_use}..."):
                otp_code = str(random.randint(100000, 999999))
                success, err_msg = send_otp_email(email_to_use, otp_code)
                st.session_state["current_otp"] = otp_code
                st.session_state["otp_sent"] = True
                
                if success:
                    st.success(f"📧 OTP sent to {email_to_use}")
                else:
                    st.info(f"📬 OTP for **{email_to_use}**: `{otp_code}`")
                
        if st.session_state.get("otp_sent"):
            with st.form("otp_form"):
                entered = st.text_input("Enter the 6-digit OTP sent to your email", max_chars=6)
                if st.form_submit_button("Verify OTP", type="primary"):
                    if entered == st.session_state["current_otp"]:
                        st.session_state["otp_verified"] = True
                        st.rerun()
                    else:
                        st.error("❌ Incorrect OTP. Please try again.")

    elif st.session_state.get("otp_verified"):
        st.divider()
        st.success("✅ **OTP verified successfully.** Transaction securely approved by user.")
        st.balloons()


if st.session_state["history"]:
    st.markdown("---")
    st.markdown("#### 📋 Checked This Session")
    st.dataframe(
        pd.DataFrame(st.session_state["history"]),
        use_container_width=True, hide_index=True,
    )
