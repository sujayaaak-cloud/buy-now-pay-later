import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BNPL Risk Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1035 50%, #0f0c29 100%);
    }
    .main-title {
        font-family: 'Syne', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #f72585, #7209b7, #4cc9f0);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        letter-spacing: -1px;
        padding: 1rem 0 0.2rem 0;
    }
    .subtitle {
        text-align: center;
        color: #a78bfa;
        font-size: 1rem;
        font-weight: 300;
        margin-bottom: 2rem;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    .metric-card {
        background: linear-gradient(135deg, rgba(114,9,183,0.25), rgba(76,201,240,0.1));
        border: 1px solid rgba(114,9,183,0.4);
        border-radius: 16px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .metric-label {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.75rem;
        font-weight: 500;
        color: #a78bfa;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .metric-value {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        color: #f0e6ff;
    }
    .metric-delta {
        font-size: 0.8rem;
        color: #4cc9f0;
        margin-top: 0.2rem;
    }
    .risk-badge-high {
        background: linear-gradient(135deg, #ff006e, #8338ec);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 30px;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
    }
    .risk-badge-medium {
        background: linear-gradient(135deg, #fb5607, #ffbe0b);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 30px;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
    }
    .risk-badge-low {
        background: linear-gradient(135deg, #06d6a0, #118ab2);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 30px;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        display: inline-block;
    }
    .section-header {
        font-family: 'Syne', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: #e0d4ff;
        border-left: 4px solid #7209b7;
        padding-left: 0.8rem;
        margin: 1.5rem 0 1rem 0;
    }
    .insight-box {
        background: rgba(114,9,183,0.15);
        border: 1px solid rgba(114,9,183,0.3);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Syne', sans-serif;
        font-weight: 600;
        color: #a78bfa;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #7209b7, #4cc9f0) !important;
        color: white !important;
    }
    .stSlider > div > div > div > div { background: #7209b7; }
    .stButton > button {
        background: linear-gradient(135deg, #f72585, #7209b7);
        color: white;
        border: none;
        border-radius: 10px;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        padding: 0.6rem 2rem;
        width: 100%;
        transition: all 0.3s;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(247,37,133,0.5);
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12003a 0%, #1a005a 100%);
        border-right: 1px solid rgba(114,9,183,0.3);
    }
    .rule-flag { font-size: 1.1rem; }
</style>
""", unsafe_allow_html=True)

# ─── Load & Train Model ─────────────────────────────────────────────────────────
@st.cache_data
def load_and_train():
    df = pd.read_csv("bnpl_sample_40000.csv")
    features = ["CreditScore", "DTIRatio", "Income", "InterestRate"]
    X = df[features]
    y = df["Default"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    return df, model, scaler, auc, fpr, tpr, cm, features

df, model, scaler, auc, fpr, tpr, cm, features = load_and_train()

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0;'>
        <div style='font-family:Syne,sans-serif; font-size:1.5rem; font-weight:800; 
                    background:linear-gradient(90deg,#f72585,#7209b7,#4cc9f0);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            💳 BNPL Risk
        </div>
        <div style='color:#a78bfa; font-size:0.7rem; letter-spacing:2px; text-transform:uppercase;'>
            AI-Powered Dashboard
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div style='color:#a78bfa; font-size:0.75rem; letter-spacing:2px; text-transform:uppercase; font-weight:600;'>📊 Dataset Info</div>", unsafe_allow_html=True)
    total = len(df)
    defaults = df['Default'].sum()
    st.markdown(f"""
    <div class='insight-box'>
        <div style='color:#e0d4ff; font-size:0.85rem;'>
            📁 <b>{total:,}</b> loan records<br>
            ⚠️ <b>{defaults:,}</b> defaults (<b>{defaults/total*100:.1f}%</b>)<br>
            ✅ <b>{total-defaults:,}</b> non-defaults<br>
            🎯 Model AUC: <b>{auc:.3f}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div style='color:#a78bfa; font-size:0.75rem; letter-spacing:2px; text-transform:uppercase; font-weight:600;'>🎯 Risk Thresholds</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='insight-box' style='font-size:0.82rem; color:#e0d4ff;'>
        🟢 <b>Low Risk</b>: prob &lt; 35%<br>
        🟡 <b>Medium Risk</b>: 35%–50%<br>
        🔴 <b>High Risk</b>: prob &gt; 50%
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div style='color:#a78bfa; font-size:0.75rem; letter-spacing:2px; text-transform:uppercase; font-weight:600;'>📋 Rule-Based Flags</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='insight-box' style='font-size:0.82rem; color:#e0d4ff;'>
        CreditScore ≤ 627<br>
        DTI Ratio ≥ 0.42<br>
        Income ≤ ₹48,955<br>
        InterestRate ≥ 14.48%<br>
        <span style='color:#f72585;'>⚠️ 3+ flags → High Risk</span>
    </div>
    """, unsafe_allow_html=True)

# ─── Main Header ────────────────────────────────────────────────────────────────
st.markdown("<div class='main-title'>BNPL Loan Default Risk Dashboard</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Buy Now Pay Later · AI Risk Analysis · Logistic Regression</div>", unsafe_allow_html=True)

# ─── KPI Row ────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
kpi_data = [
    (c1, "Total Records", f"{len(df):,}", "Dataset Size"),
    (c2, "Default Rate", f"{df['Default'].mean()*100:.1f}%", "Overall Risk Level"),
    (c3, "Avg Credit Score", f"{df['CreditScore'].mean():.0f}", "Population Mean"),
    (c4, "Avg DTI Ratio", f"{df['DTIRatio'].mean():.2f}", "Debt Burden"),
    (c5, "Model AUC", f"{auc:.3f}", "Discrimination Power"),
]
for col, label, val, sub in kpi_data:
    with col:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>{label}</div>
            <div class='metric-value'>{val}</div>
            <div class='metric-delta'>{sub}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Tabs ────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊  EDA & Overview", "📈  Risk Insights", "🔮  Predict Default"])

PLOT_BG = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(114,9,183,0.15)"
FONT_COLOR = "#e0d4ff"

def base_layout(title=""):
    return dict(
        title=dict(text=title, font=dict(family="Syne", size=14, color=FONT_COLOR)),
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        font=dict(family="DM Sans", color=FONT_COLOR, size=11),
        margin=dict(l=30, r=20, t=50, b=30),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=FONT_COLOR))
    )

# ════════════════════════════════════════════════════════════════════
# TAB 1 — EDA
# ════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-header'>Dataset Overview</div>", unsafe_allow_html=True)
    try:
        styled = df.head(10).style.map(
            lambda v: "background-color: rgba(247,37,133,0.25); color:#fff;" if v == 1 else "",
            subset=["Default"]
        )
    except AttributeError:
        styled = df.head(10).style.applymap(
            lambda v: "background-color: rgba(247,37,133,0.25); color:#fff;" if v == 1 else "",
            subset=["Default"]
        )
    st.dataframe(styled, use_container_width=True, height=280)

    st.markdown("<div class='section-header'>Key Feature Distributions</div>", unsafe_allow_html=True)
    r1c1, r1c2 = st.columns(2)

    # Credit Score distribution
    with r1c1:
        fig = go.Figure()
        for val, color, name in [(0, "#4cc9f0", "No Default"), (1, "#f72585", "Default")]:
            subset = df[df["Default"] == val]["CreditScore"]
            fig.add_trace(go.Histogram(x=subset, name=name, nbinsx=40, opacity=0.75,
                                       marker_color=color))
        fig.update_layout(**base_layout("Credit Score Distribution by Default"),
                          barmode="overlay",
                          xaxis=dict(gridcolor=GRID_COLOR),
                          yaxis=dict(gridcolor=GRID_COLOR))
        st.plotly_chart(fig, use_container_width=True)

    # DTI distribution
    with r1c2:
        fig = go.Figure()
        for val, color, name in [(0, "#06d6a0", "No Default"), (1, "#fb5607", "Default")]:
            subset = df[df["Default"] == val]["DTIRatio"]
            fig.add_trace(go.Histogram(x=subset, name=name, nbinsx=40, opacity=0.75,
                                       marker_color=color))
        fig.update_layout(**base_layout("DTI Ratio Distribution by Default"),
                          barmode="overlay",
                          xaxis=dict(gridcolor=GRID_COLOR),
                          yaxis=dict(gridcolor=GRID_COLOR))
        st.plotly_chart(fig, use_container_width=True)

    r2c1, r2c2 = st.columns(2)

    # Income distribution
    with r2c1:
        fig = go.Figure()
        for val, color, name in [(0, "#4cc9f0", "No Default"), (1, "#f72585", "Default")]:
            subset = df[df["Default"] == val]["Income"]
            fig.add_trace(go.Histogram(x=subset, name=name, nbinsx=40, opacity=0.75,
                                       marker_color=color))
        fig.update_layout(**base_layout("Income Distribution by Default"),
                          barmode="overlay",
                          xaxis=dict(gridcolor=GRID_COLOR),
                          yaxis=dict(gridcolor=GRID_COLOR))
        st.plotly_chart(fig, use_container_width=True)

    # Default pie
    with r2c2:
        counts = df["Default"].value_counts()
        fig = go.Figure(go.Pie(
            labels=["No Default", "Default"],
            values=counts.values,
            hole=0.55,
            marker=dict(colors=["#06d6a0", "#f72585"],
                        line=dict(color="#0f0c29", width=3)),
            textfont=dict(family="Syne", size=13, color="white")
        ))
        fig.update_layout(**base_layout("Default vs Non-Default Split"),
                          showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    st.markdown("<div class='section-header'>Feature Correlation Matrix</div>", unsafe_allow_html=True)
    corr = df[["CreditScore", "DTIRatio", "Income", "InterestRate", "Default"]].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale=[[0, "#0f0c29"], [0.5, "#7209b7"], [1, "#f72585"]],
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(size=12, color="white"),
        colorbar=dict(title="Correlation", tickfont=dict(color=FONT_COLOR))
    ))
    fig.update_layout(**base_layout(), height=350,
                      xaxis=dict(gridcolor=GRID_COLOR),
                      yaxis=dict(gridcolor=GRID_COLOR))
    st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# TAB 2 — INSIGHTS
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>Feature vs Default — Box Plots</div>", unsafe_allow_html=True)

    box_pairs = [
        ("CreditScore", "#7209b7", "#f72585"),
        ("DTIRatio",    "#4cc9f0", "#fb5607"),
        ("Income",      "#06d6a0", "#f72585"),
        ("InterestRate","#ffbe0b", "#ef233c"),
    ]

    for i in range(0, 4, 2):
        col_a, col_b = st.columns(2)
        for col, (feat, c0, c1_col) in zip([col_a, col_b], box_pairs[i:i+2]):
            with col:
                fig = go.Figure()
                for val, color, name in [(0, c0, "No Default"), (1, c1_col, "Default")]:
                    fig.add_trace(go.Box(
                        y=df[df["Default"] == val][feat],
                        name=name, marker_color=color,
                        line_color=color,
                        fillcolor=color.replace("#", "rgba(") + ",0.3)" if "#" in color else color
                    ))
                fig.update_layout(**base_layout(f"{feat} vs Default"),
                                  xaxis=dict(gridcolor=GRID_COLOR),
                                  yaxis=dict(gridcolor=GRID_COLOR))
                st.plotly_chart(fig, use_container_width=True)

    # ROC Curve
    st.markdown("<div class='section-header'>Model Performance — ROC Curve</div>", unsafe_allow_html=True)
    r1, r2 = st.columns(2)

    with r1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={auc:.3f})",
                                  line=dict(color="#f72585", width=3)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random",
                                  line=dict(color="#a78bfa", dash="dash", width=1)))
        fig.update_layout(**base_layout("ROC Curve"),
                          xaxis=dict(title="False Positive Rate", gridcolor=GRID_COLOR),
                          yaxis=dict(title="True Positive Rate", gridcolor=GRID_COLOR))
        st.plotly_chart(fig, use_container_width=True)

    # Confusion Matrix
    with r2:
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted: No", "Predicted: Yes"],
            y=["Actual: No", "Actual: Yes"],
            colorscale=[[0, "#12003a"], [1, "#f72585"]],
            text=cm, texttemplate="%{text}", textfont=dict(size=18, color="white"),
            showscale=False
        ))
        fig.update_layout(**base_layout("Confusion Matrix"), height=300,
                          xaxis=dict(gridcolor=GRID_COLOR),
                          yaxis=dict(gridcolor=GRID_COLOR))
        st.plotly_chart(fig, use_container_width=True)

    # Risk segment scatter
    st.markdown("<div class='section-header'>Credit Score vs DTI — Risk Landscape</div>", unsafe_allow_html=True)
    sample = df.sample(3000, random_state=42)
    X_sample = scaler.transform(sample[features])
    probs = model.predict_proba(X_sample)[:, 1]
    risk_labels = pd.cut(probs, bins=[-1, 0.35, 0.50, 1.0],
                          labels=["Low Risk", "Medium Risk", "High Risk"])
    fig = go.Figure()
    color_map = {"Low Risk": "#06d6a0", "Medium Risk": "#ffbe0b", "High Risk": "#f72585"}
    for risk, color in color_map.items():
        mask = risk_labels == risk
        fig.add_trace(go.Scatter(
            x=sample["CreditScore"][mask], y=sample["DTIRatio"][mask],
            mode="markers", name=risk,
            marker=dict(color=color, size=5, opacity=0.7,
                        line=dict(width=0.3, color="rgba(0,0,0,0.3)"))
        ))
    fig.update_layout(**base_layout("Credit Score vs DTI Ratio — Risk Segments"),
                      xaxis=dict(title="Credit Score", gridcolor=GRID_COLOR),
                      yaxis=dict(title="DTI Ratio", gridcolor=GRID_COLOR),
                      height=420)
    st.plotly_chart(fig, use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# TAB 3 — PREDICTION
# ════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>Customer Risk Predictor</div>", unsafe_allow_html=True)
    st.markdown("<p style='color:#a78bfa; font-size:0.9rem;'>Enter customer financial details to predict default risk using the trained Logistic Regression model.</p>", unsafe_allow_html=True)

    col_in, col_out = st.columns([1.1, 1.9])

    with col_in:
        st.markdown("<div style='color:#e0d4ff; font-family:Syne,sans-serif; font-weight:700; font-size:1rem; margin-bottom:0.8rem;'>📋 Customer Details</div>", unsafe_allow_html=True)

        credit_score = st.slider("🏦 Credit Score", 300, 850, 574, step=1,
                                  help="Range 300–850. Higher = better creditworthiness.")
        dti_ratio = st.slider("📊 DTI Ratio", 0.10, 0.90, 0.50, step=0.01,
                               help="Debt-to-Income ratio. Higher = more debt burden.")
        income = st.slider("💰 Annual Income (₹)", 15000, 150000, 82000, step=500,
                            help="Customer's annual income.")
        interest_rate = st.slider("📈 Interest Rate (%)", 2.0, 25.0, 13.5, step=0.1,
                                   help="Loan interest rate applied to the customer.")

        predict_clicked = st.button("🔮 Predict Risk")

    with col_out:
        if predict_clicked:
            inp = np.array([[credit_score, dti_ratio, income, interest_rate]])
            inp_scaled = scaler.transform(inp)
            prob = model.predict_proba(inp_scaled)[0][1]
            prob_pct = prob * 100

            # Risk category
            if prob < 0.35:
                risk_cat = "Low Risk"
                risk_color = "#06d6a0"
                badge_class = "low"
                emoji = "🟢"
            elif prob < 0.50:
                risk_cat = "Medium Risk"
                risk_color = "#ffbe0b"
                badge_class = "medium"
                emoji = "🟡"
            else:
                risk_cat = "High Risk"
                risk_color = "#f72585"
                badge_class = "high"
                emoji = "🔴"

            # ── Gauge Chart ──────────────────────────────────────────────────
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=prob_pct,
                number=dict(suffix="%", font=dict(family="Syne", size=36, color=FONT_COLOR)),
                delta=dict(reference=35, increasing=dict(color="#f72585"), decreasing=dict(color="#06d6a0")),
                gauge=dict(
                    axis=dict(range=[0, 100], tickfont=dict(color=FONT_COLOR), ticksuffix="%"),
                    bar=dict(color=risk_color, thickness=0.75),
                    bgcolor="rgba(255,255,255,0.05)",
                    borderwidth=0,
                    steps=[
                        dict(range=[0, 35], color="rgba(6,214,160,0.15)"),
                        dict(range=[35, 50], color="rgba(255,190,11,0.15)"),
                        dict(range=[50, 100], color="rgba(247,37,133,0.15)"),
                    ],
                    threshold=dict(
                        line=dict(color="white", width=3),
                        thickness=0.85, value=prob_pct
                    )
                ),
                title=dict(text="Default Probability", font=dict(family="Syne", size=15, color="#a78bfa"))
            ))
            fig_gauge.update_layout(
                paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                height=280, margin=dict(t=60, b=20, l=20, r=20),
                font=dict(color=FONT_COLOR)
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # ── Risk Badge ───────────────────────────────────────────────────
            st.markdown(f"""
            <div style='text-align:center; margin-bottom:1rem;'>
                <span class='risk-badge-{badge_class}'>{emoji} {risk_cat}</span>
            </div>
            """, unsafe_allow_html=True)

            # ── Rule-Based Analysis ──────────────────────────────────────────
            st.markdown("<div style='color:#a78bfa; font-family:Syne,sans-serif; font-weight:700; font-size:0.9rem; text-transform:uppercase; letter-spacing:1px; margin-bottom:0.5rem;'>Rule-Based Flag Analysis</div>", unsafe_allow_html=True)

            flags = {
                "CreditScore ≤ 627": credit_score <= 627,
                "DTI Ratio ≥ 0.42": dti_ratio >= 0.42,
                "Income ≤ 48,955": income <= 48955,
                "Interest Rate ≥ 14.48%": interest_rate >= 14.48,
            }
            flag_count = sum(flags.values())

            flag_cols = st.columns(2)
            for i, (rule, triggered) in enumerate(flags.items()):
                with flag_cols[i % 2]:
                    icon = "🔴" if triggered else "🟢"
                    bg = "rgba(247,37,133,0.15)" if triggered else "rgba(6,214,160,0.1)"
                    border = "rgba(247,37,133,0.4)" if triggered else "rgba(6,214,160,0.3)"
                    st.markdown(f"""
                    <div style='background:{bg}; border:1px solid {border}; border-radius:10px;
                                padding:0.5rem 0.8rem; margin:0.2rem 0; font-size:0.8rem; color:#e0d4ff;'>
                        {icon} {rule}
                    </div>
                    """, unsafe_allow_html=True)

            rule_risk = "High Risk" if flag_count >= 3 else ("Medium Risk" if flag_count == 2 else "Low Risk")
            rule_color = "#f72585" if flag_count >= 3 else ("#ffbe0b" if flag_count == 2 else "#06d6a0")

            st.markdown(f"""
            <div style='background:rgba(114,9,183,0.2); border:1px solid rgba(114,9,183,0.4);
                        border-radius:12px; padding:0.8rem 1rem; margin-top:0.8rem; text-align:center;'>
                <span style='color:#a78bfa; font-size:0.8rem;'>Rule Flags Triggered: </span>
                <span style='color:{rule_color}; font-family:Syne,sans-serif; font-size:1.1rem; font-weight:800;'>
                    {flag_count}/4 → {rule_risk}
                </span>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div style='display:flex; flex-direction:column; align-items:center; justify-content:center;
                        height:380px; text-align:center; color:#a78bfa;'>
                <div style='font-size:4rem; margin-bottom:1rem;'>🔮</div>
                <div style='font-family:Syne,sans-serif; font-size:1.1rem; font-weight:700; color:#e0d4ff;'>
                    Adjust sliders & click Predict
                </div>
                <div style='font-size:0.85rem; margin-top:0.5rem;'>
                    The model will calculate default probability<br>and classify your customer's risk level.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ─── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#5a4a7a; font-size:0.8rem; padding:0.5rem;'>
    BNPL Loan Default Prediction &amp; Risk Analysis · Logistic Regression · Built with Streamlit &amp; Plotly
</div>
""", unsafe_allow_html=True)
