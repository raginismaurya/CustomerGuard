"""
CustomerGuard - churn risk dashboard.

Run:  streamlit run app.py      (after `python train.py`)
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH = "models/churn_model.pkl"
METRICS_PATH = "models/metrics.json"
DATA_PATH = "data/Telco-Customer-Churn.csv"

INK, TEAL, MUTED, GRID = "#14232B", "#0F5C5C", "#5B6B73", "#E3E8EA"
RISK_COLORS = {"Low": "#2E8B6E", "Medium": "#E0A030", "High": "#C8442F"}
RISK_ORDER = ["Low", "Medium", "High"]

st.set_page_config(page_title="CustomerGuard", page_icon="🛡️", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'IBM Plex Sans', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1400px; }
h1 { font-weight: 600; letter-spacing: -0.02em; margin-bottom: 0; }
.cg-sub { color: #5B6B73; margin: 0 0 1.4rem 0; }
.kpi { background:#fff; border:1px solid #E3E8EA; border-radius:8px; padding:16px 18px; height:100%; }
.kpi .label { color:#5B6B73; font-size:0.85rem; }
.kpi .value { font-size:1.9rem; font-weight:600; line-height:1.2; color:#14232B; }
.kpi .note { color:#5B6B73; font-size:0.8rem; margin-top:2px; }
.kpi.high { border-left:4px solid #C8442F; }
.kpi.medium { border-left:4px solid #E0A030; }
.kpi.low { border-left:4px solid #2E8B6E; }
.kpi.base { border-left:4px solid #0F5C5C; }
.section { font-weight:600; font-size:1.05rem; margin:0.4rem 0 0.2rem 0; }
.caption { color:#5B6B73; font-size:0.85rem; margin-bottom:0.4rem; }
div[data-testid="stTabs"] button { font-weight:500; }
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def suggest_action(r) -> str:
    if r["Risk"] == "Low":
        return "No action needed"
    if r["Contract"] == "Month-to-month" and r["tenure"] <= 12:
        return "Onboarding call + offer a 1-year plan"
    if r["Contract"] == "Month-to-month":
        return "Offer a discounted 1-year or 2-year plan"
    if r["InternetService"] != "No" and r["TechSupport"] == "No":
        return "Offer a free tech-support trial"
    if r["MonthlyCharges"] >= 80:
        return "Review the plan and offer a better-value bundle"
    return "Personal retention call"


def layout(fig, height=320):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=12),
        legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def kpi(col, label, value, note="", kind="base"):
    col.markdown(
        f'<div class="kpi {kind}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="note">{note}</div></div>',
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ model
bundle = load_model()
metrics = load_metrics()
if bundle is None:
    st.error("Model not found. Run `python train.py` first, then reload this page.")
    st.stop()
pipeline, feature_cols = bundle["pipeline"], bundle["feature_columns"]

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("### Data")
upload = st.sidebar.file_uploader("Upload customer CSV", type="csv",
                                  help="Same columns as the IBM Telco dataset. Leave empty to use the sample data.")
if upload is not None:
    raw = pd.read_csv(upload)
elif os.path.exists(DATA_PATH):
    raw = pd.read_csv(DATA_PATH)
else:
    st.error("No data found. Upload a CSV or place the Telco CSV in the data/ folder.")
    st.stop()

missing = [c for c in feature_cols if c not in raw.columns]
if missing:
    st.error(f"The CSV is missing required columns: {', '.join(missing)}")
    st.stop()

df = clean(raw)
if "customerID" not in df.columns:
    df.insert(0, "customerID", [f"CUST-{i+1:05d}" for i in range(len(df))])

has_label = "Churn" in df.columns
active_only = False
if has_label:
    active_only = st.sidebar.toggle("Active customers only", value=True,
                                    help="Hide customers who have already left, so the dashboard shows who can still be saved.")

st.sidebar.markdown("### Risk bands")
med_t, high_t = st.sidebar.slider("Medium starts / High starts (probability)", 0.05, 0.95, (0.40, 0.70), 0.05)
currency = st.sidebar.text_input("Currency symbol", value="$")

df["ChurnProbability"] = pipeline.predict_proba(df[feature_cols])[:, 1]
df["Risk"] = pd.cut(df["ChurnProbability"], [-0.01, med_t, high_t, 1.01], labels=RISK_ORDER, right=False).astype(str)
df["SuggestedAction"] = df.apply(suggest_action, axis=1)
df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72], labels=["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"])

st.sidebar.markdown("### Filters")
base = df[df["Churn"] == "No"] if active_only else df
f_contract = st.sidebar.multiselect("Contract", sorted(base["Contract"].unique()), default=sorted(base["Contract"].unique()))
f_internet = st.sidebar.multiselect("Internet service", sorted(base["InternetService"].unique()), default=sorted(base["InternetService"].unique()))
t_min, t_max = int(base["tenure"].min()), int(base["tenure"].max())
f_tenure = st.sidebar.slider("Tenure (months)", t_min, t_max, (t_min, t_max))

view = base[
    base["Contract"].isin(f_contract)
    & base["InternetService"].isin(f_internet)
    & base["tenure"].between(*f_tenure)
]

# ------------------------------------------------------------------ header
st.markdown("# CustomerGuard")
st.markdown('<p class="cg-sub">See which customers are likely to leave, what it would cost, and what to do about it.</p>',
            unsafe_allow_html=True)

if view.empty:
    st.warning("No customers match the current filters. Widen the filters in the sidebar.")
    st.stop()

n = len(view)
cnt = view["Risk"].value_counts().reindex(RISK_ORDER, fill_value=0)
high_rev = view.loc[view["Risk"] == "High", "MonthlyCharges"].sum()
exp_loss = (view["ChurnProbability"] * view["MonthlyCharges"]).sum()

c1, c2, c3, c4, c5 = st.columns(5)
kpi(c1, "Customers analysed", f"{n:,}", "after filters")
kpi(c2, "High risk", f"{cnt['High']:,}", f"{cnt['High']/n:.1%} of customers", "high")
kpi(c3, "Medium risk", f"{cnt['Medium']:,}", f"{cnt['Medium']/n:.1%} of customers", "medium")
kpi(c4, "Monthly revenue in high-risk group", f"{currency}{high_rev:,.0f}", "sum of monthly bills", "high")
kpi(c5, "Expected monthly revenue loss", f"{currency}{exp_loss:,.0f}", "probability x monthly bill", "base")
st.write("")

tab_overview, tab_customers, tab_sim, tab_model = st.tabs(
    ["Overview", "Customers", "What-if simulator", "Model performance"]
)

# ------------------------------------------------------------------ overview
with tab_overview:
    a, b, c = st.columns([1, 1.2, 1.2])
    with a:
        st.markdown('<div class="section">Risk distribution</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=0.62, sort=False,
                               marker=dict(colors=[RISK_COLORS[r] for r in cnt.index]),
                               textinfo="percent", hovertemplate="%{label}: %{value:,} customers<extra></extra>"))
        fig.add_annotation(text=f"<b>{n:,}</b><br>customers", showarrow=False, font=dict(size=14))
        st.plotly_chart(layout(fig), width="stretch")
    with b:
        st.markdown('<div class="section">Average churn probability by contract</div>', unsafe_allow_html=True)
        g = view.groupby("Contract")["ChurnProbability"].mean().sort_values()
        fig = go.Figure(go.Bar(x=g.values, y=g.index, orientation="h", marker_color=TEAL,
                               text=[f"{v:.0%}" for v in g.values], textposition="outside",
                               hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", range=[0, max(0.1, g.max() * 1.2)])
        st.plotly_chart(layout(fig), width="stretch")
    with c:
        st.markdown('<div class="section">Average churn probability by tenure</div>', unsafe_allow_html=True)
        g = view.groupby("TenureGroup", observed=True)["ChurnProbability"].mean()
        fig = go.Figure(go.Bar(x=g.index.astype(str), y=g.values, marker_color=TEAL,
                               text=[f"{v:.0%}" for v in g.values], textposition="outside",
                               hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%", range=[0, max(0.1, g.max() * 1.2)])
        st.plotly_chart(layout(fig), width="stretch")

    d, e = st.columns([1.2, 1])
    with d:
        st.markdown('<div class="section">Monthly revenue by risk band</div>', unsafe_allow_html=True)
        st.markdown('<div class="caption">How much of the monthly bill sits in each risk band.</div>', unsafe_allow_html=True)
        g = view.groupby("Risk")["MonthlyCharges"].sum().reindex(RISK_ORDER, fill_value=0)
        fig = go.Figure(go.Bar(x=g.index, y=g.values, marker_color=[RISK_COLORS[r] for r in g.index],
                               text=[f"{currency}{v:,.0f}" for v in g.values], textposition="outside",
                               hovertemplate="%{x}: %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(range=[0, max(1, g.max() * 1.15)])
        st.plotly_chart(layout(fig, 300), width="stretch")
    with e:
        st.markdown('<div class="section">Distribution of churn probability</div>', unsafe_allow_html=True)
        st.markdown('<div class="caption">Dashed lines mark the risk-band thresholds.</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Histogram(x=view["ChurnProbability"], nbinsx=30, marker_color=TEAL))
        for t in (med_t, high_t):
            fig.add_vline(x=t, line_dash="dash", line_color=MUTED)
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(layout(fig, 300), width="stretch")

    st.markdown('<div class="section">Recommended retention actions</div>', unsafe_allow_html=True)
    st.markdown('<div class="caption">Rule-based suggestions for medium- and high-risk customers.</div>', unsafe_allow_html=True)
    acts = (view[view["Risk"] != "Low"].groupby("SuggestedAction")
            .agg(Customers=("customerID", "count"), MonthlyRevenue=("MonthlyCharges", "sum"),
                 AvgProbability=("ChurnProbability", "mean"))
            .sort_values("Customers", ascending=False).reset_index())
    acts.columns = ["Action", "Customers", f"Monthly revenue ({currency})", "Avg churn probability"]
    acts["Avg churn probability"] = acts["Avg churn probability"] * 100
    st.dataframe(acts, hide_index=True, width="stretch",
                 column_config={
                     f"Monthly revenue ({currency})": st.column_config.NumberColumn(format="%.0f"),
                     "Avg churn probability": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                 })

# ------------------------------------------------------------------ customers
with tab_customers:
    risk_pick = st.multiselect("Risk band", RISK_ORDER, default=["High", "Medium"])
    search = st.text_input("Search by customer ID", placeholder="e.g. 7590-VHVEG")
    t = view[view["Risk"].isin(risk_pick)]
    if search:
        t = t[t["customerID"].str.contains(search.strip(), case=False, na=False)]
    t = t.sort_values("ChurnProbability", ascending=False)
    show = ["customerID", "ChurnProbability", "Risk", "SuggestedAction", "Contract", "tenure",
            "MonthlyCharges", "InternetService", "PaymentMethod", "TechSupport"]
    st.caption(f"{len(t):,} customers")
    shown = t[show].copy()
    shown["ChurnProbability"] = shown["ChurnProbability"] * 100
    st.dataframe(shown, hide_index=True, width="stretch", height=480,
                 column_config={
                     "ChurnProbability": st.column_config.ProgressColumn("Churn probability", format="%.0f%%", min_value=0, max_value=100),
                     "SuggestedAction": "Suggested action",
                     "tenure": "Tenure (months)",
                     "MonthlyCharges": st.column_config.NumberColumn("Monthly charges", format="%.2f"),
                 })
    st.download_button("Download this list as CSV", t[show].to_csv(index=False).encode("utf-8"),
                       "customerguard_predictions.csv", "text/csv")

# ------------------------------------------------------------------ simulator
with tab_sim:
    st.markdown('<div class="section">Score a single customer</div>', unsafe_allow_html=True)
    st.markdown('<div class="caption">Start from a real customer or the typical profile, change the details, and see how the risk moves.</div>',
                unsafe_allow_html=True)
    pick = st.selectbox("Start from", ["Typical customer"] + view.sort_values("ChurnProbability", ascending=False)["customerID"].head(200).tolist())
    if pick == "Typical customer":
        seed = {c: (df[c].median() if pd.api.types.is_numeric_dtype(df[c]) else df[c].mode()[0]) for c in feature_cols}
    else:
        seed = df.loc[df["customerID"] == pick, feature_cols].iloc[0].to_dict()

    left, right = st.columns([1.5, 1])
    with left:
        cols = st.columns(3)
        vals = {}
        cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
        for i, ccol in enumerate(cat_cols):
            opts = sorted(df[ccol].dropna().unique())
            vals[ccol] = cols[i % 3].selectbox(ccol, opts, index=opts.index(seed[ccol]) if seed[ccol] in opts else 0, key=f"s_{ccol}")
        nc = st.columns(3)
        vals["tenure"] = nc[0].slider("tenure (months)", 0, 72, int(seed["tenure"]))
        vals["MonthlyCharges"] = nc[1].number_input("MonthlyCharges", 0.0, 500.0, float(seed["MonthlyCharges"]), 1.0)
        vals["TotalCharges"] = nc[2].number_input("TotalCharges", 0.0, 20000.0,
                                                  float(round(vals["tenure"] * vals["MonthlyCharges"], 2)), 10.0)
    row = pd.DataFrame([vals])[feature_cols]
    p = float(pipeline.predict_proba(row)[0, 1])
    band = "Low" if p < med_t else ("Medium" if p < high_t else "High")
    with right:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=44)),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=INK, thickness=0.22),
                       steps=[dict(range=[0, med_t * 100], color="#CFE8DE"),
                              dict(range=[med_t * 100, high_t * 100], color="#F6E2B8"),
                              dict(range=[high_t * 100, 100], color="#F0C4BB")])))
        st.plotly_chart(layout(fig, 270), width="stretch")
        st.markdown(f"**{band} risk.** This is a model estimate, not a certainty.")
        rr = {**vals, "Risk": band}
        st.markdown(f"Suggested action: **{suggest_action(rr)}**")

# ------------------------------------------------------------------ model performance
with tab_model:
    if not metrics:
        st.info("Run `python train.py` to generate model metrics.")
    else:
        best = metrics["best_model"]
        m = metrics["results"][best]
        st.markdown(f'<div class="section">Selected model: {best}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="caption">Chosen by cross-validated ROC-AUC on {metrics["n_train"]:,} training customers. '
                    f'Scores below come from {metrics["n_test"]:,} held-out customers the model never saw during selection.</div>',
                    unsafe_allow_html=True)
        k = st.columns(5)
        for col, (lab, key) in zip(k, [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
                                       ("F1 score", "f1"), ("ROC-AUC", "roc_auc")]):
            kpi(col, lab, f"{m[key]:.2f}")
        st.write("")

        x, y_, z = st.columns([1.2, 1, 1.2])
        with x:
            st.markdown('<div class="section">Model comparison</div>', unsafe_allow_html=True)
            names = list(metrics["results"].keys())
            fig = go.Figure()
            for key, lab, colr in [("recall", "Recall", RISK_COLORS["High"]), ("precision", "Precision", TEAL), ("roc_auc", "ROC-AUC", "#7F9AA6")]:
                fig.add_bar(name=lab, x=names, y=[metrics["results"][nm][key] for nm in names], marker_color=colr)
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(layout(fig, 320), width="stretch")
        with y_:
            st.markdown('<div class="section">Confusion matrix</div>', unsafe_allow_html=True)
            cm = metrics["confusion"]
            z_ = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            fig = go.Figure(go.Heatmap(z=z_, x=["Predicted stay", "Predicted leave"], y=["Actually stayed", "Actually left"],
                                       colorscale=[[0, "#EEF3F4"], [1, TEAL]], showscale=False,
                                       text=z_, texttemplate="%{text}", textfont=dict(size=18)))
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(layout(fig, 320), width="stretch")
        with z:
            st.markdown('<div class="section">ROC curve</div>', unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_scatter(x=metrics["roc"]["fpr"], y=metrics["roc"]["tpr"], mode="lines", line=dict(color=TEAL, width=3), name="Model")
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dash"), name="Chance")
            fig.update_xaxes(title="False positive rate")
            fig.update_yaxes(title="True positive rate")
            st.plotly_chart(layout(fig, 320), width="stretch")

        st.markdown('<div class="section">What drives churn</div>', unsafe_allow_html=True)
        st.markdown('<div class="caption">Permutation importance: how much the model\'s ROC-AUC drops when a column is shuffled.</div>', unsafe_allow_html=True)
        imp = pd.DataFrame(metrics["importance"]).sort_values("importance")
        fig = go.Figure(go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=TEAL))
        st.plotly_chart(layout(fig, 380), width="stretch")

st.caption("Churn probabilities are model estimates, not guarantees. Customers in the sample data were also used to train the model, "
           "so scores on this dataset look better than they would on brand-new customers.")
