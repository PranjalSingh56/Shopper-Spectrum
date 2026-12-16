"""Retail Analytics Dashboard: customer insights, segmentation and recommendations."""
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).parent

# ------------------------------------------------------------------ design tokens
INK, MUTED, PAPER, LINE = "#16243B", "#5B6678", "#F5F6F8", "#DDE1E8"
TEAL, AMBER, BRICK, SLATE = "#0F766E", "#D99A2B", "#B8472F", "#7C8AA5"
SEGMENT_ORDER = ["High-value", "Regular", "Occasional", "At-risk"]
SEGMENT_COLORS = {"High-value": AMBER, "Regular": TEAL, "Occasional": SLATE, "At-risk": BRICK}
SEGMENT_INFO = {
    "High-value": ("Top buyers with recent, frequent, large orders.",
                   "Offer early access and loyalty rewards."),
    "Regular": ("Steady customers with dependable repeat purchases.",
                "Cross-sell related products to grow basket size."),
    "Occasional": ("Infrequent buyers with modest spend.",
                   "Send timely reminders and seasonal offers."),
    "At-risk": ("Long inactive with low historical spend.",
                "Run a win-back campaign before they churn."),
}

st.set_page_config(page_title="Retail Analytics", page_icon="📈", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Source+Sans+3:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame {{ font-family: 'Source Sans 3', sans-serif; }}
h1, h2, h3, .hero-title {{ font-family: 'Sora', sans-serif !important; color: {INK}; letter-spacing: -0.01em; }}
.stApp {{ background: {PAPER}; }}
.block-container {{ padding-top: 2rem; max-width: 1250px; }}
.hero {{ background: {INK}; color: white; padding: 2rem 2.2rem; border-radius: 10px; margin-bottom: 1.5rem;
         border-left: 6px solid {AMBER}; }}
.hero-title {{ color: white !important; font-size: 2rem; font-weight: 700; margin: 0; }}
.hero p {{ color: #C4CCDA; margin: .5rem 0 0; max-width: 60ch; font-size: 1.05rem; }}
div[data-testid="stMetric"] {{ background: white; border: 1px solid {LINE}; border-radius: 8px; padding: 1rem 1.2rem; }}
div[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-weight: 500; }}
div[data-testid="stMetricValue"] {{ font-family: 'Sora', sans-serif; color: {INK}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ height: 46px; padding: 0 18px; border-radius: 6px 6px 0 0; color: {MUTED}; font-weight: 600; }}
.stTabs [aria-selected="true"] {{ color: {TEAL} !important; background: white; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {TEAL}; }}
.stButton > button {{ background: {TEAL}; color: white; border: 0; border-radius: 6px; font-weight: 600; padding: .5rem 1.2rem; }}
.stButton > button:hover {{ background: #0B5F59; color: white; }}
.stButton > button:focus-visible {{ outline: 3px solid {AMBER}; }}
.segment-card {{ background: white; border: 1px solid {LINE}; border-left: 6px solid var(--c); border-radius: 8px; padding: 1.2rem 1.4rem; }}
.segment-card h3 {{ margin: 0 0 .3rem; }}
.segment-card p {{ margin: .2rem 0; color: {MUTED}; }}
#MainMenu, footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=360):
    """Apply one consistent look to every Plotly chart."""
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3, sans-serif", color=INK),
        legend=dict(orientation="h", y=1.08, x=0),
    )
    fig.update_xaxes(gridcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


# ------------------------------------------------------------------ data & models
@st.cache_resource(show_spinner=False)
def load_assets():
    """Load model files. Returns (scaler, kmeans, similarity_df); missing files give None."""
    def _load(name):
        path = BASE_DIR / name
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)
    return _load("scaler.pkl"), _load("kmeans_model.pkl"), _load("item_similarity_df.pkl")


def find_data_file():
    """Locate the dataset: online_retail.csv first, then any .zip next to app.py."""
    csv = BASE_DIR / "online_retail.csv"
    if csv.exists():
        return csv
    zips = sorted(BASE_DIR.glob("*.zip"))
    return zips[0] if zips else None


def read_raw_bytes(path):
    """Return the CSV bytes from a .csv file or from the first .csv inside a .zip."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            member = next((n for n in z.namelist()
                           if n.lower().endswith(".csv") and not n.startswith("__MACOSX")), None)
            if member is None:
                return None
            return z.read(member)
    return path.read_bytes()


@st.cache_data(show_spinner="Loading transactions…")
def load_data():
    path = find_data_file()
    if path is None:
        return None
    raw = read_raw_bytes(path)
    if raw is None:
        return None
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")

    df = df.dropna(subset=["CustomerID"]).copy()
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["Description"] = df["Description"].fillna("Unknown").str.strip()
    df["TotalSpend"] = df["Quantity"] * df["UnitPrice"]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Scoring customers…")
def compute_rfm(_scaler, _kmeans):
    """RFM table for all customers, with segment labels ranked by average spend."""
    df = load_data()
    ref = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (ref - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalSpend", "sum"),
    ).reset_index()
    cols = ["Recency", "Frequency", "Monetary"]
    rfm["Cluster"] = _kmeans.predict(_scaler.transform(rfm[cols]))
    mapping = label_clusters(rfm)
    rfm["Segment"] = rfm["Cluster"].map(mapping)
    return rfm, mapping


def label_clusters(rfm):
    """Name clusters by ranking their mean Monetary value (highest first)."""
    ranked = rfm.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False).index.tolist()
    if len(ranked) == len(SEGMENT_ORDER):
        return dict(zip(ranked, SEGMENT_ORDER))
    return {c: f"Segment {i + 1}" for i, c in enumerate(ranked)}


@st.cache_data(show_spinner="Evaluating cluster counts…")
def evaluate_k(k_min=2, k_max=8):
    scaler, _, _ = load_assets()
    rfm, _ = compute_rfm(scaler, load_assets()[1])
    X = scaler.transform(rfm[["Recency", "Frequency", "Monetary"]])
    sample = X[np.random.RandomState(42).choice(len(X), min(len(X), 4000), replace=False)]
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(sample)
        rows.append((k, km.inertia_, silhouette_score(sample, km.labels_)))
    return pd.DataFrame(rows, columns=["k", "Inertia", "Silhouette"])


if find_data_file() is None:
    with st.sidebar:
        st.markdown("### Load data")
        uploaded = st.file_uploader("Upload the dataset (.csv or .zip)", type=["csv", "zip"])
        if uploaded is not None:
            name = "online_retail.csv" if uploaded.name.lower().endswith(".csv") else Path(uploaded.name).name
            (BASE_DIR / name).write_bytes(uploaded.getvalue())
            st.cache_data.clear()
            st.rerun()

scaler, kmeans, similarity_df = load_assets()
df_all = load_data()

# ------------------------------------------------------------------ sidebar filters
with st.sidebar:
    st.markdown("### Filters")
    if df_all is not None:
        d_min, d_max = df_all["InvoiceDate"].min().date(), df_all["InvoiceDate"].max().date()
        date_range = st.date_input("Order dates", (d_min, d_max), min_value=d_min, max_value=d_max)
        countries = st.multiselect("Countries", sorted(df_all["Country"].unique()),
                                   placeholder="All countries")
        st.caption("Filters apply to the Overview tab.")
    else:
        st.info("Add the dataset next to app.py to enable filters.")

df = None
if df_all is not None:
    df = df_all
    if isinstance(date_range, tuple) and len(date_range) == 2:
        df = df[df["InvoiceDate"].dt.date.between(*date_range)]
    if countries:
        df = df[df["Country"].isin(countries)]

# ------------------------------------------------------------------ header
st.markdown("""
<div class="hero">
  <p class="hero-title">Retail analytics</p>
  <p>See how sales are trending, which customer groups drive revenue,
  and which products sell together.</p>
</div>
""", unsafe_allow_html=True)

tab_overview, tab_segments, tab_recs, tab_data = st.tabs(
    ["Overview", "Customer segments", "Recommendations", "Data"])

# ------------------------------------------------------------------ overview
with tab_overview:
    if df is None:
        st.warning("The dataset (online_retail.csv or a .zip containing it) was not found. Place it next to app.py to see the overview.")
    elif df.empty:
        st.warning("No orders match these filters. Widen the date range or clear the country filter.")
    else:
        orders = df["InvoiceNo"].nunique()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Revenue", f"${df['TotalSpend'].sum():,.0f}")
        c2.metric("Customers", f"{df['CustomerID'].nunique():,}")
        c3.metric("Orders", f"{orders:,}")
        c4.metric("Average order value", f"${df['TotalSpend'].sum() / orders:,.2f}")

        st.write("")
        monthly = (df.groupby(df["InvoiceDate"].dt.to_period("M").dt.to_timestamp())["TotalSpend"]
                   .sum().reset_index())
        st.subheader("Monthly revenue")
        fig = px.area(monthly, x="InvoiceDate", y="TotalSpend", color_discrete_sequence=[TEAL],
                      labels={"InvoiceDate": "", "TotalSpend": "Revenue ($)"})
        fig.update_traces(line_width=3, fillcolor="rgba(15,118,110,0.15)")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.subheader("Revenue by country")
            by_country = (df.groupby("Country")["TotalSpend"].sum()
                          .nlargest(10).sort_values().reset_index())
            fig = px.bar(by_country, x="TotalSpend", y="Country", orientation="h",
                         color_discrete_sequence=[TEAL], labels={"TotalSpend": "Revenue ($)", "Country": ""})
            st.plotly_chart(style_fig(fig), use_container_width=True)
        with right:
            st.subheader("Best-selling products")
            top = (df.groupby("Description")["Quantity"].sum()
                   .nlargest(10).sort_values().reset_index())
            fig = px.bar(top, x="Quantity", y="Description", orientation="h",
                         color_discrete_sequence=[AMBER], labels={"Quantity": "Units sold", "Description": ""})
            st.plotly_chart(style_fig(fig), use_container_width=True)

        st.subheader("Order value distribution")
        order_value = df.groupby("InvoiceNo")["TotalSpend"].sum()
        cap = st.slider("Show orders up to ($)", 200, 5000, 1000, step=100)
        fig = px.histogram(order_value[order_value < cap], nbins=50, color_discrete_sequence=[SLATE],
                           labels={"value": "Order value ($)"})
        fig.update_layout(showlegend=False, yaxis_title="Orders", bargap=0.05)
        st.plotly_chart(style_fig(fig, 300), use_container_width=True)

# ------------------------------------------------------------------ segments
with tab_segments:
    if scaler is None or kmeans is None:
        st.warning("Model files `scaler.pkl` and `kmeans_model.pkl` were not found next to app.py.")
    else:
        rfm, mapping = (compute_rfm(scaler, kmeans) if df_all is not None else (None, None))

        st.subheader("Classify a customer")
        form_col, result_col = st.columns([1, 1.4], gap="large")
        with form_col:
            with st.form("classify"):
                recency = st.slider("Days since last order", 0, 375, 25)
                frequency = st.number_input("Number of orders", 1, 500, 12)
                monetary = st.number_input("Total spend ($)", 1.0, 350000.0, 2450.0, step=50.0)
                submitted = st.form_submit_button("Classify customer")
        with result_col:
            if submitted:
                X = pd.DataFrame([[recency, frequency, monetary]],
                                 columns=["Recency", "Frequency", "Monetary"])
                cluster = int(kmeans.predict(scaler.transform(X))[0])
                label = mapping.get(cluster, f"Segment {cluster + 1}") if mapping else f"Segment {cluster + 1}"
                desc, action = SEGMENT_INFO.get(label, ("No description available.", ""))
                st.markdown(
                    f"<div class='segment-card' style='--c:{SEGMENT_COLORS.get(label, SLATE)}'>"
                    f"<h3>{label}</h3><p>{desc}</p><p><b>Suggested action:</b> {action}</p></div>",
                    unsafe_allow_html=True)
            else:
                st.info("Enter a customer's recency, order count and spend, then select Classify customer.")

        if rfm is None:
            st.warning("Add the dataset to see how all customers are segmented.")
        else:
            st.divider()
            st.subheader("Your customer base")
            summary = rfm.groupby("Segment").agg(
                Customers=("CustomerID", "count"),
                Recency=("Recency", "mean"),
                Frequency=("Frequency", "mean"),
                Monetary=("Monetary", "mean"),
                Revenue=("Monetary", "sum"),
            ).reindex([s for s in SEGMENT_ORDER if s in rfm["Segment"].unique()]
                      + [s for s in rfm["Segment"].unique() if s not in SEGMENT_ORDER])
            summary["Revenue share"] = summary["Revenue"] / summary["Revenue"].sum()

            p1, p2 = st.columns([1, 1.5], gap="large")
            with p1:
                fig = px.pie(summary.reset_index(), names="Segment", values="Customers", hole=0.55,
                             color="Segment", color_discrete_map=SEGMENT_COLORS)
                fig.update_traces(textinfo="percent", sort=False)
                st.plotly_chart(style_fig(fig, 320), use_container_width=True)
            with p2:
                st.dataframe(
                    summary.drop(columns="Revenue").round(1),
                    use_container_width=True,
                    column_config={
                        "Recency": st.column_config.NumberColumn("Avg days since order"),
                        "Frequency": st.column_config.NumberColumn("Avg orders"),
                        "Monetary": st.column_config.NumberColumn("Avg spend", format="$%.0f"),
                        "Revenue share": st.column_config.ProgressColumn("Revenue share", format="%.0f%%",
                                                                         min_value=0, max_value=1),
                    })

            st.subheader("Segment map")
            sample = rfm.sample(min(len(rfm), 3000), random_state=42)
            fig = px.scatter_3d(sample, x="Recency", y="Frequency", z="Monetary", color="Segment",
                                color_discrete_map=SEGMENT_COLORS, opacity=0.7, hover_name="CustomerID",
                                log_y=True, log_z=True)
            fig.update_traces(marker_size=3)
            st.plotly_chart(style_fig(fig, 520), use_container_width=True)
            st.caption("Frequency and spend use log scales so heavy buyers don't hide everyone else. "
                       "Showing a random sample of up to 3,000 customers.")

            with st.expander("How many segments? Elbow and silhouette analysis"):
                if st.button("Run evaluation"):
                    ev = evaluate_k()
                    fig = go.Figure()
                    fig.add_scatter(x=ev["k"], y=ev["Inertia"], name="Inertia", mode="lines+markers",
                                    line_color=BRICK)
                    fig.add_scatter(x=ev["k"], y=ev["Silhouette"], name="Silhouette", mode="lines+markers",
                                    line_color=TEAL, yaxis="y2")
                    fig.update_layout(xaxis_title="Number of clusters (k)", yaxis_title="Inertia",
                                      yaxis2=dict(title="Silhouette score", overlaying="y", side="right"))
                    st.plotly_chart(style_fig(fig, 340), use_container_width=True)
                else:
                    st.caption("Fits a clustering model for each k from 2 to 8. This takes a few seconds.")

# ------------------------------------------------------------------ recommendations
with tab_recs:
    st.subheader("Products bought together")
    if similarity_df is None:
        st.warning("The similarity file `item_similarity_df.pkl` was not found next to app.py.")
    else:
        s1, s2 = st.columns([3, 1])
        item = s1.selectbox("Choose a product (type to search)", similarity_df.index.tolist())
        n = s2.slider("Results", 3, 10, 5)
        scores = similarity_df[item].drop(labels=[item], errors="ignore").nlargest(n)
        recs = scores.reset_index()
        recs.columns = ["Product", "Similarity"]

        a, b = st.columns([1.3, 1], gap="large")
        with a:
            fig = px.bar(recs.iloc[::-1], x="Similarity", y="Product", orientation="h",
                         color_discrete_sequence=[TEAL], labels={"Product": ""})
            st.plotly_chart(style_fig(fig, 60 + 45 * n), use_container_width=True)
        with b:
            st.dataframe(recs, use_container_width=True, hide_index=True,
                         column_config={"Similarity": st.column_config.ProgressColumn(
                             "Similarity", format="%.2f", min_value=0, max_value=1)})
        st.caption("Similarity is the cosine similarity of purchase patterns: higher means customers "
                   "who buy one product are more likely to buy the other.")

# ------------------------------------------------------------------ data
with tab_data:
    st.subheader("Cleaned transactions")
    if df_all is None:
        st.warning("The dataset (online_retail.csv or a .zip containing it) was not found. Place it next to app.py to browse the data.")
    else:
        q = st.text_input("Search product descriptions", placeholder="e.g. lantern")
        view = df_all[df_all["Description"].str.contains(q, case=False, na=False)] if q else df_all
        rows = st.slider("Rows to show", 50, 1000, 200, step=50)
        st.dataframe(view.head(rows), use_container_width=True, hide_index=True)
        st.caption(f"Showing {min(rows, len(view)):,} of {len(view):,} matching rows.")
        st.download_button("Download matching rows (CSV)", view.to_csv(index=False).encode("utf-8"),
                           file_name="transactions.csv", mime="text/csv")
