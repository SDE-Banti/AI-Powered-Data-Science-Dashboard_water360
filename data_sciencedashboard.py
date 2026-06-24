"""
AI-Powered Data Science Dashboard
=================================
Streamlit app: ingest tabular data (mock market, public JSON API, or CSV upload),
visualize it, and produce structured AI insights via OpenRouter free models.

Run: streamlit run data_sciencedashboard.py
"""

import json
import time
from datetime import datetime
from io import StringIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st


# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI-Powered Data Science Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_TIMEOUT = 30
PRIMARY_COLOR = "#00FFCC"
ACCENT_COLOR = "#FF6B6B"
PALETTE = ["#00FFCC", "#FF6B6B", "#FFD93D", "#6BCB77", "#4D96FF", "#C780FA"]


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
st.sidebar.title("Configuration ⚙️")
st.sidebar.markdown("---")

# API key (persist across reruns)
if "openrouter_key" not in st.session_state:
    st.session_state.openrouter_key = ""

openrouter_key = st.sidebar.text_input(
    "Enter OpenRouter API Key:",
    value=st.session_state.openrouter_key,
    type="password",
    help="Get a free key at https://openrouter.ai/",
)
st.session_state.openrouter_key = openrouter_key
st.sidebar.markdown("[🔑 Get a free API key](https://openrouter.ai/)")

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 AI Model")

# Curated free OpenRouter models (verified available mid-2025/2026)
model_options = {
    "Auto-Route Free Models": "openrouter/free",
    "Llama 3.3 70B Instruct (Free)": "meta-llama/llama-3.3-70b-instruct:free",
    "DeepSeek R1 (Free Reasoning)": "deepseek/deepseek-r1:free",
    "DeepSeek Chat V3 (Free)": "deepseek/deepseek-chat-v3:free",
    "Qwen 3 Coder (Free Analysis)": "qwen/qwen3-coder:free",
    "Google Gemma 3 27B (Free)": "google/gemma-3-27b-it:free",
    "Mistral Small 3.1 24B (Free)": "mistralai/mistral-small-3.1-24b-instruct:free",
}
selected_model = st.sidebar.selectbox(
    "Choose AI Insights Model:",
    list(model_options.keys()),
    help="All listed models are free-tier on OpenRouter. Auto-Route picks best for the prompt.",
)
model_id = model_options[selected_model]

st.sidebar.markdown("---")
st.sidebar.subheader("📥 Data Source")
data_source = st.sidebar.radio(
    "Choose data source:",
    ["Mock Market Engine", "Upload CSV File", "Custom Public API URL"],
    help="Mock generates synthetic OHLCV-style data. CSV uploads your own file. API fetches JSON from a public endpoint.",
)
api_url = ""
uploaded_file = None
if data_source == "Custom Public API URL":
    api_url = st.sidebar.text_input(
        "API Endpoint URL (must return JSON):",
        value="http://80.225.234.15:8080/api/tasks",
        help="Paste any URL that returns a JSON array of objects (or an object with a 'data'/'tasks'/etc. key holding one). The dashboard auto-detects the schema.",
    )
elif data_source == "Upload CSV File":
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.caption("Built with Streamlit · Plotly · OpenRouter")


# ---------------------------------------------------------------------------
# DATA INGESTION
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60, show_spinner=False)
def fetch_api_json(url: str):
    """Fetch a JSON resource. Returns (data, error_message)."""
    try:
        if not url or not url.startswith(("http://", "https://")):
            return None, "URL must start with http:// or https://"
        res = requests.get(url, timeout=10)
        if res.status_code != 200:
            return None, f"HTTP {res.status_code} from endpoint"
        try:
            return res.json(), None
        except ValueError:
            # Try wrapped / nested shapes
            text = res.text.strip()
            if text.startswith(("{", "[")):
                return json.loads(text), None
            return None, "Endpoint did not return valid JSON"
    except requests.exceptions.Timeout:
        return None, "Request timed out (>10s)"
    except requests.exceptions.ConnectionError:
        return None, "Could not connect to endpoint"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def _flatten_record(rec: dict) -> dict:
    """Flatten one level of nested dicts for DataFrame compatibility."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                out[f"{k}.{k2}"] = v2
        else:
            out[k] = v
    return out


def json_to_dataframe(payload) -> tuple[pd.DataFrame | None, str | None]:
    """Best-effort conversion of arbitrary JSON to a DataFrame."""
    try:
        if isinstance(payload, list):
            if not payload:
                return None, "Empty JSON array"
            if all(isinstance(x, dict) for x in payload):
                flat = [_flatten_record(x) for x in payload]
                return pd.DataFrame(flat), None
            return pd.DataFrame({"value": payload}), None
        if isinstance(payload, dict):
            if not payload:
                return None, "Empty JSON object"
            # Common wrapper patterns
            for key in ("data", "results", "items", "records", "rows", "tasks", "task_list"):
                if key in payload and isinstance(payload[key], list) and payload[key]:
                    flat = [_flatten_record(x) if isinstance(x, dict) else {"value": x} for x in payload[key]]
                    return pd.DataFrame(flat), None
            # dict of {col: [values,...]} or {col: scalar}
            if all(isinstance(v, list) for v in payload.values()):
                return pd.DataFrame(payload), None
            return pd.DataFrame([payload]), None
        return None, "Unsupported JSON shape (need array of objects or column dict)"
    except Exception as e:
        return None, f"Could not build DataFrame: {e}"


def generate_mock_market(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Synthetic OHLCV-style series for demos."""
    np.random.seed(seed)
    dates = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="D")
    drift = 0.0005
    vol = 0.02
    log_rets = np.random.normal(drift, vol, size=n)
    close = 100 * np.exp(np.cumsum(log_rets))
    open_ = close * (1 + np.random.normal(0, 0.005, size=n))
    high = np.maximum(open_, close) * (1 + np.abs(np.random.normal(0, 0.008, size=n)))
    low = np.minimum(open_, close) * (1 - np.abs(np.random.normal(0, 0.008, size=n)))
    volume = np.random.randint(10_000, 50_000, size=n)
    return pd.DataFrame({
        "Timestamp": dates,
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    })


def load_csv(file) -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = pd.read_csv(file)
        if df.empty:
            return None, "CSV is empty"
        return df, None
    except Exception as e:
        return None, f"Could not parse CSV: {e}"


def load_dashboard_data(source: str, url: str, uploaded):
    """Route to the right loader. Returns (df, raw_payload, source_label, error)."""
    if source == "Mock Market Engine":
        df = generate_mock_market()
        return df, None, "Mock Market Engine (synthetic OHLCV)", None
    if source == "Upload CSV File":
        if uploaded is None:
            return None, None, "CSV Upload", "Please upload a CSV file in the sidebar"
        df, err = load_csv(uploaded)
        return df, None, f"CSV: {uploaded.name}", err
    if source == "Custom Public API URL":
        payload, err = fetch_api_json(url)
        if err:
            return None, payload, f"API: {url}", err
        df, conv_err = json_to_dataframe(payload)
        return df, payload, f"API: {url}", conv_err
    return None, None, "Unknown", "Invalid source"


df, raw_payload, source_label, data_error = load_dashboard_data(
    data_source, api_url, uploaded_file
)


# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.title("📊 AI-Powered Data Science Dashboard")
st.caption(f"Source: **{source_label}** · Loaded at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
st.markdown("---")

if data_error:
    st.error(f"❌ {data_error}")
    st.info("Try a different data source, or fix the URL/upload.")

if df is None or df.empty:
    st.warning("No data available. Configure a source in the sidebar to begin.")
    st.stop()


# ---------------------------------------------------------------------------
# DATA NORMALIZATION
# ---------------------------------------------------------------------------
# Try to coerce object columns to numeric where possible (e.g. "1,234" → 1234)
for col in df.columns:
    if df[col].dtype == "object":
        coerced = pd.to_numeric(
            df[col].astype(str).str.replace(",", "").str.replace("$", "").str.strip(),
            errors="coerce",
        )
        if coerced.notna().sum() >= max(1, int(0.8 * len(df))):
            df[col] = coerced

# Identify column types
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns.tolist()
text_cols = df.select_dtypes(include=["object"]).columns.tolist()

# Try to parse a date column if none is typed as datetime
if not datetime_cols:
    for col in text_cols[:3]:
        try:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().sum() >= max(1, int(0.8 * len(df))):
                df[col] = parsed
                datetime_cols.append(col)
                if col in text_cols:
                    text_cols.remove(col)
                break
        except Exception:
            pass


# ---------------------------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("🔧 Filters")

# Date range filter
date_col = None
if datetime_cols:
    date_col = datetime_cols[0]
    min_d, max_d = df[date_col].min().date(), df[date_col].max().date()
    dr = st.sidebar.date_input("Date range", (min_d, max_d), min_value=min_d, max_value=max_d)
    if isinstance(dr, tuple) and len(dr) == 2:
        start, end = dr
        df = df[(df[date_col].dt.date >= start) & (df[date_col].dt.date <= end)]

# Numeric range filters
for col in numeric_cols[:3]:  # cap to first 3 to keep sidebar short
    if df[col].nunique() > 5:
        lo, hi = float(df[col].min()), float(df[col].max())
        rng = st.sidebar.slider(f"{col} range", lo, hi, (lo, hi))
        df = df[(df[col] >= rng[0]) & (df[col] <= rng[1])]


# ---------------------------------------------------------------------------
# DATA QUALITY PANEL
# ---------------------------------------------------------------------------
with st.expander("📋 Data Quality Report", expanded=False):
    qc1, qc2, qc3, qc4 = st.columns(4)
    qc1.metric("Rows", f"{len(df):,}")
    qc2.metric("Columns", f"{df.shape[1]}")
    qc3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    qc4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

    dq_left, dq_right = st.columns(2)
    with dq_left:
        st.markdown("**Column types**")
        st.dataframe(
            pd.DataFrame({
                "dtype": df.dtypes.astype(str),
                "non_null": df.notna().sum(),
                "unique": df.nunique(),
            }),
            width="stretch",
        )
    with dq_right:
        st.markdown("**Numeric summary**")
        if numeric_cols:
            st.dataframe(df[numeric_cols].describe().T, width="stretch")
        else:
            st.info("No numeric columns detected.")


# ---------------------------------------------------------------------------
# KPI METRICS
# ---------------------------------------------------------------------------
st.markdown("### 🎯 Key Metrics")
k1, k2, k3, k4 = st.columns(4)

# Heuristics: prefer OHLC if present, else first numeric col
ohlc_cols = {c.lower(): c for c in df.columns}
close_col = next((ohlc_cols[k] for k in ("close", "metric_value", "value", "price") if k in ohlc_cols), None)
volume_col = next((ohlc_cols[k] for k in ("volume", "vol") if k in ohlc_cols), None)
primary_col = close_col or (numeric_cols[0] if numeric_cols else None)

# Detect project-tasks data (Water360-style) and render a purpose-built view
_task_cols = {c.lower() for c in df.columns}
is_project_tasks = (
    "status" in _task_cols and
    "key_person" in _task_cols and
    ("due_date" in _task_cols or "project_name" in _task_cols)
)

if is_project_tasks:
    # Normalize the columns we care about
    for needed in ["status", "key_person", "project_name", "due_date", "completed_at", "delay_days", "days_allocated", "remark_count"]:
        if needed not in df.columns:
            df[needed] = None
    df["due_date_parsed"] = pd.to_datetime(df["due_date"], errors="coerce")
    df["completed_at_parsed"] = pd.to_datetime(df["completed_at"], errors="coerce")

    # Status counts
    status_counts = df["status"].fillna("unknown").value_counts().to_dict()
    total = int(sum(status_counts.values()))

    # Person breakdown
    by_person = (
        df.assign(_status=df["status"].fillna("unknown"))
        .groupby(["_status", "key_person"], dropna=False)
        .size()
        .reset_index(name="count")
    )

    # Top delayed items
    delay_series = pd.to_numeric(df["delay_days"], errors="coerce").fillna(0)
    top_delayed = df.assign(_delay=delay_series).nlargest(8, "_delay")[
        ["sl_no", "description", "key_person", "status", "due_date", "_delay"]
    ] if "sl_no" in df.columns else df.assign(_delay=delay_series).nlargest(8, "_delay")[
        ["description", "key_person", "status", "due_date", "_delay"]
    ]

    # Overwrite the generic KPI row with project-tasks metrics
    st_cols = st.columns(5)
    completed = status_counts.get("completed", 0)
    overdue = status_counts.get("overdue", 0)
    pending = status_counts.get("pending", 0)
    inprog = status_counts.get("in_progress", 0) + status_counts.get("in-progress", 0)
    st_cols[0].metric("Total tasks", f"{total:,}")
    st_cols[1].metric("✅ Completed", f"{completed}")
    pct_c = (completed / total * 100) if total else 0
    st_cols[1].caption(f"{pct_c:.0f}% of total")
    st_cols[2].metric("⏳ Overdue", f"{overdue}")
    pct_o = (overdue / total * 100) if total else 0
    st_cols[2].caption(f"{pct_o:.0f}% of total")
    st_cols[3].metric("📋 Pending", f"{pending}")
    st_cols[4].metric("🚧 In progress", f"{inprog}")

    st.markdown("")

    # Project-tasks visualizations
    proj_tabs = st.tabs([
        "📊 Status & People", "⏱️ Delays", "📅 Timeline", "📝 Task Table"
    ])

    with proj_tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            status_df = pd.DataFrame(
                [{"status": k, "count": v} for k, v in status_counts.items()]
            ).sort_values("count", ascending=False)
            color_map = {
                "completed": "#6BCB77", "overdue": "#FF6B6B",
                "pending": "#FFD93D", "in_progress": "#4D96FF",
                "in-progress": "#4D96FF", "unknown": "#888",
            }
            fig = px.bar(
                status_df, x="status", y="count", color="status",
                color_discrete_map=color_map, title="Task status breakdown",
                text="count",
            )
            fig.update_layout(template="plotly_dark", height=380, showlegend=False)
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, width="stretch")
        with c2:
            if not by_person.empty:
                pivot = by_person.pivot_table(
                    index="key_person", columns="_status", values="count", fill_value=0
                )
                fig = px.imshow(
                    pivot.values, x=list(pivot.columns), y=list(pivot.index),
                    aspect="auto", color_continuous_scale="Viridis",
                    text_auto=True, title="Tasks by person × status",
                )
                fig.update_layout(template="plotly_dark", height=380)
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No person data.")

    with proj_tabs[1]:
        c1, c2 = st.columns([1, 1])
        with c1:
            if "project_name" in df.columns and df["project_name"].notna().any():
                proj_delay = (
                    df.assign(_delay=delay_series)
                    .groupby("project_name")["_delay"]
                    .agg(["sum", "mean", "max", "count"])
                    .reset_index()
                    .sort_values("sum", ascending=False)
                )
                fig = px.bar(
                    proj_delay, x="project_name", y="sum",
                    title="Total delay days by project", text="sum",
                    color_discrete_sequence=[ACCENT_COLOR],
                )
                fig.update_layout(template="plotly_dark", height=380, xaxis_title="")
                fig.update_traces(textposition="outside")
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No project_name column.")
        with c2:
            st.markdown("**Top 8 most-delayed tasks**")
            st.dataframe(top_delayed, width="stretch", hide_index=True, height=340)

    with proj_tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            if df["due_date_parsed"].notna().any():
                by_date = (
                    df.dropna(subset=["due_date_parsed"])
                    .assign(month=df["due_date_parsed"].dt.to_period("M").astype(str))
                    .groupby(["month", "status"]).size()
                    .reset_index(name="count")
                )
                fig = px.bar(
                    by_date, x="month", y="count", color="status",
                    color_discrete_map=color_map, barmode="stack",
                    title="Tasks by due month × status",
                )
                fig.update_layout(template="plotly_dark", height=400, xaxis_title="")
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No parseable due_date values.")
        with c2:
            if df["due_date_parsed"].notna().any():
                scatter = df.dropna(subset=["due_date_parsed"]).copy()
                scatter["_delay"] = pd.to_numeric(scatter["delay_days"], errors="coerce").fillna(0)
                fig = px.scatter(
                    scatter, x="due_date_parsed", y="_delay",
                    color="status", color_discrete_map=color_map,
                    hover_data=[c for c in ["description", "key_person", "project_name"] if c in scatter.columns],
                    title="Delay days by due date",
                )
                fig.update_layout(template="plotly_dark", height=400)
                st.plotly_chart(fig, width="stretch")

    with proj_tabs[3]:
        display_cols = [c for c in [
            "sl_no", "description", "key_person", "status", "due_date",
            "days_allocated", "delay_days", "completed_at", "completed_by",
            "project_name", "remark_count", "remarks", "phone_number",
        ] if c in df.columns]
        st.dataframe(df[display_cols], width="stretch", height=480)
        st.download_button(
            "⬇️ Download tasks as CSV",
            df[display_cols].to_csv(index=False).encode("utf-8"),
            file_name=f"water360_tasks_{int(time.time())}.csv",
            mime="text/csv",
        )

    # Mark this so the generic viz tabs below are skipped
    skip_generic = True
else:
    skip_generic = False

if primary_col:
    series = df[primary_col].dropna()
    if len(series) >= 2:
        latest = float(series.iloc[-1])
        prev = float(series.iloc[-2])
        delta_pct = (latest - prev) / prev * 100 if prev != 0 else 0
        k1.metric(f"Latest {primary_col}", f"{latest:,.2f}", f"{delta_pct:+.2f}%")
    else:
        k1.metric(f"Latest {primary_col}", f"{series.iloc[-1]:,.2f}")

    if len(series) >= 20:
        ret = series.pct_change().dropna()
        k2.metric("20-day vol (σ)", f"{ret.tail(20).std() * 100:.2f}%")
        k3.metric("Cumulative return", f"{(series.iloc[-1]/series.iloc[0] - 1)*100:+.2f}%")
    if volume_col and volume_col in df.columns:
        k4.metric(f"Latest {volume_col}", f"{int(df[volume_col].iloc[-1]):,}")


# ---------------------------------------------------------------------------
# VISUALIZATIONS (generic — only for non-task data)
# ---------------------------------------------------------------------------
if not skip_generic:
    st.markdown("### 📈 Interactive Visualizations")

    viz_tabs = st.tabs(["Candlestick / Trend", "Distribution", "Correlation", "Custom Explorer"])

    with viz_tabs[0]:
        if {"Open", "High", "Low", "Close"}.issubset(df.columns) and date_col:
            fig = make_subplots(
                rows=2, cols=1, shared_xaxes=True,
                vertical_spacing=0.03, row_heights=[0.75, 0.25],
            )
            fig.add_trace(
                go.Candlestick(
                    x=df[date_col], open=df["Open"], high=df["High"],
                    low=df["Low"], close=df["Close"], name="OHLC",
                ),
                row=1, col=1,
            )
            # 20-day moving average
            ma20 = df["Close"].rolling(20).mean()
            fig.add_trace(go.Scatter(x=df[date_col], y=ma20, name="MA20",
                                     line=dict(color=PRIMARY_COLOR, width=1.5)), row=1, col=1)
            if "Volume" in df.columns:
                fig.add_trace(go.Bar(x=df[date_col], y=df["Volume"], name="Volume",
                                     marker_color=ACCENT_COLOR, opacity=0.5), row=2, col=1)
            fig.update_layout(xaxis_rangeslider_visible=False, height=560, template="plotly_dark")
            st.plotly_chart(fig, width="stretch")
        elif primary_col:
            fig = px.line(df, x=date_col, y=primary_col, title=f"{primary_col} over time")
            fig.update_traces(line_color=PRIMARY_COLOR)
            fig.update_layout(template="plotly_dark", height=520)
            st.plotly_chart(fig, width="stretch")
            if len(df) >= 20 and primary_col:
                ma20 = df[primary_col].rolling(20).mean()
                fig2 = px.line(df, x=date_col, y=[df[primary_col], ma20],
                               title=f"{primary_col} vs 20-day Moving Average")
                fig2.data[0].line.color = PRIMARY_COLOR
                fig2.data[1].line.color = ACCENT_COLOR
                fig2.update_layout(template="plotly_dark", height=420)
                st.plotly_chart(fig2, width="stretch")
        else:
            st.info("No numeric or date column available to plot.")

    with viz_tabs[1]:
        if numeric_cols:
            sel = st.selectbox("Numeric column:", numeric_cols, key="dist_col")
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(df, x=sel, nbins=40, title=f"Distribution of {sel}",
                                   color_discrete_sequence=[PRIMARY_COLOR])
                fig.update_layout(template="plotly_dark", height=420)
                st.plotly_chart(fig, width="stretch")
            with c2:
                fig = px.box(df, y=sel, title=f"Box plot of {sel}",
                             color_discrete_sequence=[ACCENT_COLOR])
                fig.update_layout(template="plotly_dark", height=420)
                st.plotly_chart(fig, width="stretch")
        else:
            st.info("No numeric columns to chart.")

    with viz_tabs[2]:
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            title="Correlation matrix")
            fig.update_layout(template="plotly_dark", height=520)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Need at least 2 numeric columns for correlation.")

    with viz_tabs[3]:
        if numeric_cols:
            cx, cy = st.columns(2)
            x_axis = cx.selectbox("X axis", numeric_cols, key="xax")
            y_axis = cy.selectbox("Y axis", [c for c in numeric_cols if c != x_axis] or numeric_cols, key="yax")
            kind = st.radio("Chart type", ["Scatter", "Line", "Bar"], horizontal=True)
            if kind == "Scatter":
                try:
                    fig = px.scatter(df, x=x_axis, y=y_axis, trendline="ols",
                                     color_discrete_sequence=[PRIMARY_COLOR])
                except Exception:
                    # statsmodels not installed → fall back to plain scatter
                    fig = px.scatter(df, x=x_axis, y=y_axis,
                                     color_discrete_sequence=[PRIMARY_COLOR])
            elif kind == "Line":
                fig = px.line(df, x=x_axis, y=y_axis)
            else:
                fig = px.bar(df, x=x_axis, y=y_axis)
            fig.update_layout(template="plotly_dark", height=520)
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No numeric columns to explore.")

with st.expander("🔍 View Raw Tabular Data"):
    st.dataframe(df, width="stretch", height=320)
    st.download_button(
        "⬇️ Download current view as CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name=f"dashboard_export_{int(time.time())}.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# AI INSIGHTS — STRUCTURED
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 🧠 AI Data Science Insights")
st.caption(
    "Insights are generated by the selected OpenRouter model. The model is asked to return a JSON "
    "object with sections (trends, anomalies, risks, recommendations, confidence) — we parse it "
    "and render each section as a card. If the model returns prose, we fall back to plain display."
)

# Build a tight data summary the LLM can actually reason over
def build_data_summary(df: pd.DataFrame, max_rows_in_sample: int = 8) -> str:
    parts = []
    parts.append(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    parts.append(f"Numeric columns: {numeric_cols}")
    parts.append(f"Datetime columns: {datetime_cols}")
    parts.append(f"Text columns: {text_cols}")
    parts.append(f"Missing values per column: {df.isna().sum().to_dict()}")
    if numeric_cols:
        parts.append("Numeric summary (describe):")
        parts.append(df[numeric_cols].describe().to_string())
    # sample
    parts.append(f"Sample (first {max_rows_in_sample} rows):")
    parts.append(df.head(max_rows_in_sample).to_string())
    return "\n".join(parts)


data_summary_str = build_data_summary(df)

SYSTEM_PROMPT = """
You are a Senior Data Scientist and Project Operations Consultant.

Analyze project, task, employee, attendance, procurement, and financial data.

Identify:

* Delays and root causes
* Bottlenecks
* Resource issues
* Cost risks
* Productivity issues
* Project health
* Future risks

Use only available data.
Never invent values.
Return valid JSON only.
"""

USER_PROMPT_TEMPLATE = """
Analyze the dataset and return STRICT JSON:

{{
"summary": "",
"project_health": {{
"on_track": "",
"at_risk": "",
"critical": []
}},
"delays": [
{{
"reason": "",
"root_cause": "",
"impact": ""
}}
],
"employee_insights": {{
"top_performers": [],
"overloaded": [],
"underutilized": []
}},
"bottlenecks": [],
"cost_risks": [],
"productivity_issues": [],
"future_risks": [],
"recommendations": [],
"kpis": {{
"completion_rate": "",
"attendance_rate": "",
"schedule_adherence": ""
}},
"confidence": "",
"data_quality_notes": ""
}}

Rules:

* Explain WHY issues occur.
* Reference columns when possible.
* Quantify impact when possible.
* If data is unavailable, state "Cannot be determined".

DATA SUMMARY:
{summary}
"""




def call_openrouter(key: str, model: str, system: str, user: str) -> dict:
    """Single chat-completions call. Returns dict with success/error."""
    try:
        res = requests.post(
            url=OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "Data Science Insights Dashboard",
            },
            data=json.dumps({
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
            }),
            timeout=DEFAULT_TIMEOUT,
        )
    except requests.exceptions.Timeout:
        return {"ok": False, "error": "Request timed out (>30s). Try again or pick a smaller model."}
    except requests.exceptions.ConnectionError:
        return {"ok": False, "error": "Could not reach OpenRouter. Check your network."}
    except Exception as e:
        return {"ok": False, "error": f"Network error: {e}"}

    if res.status_code != 200:
        return {"ok": False, "error": f"HTTP {res.status_code}: {res.text[:300]}"}

    try:
        j = res.json()
    except ValueError:
        return {"ok": False, "error": "OpenRouter returned non-JSON response"}

    try:
        content = j["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return {"ok": False, "error": f"Unexpected response shape: {str(j)[:300]}"}

    usage = j.get("usage", {})
    return {
        "ok": True,
        "content": content,
        "model": j.get("model", model),
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", "?"),
            "completion_tokens": usage.get("completion_tokens", "?"),
            "total_tokens": usage.get("total_tokens", "?"),
        },
    }


def parse_insight_json(content: str) -> tuple[dict | None, str]:
    """Try to extract JSON from the LLM response. Returns (parsed, raw_text)."""
    # Strip markdown fences if present
    text = content.strip()
    if text.startswith("```"):
        # Remove first line (```json or ```) and last ```
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    # Find first { and last }
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        candidate = text[first:last + 1]
        try:
            return json.loads(candidate), content
        except ValueError:
            pass
    return None, content


# Buttons row
btn_cols = st.columns([1, 1, 4])
generate_clicked = btn_cols[0].button(
    "🚀 Generate Insights", type="primary", width="stretch"
)
clear_clicked = btn_cols[1].button(
    "🗑️ Clear", width="stretch"
)
if clear_clicked:
    st.session_state.pop("insights_raw", None)
    st.session_state.pop("insights_parsed", None)
    st.session_state.pop("insights_meta", None)
    st.rerun()

if generate_clicked:
    if not openrouter_key:
        st.warning("⚠️ Add your OpenRouter API key in the sidebar first.")
    else:
        with st.spinner(f"🧠 Analyzing with {selected_model}…"):
            t0 = time.time()
            result = call_openrouter(
                openrouter_key, model_id, SYSTEM_PROMPT,
                USER_PROMPT_TEMPLATE.format(summary=data_summary_str[:6000]),
            )
            elapsed = time.time() - t0

        if not result["ok"]:
            st.error(f"❌ {result['error']}")
        else:
            parsed, raw = parse_insight_json(result["content"])
            st.session_state.insights_raw = raw
            st.session_state.insights_parsed = parsed
            st.session_state.insights_meta = {
                "model": result["model"],
                "usage": result["usage"],
                "elapsed_s": round(elapsed, 2),
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }


# Render cached insights
if "insights_raw" in st.session_state:
    parsed = st.session_state.get("insights_parsed")
    raw = st.session_state.insights_raw
    meta = st.session_state.get("insights_meta", {})

    # Meta header
    meta_cols = st.columns(4)
    meta_cols[0].metric("Model", meta.get("model", "—"))
    u = meta.get("usage", {})
    meta_cols[1].metric("Total tokens", u.get("total_tokens", "—"))
    meta_cols[2].metric("Elapsed (s)", meta.get("elapsed_s", "—"))
    meta_cols[3].metric("Generated at", meta.get("generated_at", "—"))

    st.markdown("")

    if parsed is None:
        st.warning(
            "Model did not return parseable JSON. Showing raw output below. "
            "Try a different model or click Regenerate."
        )
        st.markdown(raw)
    else:
        # Executive summary as a hero card
        es = parsed.get("executive_summary", "").strip()
        if es:
            st.markdown(
                f"""<div style="background:linear-gradient(90deg,#0f2027,#203a43,#2c5364);
                padding:1rem 1.25rem;border-radius:12px;border-left:4px solid {PRIMARY_COLOR};
                color:#fff;font-size:1.05rem;line-height:1.5;margin-bottom:1rem;">
                <b>📌 Executive Summary</b><br>{es}</div>""",
                unsafe_allow_html=True,
            )

        # Confidence + data quality notes
        conf = parsed.get("confidence", "").lower().strip()
        if conf:
            conf_color = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(conf, "⚪")
            dq = parsed.get("data_quality_notes", "").strip()
            st.markdown(f"**Model confidence:** {conf_color} {conf.upper()}")
            if dq:
                st.caption(f"Data quality note: {dq}")

        # Section renderer
        def render_section(title: str, items: list, emoji: str):
            if not items:
                return
            st.markdown(f"#### {emoji} {title}")
            for i, item in enumerate(items, 1):
                st.markdown(
                    f"""<div style="background:rgba(255,255,255,0.04);
                    padding:0.6rem 0.9rem;border-radius:8px;margin-bottom:0.4rem;
                    border-left:3px solid {PRIMARY_COLOR};">
                    <b>{i}.</b> {item}</div>""",
                    unsafe_allow_html=True,
                )

        section_cols = st.columns(2)
        with section_cols[0]:
            render_section("Trends", parsed.get("trends", []), "📈")
            render_section("Anomalies", parsed.get("anomalies", []), "⚠️")
        with section_cols[1]:
            render_section("Risks", parsed.get("risks", []), "🛡️")
            render_section("Recommendations", parsed.get("recommendations", []), "✅")

        # Additional metrics
        extra = parsed.get("additional_metrics", {})
        if extra and isinstance(extra, dict):
            st.markdown("#### 🔢 Additional Metrics")
            metric_cols = st.columns(min(4, len(extra)))
            for i, (k, v) in enumerate(extra.items()):
                metric_cols[i % len(metric_cols)].metric(k, str(v))

        # Raw JSON + download
        with st.expander("🧾 View raw model output (JSON)"):
            st.json(parsed if parsed else raw)
            st.download_button(
                "⬇️ Download insights as JSON",
                data=json.dumps(parsed if parsed else {"raw": raw}, indent=2),
                file_name=f"insights_{int(time.time())}.json",
                mime="application/json",
            )


# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "Tip: insights are only as good as the data. Try the **Mock Market Engine** to see the "
    "full candlestick + insights flow, then upload your own CSV for real analysis."
)
