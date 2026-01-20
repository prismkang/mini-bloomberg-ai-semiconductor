import streamlit as st
import pandas as pd
import yfinance as yf
import requests
from io import StringIO
import feedparser
import urllib.parse

st.set_page_config(page_title="Mini Bloomberg", layout="wide")
st.title("📊 Mini Bloomberg – AI & Semiconductor")
st.caption("Stocks • Commodities • News")

# -----------------------------
# Defaults
# -----------------------------
DEFAULT_TICKERS = [
    "SOXX", "SMH",  # sector proxies
    "NVDA", "AMD", "TSM", "ASML", "AMAT", "LRCX", "MU"
]

# One unified period selector for the whole terminal
PERIOD_OPTIONS = {
    "5D": "5d",
    "1M": "1mo",
    "3M": "3mo",
    "6M": "6mo",
    "1Y": "1y",
    "5Y": "5y",
    "MAX": "max",
}

# FRED series IDs (free, reliable)
FRED_SERIES = {
    "WTI Crude Oil": "DCOILWTICO",     # USD/barrel
    "Brent Crude Oil": "DCOILBRENTEU", # USD/barrel
    "Copper": "PCOPPUSDM",             # USD/metric ton
}

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    tickers_text = st.text_area(
        "Tickers (comma-separated)",
        value=", ".join(DEFAULT_TICKERS),
        help="예: NVDA, AMD, TSM, ASML, SOXX"
    )
    tickers = [t.strip().upper() for t in tickers_text.split(",") if t.strip()]

    global_period_label = st.selectbox(
        "Global period (Stocks & Commodities)",
        list(PERIOD_OPTIONS.keys()),
        index=1
    )
    global_period = PERIOD_OPTIONS[global_period_label]

    interval = st.selectbox(
        "Stocks interval",
        ["1d", "1h"],
        index=0,
        help="1h는 Yahoo 데이터 특성상 기간/티커에 따라 제한될 수 있어요."
    )

    show_volume = st.checkbox("Show volume chart (stocks)", value=False)

    st.divider()
    st.header("🗞️ News")
    news_mode = st.radio("News source", ["Keywords", "Tickers"], index=0)
    max_items = st.slider("Max headlines", 5, 30, 12)
    keywords_default = "AI chip OR semiconductor OR HBM OR TSMC OR NVIDIA OR ASML"
    keywords = st.text_input("Keywords query (Google News)", value=keywords_default)

# -----------------------------
# Helpers
# -----------------------------
def arrow_from_value(x):
    if x is None or pd.isna(x):
        return "→"
    return "▲" if x > 0 else ("▼" if x < 0 else "→")

@st.cache_data(ttl=120)
def fetch_quotes_batch(tickers_list, interval="1d"):
    """
    Faster snapshot: download all tickers in one request, then compute last/prev close.
    """
    if not tickers_list:
        return pd.DataFrame(columns=["Ticker", "Price", "Chg", "Chg%", "Volume", "Dir"])

    # use 5d to safely get prev day even on weekends/holidays
    df = yf.download(
        tickers_list,
        period="5d",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )

    rows = []
    for t in tickers_list:
        try:
            # yfinance returns different shapes for single vs multiple tickers
            if isinstance(df.columns, pd.MultiIndex):
                sub = df[t].dropna()
            else:
                sub = df.dropna()

            if sub.empty or len(sub) < 2:
                rows.append({"Ticker": t, "Price": None, "Chg": None, "Chg%": None, "Volume": None, "Dir": "→"})
                continue

            last_close = float(sub["Close"].iloc[-1])
            prev_close = float(sub["Close"].iloc[-2])
            chg = last_close - prev_close
            chg_pct = (chg / prev_close) * 100 if prev_close != 0 else None
            vol = int(sub["Volume"].iloc[-1]) if "Volume" in sub.columns else None

            rows.append({
                "Ticker": t,
                "Price": last_close,
                "Chg": chg,
                "Chg%": chg_pct,
                "Volume": vol,
                "Dir": arrow_from_value(chg_pct),
            })
        except Exception:
            rows.append({"Ticker": t, "Price": None, "Chg": None, "Chg%": None, "Volume": None, "Dir": "→"})

    out = pd.DataFrame(rows)
    # sort by absolute % move (big movers first)
    if "Chg%" in out.columns:
        out["AbsChg%"] = out["Chg%"].abs()
        out = out.sort_values("AbsChg%", ascending=False).drop(columns=["AbsChg%"])
    return out

@st.cache_data(ttl=300)
def fetch_stock_history(ticker, period, interval):
    """
    Always return a flat dataframe with columns:
    Time, Close, Volume
    (avoids MultiIndex columns coming from yfinance/pandas)
    """
    hist = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if hist is None or hist.empty:
        return pd.DataFrame()

    # If MultiIndex appears, flatten it safely
    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = ["_".join([str(x) for x in col if x is not None]).strip() for col in hist.columns]

    hist = hist.reset_index()

    # Normalize time column name
    if "Datetime" in hist.columns:
        hist.rename(columns={"Datetime": "Time"}, inplace=True)
    elif "Date" in hist.columns:
        hist.rename(columns={"Date": "Time"}, inplace=True)
    else:
        hist["Time"] = hist.index

    # Find Close + Volume columns robustly
    close_col = None
    vol_col = None

    # Prefer exact matches first
    if "Close" in hist.columns:
        close_col = "Close"
    elif "Adj Close" in hist.columns:
        close_col = "Adj Close"
    else:
        # Sometimes flattened names exist (e.g., Close_SOXX)
        for c in hist.columns:
            if c.lower().startswith("close"):
                close_col = c
                break

    if "Volume" in hist.columns:
        vol_col = "Volume"
    else:
        for c in hist.columns:
            if c.lower().startswith("volume"):
                vol_col = c
                break

    if close_col is None:
        return pd.DataFrame()

    out = pd.DataFrame({
        "Time": hist["Time"],
        "Close": pd.to_numeric(hist[close_col], errors="coerce"),
    })

    if vol_col is not None:
        out["Volume"] = pd.to_numeric(hist[vol_col], errors="coerce")
    else:
        out["Volume"] = pd.NA

    out = out.dropna(subset=["Close"])
    return out

@st.cache_data(ttl=3600)
def fetch_fred_csv(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    df.columns = ["Date", "Value"]
    df["Date"] = pd.to_datetime(df["Date"])
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df.dropna().set_index("Date")
    return df

def slice_time_indexed(df, period_code):
    """
    period_code in {'5d','1mo','3mo','6mo','1y','5y','max'}
    Works for FRED series (Date index).
    """
    if df.empty or period_code == "max":
        return df

    end = df.index.max()
    if period_code == "5d":
        start = end - pd.Timedelta(days=7)
    elif period_code == "1mo":
        start = end - pd.Timedelta(days=31)
    elif period_code == "3mo":
        start = end - pd.Timedelta(days=92)
    elif period_code == "6mo":
        start = end - pd.Timedelta(days=184)
    elif period_code == "1y":
        start = end - pd.Timedelta(days=366)
    elif period_code == "5y":
        start = end - pd.Timedelta(days=5 * 366)
    else:
        start = df.index.min()
    return df[df.index >= start]

def compute_latest_change(df):
    if df.empty or len(df) < 2:
        return None, None, None
    latest = float(df["Value"].iloc[-1]) if "Value" in df.columns else float(df.iloc[-1, 0])
    prev = float(df["Value"].iloc[-2]) if "Value" in df.columns else float(df.iloc[-2, 0])
    chg = latest - prev
    chg_pct = (chg / prev) * 100 if prev != 0 else None
    return latest, chg, chg_pct

def google_news_rss(query):
    q = urllib.parse.quote(query)
    return f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"

@st.cache_data(ttl=600)
def fetch_rss(url):
    feed = feedparser.parse(url)
    items = []
    for e in feed.entries:
        title = getattr(e, "title", "").strip()
        link = getattr(e, "link", "").strip()
        published = getattr(e, "published", "") or getattr(e, "updated", "")
        if title and link:
            items.append({"title": title, "link": link, "published": published})
    return items

# -----------------------------
# Data pulls (cached)
# -----------------------------
quotes = fetch_quotes_batch(tickers)

# commodities snapshot (cached per series)
commod_rows = []
for name, sid in FRED_SERIES.items():
    df_all = fetch_fred_csv(sid)
    df = slice_time_indexed(df_all, global_period)
    latest, chg, chg_pct = compute_latest_change(df.rename(columns={df.columns[0]: "Value"}) if "Value" not in df.columns else df)
    commod_rows.append({
        "Commodity": name,
        "Price": latest,
        "Chg": chg,
        "Chg%": chg_pct,
        "Dir": arrow_from_value(chg_pct),
    })
commod_df = pd.DataFrame(commod_rows)

# -----------------------------
# TOP KPI Cards
# -----------------------------
st.subheader("🏷️ Today / Snapshot")

k1, k2, k3, k4 = st.columns(4)

# 1) Sector proxy (SOXX or SMH) if exists
def get_ticker_pct(t):
    row = quotes[quotes["Ticker"] == t]
    if row.empty:
        return None
    return float(row["Chg%"].iloc[0]) if pd.notna(row["Chg%"].iloc[0]) else None

soxx_pct = get_ticker_pct("SOXX")
smh_pct = get_ticker_pct("SMH")

with k1:
    base = "SOXX" if soxx_pct is not None else ("SMH" if smh_pct is not None else "Sector")
    val = soxx_pct if soxx_pct is not None else smh_pct
    if val is None:
        st.metric("Sector proxy", "—")
    else:
        st.metric("Sector proxy", base, f"{val:.2f}%")

# 2) Top gainer / 3) Top loser (exclude ETFs if you want)
non_etf = quotes[~quotes["Ticker"].isin(["SOXX", "SMH"])].copy()
non_etf = non_etf.dropna(subset=["Chg%"]) if "Chg%" in non_etf.columns else non_etf

top_gainer = non_etf.sort_values("Chg%", ascending=False).head(1) if not non_etf.empty else pd.DataFrame()
top_loser = non_etf.sort_values("Chg%", ascending=True).head(1) if not non_etf.empty else pd.DataFrame()

with k2:
    if top_gainer.empty:
        st.metric("Top gainer", "—")
    else:
        t = top_gainer["Ticker"].iloc[0]
        p = float(top_gainer["Chg%"].iloc[0])
        st.metric("Top gainer", t, f"{p:.2f}%")

with k3:
    if top_loser.empty:
        st.metric("Top loser", "—")
    else:
        t = top_loser["Ticker"].iloc[0]
        p = float(top_loser["Chg%"].iloc[0])
        st.metric("Top loser", t, f"{p:.2f}%")

# 4) Commodity quick direction (WTI + Copper summary)
with k4:
    wti = commod_df[commod_df["Commodity"] == "WTI Crude Oil"]
    cop = commod_df[commod_df["Commodity"] == "Copper"]
    parts = []
    if not wti.empty and pd.notna(wti["Chg%"].iloc[0]):
        parts.append(f"WTI {arrow_from_value(wti['Chg%'].iloc[0])} {float(wti['Chg%'].iloc[0]):.2f}%")
    if not cop.empty and pd.notna(cop["Chg%"].iloc[0]):
        parts.append(f"Cu {arrow_from_value(cop['Chg%'].iloc[0])} {float(cop['Chg%'].iloc[0]):.2f}%")
    st.metric("Commodities", " / ".join(parts) if parts else "—")

st.caption(f"Global period: **{global_period_label}** (stocks & commodities aligned)")

# -----------------------------
# Stocks Panel
# -----------------------------
st.divider()
st.subheader("📌 Market Snapshot (Stocks)")

display_df = quotes.copy()
st.dataframe(
    display_df[["Ticker", "Dir", "Price", "Chg", "Chg%", "Volume"]],
    use_container_width=True,
    hide_index=True,
    column_config={
        "Price": st.column_config.NumberColumn(format="%.2f"),
        "Chg": st.column_config.NumberColumn(format="%.2f"),
        "Chg%": st.column_config.NumberColumn(format="%.2f"),
        "Volume": st.column_config.NumberColumn(format="%d"),
    }
)

st.subheader("📈 Quick Stock Chart")

c1, c2 = st.columns([1, 2], vertical_alignment="top")
with c1:
    selected_stock = st.selectbox("Select a stock ticker", tickers, index=0)
    st.caption("Tip: SOXX/SMH는 섹터 흐름, NVDA/TSM/ASML은 대표주 흐름 확인용")

with c2:
    hist = fetch_stock_history(selected_stock, period=global_period, interval=interval)
    if hist.empty:
        st.warning("주식 차트 데이터를 불러오지 못했어. 티커/기간/인터벌을 바꿔봐.")
    else:
        st.line_chart(hist.set_index("Time")[["Close"]], use_container_width=True)
        if show_volume:
            st.line_chart(hist.set_index("Time")[["Volume"]], use_container_width=True)

# -----------------------------
# Commodities Panel (aligned period)
# -----------------------------
st.divider()
st.subheader("📦 Commodities Snapshot (aligned)")

st.dataframe(
    commod_df[["Commodity", "Dir", "Price", "Chg", "Chg%"]],
    hide_index=True,
    use_container_width=True,
    column_config={
        "Price": st.column_config.NumberColumn(format="%.2f"),
        "Chg": st.column_config.NumberColumn(format="%.2f"),
        "Chg%": st.column_config.NumberColumn(format="%.2f"),
    }
)

st.subheader("📈 Quick Commodity Chart")

cc1, cc2 = st.columns([1, 2], vertical_alignment="top")
with cc1:
    selected_commodity = st.selectbox("Select a commodity", list(FRED_SERIES.keys()), index=0)

with cc2:
    df_all = fetch_fred_csv(FRED_SERIES[selected_commodity])
    df = slice_time_indexed(df_all, global_period)
    st.line_chart(df, use_container_width=True)

# -----------------------------
# News Panel (RSS, cached)
# -----------------------------
st.divider()
st.subheader("📰 Industry News")

if news_mode == "Keywords":
    url = google_news_rss(keywords)
    items = fetch_rss(url)[:max_items]
    st.caption("Google News RSS (keyword-based)")
else:
    # ticker-based query
    if tickers:
        ticker_query = " OR ".join(tickers[:12])
    else:
        ticker_query = "NVDA OR AMD OR TSM OR ASML"
    q = f"({ticker_query}) (semiconductor OR AI OR chips OR foundry OR HBM)"
    url = google_news_rss(q)
    items = fetch_rss(url)[:max_items]
    st.caption("Google News RSS (ticker-based)")

if not items:
    st.warning("뉴스를 불러오지 못했어. 네트워크 상태를 확인하거나 키워드를 바꿔봐.")
else:
    for it in items:
        st.markdown(f"- [{it['title']}]({it['link']})")
        if it["published"]:
            st.caption(it["published"])

st.caption("✅ 목표: 정교한 매매 분석이 아니라, **오늘 시장 흐름(방향/세기)**을 빠르게 읽는 터미널.")
