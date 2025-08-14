# Streamlit Market Mapper: Technicals + (optional) News Sentiment (FinBERT)
# ------------------------------------------------------------------------
# Mobile-friendly Streamlit app for iPhone/iPad deployment on Streamlit Community Cloud.
# - Universe: S&P 500 / NASDAQ-100 / Custom tickers
# - Signals: Trend (MA slopes + MACD), Momentum (RSI/BB), Breakouts (20/55), Volume confirm,
#            Risk (ADX sweet spot + realized vol), 52w tilt, optional News sentiment (FinBERT)
# - Charts: Candles + SMAs + Bollinger Bands, RSI panel, MACD panel
# - Downloads: CSV of signals, TXT of rationales
#
# Tip: If builds fail due to heavy deps, remove `torch` and `transformers` from requirements.txt.
# The app will run fine without news sentiment.

import math
import datetime as dt
from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import streamlit as st

from ta.momentum import RSIIndicator
from ta.trend import MACD, ADXIndicator
from ta.volatility import BollingerBands

# ----- Try to enable FinBERT. If unavailable, we continue WITHOUT news sentiment.
HAS_FINBERT = True
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
except Exception:
    HAS_FINBERT = False

st.set_page_config(page_title="Market Mapper (Tech + News)", layout="centered")
st.title("📈 Market Mapper — Tech + News")

# =================== Sidebar ===================
with st.sidebar:
    st.header("⚙️ Settings")

    universe_choice = st.selectbox(
        "Universe",
        ["S&P 500", "NASDAQ-100", "Custom tickers"],
        index=0
    )

    custom_tickers = st.text_area(
        "Custom tickers (comma or space separated)",
        help="Only used when 'Custom tickers' is selected."
    )

    lookback_years = st.slider("Price history (years)", 1, 5, 2)
    news_days = st.slider("News lookback (days)", 1, 30, 10)
    max_tickers = st.number_input("Max tickers (speed control)", min_value=0, value=200, step=25,
                                  help="0 = no cap")

    st.markdown("---")
    st.subheader("📊 Filters")
    min_dollar_vol = st.number_input("Min avg dollar volume ($)", value=5_000_000, step=1_000_000)
    min_price = st.number_input("Exclude price below ($)", value=3.0, step=0.5)

    st.markdown("---")
    st.subheader("🧮 Weights")
    w_trend = st.slider("Trend", 0.0, 1.0, 0.30, 0.05)
    w_momo  = st.slider("Momentum", 0.0, 1.0, 0.20, 0.05)
    w_break = st.slider("Breakout", 0.0, 1.0, 0.15, 0.05)
    w_volc  = st.slider("Volume confirm", 0.0, 1.0, 0.10, 0.05)
    w_risk  = st.slider("Risk (ADX & vol)", 0.0, 1.0, 0.10, 0.05)
    w_valu  = st.slider("52w tilt", 0.0, 1.0, 0.05, 0.05)
    w_news  = st.slider("News sentiment", 0.0, 1.0, 0.10, 0.05, help="Only used if News API key below is set and FinBERT is available.")

    st.caption(f"Weight sum: **{w_trend + w_momo + w_break + w_volc + w_risk + w_valu + w_news:.2f}**")

    st.markdown("---")
    st.subheader("📰 News API (optional)")
    news_api_key = st.text_input("NewsAPI.org key", type="password",
                                 help="Leave blank to skip news sentiment. App runs fine without it.")

    run_scan = st.button("🚀 Run Scan", type="primary", use_container_width=True)

AS_OF = dt.date.today().isoformat()

# =================== Helpers ===================
def _clean_company_name(name: str) -> str:
    name = name or ""
    bad = ["Inc.", "Inc", "Corporation", "Corp.", "Corp", "Class A", "Class B",
           "Ltd.", "Ltd", "Holdings", "Holding", "PLC", "Plc", "S.A.", "S.A", "N.V."]
    for b in bad:
        name = name.replace(b, "")
    return " ".join(name.split()).strip()

@st.cache_data(show_spinner=False)
def get_sp500_symbols() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    tables = pd.read_html(url)
    t = tables[0]
    df = t.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B
    df["name"] = df["name"].apply(_clean_company_name)
    return df[["ticker", "name", "sector"]]

@st.cache_data(show_spinner=False)
def get_nasdaq100_symbols() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    tables = pd.read_html(url)
    table = None
    for t in tables:
        if "Ticker" in t.columns or "Ticker symbol" in t.columns:
            table = t
            break
    col = "Ticker" if "Ticker" in table.columns else "Ticker symbol"
    name_col = "Company" if "Company" in table.columns else "Company name"
    df = table.rename(columns={col: "ticker", name_col: "name"})
    df["ticker"] = df["ticker"].astype(str).str.replace(".", "-", regex=False)
    df["name"] = df["name"].apply(_clean_company_name)
    df["sector"] = ""
    return df[["ticker", "name", "sector"]]

def parse_custom_tickers(text: str) -> List[str]:
    txt = (text or "").replace("\n", " ").replace(";", " ").replace("\t", " ")
    parts = [p.strip().upper().replace(".", "-") for p in txt.replace(",", " ").split(" ") if p.strip()]
    return list(dict.fromkeys(parts))  # de-dupe, keep order

@st.cache_data(show_spinner=False)
def fetch_history(tickers: List[str], years: int) -> Dict[str, pd.DataFrame]:
    if not tickers:
        return {}
    end = dt.date.today()
    start = end - dt.timedelta(days=int(365.25 * years))
    data = yf.download(
        tickers=tickers,
        start=start,
        end=end + dt.timedelta(days=1),
        group_by="ticker",
        auto_adjust=True,
        threads=True
    )
    out = {}
    if isinstance(data.columns, pd.MultiIndex):
        for t in tickers:
            if t in data.columns.levels[0]:
                df = data[t].dropna()
                df.columns = [c.lower() for c in df.columns]
                out[t] = df
    else:
        df = data.dropna()
        df.columns = [c.lower() for c in df.columns]
        out[tickers[0]] = df
    return out

def compute_tech_features(df: pd.DataFrame) -> pd.DataFrame:
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]

    for w in [20, 50, 100, 200]:
        df[f"sma{w}"] = c.rolling(w).mean()

    def slope(series, window=20):
        y = series.tail(window).values
        x = np.arange(len(y))
        if len(y) < window:
            return np.nan
        b1 = np.polyfit(x, y, 1)[0]
        return b1 / (np.mean(y) + 1e-9)

    df["slope50"]  = df["sma50"].rolling(50).apply(lambda s: slope(pd.Series(s), 50), raw=False)
    df["slope200"] = df["sma200"].rolling(200).apply(lambda s: slope(pd.Series(s), 200), raw=False)

    rsi = RSIIndicator(close=c, window=14); df["rsi14"] = rsi.rsi()
    macd = MACD(close=c, window_slow=26, window_fast=12, window_sign=9)
    df["macd"] = macd.macd(); df["macd_signal"] = macd.macd_signal(); df["macd_hist"] = macd.macd_diff()
    adx = ADXIndicator(high=h, low=l, close=c, window=14); df["adx14"] = adx.adx()

    bb = BollingerBands(close=c, window=20, window_dev=2)
    df["bb_h"] = bb.bollinger_hband(); df["bb_l"] = bb.bollinger_lband()
    df["bb_p"] = (c - df["bb_l"]) / (df["bb_h"] - df["bb_l"])

    df["hi20"] = h.rolling(20).max(); df["lo20"] = l.rolling(20).min()
    df["hi55"] = h.rolling(55).max(); df["lo55"] = l.rolling(55).min()
    df["breakout20_up"] = (c > df["hi20"].shift(1)).astype(int)
    df["breakout55_up"] = (c > df["hi55"].shift(1)).astype(int)
    df["breakout20_dn"] = (c < df["lo20"].shift(1)).astype(int)
    df["breakout55_dn"] = (c < df["lo55"].shift(1)).astype(int)

    df["vol20"] = v.rolling(20).mean(); df["vol_ratio"] = v / (df["vol20"] + 1)

    df["ret1"] = c.pct_change()
    df["vol_20d"] = df["ret1"].rolling(20).std() * np.sqrt(252)
    df["vol_60d"] = df["ret1"].rolling(60).std() * np.sqrt(252)

    df["hi252"] = h.rolling(252).max(); df["lo252"] = l.rolling(252).min()
    df["pct_to_hi52"] = (c - df["hi252"]) / (df["hi252"] + 1e-9)
    df["pct_above_lo52"] = (c - df["lo252"]) / (df["lo252"] + 1e-9)
    return df

def subscores_from_last(df: pd.DataFrame) -> Dict[str, float]:
    x = df.iloc[-1]

    trend = 0.0
    trend += float(np.tanh(10 * (x.get("slope50", 0))) * 0.6)
    trend += float(np.tanh(10 * (x.get("slope200", 0))) * 0.2)
    trend += (1.0 if x.get("macd", 0) > x.get("macd_signal", 0) else -1.0) * 0.2
    trend = float(np.clip(trend, -1, 1))

    rsi = x.get("rsi14", 50.0)
    momentum = (rsi - 50.0) / 50.0
    bbp = x.get("bb_p", 0.5)
    momentum = 0.7 * np.clip(momentum, -1, 1) + 0.3 * (bbp - 0.5) * 2
    momentum = float(np.clip(momentum, -1, 1))

    bo = 0.0
    bo += 0.6 if x.get("breakout20_up", 0) else 0.0
    bo += 0.4 if x.get("breakout55_up", 0) else 0.0
    bo -= 0.6 if x.get("breakout20_dn", 0) else 0.0
    bo -= 0.4 if x.get("breakout55_dn", 0) else 0.0
    bo = float(np.clip(bo, -1, 1))

    volr = x.get("vol_ratio", 1.0)
    vol_confirm = float(np.clip(np.tanh(volr - 1.0), -1, 1))

    adx = x.get("adx14", 20.0)
    adx_pref = -abs((adx - 27.5) / 27.5) + 1
    vol20 = x.get("vol_20d", 0.25)
    vol_score = 1 - np.tanh(max(0, vol20 - 0.30) * 3)
    risk = float(np.clip(0.6 * adx_pref + 0.4 * vol_score, -1, 1))

    valuation_proxy = float(np.clip(-x.get("pct_to_hi52", 0.0), -1, 1))

    return {
        "trend": trend, "momentum": momentum, "breakout": bo,
        "vol_confirm": vol_confirm, "risk": risk, "valuation_proxy": valuation_proxy
    }

# -------- News sentiment (FinBERT) --------
class FinBERT:
    def __init__(self, model_name="yiyanghkust/finbert-tone", device=None):
        self.ok = HAS_FINBERT
        if not self.ok:
            return
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def score(self, texts: List[str]) -> float:
        # returns positive - negative average; 0.0 if disabled or empty
        if not texts or not self.ok:
            return 0.0
        import torch, numpy as np
        with torch.no_grad():
            pos = neg = 0.0; n = 0
            for t in texts[:20]:
                toks = self.tokenizer(t[:512], return_tensors="pt", truncation=True).to(self.device)
                logits = self.model(**toks).logits[0]
                probs = torch.softmax(logits, dim=-1).cpu().numpy()  # [neutral, positive, negative]
                pos += float(probs[1]); neg += float(probs[2]); n += 1
        n = max(n, 1)
        return float((pos / n) - (neg / n))

@st.cache_data(show_spinner=False)
def fetch_news_newsapi(query: str, days: int, api_key: str) -> List[str]:
    if not api_key:
        return []
    base = "https://newsapi.org/v2/everything"
    from_date = (dt.datetime.utcnow() - dt.timedelta(days=days)).date().isoformat()
    params = {
        "q": query,
        "from": from_date,
        "sortBy": "relevancy",
        "language": "en",
        "pageSize": 100,
        "apiKey": api_key
    }
    try:
        r = requests.get(base, params=params, timeout=20)
        r.raise_for_status()
        js = r.json()
        out = []
        for a in js.get("articles", []):
            t = (a.get("title") or "").strip()
            d = (a.get("description") or "").strip()
            txt = (t + " — " + d).strip(" —")
            if txt:
                out.append(txt)
        return out
    except Exception:
        return []

# -------- Scoring & labeling --------
def composite_score(sub: Dict[str, float], news_sent: float, weights: Dict[str, float]) -> float:
    score = (
        weights["trend"] * sub["trend"]
        + weights["momentum"] * sub["momentum"]
        + weights["breakout"] * sub["breakout"]
        + weights["vol_confirm"] * sub["vol_confirm"]
        + weights["risk"] * sub["risk"]
        + weights["valuation_proxy"] * sub["valuation_proxy"]
        + weights["news"] * news_sent
    )
    return float(np.clip(score, -1, 1))

def label_from_score(s: float, buy_thr: float, sell_thr: float) -> str:
    if s >= buy_thr:
        return "BUY"
    if s <= sell_thr:
        return "SELL"
    return "WATCH"

def rationale_text(t: str, nm: str, sub: Dict[str, float], news: float, lbl: str) -> str:
    lines = [
        f"{t} — {nm}",
        f"Label: {lbl}",
        f"  • Trend {sub['trend']:+.2f}, Momentum {sub['momentum']:+.2f}, Breakout {sub['breakout']:+.2f}",
        f"  • Volume {sub['vol_confirm']:+.2f}, Risk {sub['risk']:+.2f}, 52w tilt {sub['valuation_proxy']:+.2f}",
        f"  • News sentiment {news:+.2f}",
        "Notes: Trend = MA slopes + MACD; Momentum = RSI/BB; Breakout = 20/55-day;"
        " Risk favors ADX ~20–35 & lower vol; News uses FinBERT (optional)."
    ]
    return "\n".join(lines)

@dataclass
class Idea:
    ticker: str
    name: str
    sector: str
    price: float
    dollar_vol: float
    subs: Dict[str, float]
    news_sent: float
    score: float
    label: str
    rationale: str

# =================== Main run ===================
if run_scan:
    # 1) Universe
    if universe_choice == "S&P 500":
        uni = get_sp500_symbols()
    elif universe_choice == "NASDAQ-100":
        uni = get_nasdaq100_symbols()
    else:
        tickers = parse_custom_tickers(custom_tickers)
        if not tickers:
            st.error("Please enter at least one ticker in Custom mode.")
            st.stop()
        uni = pd.DataFrame({"ticker": tickers, "name": tickers, "sector": ""})

    if max_tickers and max_tickers > 0:
        uni = uni.head(int(max_tickers))

    # 2) Price history
    with st.status("⏬ Fetching price history…", expanded=False):
        prices = fetch_history(uni["ticker"].tolist(), years=lookback_years)

    if not prices:
        st.warning("No price data found.")
        st.stop()

    # 3) Optional: FinBERT
    use_news = bool(news_api_key.strip()) and HAS_FINBERT
    if bool(news_api_key.strip()) and not HAS_FINBERT:
        st.info("FinBERT not available on this deployment. News sentiment will be skipped.")

    finbert = FinBERT() if use_news else None

    # 4) Score all ideas
    ideas: List[Idea] = []
    progress = st.progress(0.0)
    for idx, row in uni.reset_index(drop=True).iterrows():
        tkr, nm, sec = row["ticker"], row["name"], row["sector"]
        progress.progress((idx + 1) / len(uni))

        if tkr not in prices or prices[tkr].empty:
            continue
        df = compute_tech_features(prices[tkr].copy()).dropna()
        if df.empty:
            continue

        last = df.iloc[-1]
        price = float(last["close"])
        avgvol = float(last.get("vol20", np.nan))
        dollar_vol = price * avgvol if not math.isnan(avgvol) else 0.0

        # Liquidity / price filters
        if price < min_price or dollar_vol < min_dollar_vol:
            continue

        subs = subscores_from_last(df)

        news_score = 0.0
        if use_news:
            q = f"\"{nm}\" OR {tkr} stock"
            headlines = fetch_news_newsapi(q, news_days, news_api_key)
            news_score = finbert.score(headlines)

        weights = {
            "trend": w_trend, "momentum": w_momo, "breakout": w_break,
            "vol_confirm": w_volc, "risk": w_risk, "valuation_proxy": w_valu, "news": w_news
        }
        score = composite_score(subs, news_score, weights)
        label = label_from_score(score, buy_thr=0.60, sell_thr=-0.40)
        rat = rationale_text(tkr, nm, subs, news_score, label)

        ideas.append(Idea(
            ticker=tkr, name=nm, sector=sec, price=price, dollar_vol=dollar_vol,
            subs=subs, news_sent=news_score, score=score, label=label, rationale=rat
        ))

    if not ideas:
        st.warning("No symbols passed your filters. Try lowering the dollar volume floor or the price floor.")
        st.stop()

    # 5) Results table
    df_out = pd.DataFrame([{
        "as_of": AS_OF, "ticker": i.ticker, "name": i.name, "sector": i.sector,
        "price": round(i.price, 2), "avg_dollar_vol": int(i.dollar_vol),
        "score": round(i.score, 3), "label": i.label,
        "trend": round(i.subs["trend"], 3), "momentum": round(i.subs["momentum"], 3),
        "breakout": round(i.subs["breakout"], 3), "vol_confirm": round(i.subs["vol_confirm"], 3),
        "risk": round(i.subs["risk"], 3), "tilt_52w": round(i.subs["valuation_proxy"], 3),
        "news_sent": round(i.news_sent, 3)
    } for i in ideas]).sort_values("score", ascending=False).reset_index(drop=True)

    st.success(f"Scan complete — {len(df_out)} ideas")

    # Counts
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("BUY", int((df_out["label"]=="BUY").sum()))
    with c2: st.metric("WATCH", int((df_out["label"]=="WATCH").sum()))
    with c3: st.metric("SELL", int((df_out["label"]=="SELL").sum()))

    # Filters
    with st.expander("🔎 Filter results"):
        sectors = sorted([s for s in df_out["sector"].unique() if s])
        sel_labels = st.multiselect("Labels", ["BUY", "WATCH", "SELL"], default=["BUY", "WATCH", "SELL"])
        sel_sector = st.multiselect("Sectors", sectors, default=sectors)
        min_score = st.slider("Min score", -1.0, 1.0, 0.0, 0.05)

    df_view = df_out.copy()
    if sel_sector:
        df_view = df_view[df_view["sector"].isin(sel_sector) | (df_view["sector"]=="")]
    df_view = df_view[df_view["label"].isin(sel_labels)]
    df_view = df_view[df_view["score"] >= min_score]

    st.dataframe(df_view, use_container_width=True, hide_index=True)

    # Downloads
    st.download_button("⬇️ Download CSV", data=df_view.to_csv(index=False), file_name="signals.csv", mime="text/csv")

    # 6) Chart & details
    st.markdown("---")
    st.subheader("🖼️ Chart & Details")

    pick = st.selectbox("Select a ticker", df_view["ticker"].tolist())
    idea = next(i for i in ideas if i.ticker == pick)
    data = compute_tech_features(prices[pick].copy()).dropna()

    # Price chart with SMAs & BB using Plotly (mobile pinch-zoom)
    import plotly.graph_objects as go
    import plotly.express as px

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=data.index, open=data["open"], high=data["high"], low=data["low"], close=data["close"],
        name="Price"
    ))
    for w in [20, 50, 100, 200]:
        fig.add_trace(go.Scatter(x=data.index, y=data[f"sma{w}"], name=f"SMA{w}", mode="lines"))
    fig.add_trace(go.Scatter(x=data.index, y=data["bb_h"], name="BB High", mode="lines"))
    fig.add_trace(go.Scatter(x=data.index, y=data["bb_l"], name="BB Low", mode="lines"))
    fig.update_layout(height=480, xaxis_rangeslider_visible=False, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig, use_container_width=True)

    # RSI panel
    rsi = RSIIndicator(close=data["close"], window=14).rsi()
    st.plotly_chart(px.line(x=data.index, y=rsi, labels={"x":"Date","y":"RSI(14)"}, title="RSI(14)"),
                    use_container_width=True)

    # MACD panel
    macd = MACD(close=data["close"], window_slow=26, window_fast=12, window_sign=9)
    macd_df = pd.DataFrame({
        "date": data.index,
        "macd": macd.macd(),
        "signal": macd.macd_signal(),
        "hist": macd.macd_diff()
    })
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=macd_df["date"], y=macd_df["macd"], name="MACD", mode="lines"))
    fig2.add_trace(go.Scatter(x=macd_df["date"], y=macd_df["signal"], name="Signal", mode="lines"))
    fig2.add_trace(go.Bar(x=macd_df["date"], y=macd_df["hist"], name="Hist"))
    fig2.update_layout(height=300, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig2, use_container_width=True)

    # Idea details
    st.markdown(f"**{idea.ticker} — {idea.name}**  |  Label: **{idea.label}**  |  Score: **{idea.score:.2f}**")
    st.caption(
        f"Trend {idea.subs['trend']:+.2f} • Momentum {idea.subs['momentum']:+.2f} • "
        f"Breakout {idea.subs['breakout']:+.2f} • Vol {idea.subs['vol_confirm']:+.2f} • "
        f"Risk {idea.subs['risk']:+.2f} • 52w tilt {idea.subs['valuation_proxy']:+.2f} • "
        f"News {idea.news_sent:+.2f}"
    )

    if use_news:
        st.markdown("### 📰 Recent headlines sentiment")
        q = f"\"{idea.name}\" OR {idea.ticker} stock"
        headlines = fetch_news_newsapi(q, news_days, news_api_key)
        if not headlines:
            st.info("No headlines found or API limit reached.")
        else:
            rows = []
            for h in headlines[:20]:
                s = finbert.score([h])
                rows.append({"headline": h, "sentiment": round(s, 3)})
            news_df = pd.DataFrame(rows)
            st.dataframe(news_df, use_container_width=True, hide_index=True)

    # Rationales download
    txt = "\n" + "\n".join(i.rationale for i in ideas)
    st.download_button("📝 Download rationales", data=txt, file_name="rationales.txt", mime="text/plain")

else:
    st.info("Set your preferences on the left and tap **Run Scan**.")
    st.caption("Tip: add a NewsAPI key to enable the news sentiment boost.")
