from __future__ import annotations
import os
import urllib.request
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv
from nse_loader import download_range, normalize_participant_frame, load_uploaded_csv
from dhan_client import DhanClient
from engine import aggregate_daily, add_institutional_score, add_price_confirmation, make_forecast, backtest
from quant_engine import run_quant_forecast

load_dotenv()
st.set_page_config(page_title="SHIVAYA QUANT V2", page_icon="📊", layout="wide")
st.title("SHIVAYA | NIFTY & SENSEX Daily Market View")
st.caption("Simple daily direction · Expected opening · Intraday view · FII/PRO context")
DATA = Path("data")
DATA.mkdir(exist_ok=True)
for f in ["participants_raw.csv", "participants_normalized.csv", "nifty_prices.csv", "sensex_prices.csv"]:
    (DATA / f).touch(exist_ok=True)

PARTICIPANT_CSV_URL = (
    "https://raw.githubusercontent.com/"
    "mallikarjunasms-ctrl/SHIVAYA---DASHBOARD/"
    "nse-data/participants_normalized.csv"
)

@st.cache_data(ttl=300)
def fetch_participant_history():
    with urllib.request.urlopen(PARTICIPANT_CSV_URL, timeout=20) as response:
        return response.read()

try:
    participant_csv = fetch_participant_history()
    if participant_csv:
        (DATA / "participants_normalized.csv").write_bytes(participant_csv)
except Exception as exc:
    st.warning(f"GitHub participant data refresh failed: {exc}")

with st.sidebar:
    st.header("Data controls")
    st.info("NSE participant OI is an aggregate index-derivatives report. It cannot isolate NIFTY vs SENSEX participant positions. The same institutional overlay is shown for both indices.")
    months = st.selectbox("Participant OI lookback", ["12 months", "6 months", "3 months"], index=0)
    end_date = st.date_input("End date", value=date.today())
    start_date = end_date - timedelta(days={"12 months": 365, "6 months": 183, "3 months": 92}[months])
    if st.button("Download NSE participant reports", use_container_width=True):
        bar = st.progress(0)
        status = st.empty()
        frames, missing = download_range(start_date, end_date, lambda i, n, d: (bar.progress(i / n), status.write(f"Checking {d} ({i}/{n})")))
        if frames:
            raw = pd.concat(frames, ignore_index=True)
            raw.to_csv(DATA / "participants_raw.csv", index=False)
            normalized = pd.concat([normalize_participant_frame(f, f["report_date"].iloc[0]) for f in frames], ignore_index=True)
            normalized.to_csv(DATA / "participants_normalized.csv", index=False)
            st.success(f"Downloaded {len(frames)} reports.")
        else:
            st.error("No NSE reports downloaded. Use the official NSE All Reports page and import the participant-wise OI CSV files.")
            st.markdown("[Open NSE All Reports – Derivatives](https://www.nseindia.in/all-reports-derivatives)")
        if missing:
            st.warning(f"{len(missing)} weekdays had no report returned. Missing dates are not assumed to be zero.")
    uploads = st.file_uploader("Or upload NSE participant OI CSV files", type=["csv"], accept_multiple_files=True)
    if uploads and st.button("Import uploaded CSVs", use_container_width=True):
        imported = load_uploaded_csv(uploads)
        if not imported.empty:
            imported.to_csv(DATA / "participants_normalized.csv", index=False)
            st.success(f"Imported {len(imported)} participant rows.")
    st.divider()
    st.subheader("Dhan API")
    token = st.text_input("Access token", value=os.getenv("DHAN_ACCESS_TOKEN", ""), type="password")
    client_id = st.text_input("Client ID", value=os.getenv("DHAN_CLIENT_ID", ""))
    nifty_id = st.text_input("NIFTY security ID", value=os.getenv("NIFTY_SECURITY_ID", "13"))
    sensex_id = st.text_input("SENSEX security ID", value=os.getenv("SENSEX_SECURITY_ID", "51"))
    price_years = st.selectbox("Quant model price history", ["3 years", "5 years", "12 months"], index=0)
    if st.button("Fetch index price history", use_container_width=True):
        try:
            client = DhanClient(token, client_id)
            price_start = end_date - timedelta(days={"3 years": 1095, "5 years": 1825, "12 months": 365}[price_years])
            for name, sid in [("nifty", nifty_id), ("sensex", sensex_id)]:
                px = client.daily_index(sid, price_start, end_date)
                px.to_csv(DATA / f"{name}_prices.csv", index=False)
                st.success(f"{name.upper()}: {len(px)} daily candles downloaded.")
        except Exception as exc:
            st.error(str(exc))
    st.caption("Keep Dhan credentials private. The dashboard never places orders.")

def read_csv(path):
    try:
        df = pd.read_csv(path)
        if "date" in df:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df
    except Exception:
        return pd.DataFrame()

raw = read_csv(DATA / "participants_normalized.csv")
if not raw.empty:
    if "participant_group" not in raw.columns:
        raw = normalize_participant_frame(raw)
    inst = add_institutional_score(aggregate_daily(raw))
else:
    inst = pd.DataFrame()


def pct(v):
    return "—" if pd.isna(v) else f"{v * 100:.0f}%"

def simple_signal(result):
    """Translate model probabilities into a cautious, easy-to-read market bias."""
    if not result or not result.get("ready"):
        return ("WAIT", "Not enough reliable history to calculate a signal.", "🟡")
    probs = result["probabilities"]
    bull, bear, side = probs["bullish"], probs["bearish"], probs["sideways"]
    strongest = max(bull, bear, side)
    if side >= strongest or abs(bull - bear) < 0.08 or strongest < 0.42:
        return ("WAIT / RANGE", "The model does not show a clear directional advantage. Avoid forcing a CALL or PUT trade.", "🟡")
    if bull > bear:
        return ("BULLISH BIAS", "Prefer the CALL side only after price confirms strength. This is not an automatic buy signal.", "🟢")
    return ("BEARISH BIAS", "Prefer the PUT side only after price confirms weakness. This is not an automatic buy signal.", "🔴")

def explain_market(px, result, inst_score=None):
    notes = []
    if len(px) >= 50:
        close = float(px["close"].iloc[-1])
        ema20 = float(px["close"].ewm(span=20, adjust=False).mean().iloc[-1])
        ema50 = float(px["close"].ewm(span=50, adjust=False).mean().iloc[-1])
        notes.append("Price is above both 20-day and 50-day averages." if close > ema20 and close > ema50
                     else "Price is below both 20-day and 50-day averages." if close < ema20 and close < ema50
                     else "Price is between or crossing its 20-day and 50-day averages.")
    if result and result.get("ready"):
        p = result["probabilities"]
        notes.append(f"Model view: Bullish {pct(p['bullish'])}, Bearish {pct(p['bearish'])}, Sideways {pct(p['sideways'])}.")
    if inst_score is not None and pd.notna(inst_score):
        notes.append(f"Institutional positioning score: {float(inst_score):+.1f} (supporting context, not a trade trigger).")
    return notes

def show_index(name, pricefile):
    st.subheader(name)
    px = read_csv(DATA / pricefile)
    if px.empty:
        st.warning("Price data is missing. Use the left panel → Fetch index price history.")
        return
    px = px.sort_values("date").dropna(subset=["close"]).reset_index(drop=True)
    if inst.empty:
        scored = add_price_confirmation(px, pd.DataFrame(columns=["date", "institutional_score"]))
    else:
        scored = add_price_confirmation(px, inst)
    fc = make_forecast(scored)
    q = run_quant_forecast(px, inst if not inst.empty else None)

    if not q.get("ready"):
        st.warning("Forecast not ready: " + q.get("reason", "More price history is required."))
        st.caption(f"Available price history: {len(px)} daily candles.")
        return

    close_result = q["close"]
    signal, instruction, emoji = simple_signal(close_result)
    as_of = q.get("as_of", "unknown")
    latest_date = pd.to_datetime(px["date"].iloc[-1]).date()
    age_days = (date.today() - latest_date).days
    if age_days > 1:
        st.warning(f"DATA IS NOT CURRENT: latest price candle is {latest_date}. Refresh Dhan prices before using today's view.")
    else:
        st.caption(f"Based on latest completed daily candle: {latest_date}")

    # One clear decision area first.
    st.markdown("#### TODAY'S MARKET VIEW")
    c1, c2, c3 = st.columns([1.25, 1, 1])
    c1.metric("Market direction", f"{emoji} {signal}")
    c2.metric("Latest index value", f"{float(px['close'].iloc[-1]):,.2f}")
    c3.metric("Model expected move", f"{close_result['expected_points']:+,.0f} points")
    if signal == "WAIT / RANGE":
        st.warning(instruction)
    elif signal == "BULLISH BIAS":
        st.success(instruction)
    else:
        st.error(instruction)

    prob = close_result["probabilities"]
    st.markdown("**What the model expects for the next close**")
    p1, p2, p3 = st.columns(3)
    p1.metric("Up move", pct(prob["bullish"]))
    p2.metric("Sideways", pct(prob["sideways"]))
    p3.metric("Down move", pct(prob["bearish"]))
    st.progress(float(max(0, min(1, close_result["max_probability"]))))
    st.caption("These are model estimates, not guaranteed odds. They are not calibrated probabilities.")

    with st.expander("Why is the dashboard showing this view?", expanded=True):
        for note in explain_market(px, close_result, fc.get("institutional_score")):
            st.write("• " + note)
        if fc.get("fii_pro_divergence", False):
            st.warning("FII and PRO positions are moving differently. Treat the forecast with extra caution.")
        else:
            st.write("• No major FII–PRO disagreement was detected in the latest participant report.")

    # Opening and intraday views separated and described in everyday language.
    st.markdown("#### NEXT SESSION: OPENING AND INTRADAY")
    a, b = st.columns(2)
    with a:
        r = q.get("opening_gap", {})
        st.markdown("**1. Expected opening**")
        if r.get("ready"):
            st.write(f"**{r['direction']}**")
            st.write(f"Up {pct(r['probabilities']['bullish'])} · Flat {pct(r['probabilities']['sideways'])} · Down {pct(r['probabilities']['bearish'])}")
        else:
            st.info(r.get("reason", "Opening forecast unavailable."))
    with b:
        r = q.get("intraday", {})
        st.markdown("**2. Expected move after opening**")
        if r.get("ready"):
            st.write(f"**{r['direction']}**")
            st.write(f"Up {pct(r['probabilities']['bullish'])} · Flat {pct(r['probabilities']['sideways'])} · Down {pct(r['probabilities']['bearish'])}")
        else:
            st.info(r.get("reason", "Intraday forecast unavailable."))

    low = close_result.get("expected_range_low")
    high = close_result.get("expected_range_high")
    if low is not None and high is not None:
        st.info(f"Normal daily movement reference (ATR range): {low:,.2f} to {high:,.2f}. This is a volatility reference, not a target.")

    # Simple chart.
    st.markdown("#### INDEX PRICE TREND")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=px["date"], open=px["open"], high=px["high"], low=px["low"], close=px["close"], name=name))
    fig.add_trace(go.Scatter(x=px["date"], y=px["close"].ewm(span=20, adjust=False).mean(), name="20-day average", line=dict(width=1)))
    fig.update_layout(height=360, xaxis_rangeslider_visible=False, margin=dict(l=5, r=5, t=15, b=5))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Model reliability and historical testing"):
        st.write(f"Historical test accuracy: {pct(close_result['historical_accuracy'])} across {close_result['tested_forecasts']} completed forecasts.")
        st.write(f"Directional accuracy (excluding sideways sessions): {pct(close_result['directional_accuracy'])}.")
        st.write(f"Model trained using {close_result['train_samples']} prior observations; data through {as_of}.")
        st.caption("Historical accuracy is a diagnostic, not a promise of future performance. This model does not calculate option premiums, entry prices, stop-losses or targets.")
        btcols = st.columns(3)
        for i, n in enumerate([1, 2, 3]):
            bt = backtest(scored, n)
            btcols[i].metric(f"{n}-day legacy hit rate", "—" if pd.isna(bt["accuracy"]) else f'{bt["accuracy"] * 100:.1f}%', f'{bt["trades"]} signals')

    with st.expander("Advanced data (for review only)"):
        st.dataframe(scored.tail(10), use_container_width=True, hide_index=True)
    return scored

if inst.empty:
    st.warning("No normalized NSE participant data found yet.")
else:
    st.success(f"Participant history loaded: {inst['date'].min().date()} to {inst['date'].max().date()} · {len(inst)} sessions")
    with st.expander("Latest FII / PRO positioning", expanded=True):
        latest = inst.iloc[-1]
        previous = inst.iloc[-2] if len(inst) > 1 else None
        cols = st.columns(4)
        for i, (label, key) in enumerate([("FII net futures", "fii_fut_net"), ("PRO net futures", "pro_fut_net"), ("FII futures L/S", "fii_fut_long_short_ratio"), ("PRO futures L/S", "pro_fut_long_short_ratio")]):
            val = latest.get(key, float("nan"))
            delta_key = key.replace("_fut_net", "_fut_net_change") if key.endswith("_fut_net") else None
            delta = latest.get(delta_key, float("nan")) if delta_key else float("nan")
            cols[i].metric(label, "—" if pd.isna(val) else (f"{val:,.0f}" if "net" in key else f"{val:.3f}"),
                           None if pd.isna(delta) else f"{delta:+,.0f} vs previous session")
        if previous is None:
            st.info("Only one report session is loaded. Import at least two sessions to calculate daily changes.")
        else:
            rows = []
            for participant, prefix in [("FII", "fii"), ("PRO", "pro")]:
                now = float(latest.get(f"{prefix}_fut_net", np.nan))
                prev = float(previous.get(f"{prefix}_fut_net", np.nan))
                change = now - prev
                signal = "Net position shifted bullish" if change > 0 else ("Net position shifted bearish" if change < 0 else "No net change")
                rows.append({"Participant": participant, "Net futures": now, "Previous session": prev, "Daily net change": change, "Interpretation": signal})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    tabs = st.tabs(["NIFTY", "SENSEX", "FII / PRO data", "How to read this dashboard"])
    with tabs[0]:
        show_index("NIFTY", "nifty_prices.csv")
    with tabs[1]:
        show_index("SENSEX", "sensex_prices.csv")
    with tabs[2]:
        st.subheader("FII / PRO positioning history (supporting information)")
        cols = [c for c in ["date", "fii_fut_net", "pro_fut_net", "fii_call_net", "fii_put_net", "pro_call_net", "pro_put_net", "institutional_score", "fii_pro_divergence_label"] if c in inst]
        if not inst.empty:
            st.line_chart(inst.set_index("date")[["fii_fut_net", "pro_fut_net"]])
            st.dataframe(inst[cols].tail(60), use_container_width=True, hide_index=True)
    with tabs[3]:
        st.markdown("""
### How to read the dashboard
- **BULLISH BIAS:** the model sees a stronger chance of an upward move. Consider CALL-side setups only after live price confirms.
- **BEARISH BIAS:** the model sees a stronger chance of a downward move. Consider PUT-side setups only after live price confirms.
- **WAIT / RANGE:** the model does not see a clear advantage. Avoid forcing a trade.
- **Up / Sideways / Down percentages:** estimates from historical price behaviour and mathematical indicators. They are not guaranteed probabilities.
- **Expected points:** model-estimated next-close movement from the latest close, not an intraday target.
- **Opening:** estimates whether the next session may open above, near, or below the previous close.
- **After opening:** estimates the next session's open-to-close direction.
- **FII / PRO:** supporting institutional context only. NSE participant data is aggregate index-derivatives data and cannot isolate NIFTY from SENSEX.
- **Important:** refresh Dhan price history after each market close. This dashboard is a research aid, not an automatic CE/PE buy signal.
        """)
