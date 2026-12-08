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
st.title("SHIVAYA | Quantitative Institutional Market Predictor")
st.caption("NIFTY + SENSEX · Mathematical daily forecasts · Walk-forward validation · FII/PRO positioning")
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
    return "—" if pd.isna(v) else f"{v * 100:.1f}%"

def show_probability_block(title, result):
    st.markdown(f"**{title}**")
    if not result or not result.get("ready"):
        st.info((result or {}).get("reason", "Not enough history to calculate this forecast."))
        return
    probs = result["probabilities"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Bearish", pct(probs["bearish"]))
    c2.metric("Sideways", pct(probs["sideways"]))
    c3.metric("Bullish", pct(probs["bullish"]))
    st.write(f"**Model direction:** {result['direction']}  ·  **Expected move:** {result['expected_return'] * 100:+.3f}% ({result['expected_points']:+,.1f} points)")
    if not pd.isna(result["historical_accuracy"]):
        st.caption(f"Walk-forward class accuracy: {result['historical_accuracy'] * 100:.1f}% across {result['tested_forecasts']} completed forecasts. Directional accuracy excluding sideways: {pct(result['directional_accuracy'])}.")
    st.caption(f"Training observations: {result['train_samples']} · Highest class probability: {pct(result['max_probability'])}")

def show_index(name, pricefile):
    st.subheader(name)
    px = read_csv(DATA / pricefile)
    if px.empty:
        st.warning("No Dhan daily price history found. Fetch price history from the sidebar.")
        return
    if inst.empty:
        st.warning("No NSE participant history found. Quantitative price-only forecasts can still run, but institutional features will be neutral.")
        scored = add_price_confirmation(px, pd.DataFrame(columns=["date", "institutional_score"]))
    else:
        scored = add_price_confirmation(px, inst)
    fc = make_forecast(scored)
    q = run_quant_forecast(px, inst if not inst.empty else None)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Legacy directional score", fc["score"], help="Original score, not probability")
    c2.metric("Legacy bias", fc["label"])
    c3.metric("Legacy CE / PE bias", fc["ce_pe_bias"])
    c4.metric("Latest close", f'{fc["close"]:,.2f}')
    if q.get("ready"):
        st.divider()
        st.markdown("### Quant V2 — next trading session")
        st.caption(f"Forecast origin: {q['as_of']} · {q['observations']} daily candles · Separate models for gap, intraday and close-to-close movement")
        show_probability_block("1. Closing direction (next close vs latest close)", q["close"])
        low = q["close"].get("expected_range_low")
        high = q["close"].get("expected_range_high")
        if low is not None and high is not None:
            st.info(f"ATR-based reference range (not a probability interval): {low:,.2f} – {high:,.2f}")
        col_a, col_b = st.columns(2)
        with col_a:
            show_probability_block("2. Opening gap (next open vs latest close)", q["opening_gap"])
        with col_b:
            show_probability_block("3. Intraday direction (next close vs next open)", q["intraday"])
    else:
        st.warning("Quant V2 is not ready: " + q.get("reason", "More daily candles are required."))
    flags = []
    if fc["fii_short_covering"]: flags.append("FII short covering")
    if fc["fii_fresh_short"]: flags.append("FII fresh short buildup")
    if fc["fii_long_unwinding"]: flags.append("FII long unwinding")
    if fc["fii_long_build"]: flags.append("FII long buildup")
    st.write("**Latest institutional events:** " + (", ".join(flags) if flags else "No dominant FII futures event detected"))
    if fc.get("fii_pro_divergence", False):
        st.warning("FII vs PRO disagreement: " + fc.get("fii_pro_divergence_label", "Opposing institutional positioning") + ". Reduce conviction and wait for price confirmation.")
    else:
        st.success("No material FII–PRO disagreement detected in the latest session.")
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=scored["date"], open=scored["open"], high=scored["high"], low=scored["low"], close=scored["close"], name=name))
    fig.add_trace(go.Scatter(x=scored["date"], y=scored["ema20"], name="EMA 20", line=dict(width=1)))
    fig.update_layout(height=430, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=25, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Legacy historical signal backtest**")
    btcols = st.columns(3)
    for i, n in enumerate([1, 2, 3]):
        bt = backtest(scored, n)
        btcols[i].metric(f"{n}-day legacy hit rate", "—" if pd.isna(bt["accuracy"]) else f'{bt["accuracy"] * 100:.1f}%', f'{bt["trades"]} signals')
    display_cols = [c for c in ["date", "close", "institutional_score", "price_score", "directional_score", "bias", "ce_pe_bias", "fii_pro_divergence_label"] if c in scored]
    st.dataframe(scored.tail(15)[display_cols], use_container_width=True, hide_index=True)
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
    tabs = st.tabs(["NIFTY", "SENSEX", "Institutional history", "Methodology"])
    with tabs[0]:
        show_index("NIFTY", "nifty_prices.csv")
    with tabs[1]:
        show_index("SENSEX", "sensex_prices.csv")
    with tabs[2]:
        st.subheader("FII / PRO positioning history")
        cols = [c for c in ["date", "fii_fut_net", "pro_fut_net", "fii_call_net", "fii_put_net", "pro_call_net", "pro_put_net", "institutional_score", "fii_pro_divergence_label"] if c in inst]
        if not inst.empty:
            st.line_chart(inst.set_index("date")[["fii_fut_net", "pro_fut_net"]])
            st.dataframe(inst[cols].tail(60), use_container_width=True, hide_index=True)
    with tabs[3]:
        st.markdown("""
### Quant V2 methodology
- Daily returns: close-to-close returns over 1, 2, 3, 5, 10 and 20 sessions.
- Candle structure: gap, open-to-close return, body strength, wick size, close location and range.
- Volatility: ATR(14), ATR percentage, 5/20-session realised volatility and range relative to ATR.
- Trend/momentum: RSI(14), EMA 5/20/50 distance and return z-score.
- Institutional context: robust-normalised FII/PRO futures and options-proxy shifts plus divergence flag.
- Three separate next-session targets: opening gap, open-to-close intraday return, and close-to-close return.
- Each target has bearish/sideways/bullish classes using a volatility-aware neutral band.
- Multinomial logistic model is refitted in a walk-forward process. Each historical forecast uses only outcomes available by that forecast date.
- Reported accuracy is an out-of-sample historical diagnostic, not a guarantee or calibrated probability.
- ATR reference range is not a statistical confidence interval.
- NSE participant-wise OI is aggregate index derivatives positioning and cannot isolate NIFTY from SENSEX. The same institutional overlay is used for both.
- Daily candles cannot provide intraday 5-minute entries, option premium forecasts, or live VWAP. Those require separate intraday and option-chain datasets.
- This is a research prototype. Include transaction costs, slippage and execution constraints before considering any strategy.
        """)
