import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import date, timedelta, datetime, time as clock_time
from zoneinfo import ZoneInfo
import os
import time
import requests
import numpy as np
from predictor_engine import forecast_next_close

st.set_page_config(
    page_title="NIFTY & SENSEX Weekly Dashboard",
    page_icon="📊",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent / "dashboard_data"
DATA_DIR.mkdir(exist_ok=True)
NIFTY_FILE = DATA_DIR / "nifty_data.csv"
SENSEX_FILE = DATA_DIR / "sensex_data.csv"

COLUMNS = [
    "DAY", "Date", "GAP UP / DOWN POINTS", "INDEX OPEN", "INDEX CLOSE",
    "DIFFERENCE", "ATM STRIKE PRICE", "CALL Premium open Value",
    "CALL Premium Closing Value", "PUT Premium open Value",
    "PUT Premium Closing Value",
]
EDITABLE_COLUMNS = [c for c in COLUMNS if c not in ["DAY", "Date", "DIFFERENCE"]]

def period_options(weekday, first_date=date(2015, 1, 1), last_date=date(2035, 12, 31)):
    """Build historical and future weekly LOV entries. weekday: Monday=0 ... Sunday=6."""
    start = first_date
    while start.weekday() != weekday:
        start += timedelta(days=1)
    options = []
    while start <= last_date:
        end = start + timedelta(days=6)
        label = f"{start:%d-%b-%Y} to {end:%d-%b-%Y}"
        options.append((label, start))
        start += timedelta(days=7)
    return options

def current_period_start(weekday, today=None):
    """Return the weekly cycle start date containing today."""
    today = today or date.today()
    start = today
    while start.weekday() != weekday:
        start -= timedelta(days=1)
    return start

def session_dates(start, end):
    days = []
    d = start
    while d <= end:
        if d.weekday() < 5:  # Exclude Saturday and Sunday
            days.append(d)
        d += timedelta(days=1)
    return days

def blank_period(start):
    end = start + timedelta(days=6)
    dates = session_dates(start, end)
    rows = []
    for d in dates:
        rows.append({
            "DAY": d.strftime("%A").upper(),
            "Date": d.strftime("%d-%m-%Y"),
            **{c: pd.NA for c in COLUMNS[2:]},
        })
    return pd.DataFrame(rows, columns=COLUMNS)

def load_all(path):
    if path.exists():
        try:
            df = pd.read_csv(path)
            if "Date" in df.columns:
                for c in COLUMNS:
                    if c not in df.columns:
                        df[c] = pd.NA
                return df[COLUMNS].drop_duplicates(subset=["Date"], keep="last")
        except Exception:
            pass
    return pd.DataFrame(columns=COLUMNS)

def get_period_data(all_data, start):
    period = blank_period(start)
    if not all_data.empty:
        lookup = all_data.set_index("Date")
        for i, row in period.iterrows():
            dt = row["Date"]
            if dt in lookup.index:
                saved = lookup.loc[dt]
                if isinstance(saved, pd.DataFrame):
                    saved = saved.iloc[-1]
                for c in COLUMNS[2:]:
                    period.at[i, c] = saved.get(c, pd.NA)
    return period

def numeric(df):
    out = df.copy()
    for c in COLUMNS[2:]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["DIFFERENCE"] = out["INDEX CLOSE"] - out["INDEX OPEN"]
    out["CALL Premium Change"] = (
        out["CALL Premium Closing Value"] - out["CALL Premium open Value"]
    )
    out["PUT Premium Change"] = (
        out["PUT Premium Closing Value"] - out["PUT Premium open Value"]
    )
    return out

def fmt(x):
    if pd.isna(x):
        return "—"
    return f"{x:,.2f}".rstrip("0").rstrip(".")

def save_period(all_data, edited, path):
    combined = pd.concat([all_data, edited[COLUMNS]], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Date"], keep="last")
    combined = combined.sort_values("Date", key=lambda s: pd.to_datetime(s, format="%d-%m-%Y"))
    combined[COLUMNS].to_csv(path, index=False)


DHAN_BASE_URL = "https://api.dhan.co/v2"

INDEX_CONFIG = {
    "NIFTY 50": {
        "security_id": 13,
        "index_segment": "IDX_I",
        "option_segment": "NSE_FNO",
        "strike_step": 50,
    },
    "SENSEX": {
        "security_id": 51,
        "index_segment": "IDX_I",
        "option_segment": "BSE_FNO",
        "strike_step": 100,
    },
}

def dhan_headers():
    client_id = os.getenv("DHAN_CLIENT_ID", "").strip()
    access_token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
    if not client_id or not access_token:
        raise RuntimeError(
            "Dhan credentials are missing. Add DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN "
            "in Render → Environment."
        )
    return {
        "access-token": access_token,
        "client-id": client_id,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

def dhan_post(endpoint, payload):
    response = requests.post(
        f"{DHAN_BASE_URL}{endpoint}",
        headers=dhan_headers(),
        json=payload,
        timeout=35,
    )
    if response.status_code >= 400:
        detail = response.text[:700]
        raise RuntimeError(f"Dhan API {response.status_code} at {endpoint}: {detail}")
    try:
        body = response.json()
    except ValueError:
        raise RuntimeError(f"Dhan returned a non-JSON response for {endpoint}.")
    if isinstance(body, dict) and str(body.get("status", "")).lower() == "failure":
        raise RuntimeError(str(body.get("remarks") or body.get("message") or body)[:700])
    return body

def _to_trading_date(value):
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            # Convert epoch timestamps to the Indian market date, independent of Render's server timezone.
            return pd.to_datetime(value, unit="s", utc=True).tz_convert("Asia/Kolkata").date().isoformat()
        text_value = str(value)
        try:
            return pd.to_datetime(text_value, utc=False).date().isoformat()
        except Exception:
            return None
    except Exception:
        return None

def _find_candle_arrays(node):
    """Find a Dhan OHLC response object containing parallel arrays."""
    if isinstance(node, dict):
        keys = {str(k).lower(): k for k in node.keys()}
        time_key = next((keys[k] for k in ("timestamp", "time", "datetime") if k in keys), None)
        open_key = next((keys[k] for k in ("open",) if k in keys), None)
        close_key = next((keys[k] for k in ("close",) if k in keys), None)
        if time_key and open_key and close_key:
            ts = node[time_key]
            op = node[open_key]
            cl = node[close_key]
            if isinstance(ts, list) and isinstance(op, list) and isinstance(cl, list):
                rows = []
                for i in range(min(len(ts), len(op), len(cl))):
                    dt = _to_trading_date(ts[i])
                    if dt:
                        rows.append({
                            "date": dt,
                            "open": pd.to_numeric(op[i], errors="coerce"),
                            "close": pd.to_numeric(cl[i], errors="coerce"),
                        })
                return rows
        for value in node.values():
            found = _find_candle_arrays(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_candle_arrays(value)
            if found:
                return found
    return []

def fetch_index_history(index_name, start_date, end_date):
    cfg = INDEX_CONFIG[index_name]
    # Include prior sessions for gap calculation; toDate is exclusive.
    from_date = (start_date - timedelta(days=12)).isoformat()
    to_date = (end_date + timedelta(days=1)).isoformat()
    payload = {
        "securityId": str(cfg["security_id"]),
        "exchangeSegment": cfg["index_segment"],
        "instrument": "INDEX",
        "expiryCode": 0,
        "oi": False,
        "fromDate": from_date,
        "toDate": to_date,
    }
    response = dhan_post("/charts/historical", payload)
    rows = _find_candle_arrays(response)
    if not rows:
        raise RuntimeError(
            f"Dhan returned no parseable daily candles for {index_name}. "
            "Check the Data API subscription and index instrument mapping."
        )
    return {row["date"]: row for row in rows}


PREDICTOR_DIR = DATA_DIR / "predictor_history"
PREDICTOR_DIR.mkdir(exist_ok=True)
IST = ZoneInfo("Asia/Kolkata")

def _extract_predictor_candles(node):
    """Parse Dhan daily OHLCV parallel arrays, including nested data payloads."""
    if isinstance(node, dict):
        keys = {str(k).lower(): k for k in node}
        tkey = next((keys[k] for k in ("timestamp", "start_time", "time", "datetime") if k in keys), None)
        okey, hkey, lkey, ckey = (keys.get(k) for k in ("open", "high", "low", "close"))
        if tkey and okey and hkey and lkey and ckey:
            arrays = [node.get(tkey), node.get(okey), node.get(hkey), node.get(lkey), node.get(ckey)]
            if all(isinstance(x, list) for x in arrays):
                vkey = keys.get("volume")
                volumes = node.get(vkey, []) if vkey else []
                rows = []
                n = min(map(len, arrays))
                for i in range(n):
                    dt = _to_trading_date(arrays[0][i])
                    if not dt:
                        continue
                    rows.append({
                        "date": dt, "open": pd.to_numeric(arrays[1][i], errors="coerce"),
                        "high": pd.to_numeric(arrays[2][i], errors="coerce"),
                        "low": pd.to_numeric(arrays[3][i], errors="coerce"),
                        "close": pd.to_numeric(arrays[4][i], errors="coerce"),
                        "volume": pd.to_numeric(volumes[i], errors="coerce") if isinstance(volumes, list) and i < len(volumes) else np.nan,
                    })
                if rows:
                    return rows
        for value in node.values():
            rows = _extract_predictor_candles(value)
            if rows:
                return rows
    elif isinstance(node, list):
        for value in node:
            rows = _extract_predictor_candles(value)
            if rows:
                return rows
    return []

def fetch_predictor_history(index_name, months=12):
    cfg = INDEX_CONFIG[index_name]
    end = datetime.now(IST).date()
    start = end - timedelta(days=int(months * 31))
    payload = {
        "securityId": str(cfg["security_id"]), "exchangeSegment": cfg["index_segment"],
        "instrument": "INDEX", "expiryCode": 0, "oi": False,
        "fromDate": start.isoformat(), "toDate": (end + timedelta(days=1)).isoformat(),
    }
    response = dhan_post("/charts/historical", payload)
    rows = _extract_predictor_candles(response)
    if not rows:
        raise RuntimeError(f"Dhan returned no daily OHLCV candles for {index_name}. Check credentials, Data API access and index mapping.")
    df = pd.DataFrame(rows).drop_duplicates("date", keep="last")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df

def fetch_predictor_live_candle(index_name):
    cfg = INDEX_CONFIG[index_name]
    response = dhan_post("/marketfeed/ohlc", {cfg["index_segment"]: [int(cfg["security_id"])]})
    root = (response.get("data") or {}).get(cfg["index_segment"], {})
    quote = root.get(str(cfg["security_id"]), {}) or {}
    ohlc = quote.get("ohlc", {}) or {}
    ltp = pd.to_numeric(quote.get("last_price"), errors="coerce")
    op = pd.to_numeric(ohlc.get("open"), errors="coerce")
    hi = pd.to_numeric(ohlc.get("high"), errors="coerce")
    lo = pd.to_numeric(ohlc.get("low"), errors="coerce")
    if any(pd.isna(x) for x in (ltp, op, hi, lo)):
        raise RuntimeError(f"Dhan live OHLC quote was incomplete for {index_name}.")
    now = datetime.now(IST)
    # Only inject an in-progress candle during the exchange session. Outside
    # session hours, Dhan's last_price can be stale and must not be relabelled as today.
    if now.weekday() >= 5 or not (clock_time(9, 15) <= now.time() <= clock_time(15, 30)):
        return None, float(ltp), "Outside regular session; using the latest completed daily candle."
    return {"date": pd.Timestamp(now.date()), "open": float(op), "high": float(hi),
            "low": float(lo), "close": float(ltp), "volume": np.nan}, float(ltp), "Live intraday candle included; forecast is provisional until market close."

def _live_candle_path(index_name):
    return PREDICTOR_DIR / ("nifty_live.csv" if index_name == "NIFTY 50" else "sensex_live.csv")

def load_live_predictor_candle(index_name):
    path = _live_candle_path(index_name)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        return df.tail(1) if not df.empty else None
    except Exception:
        return None

def save_live_predictor_candle(index_name, candle):
    path = _live_candle_path(index_name)
    if candle is None:
        path.unlink(missing_ok=True)
        return
    out = pd.DataFrame([candle]).set_index("date")
    out.index.name = "date"
    out.reset_index().to_csv(path, index=False)

def load_predictor_csv(index_name):
    path = PREDICTOR_DIR / ("nifty.csv" if index_name == "NIFTY 50" else "sensex.csv")
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        return df
    except Exception:
        return pd.DataFrame()

def save_predictor_csv(index_name, df):
    path = PREDICTOR_DIR / ("nifty.csv" if index_name == "NIFTY 50" else "sensex.csv")
    out = df.copy()
    out.index.name = "date"
    out.reset_index().to_csv(path, index=False)

def render_predictor_index(index_name, months):
    """Simple decision-support card; technical validation stays in an expander."""
    history = load_predictor_csv(index_name)
    st.markdown(f"### {index_name}")
    if history.empty:
        st.info("No predictor history saved yet. Use **Fetch history + live snapshot** above.")
        return
    try:
        live_input = load_live_predictor_candle(index_name)
        result = forecast_next_close(history, current_candle=live_input)
        metrics = result["metrics"]
        bt = result["backtest"]
        reliable_edge = bool(result.get("model_used")) and bool(metrics.get("beats_baseline")) and metrics.get("samples", 0) >= 20
        direction = result["direction"] if reliable_edge else "NO RELIABLE EDGE"
        emoji = {"BULLISH": "🟢", "BEARISH": "🔴", "SIDEWAYS": "🟡", "NO RELIABLE EDGE": "⚪"}.get(direction, "⚪")
        confidence = result.get("confidence", "LOW") if reliable_edge else "LOW"
        state_note = "live provisional price" if result.get("provisional") else "last completed daily close"
        st.caption(f"Forecast for the next trading session · Inputs through {result['as_of']} · {len(history):,} completed daily candles · Based on {state_note}")
        st.markdown(f"#### {emoji} {direction}")
        if not reliable_edge:
            st.warning("The model has not demonstrated a reliable improvement over simply carrying forward the latest close. This does not mean the market will be sideways; it means there is no dependable directional signal.")
        elif confidence == "LOW":
            st.warning("The model indicates a direction, but confidence is low. Wait for price-action confirmation; do not trade from this estimate alone.")
        else:
            st.info("The model has shown an improvement over the previous-close benchmark in its historical test. This remains an estimate, not a guaranteed market outcome.")

        a, b = st.columns(2)
        a.metric("Latest completed / available close", fmt(result["base_close"]))
        if reliable_edge:
            b.metric("Estimated next close", fmt(result["predicted_close"]), f"{result['predicted_return_pct']:+.3f}%")
        else:
            b.metric("Reference close (not a forecast)", fmt(result["base_close"]), "No reliable directional edge")
        c1, c2, c3 = st.columns(3)
        c1.metric("Expected move", f"{result['predicted_return_pct']:+.3f}%" if reliable_edge else "Not reliable")
        c2.metric("Confidence", confidence)
        band = result.get("range_band_points")
        c3.metric("Historical error band", f"±{fmt(band)} points" if band is not None else "Unavailable")
        if reliable_edge and band is not None:
            st.caption(f"Illustrative error band around estimate: {fmt(result['lower_range'])} to {fmt(result['upper_range'])}. This is based on recent backtest errors, not a guaranteed trading range.")
        elif not reliable_edge:
            st.caption("No price target is being recommended because the model did not beat the simple previous-close benchmark.")
        if direction == "BULLISH":
            st.markdown("**What this means:** The model leans upward. Wait for bullish price-action confirmation before considering a trade.")
        elif direction == "BEARISH":
            st.markdown("**What this means:** The model leans downward. Wait for bearish price-action confirmation before considering a trade.")
        else:
            st.markdown("**What this means:** There is no dependable directional forecast. Wait for a clear breakout or breakdown.")

        with st.expander("Prediction accuracy and detailed backtest"):
            if metrics.get("samples", 0):
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Correct direction", f"{metrics['directional_accuracy']:.1f}%")
                m2.metric("Tested forecasts", f"{metrics['samples']:,}")
                m3.metric("Average error (MAE)", f"{fmt(metrics['mae'])} points")
                m4.metric("Large-error measure (RMSE)", f"{fmt(metrics['rmse'])} points")
                baseline_mae = metrics.get("baseline_mae", 0)
                improvement = baseline_mae - metrics.get("mae", 0)
                st.write(f"**Simple previous-close benchmark error:** {fmt(baseline_mae)} points")
                st.write(f"**Model improvement over benchmark:** {fmt(improvement)} points")
                st.write("**Benchmark result:** " + ("Model performed better in this backtest." if metrics.get("beats_baseline") else "Model did not beat the previous-close benchmark."))
                st.caption(f"Mean signed error: {fmt(metrics['mean_error'])} points · 80% of absolute errors were at or below {fmt(metrics['residual_abs_q80'])} points.")
                mix = metrics.get("model_mix", {})
                if mix:
                    st.caption("Methods selected during testing: " + " · ".join(f"{name}: {count}" for name, count in mix.items()))
                if not bt.empty:
                    chart = bt.tail(30).copy()
                    chart["date"] = pd.to_datetime(chart["date"])
                    chart = chart.set_index("date")[["predicted_close", "actual_close"]]
                    chart = chart.rename(columns={"predicted_close": "Predicted close", "actual_close": "Actual close"})
                    st.line_chart(chart, use_container_width=True)
                    recent = bt.tail(15).copy()
                    recent["date"] = pd.to_datetime(recent["date"]).dt.strftime("%d-%b-%Y")
                    recent = recent.rename(columns={"date": "Forecast date", "predicted_close": "Predicted close", "actual_close": "Actual close", "predicted_return_pct": "Predicted move %", "actual_return_pct": "Actual move %", "direction_correct": "Direction correct", "absolute_error": "Error (points)"})
                    st.dataframe(recent[["Forecast date", "Predicted close", "Actual close", "Predicted move %", "Actual move %", "Direction correct", "Error (points)"]], use_container_width=True, hide_index=True)
                st.caption("Walk-forward testing predicts one session at a time using only information available before that session. Historical accuracy is not the probability that the next forecast will be correct.")
            else:
                st.info(metrics.get("message", "Not enough history to calculate backtest metrics."))
        st.caption(f"Saved data through {pd.Timestamp(history.index.max()).date()} · Selected fetch window: {months} months")
    except Exception as exc:
        st.warning(f"Forecast unavailable: {exc}")


sensex_options = period_options(weekday=4)

nifty_all = load_all(NIFTY_FILE)
sensex_all = load_all(SENSEX_FILE)

tab_n, tab_s, tab_summary, tab_predictor = st.tabs(["NIFTY 50", "SENSEX", "Combined Summary", "Next Day Predictor"])

with tab_n:
    nifty_edited, nifty_calc, nifty_selected = render_index(
        "NIFTY 50", nifty_all, NIFTY_FILE, nifty_options, "nifty"
    )

with tab_s:
    sensex_edited, sensex_calc, sensex_selected = render_index(
        "SENSEX", sensex_all, SENSEX_FILE, sensex_options, "sensex"
    )

with tab_summary:
    st.subheader("Selected weekly periods")
    st.write(f"NIFTY 50: **{nifty_selected}**")
    st.write(f"SENSEX: **{sensex_selected}**")
    n = numeric(nifty_edited).copy()
    s = numeric(sensex_edited).copy()
    n.insert(0, "INDEX", "NIFTY 50")
    s.insert(0, "INDEX", "SENSEX")
    summary_cols = ["INDEX"] + COLUMNS
    combined = pd.concat([n[summary_cols], s[summary_cols]], ignore_index=True)
    st.dataframe(combined, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download selected NIFTY + SENSEX weeks",
        combined.to_csv(index=False).encode("utf-8"),
        file_name="nifty_sensex_selected_weeks.csv",
        mime="text/csv",
    )

with tab_predictor:
    st.subheader("SHIVAYA — Tomorrow’s Market View")
    st.caption("A simple view of expected direction, estimated close and confidence for NIFTY 50 and SENSEX. Detailed testing is kept below each index.")
    control_col, action_col = st.columns([1, 2])
    with control_col:
        lookback = st.selectbox("Historical training window", [6, 12, 24], index=1, format_func=lambda x: f"{x} months", key="predictor_lookback")
    with action_col:
        st.write("")
        st.write("")
        refresh_predictor = st.button("🔄 Fetch history + live snapshot for NIFTY & SENSEX", key="predictor_refresh", use_container_width=True)
    if refresh_predictor:
        failures = []
        for index_name in ("NIFTY 50", "SENSEX"):
            try:
                with st.spinner(f"Fetching {index_name} historical candles..."):
                    hist = fetch_predictor_history(index_name, lookback)
                live_ltp = None
                live_note = "Live quote not available; using historical daily candles."
                try:
                    live_candle, live_ltp, live_note = fetch_predictor_live_candle(index_name)
                    if live_candle:
                        # Keep today's unfinished candle separate: it may be used as a
                        # provisional forecast input, but never as a historical close/label.
                        hist = hist[hist.index != pd.Timestamp(live_candle["date"])]
                        save_live_predictor_candle(index_name, live_candle)
                    else:
                        save_live_predictor_candle(index_name, None)
                except Exception as live_exc:
                    save_live_predictor_candle(index_name, None)
                    live_note = f"Historical candles saved; live quote unavailable: {live_exc}"
                save_predictor_csv(index_name, hist)
                ltp_text = fmt(live_ltp) if live_ltp is not None else "not available"
                st.success(f"{index_name}: {len(hist)} daily candles saved. Latest LTP {ltp_text}. {live_note}")
            except Exception as exc:
                failures.append(f"{index_name}: {exc}")
        for failure in failures:
            st.error(failure)
        st.rerun()
    st.info("During market hours, the live index price may update the provisional forecast. Historical testing uses completed daily candles only. Select a history period and fetch fresh data to refresh both indices.")
    pred_left, pred_right = st.columns(2)
    with pred_left:
        render_predictor_index("NIFTY 50", lookback)
    with pred_right:
        render_predictor_index("SENSEX", lookback)
    st.divider()
    with st.expander("How this forecast is calculated and current data limitations"):
        st.write("The predictor uses daily OHLC price structure, momentum, EMA trend, RSI, volatility, ATR and prior 20-session high/low context. It compares statistical candidates against a simple previous-close benchmark using walk-forward testing.")
        st.write("GIFT NIFTY, India VIX, global markets and options OI/Greeks are not connected and are not included. Forecasts are estimates, not guaranteed closing prices or trade signals.")

st.divider()
st.caption("SHIVAYA weekly NIFTY/SENSEX dashboard with DhanHQ historical/live data controls and a separate next-day closing forecast with walk-forward backtesting.")
