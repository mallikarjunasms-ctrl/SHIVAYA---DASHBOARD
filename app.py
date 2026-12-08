from __future__ import annotations
import os
import urllib.request
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv
from nse_loader import download_range, normalize_participant_frame, load_uploaded_csv
from dhan_client import DhanClient
from engine import aggregate_daily, add_institutional_score, add_price_confirmation, make_forecast, backtest

load_dotenv()
st.set_page_config(page_title="SHIVAYA FII–PRO Predictor",page_icon="📊",layout="wide")
st.title("SHIVAYA | Institutional FII–PRO Predictor")
st.caption("NIFTY + SENSEX · NSE participant-wise OI · Dhan historical prices · 1–3 trading-day outlook")
DATA=Path("data"); DATA.mkdir(exist_ok=True)
for f in ["participants_raw.csv","participants_normalized.csv","nifty_prices.csv","sensex_prices.csv"]:
    (DATA/f).touch(exist_ok=True)
    # Automatically refresh participant history from GitHub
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
    months=st.selectbox("Historical lookback",["12 months","6 months","3 months"],index=0)
    end_date=st.date_input("End date",value=date.today())
    start_date=end_date-timedelta(days={"12 months":365,"6 months":183,"3 months":92}[months])
    if st.button("Download NSE participant reports",use_container_width=True):
        bar=st.progress(0); status=st.empty()
        frames,missing=download_range(start_date,end_date,lambda i,n,d:(bar.progress(i/n),status.write(f"Checking {d} ({i}/{n})")))
        if frames:
            raw=pd.concat(frames,ignore_index=True)
            raw.to_csv(DATA/"participants_raw.csv",index=False)
            normalized=pd.concat([normalize_participant_frame(f, f["report_date"].iloc[0]) for f in frames],ignore_index=True)
            normalized.to_csv(DATA/"participants_normalized.csv",index=False)
            st.success(f"Downloaded {len(frames)} reports.")
        else:
            st.error("No NSE reports downloaded from the official archive. Use the official NSE All Reports page to download F&O → Participant wise Open Interest CSV files, then import them below.")
            st.markdown("[Open NSE All Reports – Derivatives](https://www.nseindia.in/all-reports-derivatives)")
        if missing: st.warning(f"{len(missing)} weekdays had no report returned (this can include exchange holidays, unavailable archive dates or blocked requests). Missing dates are not assumed to be zero.")
    uploads=st.file_uploader("Or upload NSE participant OI CSV files",type=["csv"],accept_multiple_files=True)
    if uploads and st.button("Import uploaded CSVs",use_container_width=True):
        imported=load_uploaded_csv(uploads)
        if not imported.empty:
            imported.to_csv(DATA/"participants_normalized.csv",index=False)
            st.success(f"Imported {len(imported)} participant rows.")
    st.divider()
    st.subheader("Dhan API")
    token=st.text_input("Access token",value=os.getenv("DHAN_ACCESS_TOKEN",""),type="password")
    client_id=st.text_input("Client ID",value=os.getenv("DHAN_CLIENT_ID",""))
    nifty_id=st.text_input("NIFTY security ID",value=os.getenv("NIFTY_SECURITY_ID","13"))
    sensex_id=st.text_input("SENSEX security ID",value=os.getenv("SENSEX_SECURITY_ID","51"))
    if st.button("Fetch 12-month index prices",use_container_width=True):
        try:
            client=DhanClient(token,client_id)
            for name,sid in [("nifty",nifty_id),("sensex",sensex_id)]:
                px=client.daily_index(sid,start_date,end_date)
                px.to_csv(DATA/f"{name}_prices.csv",index=False)
                st.success(f"{name.upper()}: {len(px)} daily candles downloaded.")
        except Exception as e: st.error(str(e))
    st.caption("Credentials stay in this local app session. For persistence, place them in .env; never share your access token.")

def read_csv(path):
    try:
        df=pd.read_csv(path)
        if "date" in df: df["date"]=pd.to_datetime(df["date"],errors="coerce")
        return df
    except Exception: return pd.DataFrame()

raw=read_csv(DATA/"participants_normalized.csv")
if not raw.empty:
    if "participant_group" not in raw.columns:
        raw=normalize_participant_frame(raw)
    inst=add_institutional_score(aggregate_daily(raw))
else:
    inst=pd.DataFrame()

def show_index(name,pricefile):
    st.subheader(name)
    px=read_csv(DATA/pricefile)
    if px.empty or inst.empty:
        st.warning("Waiting for both participant OI history and Dhan price history. Download/import the data using the sidebar.")
        return
    scored=add_price_confirmation(px,inst)
    fc=make_forecast(scored)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Directional score",fc["score"],help="Model score, not probability")
    c2.metric("2–3 day bias",fc["label"])
    c3.metric("CE / PE bias",fc["ce_pe_bias"])
    c4.metric("Latest close",f'{fc["close"]:,.2f}')
    flags=[]
    if fc["fii_short_covering"]: flags.append("FII short covering")
    if fc["fii_fresh_short"]: flags.append("FII fresh short buildup")
    if fc["fii_long_unwinding"]: flags.append("FII long unwinding")
    if fc["fii_long_build"]: flags.append("FII long buildup")
    st.write("**Latest institutional events:** "+(", ".join(flags) if flags else "No dominant FII futures event detected"))
    if fc.get("fii_pro_divergence", False):
        st.warning("FII vs PRO disagreement detected: " + fc.get("fii_pro_divergence_label", "Opposing institutional positioning") + ". Treat the directional score cautiously and wait for price confirmation.")
    else:
        st.success("No material FII–PRO disagreement detected in the latest session.")
    fig=go.Figure()
    fig.add_trace(go.Candlestick(x=scored["date"],open=scored["open"],high=scored["high"],low=scored["low"],close=scored["close"],name=name))
    fig.add_trace(go.Scatter(x=scored["date"],y=scored["ema20"],name="EMA 20",line=dict(width=1)))
    fig.update_layout(height=430,xaxis_rangeslider_visible=False,margin=dict(l=10,r=10,t=25,b=10))
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("**1–3 trading-day outlook**")
    cols=st.columns(3)
    for i,n in enumerate([1,2,3]):
        cols[i].metric(f"{n}-day direction",fc["label"],f"Score {fc['score']:+.1f}")
    st.caption("The same current institutional score is carried forward across horizons; this is a directional bias, not a point target or probability. Forecasts must be refreshed after each new close.")
    st.markdown("**Historical signal backtest**")
    btcols=st.columns(3)
    for i,n in enumerate([1,2,3]):
        bt=backtest(scored,n)
        btcols[i].metric(f"{n}-day hit rate", "—" if pd.isna(bt["accuracy"]) else f'{bt["accuracy"]*100:.1f}%',f'{bt["trades"]} signals')
    st.dataframe(scored.tail(15)[["date","close","institutional_score","price_score","directional_score","bias","ce_pe_bias","fii_pro_divergence_label"]],use_container_width=True,hide_index=True)
    return scored

if inst.empty:
    st.warning("No normalized NSE participant data found yet.")
else:
    st.success(f"Participant history loaded: {inst['date'].min().date()} to {inst['date'].max().date()} · {len(inst)} sessions")
    with st.expander("Latest FII / PRO positioning",expanded=True):
        latest=inst.iloc[-1]
        previous=inst.iloc[-2] if len(inst) > 1 else None
        cols=st.columns(4)
        for i,(label,key) in enumerate([("FII net futures","fii_fut_net"),("PRO net futures","pro_fut_net"),("FII futures L/S","fii_fut_long_short_ratio"),("PRO futures L/S","pro_fut_long_short_ratio")]):
            val=latest.get(key,float("nan"))
            delta_key = key.replace("_fut_net", "_fut_net_change") if key.endswith("_fut_net") else None
            delta = latest.get(delta_key, float("nan")) if delta_key else float("nan")
            cols[i].metric(label,"—" if pd.isna(val) else (f"{val:,.0f}" if "net" in key else f"{val:.3f}"),
                           None if pd.isna(delta) else f"{delta:+,.0f} vs previous session")
        if previous is None:
            st.info("Only one report session is loaded. Import at least two consecutive NSE reports to calculate daily position changes.")
        else:
            st.markdown("**Daily change in futures positions**")
            rows=[]
            for participant, prefix in [("FII","fii"),("PRO","pro")]:
                net_now=float(latest.get(f"{prefix}_fut_net", float("nan")))
                net_prev=float(previous.get(f"{prefix}_fut_net", float("nan")))
                change=net_now-net_prev
                if pd.isna(net_now) or pd.isna(net_prev):
                    signal="Unavailable"
                elif change > 0:
                    signal="Net position shifted bullish"
                elif change < 0:
                    signal="Net position shifted bearish"
                else:
                    signal="No net change"
                rows.append({"Participant":participant,"Net futures":net_now,"Previous session":net_prev,"Daily net change":change,"Interpretation":signal})
            st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
            fii_change=float(latest.get("fii_fut_net",0))-float(previous.get("fii_fut_net",0))
            pro_change=float(latest.get("pro_fut_net",0))-float(previous.get("pro_fut_net",0))
            if fii_change * pro_change < 0:
                st.warning("FII and PRO net futures changed in opposite directions between the two uploaded sessions. This is a positioning divergence, not a standalone CE/PE entry signal.")
            elif fii_change * pro_change > 0:
                st.success("FII and PRO net futures changed in the same direction between the two uploaded sessions.")
            else:
                st.info("Insufficient or unchanged net-position movement to classify FII–PRO direction.")
    tabs=st.tabs(["NIFTY","SENSEX","Institutional history","Methodology"])
    with tabs[0]: nifty=show_index("NIFTY","nifty_prices.csv")
    with tabs[1]: sensex=show_index("SENSEX","sensex_prices.csv")
    with tabs[2]:
        st.subheader("FII / PRO 12-month positioning history")
        cols=[c for c in ["date","fii_fut_net","pro_fut_net","fii_call_net","fii_put_net","pro_call_net","pro_put_net","institutional_score","fii_pro_divergence_label"] if c in inst]
        st.line_chart(inst.set_index("date")[["fii_fut_net","pro_fut_net"]])
        latest_div=inst.iloc[-1]
        if bool(latest_div.get("fii_pro_divergence",False)):
            st.warning("Latest disagreement: " + str(latest_div.get("fii_pro_divergence_label")))
        else:
            st.success("Latest session: no material FII–PRO disagreement")
        st.dataframe(inst[cols].tail(60),use_container_width=True,hide_index=True)
    with tabs[3]:
        st.markdown("""
        - Futures net = index futures long minus short.
        - Call/put net = option long minus short. Options are hedged/spread positions; the option proxy is not a standalone directional signal.
        - Position changes are robust-normalized against a rolling 20-session median/MAD.
        - FII–PRO disagreement is flagged when both groups have material, opposite normalized futures shifts or opposite options-proxy shifts. It is a caution flag, not a standalone buy/sell signal.
        - Price confirmation uses EMA 5/20 and a 20-session volume-weighted typical-price proxy. It is not intraday VWAP.
        - Backtest compares the sign of the signal with the index close-to-close return over the selected horizon. It is a simple historical diagnostic, not a deployable strategy.
        - NSE participant-wise OI is exchange-level aggregate positioning. BSE participant-specific SENSEX attribution requires a separate BSE dataset.
        """)
