import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import date, timedelta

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

def render_index(name, all_data, path, options, key):
    labels = [x[0] for x in options]
    cycle_weekday = 2 if name == "NIFTY 50" else 4
    default_start = current_period_start(cycle_weekday)
    default_label = next(
        (label for label, start in options if start == default_start),
        labels[-1],
    )
    selected = st.selectbox(
        f"Select {name} weekly period",
        labels,
        index=labels.index(default_label),
        key=f"{key}_week_lov",
    )
    start = dict(options)[selected]
    end = start + timedelta(days=6)
    st.caption(
        f"Weekly cycle: {start:%A, %d %b %Y} to {end:%A, %d %b %Y} "
        " | Saturday and Sunday are excluded."
    )

    period_df = get_period_data(all_data, start)
    edited = st.data_editor(
        period_df,
        key=f"{key}_editor_{start.isoformat()}",
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        column_config={
            "DAY": st.column_config.TextColumn(disabled=True, width="small"),
            "Date": st.column_config.TextColumn(disabled=True, width="small"),
            "GAP UP / DOWN POINTS": st.column_config.NumberColumn(format="%.2f", help="Positive = gap up; negative = gap down."),
            "INDEX OPEN": st.column_config.NumberColumn(format="%.2f"),
            "INDEX CLOSE": st.column_config.NumberColumn(format="%.2f"),
            "DIFFERENCE": st.column_config.NumberColumn(disabled=True, format="%.2f"),
            "ATM STRIKE PRICE": st.column_config.NumberColumn(format="%d"),
            "CALL Premium open Value": st.column_config.NumberColumn(format="%.2f"),
            "CALL Premium Closing Value": st.column_config.NumberColumn(format="%.2f"),
            "PUT Premium open Value": st.column_config.NumberColumn(format="%.2f"),
            "PUT Premium Closing Value": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    calc = numeric(edited)

    # Place a weekly total row immediately below the editable daily table,
    # matching the user's marked location in the dashboard screenshot.
    # Only additive measures are totalled; index prices and ATM strikes stay blank.
    weekly_total_row = {
        "DAY": "WEEKLY TOTAL",
        "Date": "",
        "GAP UP / DOWN POINTS": calc["GAP UP / DOWN POINTS"].sum(min_count=1),
        "INDEX OPEN": pd.NA,
        "INDEX CLOSE": pd.NA,
        "DIFFERENCE": calc["DIFFERENCE"].sum(min_count=1),
        "ATM STRIKE PRICE": pd.NA,
        "CALL Premium open Value": pd.NA,
        "CALL Premium Closing Value": pd.NA,
        "PUT Premium open Value": pd.NA,
        "PUT Premium Closing Value": pd.NA,
    }
    total_display = pd.DataFrame([weekly_total_row], columns=COLUMNS)
    st.dataframe(
        total_display.style.format({
            c: fmt for c in [
                "GAP UP / DOWN POINTS", "INDEX OPEN", "INDEX CLOSE",
                "DIFFERENCE", "ATM STRIKE PRICE",
                "CALL Premium open Value", "CALL Premium Closing Value",
                "PUT Premium open Value", "PUT Premium Closing Value",
            ]
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Calculated movement — total row included**")
    view_cols = [
        "DAY", "Date", "GAP UP / DOWN POINTS", "DIFFERENCE",
        "CALL Premium Change", "PUT Premium Change",
    ]
    view = calc[view_cols].copy()
    total = {
        "DAY": "TOTAL",
        "Date": "",
        "GAP UP / DOWN POINTS": calc["GAP UP / DOWN POINTS"].sum(min_count=1),
        "DIFFERENCE": calc["DIFFERENCE"].sum(min_count=1),
        "CALL Premium Change": calc["CALL Premium Change"].sum(min_count=1),
        "PUT Premium Change": calc["PUT Premium Change"].sum(min_count=1),
    }
    view = pd.concat([view, pd.DataFrame([total])], ignore_index=True)
    st.dataframe(
        view.style.format({c: fmt for c in view_cols if c not in ["DAY", "Date"]}),
        use_container_width=True,
        hide_index=True,
    )

    m1, m2, m3 = st.columns(3)
    valid_diff = calc["DIFFERENCE"].dropna()
    valid_call = calc["CALL Premium Change"].dropna()
    valid_put = calc["PUT Premium Change"].dropna()
    m1.metric("Weekly index movement", fmt(valid_diff.sum()) if len(valid_diff) else "—")
    m2.metric("Weekly CALL premium change", fmt(valid_call.sum()) if len(valid_call) else "—")
    m3.metric("Weekly PUT premium change", fmt(valid_put.sum()) if len(valid_put) else "—")

    left, right = st.columns(2)
    with left:
        if st.button(f"💾 Save {name} week", key=f"save_{key}_{start.isoformat()}"):
            save_period(all_data, edited, path)
            st.success(f"{name} data saved for {selected}.")
    with right:
        st.download_button(
            f"⬇️ Download {name} selected week CSV",
            edited[COLUMNS].to_csv(index=False).encode("utf-8"),
            file_name=f"{key}_{start:%Y%m%d}_weekly.csv",
            mime="text/csv",
            key=f"download_{key}_{start.isoformat()}",
        )

    chart = calc[["Date", "INDEX OPEN", "INDEX CLOSE"]].dropna(
        subset=["INDEX OPEN", "INDEX CLOSE"]
    )
    st.markdown("**Open vs Close chart**")
    if not chart.empty:
        st.line_chart(chart.set_index("Date"), use_container_width=True)
    else:
        st.info("Enter opening and closing values to display the chart.")

    return edited, calc, selected

st.title("📊 NIFTY & SENSEX Weekly Market Dashboard")
st.caption("Select a weekly date range from the LOV, enter daily values, and save each week. Saved weeks remain available when you switch periods.")

with st.sidebar:
    st.subheader("Weekly date rules")
    st.write("**NIFTY 50:** Wednesday → Tuesday")
    st.write("Trading days: Wednesday, Thursday, Friday, Monday, Tuesday.")
    st.divider()
    st.write("**SENSEX:** Friday → Thursday")
    st.write("Trading days: Friday, Monday, Tuesday, Wednesday, Thursday.")
    st.caption("Saturday and Sunday are excluded.")
    st.divider()
    st.write("Difference = Close − Open")
    st.write("Premium change = Closing premium − Opening premium")

# Historical and future LOV periods: 01-Jan-2015 through 31-Dec-2035.
# NIFTY cycles begin on Wednesday; SENSEX cycles begin on Friday.
nifty_options = period_options(weekday=2)
sensex_options = period_options(weekday=4)

nifty_all = load_all(NIFTY_FILE)
sensex_all = load_all(SENSEX_FILE)

tab_n, tab_s, tab_summary = st.tabs(["NIFTY 50", "SENSEX", "Combined Summary"])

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

st.divider()
st.caption("This build provides weekly date LOVs and local CSV persistence. DhanHQ live/historical data integration is not included in this update.")
