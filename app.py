import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import datetime
import io

# -------------------- Configuration --------------------
st.set_page_config(
    page_title="NIFTY & SENSEX Weekly Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent / "dashboard_data"
DATA_DIR.mkdir(exist_ok=True)

NIFTY_FILE = DATA_DIR / "nifty_data.csv"
SENSEX_FILE = DATA_DIR / "sensex_data.csv"

NIFTY_DATES = [
    ("WEDNESDAY", "04-11-2026"),
    ("THURSDAY",  "05-11-2026"),
    ("FRIDAY",    "06-11-2026"),
    ("MONDAY",    "09-11-2026"),
    ("TUESDAY",   "10-11-2026"),
]
SENSEX_DATES = [
    ("FRIDAY",    "06-11-2026"),
    ("MONDAY",    "09-11-2026"),
    ("TUESDAY",   "10-11-2026"),
    ("WEDNESDAY", "11-11-2026"),
    ("THURSDAY",  "12-11-2026"),
]

COLUMNS = [
    "DAY", "Date", "GAP UP / DOWN POINTS", "INDEX OPEN", "INDEX CLOSE",
    "DIFFERENCE", "ATM STRIKE PRICE", "CALL Premium open Value",
    "CALL Premium Closing Value", "PUT Premium open Value",
    "PUT Premium Closing Value",
]

def make_template(rows):
    df = pd.DataFrame(rows, columns=["DAY", "Date"])
    for col in COLUMNS[2:]:
        df[col] = pd.NA
    return df[COLUMNS]

def load_data(path, rows):
    template = make_template(rows)
    if path.exists():
        try:
            saved = pd.read_csv(path)
            # Keep the saved values, but ensure the current table structure.
            if list(saved.columns) == COLUMNS:
                return saved
        except Exception:
            pass
    return template

def numeric(series):
    return pd.to_numeric(series, errors="coerce")

def prepare(df):
    out = df.copy()
    for col in COLUMNS[2:]:
        out[col] = numeric(out[col])
    # Difference is calculated as close minus open.
    out["DIFFERENCE"] = out["INDEX CLOSE"] - out["INDEX OPEN"]
    out["CALL Premium Change"] = (
        out["CALL Premium Closing Value"] - out["CALL Premium open Value"]
    )
    out["PUT Premium Change"] = (
        out["PUT Premium Closing Value"] - out["PUT Premium open Value"]
    )
    return out

def save_data(df, path):
    df[COLUMNS].to_csv(path, index=False)

def fmt_num(value):
    if pd.isna(value):
        return "—"
    return f"{value:,.2f}".rstrip("0").rstrip(".")

# -------------------- Header --------------------
st.title("📊 NIFTY & SENSEX Market Dashboard")
st.caption("Enter daily index and ATM option-premium values. The dashboard calculates index and option-premium changes.")

with st.sidebar:
    st.header("Dashboard controls")
    st.info(
        "Use the editable tables to enter values. Changes are saved on this computer "
        "when you click **Save data**."
    )
    st.markdown("**Calculations**")
    st.write("• Difference = Index Close − Index Open")
    st.write("• CALL change = CALL Close − CALL Open")
    st.write("• PUT change = PUT Close − PUT Open")
    st.caption("GAP UP / DOWN POINTS is kept editable because the prior-session close is not included in the supplied table.")

nifty_default = load_data(NIFTY_FILE, NIFTY_DATES)
sensex_default = load_data(SENSEX_FILE, SENSEX_DATES)

tab_nifty, tab_sensex, tab_summary = st.tabs(["NIFTY 50", "SENSEX", "Summary"])

def render_index_tab(label, original, file_path):
    st.subheader(f"{label} — daily tracking")
    st.caption("The dates and weekdays follow the supplied table. Fill the blank cells with your market data.")

    edited = st.data_editor(
        original,
        key=f"{label.lower()}_editor",
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        column_config={
            "DAY": st.column_config.TextColumn(disabled=True, width="small"),
            "Date": st.column_config.TextColumn(disabled=True, width="small"),
            "GAP UP / DOWN POINTS": st.column_config.NumberColumn(help="Enter gap in points; positive = gap up, negative = gap down.", format="%.2f"),
            "INDEX OPEN": st.column_config.NumberColumn(format="%.2f"),
            "INDEX CLOSE": st.column_config.NumberColumn(format="%.2f"),
            "DIFFERENCE": st.column_config.NumberColumn(disabled=True, format="%.2f", help="Automatically calculated: Close − Open."),
            "ATM STRIKE PRICE": st.column_config.NumberColumn(format="%d"),
            "CALL Premium open Value": st.column_config.NumberColumn(format="%.2f"),
            "CALL Premium Closing Value": st.column_config.NumberColumn(format="%.2f"),
            "PUT Premium open Value": st.column_config.NumberColumn(format="%.2f"),
            "PUT Premium Closing Value": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    calculated = prepare(edited)
    # Re-render calculated difference in a read-only view so it updates immediately.
    st.markdown("**Calculated movement**")
    view_cols = [
        "DAY", "Date", "GAP UP / DOWN POINTS", "DIFFERENCE",
        "CALL Premium Change", "PUT Premium Change"
    ]
    movement_view = calculated[view_cols].copy()

    # Add a bottom total row for cumulative point/premium movement.
    # Raw index prices and ATM strikes are intentionally not summed.
    total_row = {
        "DAY": "TOTAL",
        "Date": "",
        "GAP UP / DOWN POINTS": calculated["GAP UP / DOWN POINTS"].sum(min_count=1),
        "DIFFERENCE": calculated["DIFFERENCE"].sum(min_count=1),
        "CALL Premium Change": calculated["CALL Premium Change"].sum(min_count=1),
        "PUT Premium Change": calculated["PUT Premium Change"].sum(min_count=1),
    }
    movement_view = pd.concat(
        [movement_view, pd.DataFrame([total_row])],
        ignore_index=True
    )

    st.dataframe(
        movement_view.style.format({
            "GAP UP / DOWN POINTS": lambda x: fmt_num(x),
            "DIFFERENCE": lambda x: fmt_num(x),
            "CALL Premium Change": lambda x: fmt_num(x),
            "PUT Premium Change": lambda x: fmt_num(x),
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("TOTAL sums gap points, index point movement, and daily CALL/PUT premium changes. Index open/close prices and ATM strikes are not added because their sums are not meaningful.")

    c1, c2, c3 = st.columns(3)
    valid_idx = calculated["DIFFERENCE"].dropna()
    valid_call = calculated["CALL Premium Change"].dropna()
    valid_put = calculated["PUT Premium Change"].dropna()
    c1.metric("Net index movement", fmt_num(valid_idx.sum()) if len(valid_idx) else "—")
    c2.metric("Latest CALL premium change", fmt_num(valid_call.iloc[-1]) if len(valid_call) else "—")
    c3.metric("Latest PUT premium change", fmt_num(valid_put.iloc[-1]) if len(valid_put) else "—")

    left, right = st.columns([1, 1])
    with left:
        if st.button(f"💾 Save {label} data", key=f"save_{label}"):
            save_data(edited, file_path)
            st.success(f"{label} data saved.")
    with right:
        csv_bytes = edited.to_csv(index=False).encode("utf-8")
        st.download_button(
            f"⬇️ Download {label} CSV",
            data=csv_bytes,
            file_name=f"{label.lower().replace(' ', '_')}_market_data.csv",
            mime="text/csv",
            key=f"download_{label}",
        )

    st.markdown("**Index open vs close**")
    chart_data = calculated[["Date", "INDEX OPEN", "INDEX CLOSE"]].dropna(
        subset=["INDEX OPEN", "INDEX CLOSE"]
    )
    if not chart_data.empty:
        chart_data = chart_data.set_index("Date")
        st.line_chart(chart_data, use_container_width=True)
    else:
        st.info("Enter INDEX OPEN and INDEX CLOSE values to display the chart.")

    return edited, calculated

with tab_nifty:
    nifty_edited, nifty_calc = render_index_tab("NIFTY 50", nifty_default, NIFTY_FILE)

with tab_sensex:
    sensex_edited, sensex_calc = render_index_tab("SENSEX", sensex_default, SENSEX_FILE)

with tab_summary:
    st.subheader("NIFTY 50 vs SENSEX — overview")
    n = prepare(nifty_edited)
    s = prepare(sensex_edited)
    n.insert(0, "INDEX", "NIFTY 50")
    s.insert(0, "INDEX", "SENSEX")
    combined = pd.concat([n, s], ignore_index=True)
    summary_cols = [
        "INDEX", "DAY", "Date", "GAP UP / DOWN POINTS", "INDEX OPEN",
        "INDEX CLOSE", "DIFFERENCE", "ATM STRIKE PRICE",
        "CALL Premium open Value", "CALL Premium Closing Value",
        "PUT Premium open Value", "PUT Premium Closing Value",
    ]
    st.dataframe(
        combined[summary_cols].style.format({
            col: lambda x: fmt_num(x) for col in summary_cols
            if col not in ["INDEX", "DAY", "Date"]
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Index movement comparison**")
    comparison = pd.concat([
        n[["Date", "DIFFERENCE"]].rename(columns={"DIFFERENCE": "NIFTY 50"}),
        s[["Date", "DIFFERENCE"]].rename(columns={"DIFFERENCE": "SENSEX"}),
    ]).groupby("Date").sum(min_count=1)
    if not comparison.dropna(how="all").empty:
        st.bar_chart(comparison, use_container_width=True)
    else:
        st.info("Enter opening and closing values in either index tab to populate the comparison.")

    combined_csv = combined[summary_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download combined NIFTY + SENSEX CSV",
        data=combined_csv,
        file_name="nifty_sensex_combined.csv",
        mime="text/csv",
    )

st.divider()
st.caption("Note: This version is a manual-entry dashboard. It does not fetch live or historical Dhan data. The GAP field is manually entered until previous-session close data is added.")
