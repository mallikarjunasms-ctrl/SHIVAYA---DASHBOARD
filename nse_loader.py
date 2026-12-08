from __future__ import annotations
import io, re, time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urljoin
import pandas as pd
import requests

BASE = "https://www.nseindia.com"
REPORT_PAGE = "https://www.nseindia.in/all-reports-derivatives"
# NSE publishes participant-wise F&O OI under the NSCCL archive path.
ARCHIVES = (
    "https://nsearchives.nseindia.com/content/nsccl/",
    "https://nsearchives.nseindia.com/content/fo/",  # legacy fallback
)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/121 Safari/537.36",
    "Accept": "text/csv,application/json,text/plain,*/*",
    "Referer": "https://www.nseindia.in/all-reports-derivatives",
}

def _session():
    s = requests.Session()
    s.headers.update(HEADERS)
    try:
        s.get(BASE, timeout=15)
        s.get(REPORT_PAGE, timeout=15)
    except requests.RequestException:
        pass
    return s

def report_url_for_day(day: date) -> str:
    # NSE archive naming convention: fao_participant_oi_DDMMYYYY.csv
    return urljoin(ARCHIVES[0], f"fao_participant_oi_{day:%d%m%Y}.csv")

def download_day(day: date, session=None) -> pd.DataFrame | None:
    s = session or _session()
    filename = f"fao_participant_oi_{day:%d%m%Y}.csv"
    for archive in ARCHIVES:
        url = urljoin(archive, filename)
        try:
            r = s.get(url, timeout=20)
            if r.status_code != 200 or not r.content:
                continue
            # Reject NSE block pages / HTML error responses before parsing.
            prefix = r.content[:1000].lstrip().lower()
            if b"<html" in prefix or b"<!doctype html" in prefix:
                continue
            df = pd.read_csv(io.BytesIO(r.content))
            if df.empty or len(df.columns) < 2:
                continue
            df["report_date"] = pd.Timestamp(day)
            df["source_file"] = filename
            return df
        except Exception:
            continue
    return None

def download_range(start: date, end: date, progress=None) -> tuple[list[pd.DataFrame], list[str]]:
    s = _session()
    frames, missing = [], []
    trading_weekdays = [start + timedelta(days=i) for i in range((end-start).days + 1)
                        if (start + timedelta(days=i)).weekday() < 5]
    total = len(trading_weekdays)
    for idx, d in enumerate(trading_weekdays, start=1):
        df = download_day(d, s)
        if df is not None:
            frames.append(df)
        else:
            missing.append(d.isoformat())
        if progress:
            progress(idx, total, d)
        time.sleep(0.12)
    return frames, missing

def normalize_participant_frame(raw: pd.DataFrame, fallback_date=None) -> pd.DataFrame:
    """
    Normalize NSE participant-wise OI CSV into one row per participant/date.
    NSE has revised labels/layouts over time; preserve raw columns and map
    common column aliases rather than silently guessing missing values.
    """
    df = raw.copy()
    df.columns = [re.sub(r"\s+", " ", str(c).strip().lower()) for c in df.columns]
    date_col = next((c for c in df.columns if c in ("date", "report_date", "trade date")), None)
    if date_col:
        df["date"] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
    elif fallback_date is not None:
        df["date"] = pd.to_datetime(fallback_date)
    else:
        df["date"] = pd.NaT

    # Convert common NSE headings into a compact canonical schema.
    def find_col(patterns):
        for p in patterns:
            for c in df.columns:
                if re.search(p, c):
                    return c
        return None

    participant_col = find_col([r"client type", r"participant", r"category", r"client"])
    if participant_col is None:
        # NSE CSVs commonly have first column "Client Type".
        participant_col = df.columns[0]
    df["participant"] = df[participant_col].astype(str).str.upper().str.strip()

    aliases = {
        "future_index_long": [r"future.*index.*long", r"fut.*idx.*long"],
        "future_index_short": [r"future.*index.*short", r"fut.*idx.*short"],
        "call_long": [r"option.*index.*call.*long", r"opt.*idx.*call.*long", r"call.*long"],
        "call_short": [r"option.*index.*call.*short", r"opt.*idx.*call.*short", r"call.*short"],
        "put_long": [r"option.*index.*put.*long", r"opt.*idx.*put.*long", r"put.*long"],
        "put_short": [r"option.*index.*put.*short", r"opt.*idx.*put.*short", r"put.*short"],
    }
    for target, patterns in aliases.items():
        col = find_col(patterns)
        df[target] = pd.to_numeric(df[col], errors="coerce") if col else pd.NA
    df["participant_group"] = df["participant"].map(
        lambda x: "FII" if ("FII" in x or "FPI" in x or "FOREIGN" in x)
        else ("PRO" if "PRO" in x or "PROPRIET" in x
        else ("DII" if "DII" in x or "DOMESTIC" in x else ("CLIENT" if "CLIENT" in x else x)))
    )
    return df

def load_uploaded_csv(uploaded_files) -> pd.DataFrame:
    frames=[]
    for f in uploaded_files:
        raw=pd.read_csv(f, header=1)  # NSE CSV row 1 is a title; row 2 contains the actual column headers.
        fallback=None
        m=re.search(r"(\d{2})(\d{2})(\d{4})", getattr(f,"name",""))
        if m:
            fallback=f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
        frames.append(normalize_participant_frame(raw, fallback))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
