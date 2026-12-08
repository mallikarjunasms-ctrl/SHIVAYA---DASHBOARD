from __future__ import annotations
import io,re,time
from datetime import date,timedelta
from urllib.parse import urljoin
import pandas as pd
import requests
BASE="https://www.nseindia.com"
REPORT_PAGE="https://www.nseindia.in/all-reports-derivatives"
ARCHIVES=("https://nsearchives.nseindia.com/content/nsccl/","https://nsearchives.nseindia.com/content/fo/")
HEADERS={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/121 Safari/537.36","Accept":"text/csv,application/json,text/plain,*/*","Referer":REPORT_PAGE}
def _session():
 s=requests.Session(); s.headers.update(HEADERS)
 try: s.get(BASE,timeout=15); s.get(REPORT_PAGE,timeout=15)
 except requests.RequestException: pass
 return s
def download_day(day,session=None):
 s=session or _session(); filename=f"fao_participant_oi_{day:%d%m%Y}.csv"
 for archive in ARCHIVES:
  try:
   r=s.get(urljoin(archive,filename),timeout=20)
   if r.status_code!=200 or not r.content or b"<html" in r.content[:1000].lower(): continue
   df=pd.read_csv(io.BytesIO(r.content))
   if df.empty or len(df.columns)<2: continue
   df["report_date"]=pd.Timestamp(day); df["source_file"]=filename
   return df
  except Exception: pass
 return None
def download_range(start,end,progress=None):
 s=_session(); frames=[]; missing=[]
 days=[start+timedelta(days=i) for i in range((end-start).days+1) if (start+timedelta(days=i)).weekday()<5]
 for idx,d in enumerate(days,1):
  df=download_day(d,s)
  if df is not None: frames.append(df)
  else: missing.append(d.isoformat())
  if progress: progress(idx,len(days),d)
  time.sleep(.12)
 return frames,missing
def normalize_participant_frame(raw,fallback_date=None):
 df=raw.copy(); df.columns=[re.sub(r"\s+"," ",str(c).strip().lower()) for c in df.columns]
 date_col=next((c for c in df.columns if c in ("date","report_date","trade date")),None)
 df["date"]=pd.to_datetime(df[date_col],errors="coerce",dayfirst=True) if date_col else pd.to_datetime(fallback_date) if fallback_date is not None else pd.NaT
 def find_col(patterns):
  return next((c for pat in patterns for c in df.columns if re.search(pat,c)),None)
 pc=find_col([r"client type",r"participant",r"category",r"client"]) or df.columns[0]
 df["participant"]=df[pc].astype(str).str.upper().str.strip()
 aliases={"future_index_long":[r"future.*index.*long",r"fut.*idx.*long"],"future_index_short":[r"future.*index.*short",r"fut.*idx.*short"],"call_long":[r"option.*index.*call.*long",r"opt.*idx.*call.*long",r"call.*long"],"call_short":[r"option.*index.*call.*short",r"opt.*idx.*call.*short",r"call.*short"],"put_long":[r"option.*index.*put.*long",r"opt.*idx.*put.*long",r"put.*long"],"put_short":[r"option.*index.*put.*short",r"opt.*idx.*put.*short",r"put.*short"]}
 for target,pats in aliases.items():
  col=find_col(pats); df[target]=pd.to_numeric(df[col],errors="coerce") if col else pd.NA
 df["participant_group"]=df["participant"].map(lambda x:"FII" if any(k in x for k in ["FII","FPI","FOREIGN"]) else "PRO" if any(k in x for k in ["PRO","PROPRIET"]) else "DII" if any(k in x for k in ["DII","DOMESTIC"]) else "CLIENT" if "CLIENT" in x else x)
 return df
def load_uploaded_csv(uploaded_files):
 frames=[]
 for f in uploaded_files:
  raw=pd.read_csv(f,header=1); m=re.search(r"(\d{2})(\d{2})(\d{4})",getattr(f,"name",""))
  fallback=f"{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else None
  frames.append(normalize_participant_frame(raw,fallback))
 return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
