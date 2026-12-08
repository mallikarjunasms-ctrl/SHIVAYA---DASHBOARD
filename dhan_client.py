from __future__ import annotations
import os, requests
import pandas as pd
from datetime import date
from dotenv import load_dotenv
load_dotenv()

BASE="https://api.dhan.co/v2"

class DhanClient:
    def __init__(self, token=None, client_id=None):
        self.token=token or os.getenv("DHAN_ACCESS_TOKEN","")
        self.client_id=client_id or os.getenv("DHAN_CLIENT_ID","")
        if not self.token:
            raise ValueError("DHAN_ACCESS_TOKEN is missing. Add it to .env.")
        self.session=requests.Session()
        self.session.headers.update({"access-token":self.token,"Content-Type":"application/json","Accept":"application/json"})
    def daily_index(self, security_id: str, start: date, end: date,
                    exchange_segment="IDX_I", instrument="INDEX") -> pd.DataFrame:
        payload={
            "securityId":str(security_id),
            "exchangeSegment":exchange_segment,
            "instrument":instrument,
            "expiryCode":0,
            "oi":False,
            "fromDate":start.isoformat(),
            "toDate":end.isoformat()
        }
        r=self.session.post(BASE+"/charts/historical",json=payload,timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"Dhan historical API {r.status_code}: {r.text[:500]}")
        data=r.json()
        if not isinstance(data,dict) or "timestamp" not in data:
            raise RuntimeError(f"Unexpected Dhan response: {str(data)[:500]}")
        df=pd.DataFrame({
            "timestamp":data.get("timestamp",[]),
            "open":data.get("open",[]),
            "high":data.get("high",[]),
            "low":data.get("low",[]),
            "close":data.get("close",[]),
            "volume":data.get("volume",[])
        })
        df["date"]=pd.to_datetime(df["timestamp"],unit="s",utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
        for c in ["open","high","low","close","volume"]:
            df[c]=pd.to_numeric(df[c],errors="coerce")
        return df.dropna(subset=["date","close"]).sort_values("date").drop_duplicates("date")
