from __future__ import annotations
import numpy as np
import pandas as pd

PART_COLS=["future_index_long","future_index_short","call_long","call_short","put_long","put_short"]

def aggregate_daily(participants: pd.DataFrame) -> pd.DataFrame:
    if participants.empty: return pd.DataFrame()
    x=participants.copy()
    x["date"]=pd.to_datetime(x["date"]).dt.normalize()
    x=x[x["participant_group"].isin(["FII","PRO","DII","CLIENT"])]
    agg=x.groupby(["date","participant_group"],dropna=False)[PART_COLS].sum(min_count=1).reset_index()
    wide=agg.pivot(index="date",columns="participant_group",values=PART_COLS)
    wide.columns=[f"{g.lower()}_{p.lower()}" for p,g in wide.columns]
    wide=wide.reset_index().sort_values("date")
    for g in ["fii","pro"]:
        for c in PART_COLS:
            col=f"{g}_{c}"
            if col not in wide: wide[col]=np.nan
        wide[f"{g}_fut_net"]=wide[f"{g}_future_index_long"]-wide[f"{g}_future_index_short"]
        wide[f"{g}_call_net"]=wide[f"{g}_call_long"]-wide[f"{g}_call_short"]
        wide[f"{g}_put_net"]=wide[f"{g}_put_long"]-wide[f"{g}_put_short"]
        wide[f"{g}_option_net_proxy"]=wide[f"{g}_call_net"]-wide[f"{g}_put_net"]
        wide[f"{g}_fut_long_short_ratio"]=wide[f"{g}_future_index_long"]/wide[f"{g}_future_index_short"].replace(0,np.nan)
        wide[f"{g}_fut_net_change"]=wide[f"{g}_fut_net"].diff()
        wide[f"{g}_call_net_change"]=wide[f"{g}_call_net"].diff()
        wide[f"{g}_put_net_change"]=wide[f"{g}_put_net"].diff()
    return wide

def _signed_component(s: pd.Series, window=20):
    # Robust rolling normalization, bounded to [-1,1]; no future data used.
    med=s.rolling(window,min_periods=5).median()
    mad=(s-med).abs().rolling(window,min_periods=5).median().replace(0,np.nan)
    z=((s-med)/(1.4826*mad)).replace([np.inf,-np.inf],np.nan).fillna(0)
    return np.tanh(z/2)

def add_institutional_score(daily: pd.DataFrame) -> pd.DataFrame:
    if daily.empty: return daily
    x=daily.copy().sort_values("date")
    # Score is based on daily change in net positions; positive means net-long shift.
    x["fii_fut_signal"]=_signed_component(x["fii_fut_net"].diff())
    x["pro_fut_signal"]=_signed_component(x["pro_fut_net"].diff())
    x["fii_opt_signal"]=_signed_component(x["fii_option_net_proxy"].diff())
    x["pro_opt_signal"]=_signed_component(x["pro_option_net_proxy"].diff())
    # Explicit disagreement detector: compare normalized futures positioning shifts.
    # A divergence is flagged only when both groups have a meaningful, opposite signal.
    x["fii_pro_futures_divergence"]=(
        (x["fii_fut_signal"].abs() >= 0.25) &
        (x["pro_fut_signal"].abs() >= 0.25) &
        (np.sign(x["fii_fut_signal"]) != np.sign(x["pro_fut_signal"]))
    )
    x["fii_pro_options_divergence"]=(
        (x["fii_opt_signal"].abs() >= 0.25) &
        (x["pro_opt_signal"].abs() >= 0.25) &
        (np.sign(x["fii_opt_signal"]) != np.sign(x["pro_opt_signal"]))
    )
    x["fii_pro_divergence"]=x["fii_pro_futures_divergence"] | x["fii_pro_options_divergence"]
    x["fii_pro_divergence_label"] = np.select(
        [x["fii_pro_futures_divergence"] & (x["fii_fut_signal"] > 0),
         x["fii_pro_futures_divergence"] & (x["fii_fut_signal"] < 0),
         x["fii_pro_options_divergence"] & (x["fii_opt_signal"] > 0),
         x["fii_pro_options_divergence"] & (x["fii_opt_signal"] < 0)],
        ["FII bullish / PRO bearish (futures)",
         "FII bearish / PRO bullish (futures)",
         "FII bullish / PRO bearish (options proxy)",
         "FII bearish / PRO bullish (options proxy)"],
        default="No material disagreement"
    )
    x["fii_fut_score"]=x["fii_fut_signal"]*30
    x["pro_fut_score"]=x["pro_fut_signal"]*20
    x["fii_opt_score"]=x["fii_opt_signal"]*15
    x["pro_opt_score"]=x["pro_opt_signal"]*10
    x["institutional_score"]=x[["fii_fut_score","pro_fut_score","fii_opt_score","pro_opt_score"]].sum(axis=1,min_count=1)/75*75
    x["institutional_score"]=x["institutional_score"].clip(-75,75)
    x["fii_short_covering"]=(x["fii_fut_net"].diff()>0)&(x["fii_fut_net"]<0)
    x["fii_long_unwinding"]=(x["fii_fut_net"].diff()<0)&(x["fii_fut_net"]>0)
    x["fii_fresh_short"]=(x["fii_fut_net"].diff()<0)&(x["fii_fut_net"]<0)
    x["fii_long_build"]=(x["fii_fut_net"].diff()>0)&(x["fii_fut_net"]>0)
    return x

def add_price_confirmation(price: pd.DataFrame, inst: pd.DataFrame) -> pd.DataFrame:
    p=price.copy().sort_values("date")
    p["return_1d"]=p["close"].pct_change()
    p["return_3d"]=p["close"].pct_change(3)
    p["ema5"]=p["close"].ewm(span=5,adjust=False).mean()
    p["ema20"]=p["close"].ewm(span=20,adjust=False).mean()
    # Daily VWAP unavailable from daily OHLCV; use typical-price proxy, clearly labelled.
    p["typical_price"]=(p["high"]+p["low"]+p["close"])/3
    p["vwap_proxy20"]=(p["typical_price"]*p["volume"].fillna(0)).rolling(20,min_periods=1).sum()/p["volume"].fillna(0).rolling(20,min_periods=1).sum().replace(0,np.nan)
    p["price_score"]=(
        np.sign(p["ema5"]-p["ema20"])*7.5+
        np.sign(p["close"]-p["vwap_proxy20"])*7.5
    )
    merge_cols=["date","institutional_score","fii_short_covering","fii_long_unwinding","fii_fresh_short","fii_long_build",
                "fii_pro_futures_divergence","fii_pro_options_divergence","fii_pro_divergence","fii_pro_divergence_label"]
    x=p.merge(inst[merge_cols],on="date",how="left")
    for c in ["fii_pro_futures_divergence","fii_pro_options_divergence","fii_pro_divergence"]:
        x[c]=x[c].fillna(False).astype(bool)
    x["fii_pro_divergence_label"]=x["fii_pro_divergence_label"].fillna("No material disagreement")
    x["institutional_score"]=x["institutional_score"].fillna(0)
    x["directional_score"]=(x["institutional_score"]+x["price_score"]).clip(-100,100)
    x["bias"]=np.select([x["directional_score"]>=25,x["directional_score"]<=-25],["BULLISH","BEARISH"],default="NEUTRAL")
    x["ce_pe_bias"]=np.select([x["directional_score"]>=25,x["directional_score"]<=-25],["CE preference","PE preference"],default="Wait / no directional bias")
    return x

def make_forecast(price_scored: pd.DataFrame) -> dict:
    if price_scored.empty: return {}
    last=price_scored.iloc[-1]
    score=float(last["directional_score"])
    # Directional confidence is a score bucket, NOT a probability.
    if score>=60: label="Strong bullish"
    elif score>=25: label="Bullish"
    elif score<=-60: label="Strong bearish"
    elif score<=-25: label="Bearish"
    else: label="Neutral / mixed"
    return {"date":last["date"],"score":round(score,1),"label":label,
            "ce_pe_bias":last["ce_pe_bias"],"close":last["close"],
            "fii_short_covering":bool(last.get("fii_short_covering",False)),
            "fii_fresh_short":bool(last.get("fii_fresh_short",False)),
            "fii_long_unwinding":bool(last.get("fii_long_unwinding",False)),
            "fii_long_build":bool(last.get("fii_long_build",False)),
            "fii_pro_divergence":bool(last.get("fii_pro_divergence",False)),
            "fii_pro_divergence_label":str(last.get("fii_pro_divergence_label","No material disagreement")),
            "horizons":{f"{n}d":label for n in (1,2,3)}}

def backtest(price_scored: pd.DataFrame, horizon=1, threshold=25) -> dict:
    x=price_scored.copy().sort_values("date")
    x["future_return"]=x["close"].shift(-horizon)/x["close"]-1
    x=x.dropna(subset=["future_return"])
    x=x[x["directional_score"].abs()>=threshold]
    if x.empty: return {"trades":0,"accuracy":np.nan,"avg_return":np.nan,"hit_rate":np.nan,"data":x}
    pred=np.sign(x["directional_score"])
    actual=np.sign(x["future_return"])
    correct=(pred==actual)
    signed_return=pred*x["future_return"]
    return {"trades":len(x),"accuracy":float(correct.mean()),"avg_return":float(signed_return.mean()),
            "hit_rate":float((signed_return>0).mean()),"data":x}
