from __future__ import annotations
import numpy as np
import pandas as pd
PART_COLS=["future_index_long","future_index_short","call_long","call_short","put_long","put_short"]
def aggregate_daily(participants):
    if participants.empty: return pd.DataFrame()
    x=participants.copy(); x["date"]=pd.to_datetime(x["date"]).dt.normalize()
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
def _signed_component(s,window=20):
    med=s.rolling(window,min_periods=5).median()
    mad=(s-med).abs().rolling(window,min_periods=5).median().replace(0,np.nan)
    z=((s-med)/(1.4826*mad)).replace([np.inf,-np.inf],np.nan).fillna(0)
    return np.tanh(z/2)
def add_institutional_score(daily):
    if daily.empty: return daily
    x=daily.copy().sort_values("date")
    x["fii_fut_signal"]=_signed_component(x["fii_fut_net"].diff())
    x["pro_fut_signal"]=_signed_component(x["pro_fut_net"].diff())
    x["fii_opt_signal"]=_signed_component(x["fii_option_net_proxy"].diff())
    x["pro_opt_signal"]=_signed_component(x["pro_option_net_proxy"].diff())
    x["fii_pro_futures_divergence"]=(x["fii_fut_signal"].abs()>=.25)&(x["pro_fut_signal"].abs()>=.25)&(np.sign(x["fii_fut_signal"])!=np.sign(x["pro_fut_signal"]))
    x["fii_pro_options_divergence"]=(x["fii_opt_signal"].abs()>=.25)&(x["pro_opt_signal"].abs()>=.25)&(np.sign(x["fii_opt_signal"])!=np.sign(x["pro_opt_signal"]))
    x["fii_pro_divergence"]=x["fii_pro_futures_divergence"]|x["fii_pro_options_divergence"]
    x["fii_pro_divergence_label"]=np.select([x["fii_pro_futures_divergence"]&(x["fii_fut_signal"]>0),x["fii_pro_futures_divergence"]&(x["fii_fut_signal"]<0),x["fii_pro_options_divergence"]&(x["fii_opt_signal"]>0),x["fii_pro_options_divergence"]&(x["fii_opt_signal"]<0)],["FII bullish / PRO bearish (futures)","FII bearish / PRO bullish (futures)","FII bullish / PRO bearish (options proxy)","FII bearish / PRO bullish (options proxy)"],default="No material disagreement")
    x["fii_fut_score"]=x["fii_fut_signal"]*30; x["pro_fut_score"]=x["pro_fut_signal"]*20
    x["fii_opt_score"]=x["fii_opt_signal"]*15; x["pro_opt_score"]=x["pro_opt_signal"]*10
    x["institutional_score"]=x[["fii_fut_score","pro_fut_score","fii_opt_score","pro_opt_score"]].sum(axis=1,min_count=1).clip(-75,75)
    x["fii_short_covering"]=(x["fii_fut_net"].diff()>0)&(x["fii_fut_net"]<0)
    x["fii_long_unwinding"]=(x["fii_fut_net"].diff()<0)&(x["fii_fut_net"]>0)
    x["fii_fresh_short"]=(x["fii_fut_net"].diff()<0)&(x["fii_fut_net"]<0)
    x["fii_long_build"]=(x["fii_fut_net"].diff()>0)&(x["fii_fut_net"]>0)
    return x
def add_price_confirmation(price,inst):
    p=price.copy().sort_values("date"); p["date"]=pd.to_datetime(p["date"]).dt.normalize()
    p["return_1d"]=p["close"].pct_change(); p["return_3d"]=p["close"].pct_change(3)
    p["ema5"]=p["close"].ewm(span=5,adjust=False).mean(); p["ema20"]=p["close"].ewm(span=20,adjust=False).mean()
    p["typical_price"]=(p["high"]+p["low"]+p["close"])/3
    vol=p["volume"].fillna(0)
    p["vwap_proxy20"]=(p["typical_price"]*vol).rolling(20,min_periods=1).sum()/vol.rolling(20,min_periods=1).sum().replace(0,np.nan)
    p["price_score"]=np.sign(p["ema5"]-p["ema20"])*7.5+np.sign(p["close"]-p["vwap_proxy20"])*7.5
    if inst.empty:
        for c in ["institutional_score","fii_short_covering","fii_long_unwinding","fii_fresh_short","fii_long_build","fii_pro_futures_divergence","fii_pro_options_divergence","fii_pro_divergence"]:
            p[c]=0
        p["fii_pro_divergence_label"]="No institutional data"
    else:
        cols=["date","institutional_score","fii_short_covering","fii_long_unwinding","fii_fresh_short","fii_long_build","fii_pro_futures_divergence","fii_pro_options_divergence","fii_pro_divergence","fii_pro_divergence_label"]
        p=p.merge(inst[cols],on="date",how="left")
    for c in ["fii_pro_futures_divergence","fii_pro_options_divergence","fii_pro_divergence"]:
        p[c]=p[c].fillna(False).astype(bool)
    p["fii_pro_divergence_label"]=p["fii_pro_divergence_label"].fillna("No material disagreement")
    p["institutional_score"]=p["institutional_score"].fillna(0)
    p["directional_score"]=(p["institutional_score"]+p["price_score"]).clip(-100,100)
    p["bias"]=np.select([p["directional_score"]>=25,p["directional_score"]<=-25],["BULLISH","BEARISH"],default="NEUTRAL")
    p["ce_pe_bias"]=np.select([p["directional_score"]>=25,p["directional_score"]<=-25],["CE preference","PE preference"],default="Wait / no directional bias")
    return p
def make_forecast(x):
    last=x.iloc[-1]; score=float(last["directional_score"])
    label="Strong bullish" if score>=60 else "Bullish" if score>=25 else "Strong bearish" if score<=-60 else "Bearish" if score<=-25 else "Neutral / mixed"
    return {"date":last["date"],"score":round(score,1),"label":label,"ce_pe_bias":last["ce_pe_bias"],"close":last["close"],"fii_short_covering":bool(last.get("fii_short_covering",False)),"fii_fresh_short":bool(last.get("fii_fresh_short",False)),"fii_long_unwinding":bool(last.get("fii_long_unwinding",False)),"fii_long_build":bool(last.get("fii_long_build",False)),"fii_pro_divergence":bool(last.get("fii_pro_divergence",False)),"fii_pro_divergence_label":str(last.get("fii_pro_divergence_label","No material disagreement"))}
def backtest(x,horizon=1,threshold=25):
    d=x.copy().sort_values("date"); d["future_return"]=d["close"].shift(-horizon)/d["close"]-1
    d=d.dropna(subset=["future_return"]); d=d[d["directional_score"].abs()>=threshold]
    if d.empty: return {"trades":0,"accuracy":np.nan,"avg_return":np.nan,"hit_rate":np.nan}
    pred=np.sign(d["directional_score"]); signed=pred*d["future_return"]
    return {"trades":len(d),"accuracy":float((pred==np.sign(d["future_return"])).mean()),"avg_return":float(signed.mean()),"hit_rate":float((signed>0).mean())}
