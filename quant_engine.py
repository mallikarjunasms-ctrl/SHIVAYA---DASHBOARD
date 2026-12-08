from __future__ import annotations

"""Leakage-aware quantitative next-session forecasting for daily index OHLCV.

At each forecast origin, the model trains only on outcomes already completed.
Targets are next-session close-to-close return, opening gap, and open-to-close
intraday return. This is a research model, not a trading system.
"""
import numpy as np
import pandas as pd

CLASS_NAMES = {0: "Bearish", 1: "Sideways", 2: "Bullish"}
CLASS_ORDER = [0, 1, 2]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(price: pd.DataFrame) -> pd.DataFrame:
    p = price.copy()
    p.columns = [str(c).strip().lower() for c in p.columns]
    required = {"date", "open", "high", "low", "close"}
    missing = required - set(p.columns)
    if missing:
        raise ValueError("Price history missing columns: " + ", ".join(sorted(missing)))
    p["date"] = pd.to_datetime(p["date"], errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        if c in p:
            p[c] = pd.to_numeric(p[c], errors="coerce")
    if "volume" not in p:
        p["volume"] = 0.0
    p = p.dropna(subset=["date", "open", "high", "low", "close"]).sort_values("date")
    p = p.drop_duplicates("date").reset_index(drop=True)
    prev = p["close"].shift(1)
    tr = pd.concat([(p["high"] - p["low"]), (p["high"] - prev).abs(),
                    (p["low"] - prev).abs()], axis=1).max(axis=1)
    p["atr14"] = tr.rolling(14, min_periods=5).mean()
    p["atr_pct"] = p["atr14"] / p["close"]
    p["ret_1"] = p["close"].pct_change(1)
    for n in [2, 3, 5, 10, 20]:
        p[f"ret_{n}"] = p["close"].pct_change(n)
    p["gap_pct"] = p["open"] / prev - 1
    p["intraday_pct"] = p["close"] / p["open"] - 1
    day_range = (p["high"] - p["low"]).replace(0, np.nan)
    p["close_location"] = ((p["close"] - p["low"]) / day_range).clip(0, 1)
    p["body_strength"] = ((p["close"] - p["open"]).abs() / day_range).clip(0, 1)
    p["upper_wick_pct"] = (p["high"] - p[["open", "close"]].max(axis=1)) / p["close"]
    p["lower_wick_pct"] = (p[["open", "close"]].min(axis=1) - p["low"]) / p["close"]
    p["range_pct"] = (p["high"] - p["low"]) / prev
    p["range_vs_atr"] = (p["high"] - p["low"]) / p["atr14"].replace(0, np.nan)
    p["rsi14"] = _rsi(p["close"])
    ema5 = p["close"].ewm(span=5, adjust=False).mean()
    ema20 = p["close"].ewm(span=20, adjust=False).mean()
    ema50 = p["close"].ewm(span=50, adjust=False).mean()
    p["ema5_gap"] = p["close"] / ema5 - 1
    p["ema20_gap"] = p["close"] / ema20 - 1
    p["ema50_gap"] = p["close"] / ema50 - 1
    p["ema5_20"] = ema5 / ema20 - 1
    p["volatility_5"] = p["ret_1"].rolling(5).std()
    p["volatility_20"] = p["ret_1"].rolling(20).std()
    p["volume_ratio"] = p["volume"] / p["volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    p["return_z20"] = (p["ret_1"] - p["ret_1"].rolling(20, min_periods=8).mean()) / p["ret_1"].rolling(20, min_periods=8).std().replace(0, np.nan)
    for c in ["institutional_score", "fii_fut_signal", "pro_fut_signal", "fii_opt_signal", "pro_opt_signal"]:
        if c not in p:
            p[c] = 0.0
        p[c] = pd.to_numeric(p[c], errors="coerce").fillna(0.0)
    if "fii_pro_divergence" not in p:
        p["fii_pro_divergence"] = False
    p["fii_pro_divergence"] = p["fii_pro_divergence"].fillna(False).astype(float)
    return p


FEATURE_COLUMNS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",
    "gap_pct", "intraday_pct", "close_location", "body_strength",
    "upper_wick_pct", "lower_wick_pct", "range_pct", "range_vs_atr",
    "atr_pct", "rsi14", "ema5_gap", "ema20_gap", "ema50_gap", "ema5_20",
    "volatility_5", "volatility_20", "volume_ratio", "return_z20",
    "institutional_score", "fii_fut_signal", "pro_fut_signal",
    "fii_opt_signal", "pro_opt_signal", "fii_pro_divergence",
]


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -30, 30))
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _fit_multinomial(x: np.ndarray, y: np.ndarray, iterations: int = 130):
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-8)] = 1.0
    xs = np.clip((np.nan_to_num(x, nan=mu) - mu) / sd, -6, 6)
    xs = np.column_stack([np.ones(len(xs)), xs])
    weights = np.zeros((xs.shape[1], 3), dtype=float)
    onehot = np.eye(3)[y]
    for _ in range(iterations):
        probs = _softmax(xs @ weights)
        grad = (xs.T @ (probs - onehot)) / len(xs)
        grad[1:] += 0.08 * weights[1:]
        weights -= 0.18 * grad
    return weights, mu, sd


def _classify(values: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    return np.where(values > threshold, 2, np.where(values < -threshold, 0, 1)).astype(int)


def _walk_forward(features: pd.DataFrame, target: pd.Series, floor: float,
                  min_train: int = 80, max_train: int = 750) -> pd.DataFrame:
    n = len(features)
    out = pd.DataFrame(index=features.index, columns=[
        "p_bear", "p_side", "p_bull", "expected_return", "predicted_class",
        "actual_class", "actual_return", "train_samples"
    ])
    x_all = features[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    x_all = np.nan_to_num(x_all, nan=0.0)
    y_values = target.to_numpy(dtype=float)
    atr = features["atr_pct"].fillna(features["atr_pct"].median()).fillna(0.01).to_numpy()
    thresholds = np.maximum(floor, 0.20 * np.nan_to_num(atr, nan=0.01))
    labels = np.full(n, -1, dtype=int)
    for i in range(n - 1):
        if np.isfinite(y_values[i]):
            labels[i] = _classify(np.array([y_values[i]]), np.array([thresholds[i]]))[0]
    last_fit = None
    for t in range(min_train, n):
        start = max(0, t - max_train)
        train_idx = np.arange(start, t)
        valid = (labels[train_idx] >= 0) & np.isfinite(y_values[train_idx])
        train_idx = train_idx[valid]
        if len(train_idx) < min_train or len(np.unique(labels[train_idx])) < 3:
            continue
        if last_fit is None or t % 5 == 0:
            last_fit = _fit_multinomial(x_all[train_idx], labels[train_idx])
        weights, mu, sd = last_fit
        xt = np.clip((x_all[t:t+1] - mu) / sd, -6, 6)
        xt = np.column_stack([np.ones(1), xt])
        prob = _softmax(xt @ weights)[0]
        means = []
        for cls in [0, 1, 2]:
            vals = y_values[train_idx][labels[train_idx] == cls]
            means.append(float(np.mean(vals)) if len(vals) else 0.0)
        out.loc[t, ["p_bear", "p_side", "p_bull"]] = prob
        out.loc[t, "expected_return"] = float(np.dot(prob, means))
        out.loc[t, "predicted_class"] = int(np.argmax(prob))
        out.loc[t, "train_samples"] = len(train_idx)
        if labels[t] >= 0:
            out.loc[t, "actual_class"] = int(labels[t])
            out.loc[t, "actual_return"] = float(y_values[t])
    return out


def run_quant_forecast(price: pd.DataFrame, institutional: pd.DataFrame | None = None) -> dict:
    p = price.copy()
    p.columns = [str(c).strip().lower() for c in p.columns]
    if institutional is not None and not institutional.empty:
        inst = institutional.copy()
        inst["date"] = pd.to_datetime(inst["date"]).dt.normalize()
        p["date"] = pd.to_datetime(p["date"]).dt.normalize()
        keep = ["date"] + [c for c in ["institutional_score", "fii_fut_signal",
                "pro_fut_signal", "fii_opt_signal", "pro_opt_signal", "fii_pro_divergence"]
                if c in inst.columns]
        p = p.merge(inst[keep].drop_duplicates("date"), on="date", how="left")
    f = build_features(p)
    if len(f) < 100:
        return {"ready": False, "reason": f"Need at least 100 daily candles; currently {len(f)}.", "observations": len(f)}
    targets = {
        "close": f["close"].shift(-1) / f["close"] - 1,
        "gap": f["open"].shift(-1) / f["close"] - 1,
        "intraday": f["close"].shift(-1) / f["open"].shift(-1) - 1,
    }
    floors = {"close": 0.0015, "gap": 0.0007, "intraday": 0.0010}
    results = {}
    feature_frame = f[FEATURE_COLUMNS].copy()
    for key, target in targets.items():
        wf = _walk_forward(feature_frame, target, floors[key])
        f = f.join(wf.add_prefix(key + "_"))
        available = wf.dropna(subset=["p_bear", "p_side", "p_bull"])
        if available.empty:
            results[key] = {"ready": False, "reason": "Insufficient class-balanced training history."}
            continue
        last = available.iloc[-1]
        pvec = np.array([last["p_bear"], last["p_side"], last["p_bull"]], dtype=float)
        pred_class = int(np.argmax(pvec))
        eval_rows = available.dropna(subset=["actual_class"])
        if len(eval_rows):
            hit = (eval_rows["predicted_class"].astype(int) == eval_rows["actual_class"].astype(int)).mean()
            directional = eval_rows[eval_rows["actual_class"].astype(int) != 1]
            dir_hit = ((directional["predicted_class"].astype(int) == directional["actual_class"].astype(int)).mean()
                       if len(directional) else np.nan)
        else:
            hit, dir_hit = np.nan, np.nan
        results[key] = {
            "ready": True,
            "probabilities": {"bearish": float(pvec[0]), "sideways": float(pvec[1]), "bullish": float(pvec[2])},
            "direction": CLASS_NAMES[pred_class],
            "expected_return": float(last["expected_return"]),
            "expected_points": float(last["expected_return"] * f.iloc[-1]["close"]),
            "train_samples": int(last["train_samples"]),
            "max_probability": float(pvec.max()),
            "historical_accuracy": float(hit) if pd.notna(hit) else np.nan,
            "directional_accuracy": float(dir_hit) if pd.notna(dir_hit) else np.nan,
            "tested_forecasts": int(len(eval_rows)),
        }
    latest = f.iloc[-1]
    atr_points = float(latest["atr14"]) if pd.notna(latest["atr14"]) else np.nan
    close_result = results.get("close", {})
    if close_result.get("ready"):
        close_result["expected_range_low"] = float(latest["close"] - atr_points)
        close_result["expected_range_high"] = float(latest["close"] + atr_points)
        close_result["latest_close"] = float(latest["close"])
        close_result["as_of"] = pd.Timestamp(latest["date"]).strftime("%Y-%m-%d")
    return {"ready": bool(close_result.get("ready")), "observations": len(f),
            "as_of": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
            "close": close_result, "opening_gap": results.get("gap", {}),
            "intraday": results.get("intraday", {}), "features": f}
