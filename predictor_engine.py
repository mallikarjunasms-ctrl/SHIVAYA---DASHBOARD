"""SHIVAYA Predictor V2: leakage-safe, adaptive walk-forward close forecasting.

Only daily OHLCV available from DhanHQ is used. No options OI, India VIX,
GIFT NIFTY or global-market inputs are fabricated; those are explicitly shown
as unavailable until connected as real data sources.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_2", "ret_5", "ret_10", "gap_pct", "intraday_ret",
    "range_pct", "close_location", "ema5_gap", "ema20_gap", "ema20_slope",
    "rsi14", "volatility10", "volatility20", "atr_pct", "high20_gap", "low20_gap",
]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(candles: pd.DataFrame) -> pd.DataFrame:
    df = candles.copy()
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).sort_index()
    close, prev = df["close"], df["close"].shift(1)
    df["ret_1"] = close.pct_change(1)
    df["ret_2"] = close.pct_change(2)
    df["ret_5"] = close.pct_change(5)
    df["ret_10"] = close.pct_change(10)
    df["gap_pct"] = df["open"] / prev - 1
    df["intraday_ret"] = close / df["open"] - 1
    df["range_pct"] = (df["high"] - df["low"]) / prev
    span = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_location"] = (close - df["low"]) / span - 0.5
    ema5 = close.ewm(span=5, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    df["ema5_gap"] = close / ema5 - 1
    df["ema20_gap"] = close / ema20 - 1
    df["ema20_slope"] = ema20.pct_change(5)
    df["rsi14"] = _rsi(close) / 100 - 0.5
    df["volatility10"] = df["ret_1"].rolling(10, min_periods=5).std()
    df["volatility20"] = df["ret_1"].rolling(20, min_periods=10).std()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    df["atr_pct"] = tr.rolling(14, min_periods=5).mean() / close
    prior_high = df["high"].shift(1).rolling(20, min_periods=10).max()
    prior_low = df["low"].shift(1).rolling(20, min_periods=10).min()
    df["high20_gap"] = close / prior_high - 1
    df["low20_gap"] = close / prior_low - 1
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    return df


def _fit_ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float = 15.0) -> float:
    mean = np.nanmean(train_x, axis=0)
    scale = np.nanstd(train_x, axis=0)
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    x = np.nan_to_num((train_x - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    xt = np.nan_to_num((test_x - mean) / scale, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.column_stack([np.ones(len(x)), x])
    xt = np.r_[1.0, xt]
    penalty = np.eye(x.shape[1]) * alpha
    penalty[0, 0] = 0.0
    try:
        beta = np.linalg.solve(x.T @ x + penalty, x.T @ train_y)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(x.T @ x + penalty) @ (x.T @ train_y)
    return float(xt @ beta)


def _prepare(candles: pd.DataFrame):
    feat = build_features(candles)
    target = feat["close"].shift(-1) / feat["close"] - 1
    valid = feat[FEATURES].notna().all(axis=1) & target.notna()
    return feat.loc[valid].copy(), target.loc[valid].copy()


def _candidate_predictions(feat: pd.DataFrame, target: pd.Series, i: int) -> dict[str, float]:
    train_x = feat[FEATURES].iloc[:i].to_numpy(float)
    train_y = target.iloc[:i].to_numpy(float)
    x = feat[FEATURES].iloc[i].to_numpy(float)
    ridge = _fit_ridge_predict(train_x, train_y, x)
    # Simple transparent return-only alternatives; each uses past returns only.
    drift = float(np.mean(train_y[-20:]))
    momentum = float(np.clip(feat["ret_5"].iloc[i] * 0.12, -0.003, 0.003))
    return {"Ridge V2": ridge, "Recent drift": drift, "Momentum": momentum, "Previous close": 0.0}


def _select_candidate(history_rows: list[dict], candidates: dict[str, float], window: int = 20) -> str:
    if len(history_rows) < 8:
        return "Previous close"
    recent = history_rows[-window:]
    scores = {}
    for name in candidates:
        errors = [abs(r["candidate_predictions"][name] - r["actual_return"]) for r in recent]
        scores[name] = float(np.mean(errors))
    best = min(scores, key=scores.get)
    # Require a measurable edge over no-change before trusting a fitted strategy.
    if best == "Previous close" or scores[best] >= scores["Previous close"] * 0.95:
        return "Previous close"
    return best


def walk_forward_backtest(candles: pd.DataFrame, min_train: int = 40):
    feat, target = _prepare(candles)
    rows: list[dict] = []
    for i in range(min_train, len(feat)):
        candidates = _candidate_predictions(feat, target, i)
        chosen = _select_candidate(rows, candidates)
        pred = candidates[chosen]
        actual = float(target.iloc[i])
        base = float(feat["close"].iloc[i])
        pred_close, actual_close = base * (1 + pred), base * (1 + actual)
        rows.append({
            "date": feat.index[i], "base_close": base,
            "selected_model": chosen,
            "predicted_return_pct": pred * 100, "actual_return_pct": actual * 100,
            "predicted_close": pred_close, "actual_close": actual_close,
            "direction_correct": (pred >= 0) == (actual >= 0),
            "absolute_error": abs(pred_close - actual_close),
            "baseline_close": base, "baseline_error": abs(base - actual_close),
            "candidate_predictions": candidates, "actual_return": actual,
        })
    if not rows:
        return pd.DataFrame(), {"samples": 0, "message": f"Need at least {min_train + 20} valid completed daily candles for walk-forward validation."}
    result = pd.DataFrame(rows)
    errors = result["predicted_close"] - result["actual_close"]
    metrics = {
        "samples": int(len(result)),
        "directional_accuracy": float(result["direction_correct"].mean() * 100),
        "mae": float(errors.abs().mean()),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mean_error": float(errors.mean()),
        "median_absolute_error": float(errors.abs().median()),
        "residual_abs_q80": float(errors.abs().quantile(0.80)),
        "baseline_mae": float(result["baseline_error"].mean()),
        "beats_baseline": bool(errors.abs().mean() < result["baseline_error"].mean()),
        "model_mix": result["selected_model"].value_counts().to_dict(),
    }
    # Remove internal dictionaries from the display dataframe.
    result = result.drop(columns=["candidate_predictions", "actual_return"])
    return result, metrics


def forecast_next_close(candles: pd.DataFrame, current_candle: pd.DataFrame | None = None, min_train: int = 40) -> dict:
    completed = candles.copy().sort_index()
    train_feat, train_y = _prepare(completed)
    if len(train_feat) < min_train:
        raise ValueError(f"Need at least {min_train} labelled completed historical sessions; found {len(train_feat)}.")
    prediction_series = completed
    provisional = current_candle is not None and not current_candle.empty
    if provisional:
        prediction_series = pd.concat([completed[completed.index != current_candle.index[-1]], current_candle]).sort_index()
    latest = build_features(prediction_series).dropna(subset=FEATURES + ["close"])
    if latest.empty:
        raise ValueError("Not enough recent daily candles to calculate forecast features.")
    latest_row = latest.iloc[-1]
    bt, metrics = walk_forward_backtest(completed, min_train=min_train)
    # Candidate model selection for the live forecast uses only completed historical
    # out-of-sample forecast errors from the backtest.
    # Generate candidates against all available labelled rows (the last labelled row
    # is historical; latest feature row may be today's provisional candle).
    x = latest_row[FEATURES].to_numpy(float)
    ridge = _fit_ridge_predict(train_feat[FEATURES].to_numpy(float), train_y.to_numpy(float), x)
    drift = float(np.mean(train_y.iloc[-20:]))
    momentum = float(np.clip(float(latest_row["ret_5"]) * 0.12, -0.003, 0.003))
    live_candidates = {"Ridge V2": ridge, "Recent drift": drift, "Momentum": momentum, "Previous close": 0.0}
    # Use the most recent OOS candidate performance to decide; conservative fallback.
    hist_feat, hist_target = _prepare(completed)
    history_rows = []
    for i in range(min_train, len(hist_feat)):
        cp = _candidate_predictions(hist_feat, hist_target, i)
        history_rows.append({"candidate_predictions": cp, "actual_return": float(hist_target.iloc[i])})
    chosen = _select_candidate(history_rows, live_candidates)
    pred_return = float(live_candidates[chosen])
    # Bound extreme point forecasts to a conservative multiple of recent realized ATR.
    atr_cap = max(0.0015, float(latest_row.get("atr_pct", 0.01) or 0.01) * 0.75)
    pred_return = float(np.clip(pred_return, -atr_cap, atr_cap))
    base = float(latest_row["close"])
    predicted_close = base * (1 + pred_return)
    if len(bt) >= 8:
        band = float(bt["absolute_error"].tail(60).quantile(0.80))
    else:
        band = base * max(float(latest_row.get("volatility20", 0.01) or 0.01), 0.003)
    band = max(band, base * 0.0015)
    vol = float(latest_row.get("volatility20", 0.01) or 0.01)
    threshold = max(0.0010, vol * 0.12)
    direction = "BULLISH" if pred_return > threshold else "BEARISH" if pred_return < -threshold else "SIDEWAYS"
    # Confidence is a calibrated descriptive label based on the model's recent
    # advantage and forecast magnitude, not a probability.
    if not metrics.get("beats_baseline") or metrics.get("samples", 0) < 20:
        confidence = "LOW"
    elif chosen == "Previous close":
        confidence = "LOW"
    elif abs(pred_return) < threshold:
        confidence = "LOW"
    else:
        confidence = "MODERATE"
    return {
        "as_of": pd.Timestamp(latest.index[-1]).date().isoformat(),
        "provisional": provisional, "model_used": chosen != "Previous close",
        "selected_model": chosen, "base_close": base,
        "predicted_return_pct": pred_return * 100, "predicted_close": predicted_close,
        "direction": direction, "confidence": confidence,
        "lower_range": predicted_close - band, "upper_range": predicted_close + band,
        "range_band_points": band, "metrics": metrics, "backtest": bt,
        "data_inputs": "Daily OHLCV only; external sentiment/derivatives inputs are not connected.",
    }
