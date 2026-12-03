"""SHIVAYA next-session close model with completed-candle-only validation."""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_2", "ret_5", "intraday_ret", "gap_pct",
    "range_pct", "close_location", "ema5_gap", "ema20_gap",
    "rsi14", "volatility10", "atr_pct", "volume_change",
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
    close = df["close"]
    prev_close = close.shift(1)
    df["ret_1"] = close.pct_change(1)
    df["ret_2"] = close.pct_change(2)
    df["ret_5"] = close.pct_change(5)
    df["intraday_ret"] = close / df["open"] - 1
    df["gap_pct"] = df["open"] / prev_close - 1
    df["range_pct"] = (df["high"] - df["low"]) / prev_close
    span = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_location"] = (close - df["low"]) / span - 0.5
    df["ema5_gap"] = close / close.ewm(span=5, adjust=False).mean() - 1
    df["ema20_gap"] = close / close.ewm(span=20, adjust=False).mean() - 1
    df["rsi14"] = _rsi(close) / 100.0 - 0.5
    df["volatility10"] = df["ret_1"].rolling(10, min_periods=5).std()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr_pct"] = tr.rolling(14, min_periods=5).mean() / close
    vol = df["volume"].replace(0, np.nan)
    df["volume_change"] = vol.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).clip(-5, 5).fillna(0.0)
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan)
    return df


def _fit_ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float = 8.0) -> float:
    mean = np.nanmean(train_x, axis=0)
    scale = np.nanstd(train_x, axis=0)
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    x = (train_x - mean) / scale
    xt = (test_x - mean) / scale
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


def walk_forward_backtest(candles: pd.DataFrame, min_train: int = 40):
    feat, target = _prepare(candles)
    rows = []
    for i in range(min_train, len(feat)):
        pred = _fit_ridge_predict(feat[FEATURES].iloc[:i].to_numpy(float), target.iloc[:i].to_numpy(float), feat[FEATURES].iloc[i].to_numpy(float))
        actual = float(target.iloc[i])
        base = float(feat["close"].iloc[i])
        model_close = base * (1 + pred)
        actual_close = base * (1 + actual)
        rows.append({
            "date": feat.index[i], "base_close": base,
            "predicted_return_pct": pred * 100, "actual_return_pct": actual * 100,
            "predicted_close": model_close, "actual_close": actual_close,
            "direction_correct": (pred >= 0) == (actual >= 0),
            "absolute_error": abs(model_close - actual_close),
            "baseline_close": base,
            "baseline_error": abs(base - actual_close),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result, {"samples": 0, "message": f"Need at least {min_train + 15} valid completed daily candles for a meaningful walk-forward test."}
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
    }
    metrics["beats_baseline"] = metrics["mae"] < metrics["baseline_mae"]
    return result, metrics


def forecast_next_close(candles: pd.DataFrame, current_candle: pd.DataFrame | None = None, min_train: int = 40) -> dict:
    """Train/backtest on completed candles; optionally use today's partial candle only as forecast features."""
    completed = candles.copy().sort_index()
    train_feat, train_y = _prepare(completed)
    if len(train_feat) < min_train:
        raise ValueError(f"Need at least {min_train} labelled completed historical sessions; found {len(train_feat)}.")
    prediction_series = completed
    provisional = current_candle is not None and not current_candle.empty
    if provisional:
        # A partial live candle is a forecast input only. It is never a training label or backtest actual.
        prediction_series = pd.concat([completed[completed.index != current_candle.index[-1]], current_candle]).sort_index()
    all_features = build_features(prediction_series)
    latest = all_features.dropna(subset=FEATURES + ["close"])
    if latest.empty:
        raise ValueError("Not enough recent daily candles to calculate forecast features.")
    latest_row = latest.iloc[-1]
    raw_return = _fit_ridge_predict(train_feat[FEATURES].to_numpy(float), train_y.to_numpy(float), latest_row[FEATURES].to_numpy(float))
    bt, metrics = walk_forward_backtest(completed, min_train=min_train)
    # A complex model must earn its place: if historical walk-forward MAE is worse
    # than simply forecasting no change, fall back to the previous close baseline.
    use_model = bool(metrics.get("samples", 0)) and metrics.get("beats_baseline", False)
    pred_return = raw_return if use_model else 0.0
    base = float(latest_row["close"])
    predicted_close = base * (1 + pred_return)
    if len(bt) >= 8:
        band = float(bt["absolute_error"].quantile(0.80))
    else:
        band = float(max(base * float(latest_row.get("volatility10", 0.01) or 0.01), base * 0.003))
    band = max(band, base * 0.0015)
    threshold = max(0.0015, float(latest_row.get("volatility10", 0.01) or 0.01) * 0.10)
    direction = "BULLISH" if pred_return > threshold else "BEARISH" if pred_return < -threshold else "SIDEWAYS"
    return {
        "as_of": pd.Timestamp(latest.index[-1]).date().isoformat(),
        "provisional": provisional, "model_used": use_model, "raw_model_return_pct": raw_return * 100,
        "base_close": base, "predicted_return_pct": pred_return * 100,
        "predicted_close": predicted_close, "direction": direction,
        "lower_range": predicted_close - band, "upper_range": predicted_close + band,
        "range_band_points": band, "metrics": metrics, "backtest": bt,
    }
