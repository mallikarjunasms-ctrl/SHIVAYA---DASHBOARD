"""SHIVAYA next-session close model and strictly walk-forward backtest.

Uses only information available at each forecast origin. No future candle values
are used to construct features for that forecast.
"""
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
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr_pct"] = tr.rolling(14, min_periods=5).mean() / close
    vol = df["volume"].replace(0, np.nan)
    volume_change = vol.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).clip(-5, 5)
    # Index volume is not always supplied by the broker. Treat unavailable volume
    # as neutral rather than discarding every training row.
    df["volume_change"] = volume_change.fillna(0.0)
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
        beta = np.linalg.pinv(x.T @ x + penalty) @ x.T @ train_y
    return float(xt @ beta)


def _prepare(candles: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    feat = build_features(candles)
    # Target at date t is the return from close(t) to close(t+1).
    target = feat["close"].shift(-1) / feat["close"] - 1
    valid = feat[FEATURES].notna().all(axis=1) & target.notna()
    return feat.loc[valid].copy(), target.loc[valid].copy()


def walk_forward_backtest(candles: pd.DataFrame, min_train: int = 25) -> tuple[pd.DataFrame, dict]:
    feat, target = _prepare(candles)
    rows = []
    # At forecast origin i, train labels only from rows before i. The final
    # available candle is not a labelled sample because its next close is unknown.
    for i in range(min_train, len(feat)):
        train_x = feat[FEATURES].iloc[:i].to_numpy(dtype=float)
        train_y = target.iloc[:i].to_numpy(dtype=float)
        pred = _fit_ridge_predict(train_x, train_y, feat[FEATURES].iloc[i].to_numpy(dtype=float))
        actual = float(target.iloc[i])
        origin_close = float(feat["close"].iloc[i])
        actual_close = origin_close * (1 + actual)
        predicted_close = origin_close * (1 + pred)
        rows.append({
            "date": feat.index[i], "base_close": origin_close,
            "predicted_return_pct": pred * 100,
            "actual_return_pct": actual * 100,
            "predicted_close": predicted_close,
            "actual_close": actual_close,
            "direction_correct": (pred >= 0) == (actual >= 0),
            "absolute_error": abs(predicted_close - actual_close),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result, {"samples": 0, "message": f"Need at least {min_train + 15} valid daily candles for a meaningful walk-forward test."}
    errors = result["predicted_close"] - result["actual_close"]
    metrics = {
        "samples": int(len(result)),
        "directional_accuracy": float(result["direction_correct"].mean() * 100),
        "mae": float(errors.abs().mean()),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mean_error": float(errors.mean()),
        "median_absolute_error": float(errors.abs().median()),
        "residual_abs_q80": float(errors.abs().quantile(0.80)),
    }
    return result, metrics


def forecast_next_close(candles: pd.DataFrame, min_train: int = 25) -> dict:
    feat, target = _prepare(candles)
    # Features include the latest candle, while training labels stop one candle
    # earlier so every training target is already known at forecast time.
    all_features = build_features(candles)
    latest = all_features.dropna(subset=FEATURES + ["close"])
    if len(latest) < min_train + 1:
        raise ValueError(f"Need at least {min_train + 1} usable daily candles; found {len(latest)}.")
    train_feat = feat
    train_y = target
    if len(train_feat) < min_train:
        raise ValueError(f"Need at least {min_train} labelled historical sessions; found {len(train_feat)}.")
    latest_row = latest.iloc[-1]
    pred_return = _fit_ridge_predict(
        train_feat[FEATURES].to_numpy(dtype=float),
        train_y.to_numpy(dtype=float),
        latest_row[FEATURES].to_numpy(dtype=float),
    )
    base = float(latest_row["close"])
    predicted_close = base * (1 + pred_return)
    bt, metrics = walk_forward_backtest(candles, min_train=min_train)
    if len(bt) >= 8:
        band = float(bt["absolute_error"].quantile(0.80))
    else:
        band = float(max(base * float(latest_row.get("volatility10", 0.01) or 0.01), base * 0.003))
    # Avoid a degenerate interval even in unusually quiet samples.
    band = max(band, base * 0.0015)
    threshold = max(0.0015, float(latest_row.get("volatility10", 0.01) or 0.01) * 0.10)
    direction = "BULLISH" if pred_return > threshold else "BEARISH" if pred_return < -threshold else "SIDEWAYS"
    return {
        "as_of": pd.Timestamp(latest.index[-1]).date().isoformat(),
        "base_close": base,
        "predicted_return_pct": pred_return * 100,
        "predicted_close": predicted_close,
        "direction": direction,
        "lower_range": predicted_close - band,
        "upper_range": predicted_close + band,
        "range_band_points": band,
        "metrics": metrics,
        "backtest": bt,
        "features": {k: float(latest_row[k]) if pd.notna(latest_row[k]) else None for k in FEATURES},
    }
