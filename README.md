# SHIVAYA QUANT V2 — Daily Mathematical Market Forecast

Streamlit dashboard for separate NIFTY and SENSEX daily forecasts using Dhan OHLCV history and NSE participant-wise derivatives positioning.

## V2 features
- Mathematical price features: daily returns, gap, intraday return, candle body/wicks, close location, range, ATR, realised volatility, RSI, EMA trend, volume ratio and return z-score.
- Three separate next-session models: opening gap, open-to-close intraday direction, and close-to-close direction.
- Bearish / sideways / bullish probabilities and expected return/points.
- Volatility-aware neutral class.
- Walk-forward multinomial model: past forecasts are trained only on outcomes known by that historical forecast date.
- Historical out-of-sample classification accuracy and directional accuracy.
- FII/PRO normalized futures/options positioning used as supporting model features.
- Existing FII–PRO disagreement warning retained.
- NIFTY and SENSEX price models are separate. NSE participant OI remains a shared aggregate overlay.

## Setup (Windows)
1. Install Python 3.10+.
2. Extract the ZIP.
3. Open PowerShell in this folder.
4. Run:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   copy .env.example .env
   ```
5. Put your Dhan token/client ID in `.env` (never share them).
6. Run:
   ```
   streamlit run app.py
   ```

## Data
- Fetch 3 years of daily index history to begin; 5 years is available if Dhan returns it for the configured instruments.
- Current participant OI archive/import remains independent and defaults to 12 months.
- Dhan instrument IDs in the sidebar default to the values previously configured in the existing dashboard. Verify against the current Dhan instrument master.
- NSE participant-wise OI is aggregate index derivatives positioning; it cannot attribute participant positions separately to NIFTY and SENSEX.
- At least 100 daily candles are required. Longer histories are preferable for more stable validation.

## Interpretation and limitations
- Probabilities are model outputs, not guaranteed or necessarily perfectly calibrated probabilities.
- Historical accuracy is a walk-forward diagnostic. Review sample count, regime changes and class imbalance before using it.
- The ATR reference range is a simple volatility reference, not a confidence interval or guaranteed high/low.
- Daily data cannot generate 5-minute entry signals, option premium targets, live VWAP or option Greeks.
- No orders are placed. This is a research prototype, not investment advice.
- Backtests do not include brokerage, taxes, slippage, liquidity, spreads or actual option execution.
