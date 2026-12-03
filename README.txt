SHIVAYA — NIFTY & SENSEX WEEKLY DASHBOARD + NEXT DAY CLOSING PREDICTOR V2

RENDER BUILD SETTINGS
Build command:
  pip install -r requirements.txt
Start command:
  streamlit run app.py --server.port $PORT --server.address 0.0.0.0

RENDER ENVIRONMENT VARIABLES
- DHAN_CLIENT_ID = your Dhan Client ID
- DHAN_ACCESS_TOKEN = your current Dhan access token
Never commit credentials to GitHub or paste them into chat.

EXISTING WEEKLY DASHBOARD — RETAINED
- NIFTY 50 weekly cycle: Wednesday to Tuesday.
- SENSEX weekly cycle: Friday to Thursday.
- Saturday and Sunday excluded.
- Historical/future weekly date LOVs retained.
- Original 11-column daily table and weekly total row retained.
- Local CSV persistence and combined summary retained.

NEW TAB: SHIVAYA NEXT DAY CLOSING PREDICTOR — V2
- Forecasts NIFTY 50 and SENSEX separately.
- Outputs Bullish / Bearish / Sideways, estimated next-session close, estimated move,
  and a historical-error-based upper/lower range.
- Fetches daily index OHLCV from DhanHQ /charts/historical.
- Fetches the live index OHLC/LTP snapshot from /marketfeed/ohlc.
- During 09:15–15:30 IST on weekdays, a valid live candle is included as provisional.
  Outside that session window, the model uses the latest completed daily candle.
- Saves predictor history separately under dashboard_data/predictor_history/.
- Lookback choices: 6, 12 or 24 months (12 months is the default).
- Walk-forward backtest uses expanding training windows and completed daily candles only.
  An unfinished live candle is stored separately and can be used only as a provisional
  forecast feature row; it is never used as a historical close, training label or backtest
  actual. Reports directional accuracy, MAE, RMSE, mean error, 80th percentile absolute
  error, previous-close baseline MAE and recent prediction-vs-actual rows.
- V2 compares four candidates: regularized Ridge, recent-return drift, a capped
  short-momentum estimate and previous-close (zero-change) benchmark.
- At each historical test session, the selected candidate is chosen only from the
  earlier out-of-sample forecast errors. It never selects a model using that session's
  actual close or any later observations.
- A candidate must show at least a 5% MAE advantage over the previous-close benchmark
  in the recent selection window; otherwise V2 falls back to previous close.
- The displayed confidence is LOW or MODERATE, not a probability. LOW is used when
  there is insufficient validation, the baseline is not beaten, or the predicted move
  is too small relative to volatility.

MODEL DETAILS / INTERPRETATION
- V2 uses daily OHLC price structure: lagged returns, opening gap, intraday return,
  range, close location, EMA trend/slope, RSI, realized volatility, ATR and distance
  from prior 20-session high/low. External sentiment inputs are not fabricated.
- GIFT NIFTY, India VIX, global indices, futures positioning and options OI/Greeks are
  NOT connected in this build. They are not included in the model until real data
  sources and mappings are implemented and validated.
- The next close estimate is the latest available close multiplied by the selected
  next-session return estimate. Extreme returns are capped using recent ATR.
- The upper/lower range is based on recent walk-forward absolute close errors. It is
  an empirical error range, not a guaranteed 80% probability interval.
- Backtest accuracy is not a probability that tomorrow's forecast will be correct.
  Large regime shifts, news and overnight gaps can still cause substantial errors.
- No orders are placed. Forecasts are research estimates, not investment advice.

DHANHQ DATA NOTES
- Index security IDs are configured as NIFTY 50 = 13 and SENSEX = 51, segment IDX_I.
  Verify these IDs in the current Dhan instrument master/account before production use.
- Dhan Data API subscription and a valid, unexpired access token are required.
- The existing weekly table's historical rolling-option premium endpoint remains separate
  from this predictor. The predictor does not require option-chain history to forecast
  the underlying index close.
- If Dhan rejects a request, the index panel shows the API error. The code never prints
  credentials or embeds tokens.

RUN LOCALLY
  pip install -r requirements.txt
  streamlit run app.py

PERSISTENCE
The app stores editable weekly data and predictor OHLCV CSV files in dashboard_data/.
On Render, local filesystem persistence may be ephemeral unless a persistent disk is
configured. Back up CSVs or use persistent storage if the deployment must retain them.


WINDOWS QUICK START
1. Install Python 3.10 or newer.
2. Open a terminal in this folder and run: pip install -r requirements.txt
3. Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN as environment variables.
4. Run: streamlit run app.py
5. Open the local URL printed by Streamlit (normally http://localhost:8501).

The predictor is a real interactive Streamlit tab in the same app as the weekly dashboard.
It is not a standalone image or a separate mock-up. The forecast panels remain empty until
valid DhanHQ history is fetched and saved.
