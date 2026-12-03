SHIVAYA — NIFTY & SENSEX WEEKLY DASHBOARD + NEXT DAY CLOSING PREDICTOR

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

NEW TAB: SHIVAYA NEXT DAY CLOSING PREDICTOR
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
- The model is used only when its walk-forward MAE beats the previous-close baseline.
  Otherwise the estimate falls back to the previous-close benchmark and displays a
  warning. This is a conservative fallback, not a guarantee of forecast accuracy.

MODEL DETAILS / INTERPRETATION
- Regularized linear regression with lagged returns, opening gap, intraday return,
  daily range, close location, EMA distance, RSI, volatility, ATR and volume change.
- The next close estimate is the latest close multiplied by the predicted next-session
  return. Direction uses a volatility-aware dead zone to avoid calling tiny moves a trend.
- The upper/lower range is based on the 80th percentile of historical walk-forward
  absolute close errors. It is an empirical guide, not a guaranteed 80% probability band.
- Directional accuracy is a historical backtest statistic, not a calibrated probability
  that the next forecast will be correct. Re-check after new data and regime changes.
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
