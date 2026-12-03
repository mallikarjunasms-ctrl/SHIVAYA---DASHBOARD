SHIVAYA — WEEKLY INDEX DASHBOARD + NEXT DAY MARKET VIEW

RENDER BUILD SETTINGS
Build command:
  pip install -r requirements.txt
Start command:
  streamlit run app.py --server.port $PORT --server.address 0.0.0.0

RENDER ENVIRONMENT VARIABLES
Copy the keys and values from .env.example into Render → Your Service → Environment.
Set your own DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN. Never commit credentials to GitHub.
The application reads the index IDs, index segments, option segments, instrument types,
expiry flags and strike steps from environment variables. Existing defaults are retained
for compatibility, but explicit Render variables are recommended.

CONFIGURED INDEX MAPPINGS
NIFTY 50: security ID 13, index segment IDX_I, options segment NSE_FNO.
BANKNIFTY: security ID 25, index segment IDX_I, options segment NSE_FNO.
SENSEX: security ID 51, index segment IDX_I, options segment BSE_FNO.
These are the existing working mappings carried forward from the project. Verify every
security ID and segment against Dhan's current instrument master before production use.
BANKNIFTY configuration is included and visible in the DhanHQ configuration panel; the
current weekly dashboard tabs remain NIFTY 50 and SENSEX, as in the previous build.

EXPIRED / ROLLING OPTIONS HISTORY FIX
Endpoint: POST /charts/rollingoption
- Requests are split into consecutive date chunks of no more than 30 calendar days.
- Only dates within Dhan's rolling five-year history window are sent to this endpoint.
- Future dates are excluded from expired-options requests.
- The request uses the configured option exchange segment and instrument type.
- The request uses interval "1" and the minimum required data fields: open, close, strike.
- Expiry code 1 is used for the near expiry on the rolling-options endpoint.
- If the selected week is older than the supported five-year window, the app skips the
  options request and reports that ATM option premiums are unavailable for those dates.
  It does not send invalid 2018-era dates to Dhan and does not silently fabricate premiums.
- If Dhan returns no option candles for a valid range, the app displays a clear warning.

The rolling-options endpoint returns minute candles. The app converts them to daily
session opening and closing premiums using the first and last returned candles per day.
The ATM strike is the strike value returned by Dhan. It is not reconstructed from spot.

EXISTING WEEKLY DASHBOARD — RETAINED
- NIFTY 50 weekly cycle: Wednesday to Tuesday.
- SENSEX weekly cycle: Friday to Thursday.
- Saturday and Sunday excluded.
- Historical/future weekly date selectors retained.
- Editable daily table and weekly total row retained.
- Local CSV persistence and Combined Summary retained.
- DhanHQ historical index and live index/option-chain controls retained.

NEXT DAY PREDICTOR
- Forecasts NIFTY 50 and SENSEX separately.
- Displays a simple market direction, estimated close, expected move, confidence and
  historical error range.
- Fetches daily index OHLCV from DhanHQ and stores predictor data separately.
- Uses walk-forward backtesting and compares models against the previous-close baseline.
- The BANKNIFTY environment configuration is available for subsequent dashboard support;
  this release does not add a BANKNIFTY weekly tab or predictor card.
- GIFT NIFTY, India VIX, global indices and options OI/Greeks are not connected unless a
  separately validated data source is implemented. The app does not invent those inputs.

RUN LOCALLY
  pip install -r requirements.txt
  streamlit run app.py

PERSISTENCE
Weekly records and predictor OHLCV are saved under dashboard_data/. Render's local
filesystem may be ephemeral unless a persistent disk is configured. Back up the CSVs.


ROLLING OPTIONS REQUEST UPDATE
- app.py sends securityId as a string and interval as integer 1.
- Requests all documented rolling-option data fields.
- Sends inclusive toDate values for each <=30-calendar-day batch.
- Removes the previous interval retry logic.
- Python syntax checked locally. Live DhanHQ account/API acceptance has not been verified.
