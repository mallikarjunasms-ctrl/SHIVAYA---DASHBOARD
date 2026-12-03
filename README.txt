# SHIVAYA NIFTY & SENSEX Weekly Dashboard — DhanHQ

## Render build settings
Build command:
`pip install -r requirements.txt`

Start command:
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

## Render Environment Variables
Add these in Render → SHIVAYA service → Environment:
- `DHAN_CLIENT_ID` = your Dhan Client ID
- `DHAN_ACCESS_TOKEN` = your current Dhan access token

Never commit credentials to GitHub or paste them into chat.

## Weekly cycles
- NIFTY 50: Wednesday to Tuesday.
- SENSEX: Friday to Thursday.
- Saturday and Sunday are excluded.
- Historical weekly LOV spans 2015–2035.

## DhanHQ integration
- Historical index daily OHLC: `/charts/historical`
- Historical rolling ATM option candles: `/charts/rollingoption`
- Live index quote: `/marketfeed/ohlc`
- Live ATM CE/PE premiums: `/optionchain/expirylist` and `/optionchain`

Click **Fetch historical data** for the selected week. Click **Fetch live snapshot** while viewing the current weekly cycle. Live index close is populated with the current LTP until the official close is available; live option open values are left blank because the option-chain endpoint supplies current LTP, not the session's opening premium.

## Important limitations and checks
- Dhan Data API subscription is required for historical/real-time data endpoints.
- Dhan access tokens are time-limited; refresh the Render environment variable when Dhan expires the token.
- Dhan expired-option history has a bounded historical window. Older weekly dates may not have option-premium data even if the index daily history exists.
- The rolling-option API uses the ATM-relative contract (`strike: ATM`) and weekly expiry (`expiryFlag: WEEK`, `expiryCode: 0`). Validate the returned expiry/strike against the intended historical weekly contract before using the figures.
- Index IDs are configured as NIFTY 50 = 13 and SENSEX = 51, both on `IDX_I`; verify these IDs in your Dhan scrip master/account before production use.
- The application reports API errors in the relevant index tab. No credentials are embedded in source code.

## Run locally
`pip install -r requirements.txt`
`streamlit run app.py`


## Fix for Dhan DH-905 on /charts/rollingoption
The expired-options endpoint now sends expiryCode=1 (near expiry).
Dhan's expired-options API uses expiryCode 1=near, 2=next, 3=far;
0 is rejected as missing. The daily index historical endpoint keeps
its separate expiryCode=0 setting where applicable.


## DH-905 rolling-option validation diagnostics
The rolling-option request now sends `securityId` as a string, uses the full
documented `requiredData` field list, and retains `interval="1"`,
`expiryFlag="WEEK"`, and `expiryCode=1` (near expiry). If Dhan rejects the
request, the UI displays the non-secret request parameters alongside the API
error for diagnosis. Credentials are never included in the diagnostic output.
