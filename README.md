# SHIVAYA FII–PRO Institutional Predictor

Standalone Streamlit dashboard for NIFTY and SENSEX using NSE participant-wise index derivatives OI and Dhan historical index prices.

## What it does
- NSE participant-wise OI report ingestion (FII, PRO, DII, Client)
- 12-month lookback, with CSV upload fallback
- FII/PRO futures net, option net proxies, long/short ratios and daily changes
- FII short covering, fresh short buildup, long unwinding and long buildup flags
- FII vs PRO disagreement detector for materially opposite futures/options positioning shifts
- Disagreement alert on index pages and institutional history tab
- Institutional score and index-specific price confirmation
- NIFTY and SENSEX separate views
- 1-, 2- and 3-session directional outlook
- Basic close-to-close historical signal backtest
- CE/PE preference as a directional bias only; no order execution

## Important data scope
NSE participant-wise OI is aggregate index-derivatives positioning and cannot attribute the report specifically to NIFTY or SENSEX. The same aggregate institutional overlay is therefore used for both indices, while price confirmation is index-specific. To isolate SENSEX participants, add a separate BSE participant-wise source.

## Setup (Windows)
1. Install Python 3.10+.
2. Extract this ZIP.
3. Open Command Prompt in the extracted folder.
4. Run:
   ```
   python -m venv .venv
   .venv\\Scripts\\activate
   pip install -r requirements.txt
   copy .env.example .env
   ```
5. Edit `.env` and add your Dhan access token and client ID. Do not send these credentials to anyone.
6. Run:
   ```
   streamlit run app.py
   ```

## Dhan instrument mapping
The starter configuration uses the IDs previously supplied in your workflow:
- NIFTY: security ID 13, segment IDX_I, instrument INDEX
- SENSEX: security ID 51, segment IDX_I, instrument INDEX

Verify these IDs against the latest Dhan instrument master before use. If Dhan rejects either instrument, update the IDs in the sidebar or `.env`.

The app calls Dhan v2 `POST /charts/historical` for daily candles. It does not place orders.

## NSE participant reports
The NSE CSV has a title row before the actual column-header row. The importer reads the second row as the header (`header=1`) so participant names and futures/options columns are mapped correctly. Import at least two sessions to see daily net-position changes.
The downloader first checks the official NSE/NSCCL archive path `https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_DDMMYYYY.csv`, then tries the legacy archive path as a fallback. If automated access is blocked, open [NSE All Reports – Derivatives](https://www.nseindia.in/all-reports-derivatives), select F&O > Participant wise Open Interest, download the CSV reports, and import them with the uploader. The unavailable weekday count can include exchange holidays as well as missing or blocked archive responses.

Missing report days are not filled with zero. Check the downloaded date coverage before relying on the score. Historical archive availability may be incomplete.

## FII–PRO disagreement detector
The dashboard compares robust-normalized daily changes in FII and PRO net futures and options positioning. It flags disagreement only when both participant groups have a material signal in opposite directions. The alert is a caution to reduce conviction and wait for price confirmation; it is not a direct trading signal.

## Model caveats
- The model is a research prototype, not a validated predictive system.
- Scores are directional model scores, not probabilities.
- The option net proxy is a crude indicator; options positions may be hedged or part of spreads.
- Current prototype backtest is close-to-close and does not model slippage, brokerage, taxes, option premium decay, fills, or intraday execution.
- CE/PE bias is not a trade recommendation. Confirm with live price, VWAP, OI, liquidity and risk limits.
- Daily Dhan candles are used. Intraday VWAP/5-minute entry confirmation is not implemented in this initial build.
