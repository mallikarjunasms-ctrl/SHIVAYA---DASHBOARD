# SHIVAYA NIFTY & SENSEX Weekly Dashboard

## Render settings
Build command:
`pip install -r requirements.txt`

Start command:
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

## Weekly LOV rules
- NIFTY 50: Wednesday through Tuesday.
- SENSEX: Friday through Thursday.
- Saturday and Sunday are excluded from the daily table.
- Select a weekly period from the dropdown (LOV) in each index tab.
- Historical and future weekly periods are available from 01-Jan-2015 through 31-Dec-2035.
- The default selection is the current weekly cycle.
- Each index saves data by date to dashboard_data CSV files so changing the LOV does not overwrite another saved week.

## Run locally
`pip install -r requirements.txt`
`streamlit run app.py`
