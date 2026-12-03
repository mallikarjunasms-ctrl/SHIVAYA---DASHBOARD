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


## Weekly total row
A bold WEEKLY TOTAL strip is rendered directly below the editable daily table.
It sums GAP UP / DOWN POINTS and DIFFERENCE. Non-additive values (index prices,
ATM strikes, and daily option premiums) are intentionally left blank.


## Single-table weekly total
The WEEKLY TOTAL row is now the final row inside the same editable table.
It displays the sum of GAP UP / DOWN POINTS and INDEX DIFFERENCE.
Click Save to persist daily rows and refresh the total row. The summary row
is excluded from saved daily records.
