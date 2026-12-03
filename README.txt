# NIFTY & SENSEX Python Dashboard

## Run on Windows

1. Install Python 3.10 or newer.
2. Open Command Prompt in this folder.
3. Install dependencies:

   `py -m pip install -r requirements.txt`

4. Start the dashboard:

   `py -m streamlit run app.py`

5. Open the local URL shown in the terminal (usually http://localhost:8501).

## Features
- Separate NIFTY 50 and SENSEX tabs.
- Dates and weekdays pre-filled exactly as supplied.
- Editable gap, index open/close, ATM strike, CALL and PUT premiums.
- Automatic Difference = Index Close - Index Open.
- Automatic CALL/PUT premium change calculations.
- Open-vs-close chart, combined summary, CSV downloads.
- Save entered data locally in `dashboard_data/`.

## Notes
- GAP UP / DOWN POINTS is manual because the supplied table does not contain previous-session close.
- This starter version does not connect to DhanHQ or fetch historical data.
