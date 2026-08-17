# covid_app

Small Streamlit app for exploring and predicting COVID-19 death risk from the
bundled dataset.

## Streamlit Community Cloud

Deploy with:

- Repository: `dwestjohn/covid_app`
- Branch: `main`
- Main file path: `app3.py`
- Python version: `3.12`

This app now trains its lightweight logistic regression model at startup from
`covid19.csv` and caches the result, which avoids cross-version pickle issues
on Streamlit Community Cloud.
