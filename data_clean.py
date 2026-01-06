import pandas as pd

returns = pd.read_csv(
    "data/daily_returns.csv",
    header=[1],          # skip the first "Price" row
    index_col=0,         # use Date as index
    parse_dates=True
)

print(returns.head())