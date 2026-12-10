import pandas as pd
df = pd.read_csv("data/ETF_data.csv", thousands=",")
df.to_csv("data/ETF_data_clean.csv", index=False)
print(df.head())
print(df.dtypes)
