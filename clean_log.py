import numpy as np
import pandas as pd
df = pd.read_csv("data/ETF_data_clean.csv")
df["log_volume"] = np.log(df["Volume"])
df.to_csv("data/ETF_data_log.csv", index=False)
