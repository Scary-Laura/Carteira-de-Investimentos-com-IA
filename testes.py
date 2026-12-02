import pandas as pd
df = pd.read_excel("dados/FINAL_CLUSTERED_DATA.xlsx")
print(df[["Cluster", "Risk_Level"]].drop_duplicates())