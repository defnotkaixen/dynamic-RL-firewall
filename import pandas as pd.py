import pandas as pd

train_df = pd.read_parquet(r"C:\Users\samob\Downloads\archive\UNSW_NB15_training-set.parquet")
test_df  = pd.read_parquet(r"C:\Users\samob\Downloads\archive\UNSW_NB15_testing-set.parquet")

print("Loaded successfully!")
print(train_df.columns.tolist())
print(train_df.head(5))
