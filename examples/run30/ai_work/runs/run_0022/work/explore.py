import pandas as pd, numpy as np
p = "input/raw_data/nycha_energy.csv"
df = pd.read_csv(p, parse_dates=["reading_datetime"], dtype={"bedrooms":str}, low_memory=False)
print("shape", df.shape)
print("unique apt", df.apartment_id.nunique())
print("bedrooms counts\n", df.bedrooms.value_counts(dropna=False))
print("is_valid\n", df.is_valid.value_counts(dropna=False))
print("date min/max", df.reading_datetime.min(), df.reading_datetime.max())
print("null counts\n", df.isnull().sum())
apt = df.groupby("apartment_id").agg(t=("treatment","first"), dev=("development","first"), bed=("bedrooms","first"))
print("apt-level treatment\n", apt.t.value_counts(dropna=False))
print("apt per dev\n", apt.dev.value_counts().sort_index())
print("apt per bed\n", apt.bed.value_counts().sort_index())
# readings per apt
print("n readings per apt describe\n", df.groupby("apartment_id").size().describe())
# validity: fraction invalid per apt
iv = df.groupby("apartment_id").is_valid.mean()
print("frac valid per apt describe\n", iv.describe())
print("apts with any invalid", (df.groupby('apartment_id').is_valid.min()==0).sum())
