import pandas as pd, numpy as np
df = pd.read_csv("input/raw_data/nycha_energy.csv", parse_dates=["reading_datetime"], dtype={"bedrooms":str}, low_memory=False)
df = df.sort_values(["apartment_id","reading_datetime"])
periods = {"base":("2018-08-01","2018-08-15"),"w1":("2018-08-22","2018-08-29"),"w8":("2018-08-22","2018-10-17")}
for name,(a,b) in periods.items():
    s = df[(df.reading_datetime>=a)&(df.reading_datetime<b)]
    n = s.groupby("apartment_id").is_valid.agg(["size","sum"])
    n["invalid"] = n["size"]-n["sum"]
    print(name, "invalid per apt: min", n.invalid.min(), "max", n.invalid.max(), "mean", round(n.invalid.mean(),1), "zero-invalid apts", (n.invalid==0).sum())
# Are invalid readings contiguous? look at run lengths for apt1
g = df[df.apartment_id==1].reset_index(drop=True)
g["blk"]=(g.is_valid!=g.is_valid.shift()).cumsum()
runs = g.groupby("blk").agg(v=("is_valid","first"), n=("is_valid","size"))
print("apt1 invalid run lengths:"); print(runs[runs.v==0].n.describe())
print(runs.head(20))
