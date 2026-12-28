import pandas as pd, numpy as np
df = pd.read_csv("input/raw_data/nycha_energy.csv", parse_dates=["reading_datetime"], dtype={"bedrooms":str}, low_memory=False)
df = df.sort_values(["apartment_id","reading_datetime"])
df["d"] = df.reading_datetime.dt.normalize()
# invalid per apt per day (baseline)
for name,(a,b) in {"base":("2018-08-01","2018-08-15"),"w1":("2018-08-22","2018-08-29"),"w8":("2018-08-22","2018-10-17")}.items():
    s = df[(df.reading_datetime>=a)&(df.reading_datetime<b)]
    invday = s.groupby(["apartment_id","d"]).is_valid.min().reset_index()
    bad = invday.groupby("apartment_id").is_valid.apply(lambda x:(x==0).sum())
    print(name, "days total", s.groupby('apartment_id').d.nunique().iloc[0], "| apts with >=1 bad day:", (bad>0).sum(), "| max bad days", bad.max())
# endpoint validity
for name,(a,b) in {"base":("2018-08-01","2018-08-15"),"w1":("2018-08-22","2018-08-29"),"w8":("2018-08-22","2018-10-17")}.items():
    s = df[(df.reading_datetime>=a)&(df.reading_datetime<b)]
    first = s.groupby("apartment_id").apply(lambda g: g.iloc[0].is_valid, include_groups=False)
    last = s.groupby("apartment_id").apply(lambda g: g.iloc[-1].is_valid, include_groups=False)
    print(name,"last reading time", s.reading_datetime.max(), "first valid?", first.mean(), "last valid?", last.mean())
# check whether cumulative_kwh resets or is monotonic within apt
g = df[df.apartment_id==df.apartment_id.iloc[0]]
print("monotonic non-decreasing overall?", (g.cumulative_kwh.diff().dropna()>=-1e-9).all())
# what do invalid rows look like
print("invalid sample\n", df[df.is_valid==0].head(5))
print("valid cum around invalid (apt1 early):")
print(df[(df.apartment_id==1)&(df.reading_datetime<'2018-08-01 02:00')][["reading_datetime","cumulative_kwh","is_valid"]].to_string())
