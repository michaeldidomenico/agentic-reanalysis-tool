import pandas as pd, numpy as np
df = pd.read_csv("input/raw_data/nycha_energy.csv", parse_dates=["reading_datetime"], dtype={"bedrooms":str}, low_memory=False)
df = df.sort_values(["apartment_id","reading_datetime"]).reset_index(drop=True)
v = df[df.is_valid==1].copy()

periods = {
 "baseline": (pd.Timestamp("2018-08-01 00:00"), pd.Timestamp("2018-08-15 00:00"), 14),
 "w1":       (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-08-29 00:00"), 7),
 "w8":       (pd.Timestamp("2018-08-22 00:00"), pd.Timestamp("2018-10-17 00:00"), 56),
}
rows=[]
for apt, g in v.groupby("apartment_id"):
    rec={"apartment_id":apt}
    for name,(t0,t1,days) in periods.items():
        gg = g[(g.reading_datetime>=t0)&(g.reading_datetime<t1)]
        if len(gg)==0:
            rec[name+"_avg"]=np.nan; rec[name+"_span"]=np.nan; rec[name+"_extrap"]=np.nan; continue
        t0s = gg.reading_datetime.iloc[0]; t1s = gg.reading_datetime.iloc[-1]
        ystar = gg.cumulative_kwh.iloc[-1]-gg.cumulative_kwh.iloc[0]
        span = (t1s-t0s).total_seconds()/86400
        rec[name+"_avg"] = ystar/span if span>0 else np.nan
        rec[name+"_span"] = (t1s-t0s).total_seconds()/60  # minutes
        rec[name+"_extrap"] = int(t0s>t0 or t1s<t1)
    rows.append(rec)
U = pd.DataFrame(rows)
# metadata
meta = df.groupby("apartment_id").agg(development=("development","first"), bedrooms=("bedrooms","first"), treatment=("treatment","first")).reset_index()
U = U.merge(meta, on="apartment_id")
U["bedroom_block"] = U.bedrooms.map({"EF":1,"02":1,"03":1,"04":2,"05":3,"06":4,"07":4})
U["block"] = U.development.astype(str)+"_"+U.bedroom_block.astype(str)
print(U[["baseline_avg","w1_avg","w8_avg"]].describe())
print("extrap counts", U.baseline_extrap.sum(), U.w1_extrap.sum(), U.w8_extrap.sum())
print("span min baseline/w1/w8 (min)", U.baseline_span.min(), U.w1_span.min(), U.w8_span.min())
print("spans vs 75%: base",(U.baseline_span<0.75*14*1440).sum(),"w1",(U.w1_span<0.75*7*1440).sum(),"w8",(U.w8_span<0.75*56*1440).sum())
print("baseline_avg NaN", U.baseline_avg.isna().sum(), "w1 NaN", U.w1_avg.isna().sum(), "w8 NaN", U.w8_avg.isna().sum())
print("block sizes"); print(U.groupby("block").size())
print("block treatment balance (blocks with 1 level):")
bt = U.groupby("block").treatment.agg(["mean","size"])
print(bt[(bt["mean"]==0)|(bt["mean"]==1)])
print(bt.describe())
U.to_csv("work/unit_level.csv", index=False)
