import pandas as pd, numpy as np
df = pd.read_csv("input/raw_data/nycha_energy.csv", parse_dates=["reading_datetime"], dtype={"bedrooms":str}, low_memory=False)
# grid check
print("readings per apt unique", df.groupby("apartment_id").size().unique())
# exact endpoints validity baseline
b = df[(df.reading_datetime>="2018-08-01")&(df.reading_datetime<"2018-08-15")]
first = b[b.reading_datetime=="2018-08-01 00:00"][["apartment_id","is_valid"]].set_index("apartment_id").is_valid
last  = b[b.reading_datetime=="2018-08-14 23:45"][["apartment_id","is_valid"]].set_index("apartment_id").is_valid
print("baseline 00:00 valid count", first.sum(), "/", len(first))
print("baseline 23:45 valid count", last.sum(), "/", len(last))
# any baseline invalid count per apt validity
inv = df[(df.reading_datetime>="2018-08-01")&(df.reading_datetime<"2018-08-15")].groupby("apartment_id").is_valid.apply(lambda x:(x==0).sum())
print("baseline invalid per apt min/max", inv.min(), inv.max())
