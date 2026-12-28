import pandas as pd, numpy as np
U = pd.read_csv("work/unit_level.csv", dtype={"bedrooms":str})
print("baseline mean by treatment:\n", U.groupby("treatment")[["baseline_avg","w1_avg","w8_avg"]].mean())
print("corr baseline,w1", U[["baseline_avg","w1_avg","w8_avg"]].corr().round(3))
print("n per treatment", U.treatment.value_counts().to_dict())
# effect as difference adjusting baseline via simple residual
import statsmodels.formula.api as smf
for o in ["w1_avg","w8_avg"]:
    m=smf.ols(f"{o} ~ treatment + baseline_avg", data=U).fit()
    print(o,"adj diff",m.params["treatment"])
# check daily pattern: is treatment effect in first week only?
