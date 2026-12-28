import pandas as pd, numpy as np, statsmodels.formula.api as smf
U = pd.read_csv("work/unit_level.csv", dtype={"bedrooms":str})
U["baseline_imputed_indicator"] = 1  # all units have missing baseline readings (documented)
print("constant indicator? nunique", U.baseline_imputed_indicator.nunique())
# drop singleton blocks
sz = U.groupby("block").apartment_id.transform("size")
U = U[sz>1].copy()
print("n after singleton drop", len(U))
for outc in ["w1_avg","w8_avg"]:
    d = U.dropna(subset=[outc,"baseline_avg","treatment","block"])
    f = f"{outc} ~ treatment + baseline_avg + C(block)"
    m = smf.ols(f, data=d).fit(cov_type="HC2")
    print("="*40, outc, "n=",int(m.nobs))
    print("coef treatment", m.params["treatment"], "se", m.bse["treatment"], "p", m.pvalues["treatment"], "ci", m.conf_int().loc["treatment"].values)
    print("raw group means:", d.groupby("treatment")[outc].mean().to_dict())
    print("R2", m.rsquared)
