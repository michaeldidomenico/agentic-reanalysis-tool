import pandas as pd, numpy as np, statsmodels.formula.api as smf
U = pd.read_csv("work/unit_level.csv", dtype={"bedrooms":str})
U = U.rename(columns={"baseline_avg":"baseline_energy_use"})
U["baseline_imputed_indicator"]=1
sz = U.groupby("block").apartment_id.transform("size")
U = U[sz>1].copy()
for o in ["w1_avg","w8_avg"]:
    f1=f"{o} ~ treatment + baseline_energy_use + baseline_imputed_indicator + C(block)"
    m=smf.ols(f1,data=U).fit(cov_type="HC2")
    print(o,"with indicator: coef",round(m.params['treatment'],4),"se",round(m.bse['treatment'],4))
    f2=f"{o} ~ treatment + baseline_energy_use + C(block)"
    m2=smf.ols(f2,data=U).fit(cov_type="HC2")
    print(o,"without:      coef",round(m2.params['treatment'],4),"se",round(m2.bse['treatment'],4))
    print("   indicator params:", {k:round(v,3) for k,v in m.params.items() if 'imputed' in k})
 # also nonrobust
    m3=smf.ols(f2,data=U).fit(cov_type="nonrobust")
    print(o,"nonrobust se",round(m3.bse['treatment'],4))
