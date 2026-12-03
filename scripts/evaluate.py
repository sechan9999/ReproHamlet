"""Evaluate with HaMLET's own metric functions + BCa bootstrap CIs.
Operating points chosen on the validation set (not the test set), as the paper does.
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import bootstrap
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, os.environ.get("HAMLET_DIR", "external/hamlet"))  # HaMLET package (git clone cdcai/hamlet)
from hamlet.tools import metrics as tm

O = os.environ.get("OUT_DIR", "out")
va, te, mc = (pd.read_csv(f"{O}/pred_{n}.csv") for n in ["val", "test", "montgomery"])

# Step 1: cutpoints from validation set
fpr, tpr, cut = roc_curve(va.y, va.prob)
cut_j = cut[np.argmax(tpr - fpr)]                                   # Youden's J (paper option 1)
cut_s90 = float(tm.sens_spec_target(va.y, va.prob, target_sens=0.9).cutpoint.iloc[0])  # 90% sensitivity

def bca(y, p, stat):
    r = bootstrap((y, p), stat, paired=True, vectorized=False, n_resamples=2000,
                  method="BCa", random_state=2022)
    return r.confidence_interval.low, r.confidence_interval.high

rows = []
for name, d in [("Shenzhen internal test", te), ("Montgomery external", mc)]:
    y, p = d.y.values, d.prob.values
    auc = roc_auc_score(y, p); lo, hi = bca(y, p, lambda a, b: roc_auc_score(a, b))
    r = {"set": name, "n": len(y), "TB": int(y.sum()), "AUC": auc, "AUC_lo": lo, "AUC_hi": hi}
    for tag, c in [("J", cut_j), ("S90", cut_s90)]:
        yh = (p >= c).astype(int)
        r[f"sens_{tag}"] = tm.sensitivity(y, yh); r[f"spec_{tag}"] = tm.specificity(y, yh)
    # Specificity at 90% sensitivity on this set itself (paper's external-set metric)
    r["spec_at_sens90_own"] = float(tm.sens_spec_target(y, p, target_sens=0.9, pct=False).spec.iloc[0])
    # Paper's QC use: predicted vs true abnormal count (prevalence error) at cutpoint J
    r["count_err_pct"] = 100 * ((p >= cut_j).sum() - y.sum()) / y.sum()
    rows.append(r)

res = pd.DataFrame(rows).round(3)
res.to_csv(f"{O}/results.csv", index=False)
print("cutpoints  J=%.3f  S90=%.3f" % (cut_j, cut_s90))
print(res.T.to_string())
