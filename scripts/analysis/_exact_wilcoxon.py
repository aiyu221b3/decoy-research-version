import numpy as np
from scipy import stats

def exact_wilcoxon_p(diff) -> float:
    d = np.round(np.asarray(diff, dtype=float), 12)
    nz = d[d != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0
    if m > 16:
        return float(stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
    ranks = stats.rankdata(np.abs(nz), method="average")
    total = float(np.sum(ranks))
    obs_dev = abs(2.0 * float(np.sum(ranks[nz > 0.0])) - total)
    masks = ((np.arange(1 << m, dtype=np.uint32)[:, None] >> np.arange(m, dtype=np.uint32)) & 1).astype(float)
    devs = np.abs(2.0 * (masks @ ranks) - total)
    return float(np.mean(devs >= obs_dev - 1e-12))
