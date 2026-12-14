"""Show how the mean response depends on individual clips and initial deficits."""
import numpy as np
from common import write
from measure import metrics
from scripts.v10.report import table
from scripts.v11.compare import series, contrast
from scripts.v12.compare import arms


def robust(x):
    idx = np.random.default_rng(481).integers(len(x), size=(5000, len(x)))
    boot = np.median(x[idx], axis=1)
    return dict(**contrast(x), median=np.median(x), wins=int((x > 0).sum()),
                median_ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                trimmed_mean=np.mean(np.sort(x)[7:-7]),
                loo_range=np.percentile((x.sum()-x)/(len(x)-1), [0, 100]).tolist())


names = [*arms.values(), *arms, "vi"]
values = {name: series(name)["dry"] for name in names}
keys = sorted(values["vi"])
assert len(keys) == 72 and all(sorted(v) == keys for v in values.values())
x = {n: np.array([v[k] for k in keys]) for n, v in values.items()}
small, medium, large = arms
changes = {n: x[n]-x[start] for n, start in arms.items()}
out = {n: robust(z) for n, z in changes.items()}
for other in (small, medium):
    out[large+"__"+other] = robust(changes[large]-changes[other])
    out["level__"+other] = robust(x[large]-x[other])
table("dry.csv", [dict(file=f, **{n: x[n][i] for n in names},
                       **{"change_"+n: z[i] for n, z in changes.items()}) for i, f in enumerate(keys)])
write(metrics/"sensitivity.json", out)
