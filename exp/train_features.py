"""Rebuild the training table in memory without saving images or trajectories."""
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from extension import DEST, R, SETS, apparatus, branch, config, obs


def example(i):
    g = config("train", i)
    m = apparatus(g)
    x = obs(g, m)
    row = dict(id=g["id"], seed=g["seed"], queue=i // 16, lot=g["lot"],
               fric=g["f"], pin=g["k"], offset_mm=1000 * g["offset"])
    for key, values in (("X", x[:37]), ("V", x[37:])):
        row.update({f"{key}{j}": v for j, v in enumerate(values)})
    for name, shift, key in (("base", None, None), ("center", 0., "T"),
                             ("offset", g["offset"], "U")):
        outcome, trace = branch(m, g, shift)
        if key:
            row.update({f"{key}{j}": v for j, v in enumerate(trace["touch"])})
        row[name+"lift"] = outcome["lift"]
        row[name+"place"] = outcome["place"]
        row[name+"clear"] = 1 - outcome["pick"]["hit"]
        row[name+"rail"] = outcome["drop"]["rail"]
        row[name+"probe"] = outcome.get("probe", {}).get("hit", 0)
        row[name+"error"] = 1000 * (outcome["drop"]["pos"][1] - DEST)
    return row


def training_table(rows):
    from decision import fit
    from estimate import features
    d = pd.DataFrame(rows)
    _, scores = fit(*(features(d, k) for k in "XVT"), d.centerclear.values,
                    d.baseplace.values, d.centerplace.values, d.fric.values)
    return d.assign(**{f"oof{j}": scores[:, j] for j in range(4)})


if __name__ == "__main__":
    R.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("SIM_WORKERS", "4"))) as pool:
        rows = list(pool.map(example, range(SETS["train"][1])))
    training_table(rows).to_csv(R / "train_features.csv.gz", index=False)
