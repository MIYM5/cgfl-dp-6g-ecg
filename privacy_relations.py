"""Record-level privacy of the main runs under two neighbouring relations.

The training mechanism of hospital k is the Poisson-subsampled Gaussian mechanism with rate q_k and noise
multiplier sigma_k, composed over T_k * tau steps; q_k and sigma_k are fixed from the public size before training.
sigma_k was calibrated with our Renyi-DP accountant to epsilon = 3 under add/remove-one adjacency. This script
recomputes, for every hospital of every 20-seed run (all four settings),
  - epsilon under add/remove-one   (Renyi-DP accountant used for calibration, and a PLD accountant as a check)
  - epsilon under replace-one      (PLD accountant), the relation that applies when the size n_k is disclosed.
Usage:  python privacy_relations.py <repo_dir> <results_dir> <out.json>
Needs:  pip install dp-accounting
"""
import argparse
import json
import os
import sys

import numpy as np

REPO, RES, OUT = sys.argv[1:4]
sys.path.insert(0, REPO)
sys.argv = sys.argv[:1]
import cgfl  # noqa: E402
import dp_accounting as dpa  # noqa: E402
from dp_accounting import NeighboringRelation as NR  # noqa: E402
from dp_accounting.pld import pld_privacy_accountant as pld  # noqa: E402

BASE = vars(cgfl.defaults().parse_args(["--lr_dp", "0.5"]))
SET = {"PTB-XL default": {}, "PTB-XL tuned": dict(tau=5),
       "44 statements": dict(task="multi", labelset="diag"), "CinC-2021": cgfl.CINC}
DP = dict(method="fixed", dp="record", mask="public")
_cache, _sig = {}, {}


def _rdp(q, sig, steps, delta):
    return cgfl.epsilon(q, sig, steps, delta)


def eps_pld(q, sigma, steps, delta, rel):
    key = (round(q, 6), round(sigma, 6), steps, rel)
    if key not in _cache:
        acc = pld.PLDAccountant(neighboring_relation=rel, value_discretization_interval=1e-3)
        acc.compose(dpa.SelfComposedDpEvent(dpa.PoissonSampledDpEvent(q, dpa.GaussianDpEvent(sigma)), steps))
        _cache[key] = acc.get_epsilon(delta)
    return _cache[key]


# partition sizes depend only on (dataset, split, N, alpha, seed): take them from any run that logged them
SIZES = {}
for fn in os.listdir(RES):
    if fn.endswith(".json"):
        r_ = json.load(open(os.path.join(RES, fn)))
        if "part_sizes" in r_.get("test", {}):
            c = {**BASE, **r_["cfg"]}
            SIZES[(c["dataset"], c["cinc_split"], c["N"], c["alpha_dir"], c["seed"])] = r_["test"]["part_sizes"]

out = {}
for name, o in SET.items():
    rows = []
    for seed in range(1, 21):
        a = argparse.Namespace(**{**BASE, **DP, **o, "seed": seed})
        f = os.path.join(RES, cgfl.run_id(a)[0] + ".json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        nk = np.asarray(SIZES[(a.dataset, a.cinc_split, a.N, a.alpha_dir, a.seed)])
        rng = np.random.default_rng(a.seed)
        m = max(1, int(round(a.part * a.N)))
        sched = [rng.choice(a.N, m, replace=False) for _ in range(a.T)]
        pc = np.bincount(np.concatenate(sched), minlength=a.N)
        for k in range(a.N):
            q = min(a.batch / nk[k], 0.5)
            steps = int(pc[k] * a.tau)
            key = (round(q, 5), steps, a.eps, a.delta)
            if key not in _sig:
                _sig[key] = cgfl.solve_sigma(a.eps, a.delta, round(q, 5), steps)
            sig = _sig[key]
            rows.append(dict(seed=seed, k=k, n=int(nk[k]), q=q, steps=steps, sigma=sig,
                             eps_rdp=_rdp(round(q, 5), sig, steps, a.delta),
                             eps_ar=eps_pld(round(q, 5), sig, steps, a.delta, NR.ADD_OR_REMOVE_ONE),
                             eps_ro=eps_pld(round(q, 5), sig, steps, a.delta, NR.REPLACE_ONE)))
    if not rows:
        continue
    col = lambda c: np.array([x[c] for x in rows])
    out[name] = dict(n_seeds=len(set(col("seed"))), n_hosp=len(rows),
                     sigma=[float(col("sigma").min()), float(col("sigma").max())],
                     eps_rdp_max=float(col("eps_rdp").max()),
                     eps_ar=[float(np.median(col("eps_ar"))), float(col("eps_ar").max())],
                     eps_ro=[float(np.median(col("eps_ro"))), float(col("eps_ro").max())])
    print(name, out[name], flush=True)

# batch cap: the physical batch is truncated at max_phys_batch; bound the probability that it ever binds
from scipy.stats import binom  # noqa: E402
worst = 0.0
for name, o in SET.items():
    a = argparse.Namespace(**{**BASE, **DP, **o})
    worst = max(worst, float(binom.sf(a.max_phys_batch, 100000, a.batch / 100000)))   # Poisson(64) tail, any n
out["p_cap_binds_per_step"] = worst
json.dump(out, open(OUT, "w"), indent=1)
print("P(batch > cap) per step <=", worst)
