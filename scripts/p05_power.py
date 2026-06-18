"""Phase 0.5 step 6 — power simulation for the within-category test (PRELIM-PLAN.md §6.1.6).

Monte-Carlo power for detecting a within-category importance<->phi association under a
mixed model with problem-level clustering (traces nested in problems). Inputs:
  * the EMPIRICAL importance distribution and its bootstrap-CI-derived measurement noise
    (read from importance.jsonl) -> the importance-axis noise (§4);
  * an ASSUMED phi effect size and phi-axis noise (phi is not measured in Phase 0.5, so
    this is explicitly an assumption swept over a range);
  * problem-level clustering via a random intercept (ICC).

Model:  phi_ij = beta * z(importance_true_ij) + u_i + e_ij,  u_i~N(0,ICC), e~N(0,1-ICC)
Observed importance carries measurement error tau (from CIs), attenuating beta.
Estimation: within-problem (fixed-effects) slope with CR1 cluster-robust SE by problem,
two-sided t-test. Power = P(reject H0: beta=0 with correct sign) over many sims.

Sweeps the number of problems to find the smallest adequately-powered (>=0.8) design.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from scipy import stats


def log(m): print(m, flush=True)


def cluster_robust_slope_test(z, phi, prob_id):
    """Within-problem slope of phi~z with CR1 cluster-robust SE; return (beta, t)."""
    # demean within problem (fixed effects)
    zc = np.empty_like(z); pc = np.empty_like(phi)
    for p in np.unique(prob_id):
        m = prob_id == p
        zc[m] = z[m] - z[m].mean()
        pc[m] = phi[m] - phi[m].mean()
    sxx = float(zc @ zc)
    if sxx <= 1e-9:
        return 0.0, 0.0
    beta = float(zc @ pc) / sxx
    resid = pc - beta * zc
    # CR1 cluster-robust variance
    clusters = np.unique(prob_id)
    G = len(clusters)
    meat = 0.0
    for p in clusters:
        m = prob_id == p
        s = float(zc[m] @ resid[m])
        meat += s * s
    n, k = len(z), 1
    adj = (G / (G - 1)) * ((n - 1) / (n - k)) if G > 1 else 1.0
    var = adj * meat / (sxx ** 2)
    se = np.sqrt(max(var, 1e-12))
    return beta, beta / se


def simulate_power(emp_imp, tau_z, beta, icc, n_problems, n_traces, n_sent,
                   n_sims, rng, phi_extra=0.0):
    """Power to detect `beta` for a one-category stratum of the given size."""
    reject = 0
    n_per_problem = n_traces * n_sent
    res_sd = np.sqrt(max(1e-6, 1 - icc) + phi_extra ** 2)  # extra phi-axis noise (§6.1.6)
    for _ in range(n_sims):
        prob_id = np.repeat(np.arange(n_problems), n_per_problem)
        n = len(prob_id)
        # true standardized importance: resample empirical, then standardize
        imp = rng.choice(emp_imp, size=n, replace=True)
        z_true = (imp - imp.mean()) / (imp.std() + 1e-9)
        u = rng.normal(0, np.sqrt(icc), size=n_problems)[prob_id]
        e = rng.normal(0, res_sd, size=n)
        phi = beta * z_true + u + e
        # measurement error on importance (attenuation)
        z_obs = z_true + rng.normal(0, tau_z, size=n)
        _, t = cluster_robust_slope_test(z_obs, phi, prob_id)
        # few-cluster correction: t critical value on G-1 df (CR1 with problem clusters)
        tcrit = stats.t.ppf(0.975, max(1, n_problems - 1))
        if abs(t) > tcrit:
            reject += 1
    return reject / n_sims


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--importance", default="outputs/importance.jsonl")
    ap.add_argument("--min-keep", type=int, default=5)
    ap.add_argument("--min-replace", type=int, default=5)
    ap.add_argument("--betas", type=float, nargs="*", default=[0.2, 0.3, 0.4])
    ap.add_argument("--icc", type=float, default=0.3)
    ap.add_argument("--phi-noise-extra", type=float, default=0.0,
                    help="extra phi-axis noise SD added in quadrature to residual")
    ap.add_argument("--traces", type=int, default=4)
    ap.add_argument("--sent-per-cat", type=int, default=6,
                    help="measurable sentences per problem falling in the test category")
    ap.add_argument("--problems", type=int, nargs="*",
                    default=[5, 10, 15, 20, 30, 40, 60])
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/power_report.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.importance)]
    meas = [r for r in rows if r["n_keep"] >= args.min_keep
            and r["n_replace"] >= args.min_replace and r["importance"] == r["importance"]]
    emp_imp = np.array([r["importance"] for r in meas])
    # bootstrap 95% CI half-width -> SE -> standardized measurement-error tau
    se = np.array([(r["ci_hi"] - r["ci_lo"]) / (2 * 1.96) for r in meas])
    imp_sd = emp_imp.std() + 1e-9
    tau_z = float(np.median(se) / imp_sd)
    log(f"[power] {len(meas)} measurable sentences; importance SD={imp_sd:.3f}; "
        f"median measurement SE={np.median(se):.3f}; tau (z-units)={tau_z:.3f}")
    icc_eff = args.icc
    log(f"[power] ICC={icc_eff}, traces/problem={args.traces}, "
        f"measurable sent/category/problem={args.sent_per_cat}, sims={args.sims}")

    rng = np.random.default_rng(args.seed)
    result = {"tau_z": tau_z, "icc": icc_eff, "traces": args.traces,
              "sent_per_cat": args.sent_per_cat, "grid": {}}
    log(f"\n{'beta':>6} | " + " ".join(f"P={p:<4}" for p in args.problems))
    for beta in args.betas:
        # fold extra phi-noise into residual via reduced effective signal isn't needed;
        # phi already has unit residual; extra noise inflates residual variance:
        powers = []
        for P in args.problems:
            pw = simulate_power(emp_imp, tau_z, beta, icc_eff, P, args.traces,
                                args.sent_per_cat, args.sims, rng,
                                phi_extra=args.phi_noise_extra)
            powers.append(pw)
        result["grid"][f"beta={beta}"] = dict(zip(map(str, args.problems), powers))
        row = " ".join(f"{pw:>5.2f}" for pw in powers)
        # smallest P reaching 0.8
        ok = [P for P, pw in zip(args.problems, powers) if pw >= 0.8]
        smallest = min(ok) if ok else None
        log(f"{beta:>6.2f} | {row}   -> P*>=0.8: {smallest}")
        result["grid"][f"beta={beta}"]["smallest_P_pow0.8"] = smallest

    json.dump(result, open(args.out, "w"), indent=2)
    log(f"\n[power] wrote {args.out}")
    log("[power] NOTE: phi effect size and ICC are assumptions (phi unmeasured in 0.5); "
        "importance-axis noise (tau) is measured from the bootstrap CIs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
