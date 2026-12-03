#!/usr/bin/env python3
"""
FORCE & MAP SINGLE-CHANNEL LIGHT-FIT BREAKDOWN
==============================================
Tests scenarios where fitting a single coherent light-Majorana NME set (with
free overall mass scale) fails across 76Ge, 136Xe, and 130Te:

  1. Cross-model hybrid: light from set_light (e.g. SM set 1), heavy from
     set_heavy (e.g. EDF set 13), scanning heavy weight alpha in [0, 1].
  2. Isotope-selective heavy enhancement: heavy coupling on 76Ge scaled by
     factor beta_Ge in [1, 20] relative to 136Xe and 130Te.
  3. Per-isotope rate distortion: multiplying one isotope's rate by an
     anomalous factor gamma_anom in [0.2, 5.0] to find exact breakdown thresholds.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    from nme_audit import M_P_EV, NMEModel, t12_from_eta, t12_from_mbb
except ImportError as exc:
    raise RuntimeError("Could not import nme_audit.py.") from exc


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def fit_best_pure_light(model: NMEModel, y_logt: dict[str, float],
                        isos: list[str], sigma: float) -> dict:
    """Find pure-light set + optimal log(m_mev) minimizing chi2."""
    best = {
        "chi2": float("inf"),
        "set_id": -1,
        "family": "",
        "m_hat_mev": float("nan"),
        "z_res": {},
    }
    for s in model.sets:
        if not all(iso in s["ml"] for iso in isos):
            continue
        # ln T12(m_mev) = ln T12(1 meV) - 2 * ln(m_mev)
        deltas = [y_logt[iso] - math.log(t12_from_mbb(1e-3, iso, s["ml"][iso])) for iso in isos]
        ln_m_hat = -0.5 * float(np.mean(deltas))
        z_map = {iso: (d + 2.0 * ln_m_hat) / sigma for iso, d in zip(isos, deltas)}
        chi2 = sum(z * z for z in z_map.values())
        if chi2 < best["chi2"]:
            best = {
                "chi2": chi2,
                "set_id": s["id"],
                "family": s["family"],
                "m_hat_mev": math.exp(ln_m_hat),
                "z_res": z_map,
            }
    dof = max(1, len(isos) - 1)
    best["dof"] = dof
    best["red_chi2"] = best["chi2"] / dof
    best["worst_iso"] = max(isos, key=lambda iso: abs(best["z_res"][iso]))
    best["worst_z"] = best["z_res"][best["worst_iso"]]
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description="Single-channel breakdown mapper")
    ap.add_argument("--sigma", type=float, default=0.10, help="fractional error per isotope")
    ap.add_argument("--light-set", type=int, default=1, help="set ID for light channel")
    ap.add_argument("--heavy-set", type=int, default=13, help="set ID for heavy channel")
    ap.add_argument("--outdir", default="breakdown_out")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    model = NMEModel("equal")
    s_l = next(s for s in model.sets if s["id"] == args.light_set)
    s_h = next(s for s in model.sets if s["id"] == args.heavy_set)

    isos = ["76Ge", "136Xe", "130Te"]
    m_ev = 20.0e-3
    # Scale eta so heavy rate is comparable to light rate on 76Ge
    eta_76 = m_ev / M_P_EV * (s_l["ml"]["76Ge"] / s_h["mh"]["76Ge"]) * (M_P_EV / 510998.95)

    lines: list[str] = []
    rows: list[dict] = []

    lines.append("=" * 84)
    lines.append(f"1. CROSS-SET HYBRID (light=set {args.light_set}, heavy=set {args.heavy_set}, sigma={args.sigma:.0%})")
    lines.append("=" * 84)
    for alpha in [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.0]:
        y_obs = {}
        for iso in isos:
            rl = 1.0 / t12_from_mbb(m_ev, iso, s_l["ml"][iso])
            rh = 1.0 / t12_from_eta(eta_76, iso, s_h["mh"][iso])
            rtot = max(1e-45, (1.0 - alpha) * rl + alpha * rh)
            y_obs[iso] = math.log(1.0 / rtot)
        fit = fit_best_pure_light(model, y_obs, isos, args.sigma)
        flag = "BREAKDOWN" if fit["red_chi2"] > 4.0 else ("TENSION" if fit["red_chi2"] > 1.5 else "OK")
        line = (
            f"  alpha={alpha:4.2f} -> best_set={fit['set_id']:2d}({fit['family']:<4s}) "
            f"m_hat={fit['m_hat_mev']:5.1f}meV red_chi2={fit['red_chi2']:6.2f} "
            f"worst={fit['worst_iso']}(z={fit['worst_z']:+5.2f}) [{flag}]"
        )
        lines.append(line)
        rows.append({
            "scenario": "cross_set_hybrid",
            "param_name": "alpha_heavy",
            "param_val": alpha,
            "best_light_set": fit["set_id"],
            "best_light_family": fit["family"],
            "m_hat_mev": round(fit["m_hat_mev"], 3),
            "red_chi2": round(fit["red_chi2"], 4),
            "worst_iso": fit["worst_iso"],
            "worst_z": round(fit["worst_z"], 3),
            "status": flag,
        })

    lines.append("")
    lines.append("=" * 84)
    lines.append(f"2. ISOTOPE-SELECTIVE HEAVY ENHANCEMENT ON 76Ge (alpha=0.5, beta_Ge scan, sigma={args.sigma:.0%})")
    lines.append("=" * 84)
    for beta_ge in [1.0, 2.0, 4.0, 8.0, 16.0]:
        y_obs = {}
        for iso in isos:
            rl = 1.0 / t12_from_mbb(m_ev, iso, s_l["ml"][iso])
            eta_use = eta_76 * (beta_ge if iso == "76Ge" else 1.0)
            rh = 1.0 / t12_from_eta(eta_use, iso, s_h["mh"][iso])
            rtot = max(1e-45, 0.5 * rl + 0.5 * rh)
            y_obs[iso] = math.log(1.0 / rtot)
        fit = fit_best_pure_light(model, y_obs, isos, args.sigma)
        flag = "BREAKDOWN" if fit["red_chi2"] > 4.0 else ("TENSION" if fit["red_chi2"] > 1.5 else "OK")
        line = (
            f"  beta_Ge={beta_ge:5.1f} -> best_set={fit['set_id']:2d}({fit['family']:<4s}) "
            f"m_hat={fit['m_hat_mev']:5.1f}meV red_chi2={fit['red_chi2']:6.2f} "
            f"worst={fit['worst_iso']}(z={fit['worst_z']:+5.2f}) [{flag}]"
        )
        lines.append(line)
        rows.append({
            "scenario": "selective_76Ge_heavy",
            "param_name": "beta_Ge",
            "param_val": beta_ge,
            "best_light_set": fit["set_id"],
            "best_light_family": fit["family"],
            "m_hat_mev": round(fit["m_hat_mev"], 3),
            "red_chi2": round(fit["red_chi2"], 4),
            "worst_iso": fit["worst_iso"],
            "worst_z": round(fit["worst_z"], 3),
            "status": flag,
        })

    lines.append("")
    lines.append("=" * 84)
    lines.append(f"3. SINGLE-ISOTOPE ANOMALY FACTOR ON 136Xe (gamma_Xe scan, sigma={args.sigma:.0%})")
    lines.append("=" * 84)
    for gamma_xe in [0.25, 0.50, 0.80, 1.00, 1.25, 2.00, 4.00]:
        y_obs = {}
        for iso in isos:
            rl = 1.0 / t12_from_mbb(m_ev, iso, s_l["ml"][iso])
            scale = gamma_xe if iso == "136Xe" else 1.0
            y_obs[iso] = math.log(1.0 / max(1e-45, rl * scale))
        fit = fit_best_pure_light(model, y_obs, isos, args.sigma)
        flag = "BREAKDOWN" if fit["red_chi2"] > 4.0 else ("TENSION" if fit["red_chi2"] > 1.5 else "OK")
        line = (
            f"  gamma_Xe={gamma_xe:4.2f} -> best_set={fit['set_id']:2d}({fit['family']:<4s}) "
            f"m_hat={fit['m_hat_mev']:5.1f}meV red_chi2={fit['red_chi2']:6.2f} "
            f"worst={fit['worst_iso']}(z={fit['worst_z']:+5.2f}) [{flag}]"
        )
        lines.append(line)
        rows.append({
            "scenario": "single_iso_136Xe_anomaly",
            "param_name": "gamma_Xe",
            "param_val": gamma_xe,
            "best_light_set": fit["set_id"],
            "best_light_family": fit["family"],
            "m_hat_mev": round(fit["m_hat_mev"], 3),
            "red_chi2": round(fit["red_chi2"], 4),
            "worst_iso": fit["worst_iso"],
            "worst_z": round(fit["worst_z"], 3),
            "status": flag,
        })

    report = "\n".join(lines)
    print(report)
    write_csv(os.path.join(args.outdir, "single_channel_breakdown.csv"), rows)
    with open(os.path.join(args.outdir, "single_channel_breakdown.txt"), "w") as fh:
        fh.write(report + "\n")
    print(f"\n[wrote single_channel_breakdown.csv + .txt to {args.outdir}/]")


if __name__ == "__main__":
    main()
