#!/usr/bin/env python3
"""
TWO-CHANNEL TENSION PLANE & ISOTOPE-PAIR OVERLAP ZOOM
=======================================================
1. Scans (alpha_heavy, kappa_eta_scale) across coherent multi-isotope sets
   (76Ge, 136Xe, 130Te) to locate where single-channel light-Majorana fits
   break down (reduced chi2 > 4.0 -> ANOMALY/TENSION).
2. Zooms into fine log-ratio bins across key isotope pairs to map exact
   light vs. heavy density overlap, log-likelihood ambiguity, and family
   contributions inside the overlap zone.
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
    from nme_audit import (
        FAMILIES,
        G0NU,
        M_P_EV,
        NMEModel,
        t12_from_eta,
        t12_from_mbb,
    )
except ImportError as exc:
    raise RuntimeError(
        "Could not import nme_audit.py. Run from /root/projects/bobalice/delete."
    ) from exc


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


def scan_tension_plane(model: NMEModel, sigma: float, out: list[str]) -> list[dict]:
    """Map single-channel light-fit reduced chi2 over (alpha, kappa_eta)."""
    out.append("=" * 84)
    out.append("PART A: (alpha_heavy, kappa_eta) SINGLE-CHANNEL TENSION PLANE")
    out.append("=" * 84)
    out.append(f"  Reference m_bb = 20 meV (EDF set 13), eta_base = m_bb / M_P_EV,")
    out.append(f"  eta = kappa_eta * eta_base, per-isotope fractional error sigma = {sigma:.0%}.")
    out.append("  Regimes: DEGENERATE (red_chi2 <= 1.5), PARTIAL (1.5 < red_chi2 <= 4.0),")
    out.append("           ANOMALY/TENSION (red_chi2 > 4.0).")
    out.append("")

    base_set = next(s for s in model.sets if s["id"] == 13)
    m_bb_ev = 20.0e-3
    eta_base = m_bb_ev / M_P_EV
    isos = ["76Ge", "136Xe", "130Te"]
    dof = max(1, len(isos) - 1)

    alphas = [0.10, 0.25, 0.50, 0.75, 1.00]
    kappas = [0.25, 0.50, 1.00, 2.00, 4.00, 8.00]
    rows: list[dict] = []

    for alpha in alphas:
        row_summary = []
        for kappa in kappas:
            eta_val = kappa * eta_base
            y_obs = {}
            for iso in isos:
                rate_l = 1.0 / t12_from_mbb(m_bb_ev, iso, base_set["ml"][iso])
                rate_h = 1.0 / t12_from_eta(eta_val, iso, base_set["mh"][iso])
                rate_tot = max(1e-45, (1.0 - alpha) * rate_l + alpha * rate_h)
                y_obs[iso] = math.log(1.0 / rate_tot)

            best_chi2 = float("inf")
            best_id = -1
            for s in model.sets:
                if not all(iso in s["ml"] for iso in isos):
                    continue
                res = [
                    y_obs[iso] - math.log(t12_from_mbb(1e-3, iso, s["ml"][iso]))
                    for iso in isos
                ]
                ln_m_hat = -0.5 * float(np.mean(res))
                chi2 = sum(((res[k] + 2.0 * ln_m_hat) / sigma) ** 2 for k in range(len(isos)))
                if chi2 < best_chi2:
                    best_chi2 = chi2
                    best_id = s["id"]

            red_chi2 = best_chi2 / dof
            if red_chi2 > 4.0:
                regime = "ANOMALY"
                tag = f"k={kappa:4.2f}:{red_chi2:5.1f}!"
            elif red_chi2 > 1.5:
                regime = "PARTIAL"
                tag = f"k={kappa:4.2f}:{red_chi2:5.1f}?"
            else:
                regime = "DEGENERATE"
                tag = f"k={kappa:4.2f}:{red_chi2:5.1f}."

            row_summary.append(tag)
            rows.append({
                "alpha_heavy": alpha,
                "kappa_eta": kappa,
                "best_pure_light_set_id": best_id,
                "min_chi2": round(best_chi2, 4),
                "dof": dof,
                "reduced_chi2": round(red_chi2, 4),
                "regime": regime,
            })

        out.append(f"  alpha={alpha:4.2f} -> " + "  ".join(row_summary))

    n_anom = sum(1 for r in rows if r["regime"] == "ANOMALY")
    n_part = sum(1 for r in rows if r["regime"] == "PARTIAL")
    out.append("")
    out.append(f"  Grid summary ({len(rows)} points): {n_anom} ANOMALY (red_chi2 > 4.0), "
               f"{n_part} PARTIAL, {len(rows) - n_anom - n_part} DEGENERATE.")
    out.append("")
    return rows


def zoom_pair_overlap(model: NMEModel, iso_a: str, iso_b: str,
                      sigma: float, out: list[str]) -> list[dict]:
    """Fine-grained bin zoom into light vs. heavy ln(T_a / T_b) overlap."""
    out.append("=" * 84)
    out.append(f"PART B: ZOOM ON {iso_a}/{iso_b} RATIO OVERLAP BAND (sigma = {sigma:.0%})")
    out.append("=" * 84)

    def get_band(mech: str):
        kind = "ml" if mech == "light" else "mh"
        idx, w = model.usable_sets([iso_a, iso_b], kind)
        vals = np.array([
            math.log((G0NU[iso_b] * (model.sets[i][kind][iso_b] ** 2)) /
                     (G0NU[iso_a] * (model.sets[i][kind][iso_a] ** 2)))
            for i in idx
        ], dtype=float)
        fams = [model.sets[i]["family"] for i in idx]
        return vals, np.asarray(w, dtype=float), fams

    rl, wl, fl = get_band("light")
    rh, wh, fh = get_band("heavy")

    lo = min(float(rl.min()), float(rh.min())) - 0.15
    hi = max(float(rl.max()), float(rh.max())) + 0.15
    edges = np.linspace(lo, hi, 17)  # 16 fine bins
    centers = 0.5 * (edges[:-1] + edges[1:])

    out.append(f"  {'ln(Ta/Tb) bin':>15s} {'ratio':>11s} {'p_light':>8s} {'p_heavy':>8s}"
               f" {'dLL(L-H)':>9s} {'status':>11s} {'dominant families'}")

    rows: list[dict] = []
    for k in range(len(centers)):
        x = centers[k]
        pl = float(np.sum(wl * np.exp(-0.5 * ((x - rl) / sigma) ** 2) /
                          (math.sqrt(2.0 * math.pi) * sigma)))
        ph = float(np.sum(wh * np.exp(-0.5 * ((x - rh) / sigma) ** 2) /
                          (math.sqrt(2.0 * math.pi) * sigma)))
        dll = math.log(max(pl, 1e-300) / max(ph, 1e-300))

        if abs(dll) < 0.35:
            status = "DEGENERATE"
        elif dll >= 0.35:
            status = "LIGHT_FAVOR"
        else:
            status = "HEAVY_FAVOR"

        # Nearest-neighbor family weights around bin center
        fam_scores = {}
        for f in FAMILIES:
            sc_l = sum(w_i * math.exp(-0.5 * ((x - v_i) / sigma) ** 2)
                       for v_i, w_i, f_i in zip(rl, wl, fl) if f_i == f)
            sc_h = sum(w_i * math.exp(-0.5 * ((x - v_i) / sigma) ** 2)
                       for v_i, w_i, f_i in zip(rh, wh, fh) if f_i == f)
            fam_scores[f] = sc_l + sc_h
        tot_sc = sum(fam_scores.values()) or 1.0
        top_fams = sorted(
            ((f, v / tot_sc) for f, v in fam_scores.items() if v / tot_sc >= 0.12),
            key=lambda item: -item[1]
        )
        fam_str = ", ".join(f"{f}:{frac:.0%}" for f, frac in top_fams) or "low-density"

        bin_label = f"[{edges[k]:+.2f},{edges[k+1]:+.2f}]"
        ratio_label = f"{math.exp(edges[k]):.2f}-{math.exp(edges[k+1]):.2f}x"
        out.append(f"  {bin_label:>15s} {ratio_label:>11s} {pl:>8.3f} {ph:>8.3f}"
                   f" {dll:+9.2f} {status:>11s} {fam_str}")

        rows.append({
            "pair": f"{iso_a}/{iso_b}",
            "bin_lo": round(float(edges[k]), 4),
            "bin_hi": round(float(edges[k + 1]), 4),
            "ratio_lo": round(math.exp(float(edges[k])), 4),
            "ratio_hi": round(math.exp(float(edges[k + 1])), 4),
            "pdf_light": round(pl, 5),
            "pdf_heavy": round(ph, 5),
            "delta_lnL_light_minus_heavy": round(dll, 4),
            "status": status,
            "dominant_families": fam_str,
        })

    out.append("")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-channel tension plane & pair overlap zoom")
    ap.add_argument("--weights", default="equal", choices=("equal", "empirical"))
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--pair", default="76Ge/136Xe", help="ISOTOPE_A/ISOTOPE_B to zoom into")
    ap.add_argument("--outdir", default="anomaly_zoom_out")
    args = ap.parse_args()

    if "/" not in args.pair:
        raise ValueError("--pair must be formatted as ISOA/ISOB, e.g. 76Ge/136Xe")
    iso_a, iso_b = args.pair.split("/", 1)

    os.makedirs(args.outdir, exist_ok=True)
    model = NMEModel(args.weights)
    out: list[str] = []

    r_plane = scan_tension_plane(model, args.sigma, out)
    r_zoom = zoom_pair_overlap(model, iso_a, iso_b, args.sigma, out)

    report = "\n".join(out)
    print(report)

    write_csv(os.path.join(args.outdir, "tension_plane.csv"), r_plane)
    write_csv(os.path.join(args.outdir, f"zoom_{iso_a}_{iso_b}.csv"), r_zoom)
    with open(os.path.join(args.outdir, "anomaly_and_pair_zoom.txt"), "w") as fh:
        fh.write(report + "\n")

    print(f"[wrote 2 CSVs + anomaly_and_pair_zoom.txt to {args.outdir}/]")


if __name__ == "__main__":
    main()
