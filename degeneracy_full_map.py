#!/usr/bin/env python3
"""
FULL ANOMALY & DEGENERACY MAPPER FOR 0vbb NME ENSEMBLES
========================================================
Maps:
  1. Cross-isotope half-life ratio bands, overlap intervals, and ambiguity zones
     (light vs. heavy Majorana exchange across all available isotope pairs).
  2. Mass-model degeneracy ridges (where different nuclear families produce the
     same T1/2 at different effective mass scales m_bb or eta).
  3. Two-channel (light + heavy) interference/cancellation ridges and single-channel
     model tension/anomaly diagnostics across isotopes.
  4. Precision (sigma) x weighting (equal vs. empirical) degeneracy phase map.

Outputs CSV maps and a full text report into ./degeneracy_map_out/ by default.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from itertools import combinations

import numpy as np

# Ensure local nme_audit.py is importable when invoked from anywhere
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
        "Could not import nme_audit.py. Run this script from /root/projects/bobalice/delete "
        "or keep degeneracy_full_map.py next to nme_audit.py."
    ) from exc


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def ratio_samples(model: NMEModel, iso_a: str, iso_b: str, mech: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (ln_ratio_array, weights_array, families_list) for coherent sets."""
    kind = "ml" if mech == "light" else "mh"
    idx, w = model.usable_sets([iso_a, iso_b], kind)
    ln_r = []
    fams = []
    for i in idx:
        s = model.sets[i]
        ma = s[kind][iso_a]
        mb = s[kind][iso_b]
        # T_a / T_b = (G_b * M_b^2) / (G_a * M_a^2)
        ratio = (G0NU[iso_b] * (mb ** 2)) / (G0NU[iso_a] * (ma ** 2))
        ln_r.append(math.log(ratio))
        fams.append(s["family"])
    return np.asarray(ln_r, dtype=float), np.asarray(w, dtype=float), fams


def band_overlap_stats(r_light: np.ndarray, w_light: np.ndarray,
                       r_heavy: np.ndarray, w_heavy: np.ndarray,
                       sigma: float = 0.10, n_grid: int = 2000) -> dict:
    """Compute interval overlap, weighted density overlap, and ambiguous observable range."""
    lo_l, hi_l = float(r_light.min()), float(r_light.max())
    lo_h, hi_h = float(r_heavy.min()), float(r_heavy.max())

    inter_lo = max(lo_l, lo_h)
    inter_hi = min(hi_l, hi_h)
    union_lo = min(lo_l, lo_h)
    union_hi = max(hi_l, hi_h)

    raw_overlap = max(0.0, inter_hi - inter_lo)
    raw_union = max(1e-12, union_hi - union_lo)
    jaccard_span = raw_overlap / raw_union

    pad = 4.0 * sigma + 0.25
    grid = np.linspace(union_lo - pad, union_hi + pad, n_grid)
    dx = grid[1] - grid[0]

    # Mixture PDFs convolved with Gaussian measurement resolution sigma
    pdf_l = np.zeros_like(grid)
    for mu, wt in zip(r_light, w_light):
        pdf_l += wt * np.exp(-0.5 * ((grid - mu) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)

    pdf_h = np.zeros_like(grid)
    for mu, wt in zip(r_heavy, w_heavy):
        pdf_h += wt * np.exp(-0.5 * ((grid - mu) / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)

    # Total variation / overlapping probability mass: integral min(p_L, p_H) dx
    overlap_mass = float(np.sum(np.minimum(pdf_l, pdf_h)) * dx)

    # Ambiguous observable slice where |ln(pdf_L / pdf_H)| < 0.5 (log-likelihood diff < 0.5)
    eps = 1e-300
    llr = np.log(np.maximum(pdf_l, eps) / np.maximum(pdf_h, eps))
    amb_mask = np.abs(llr) < 0.5
    if np.any(amb_mask):
        amb_lo = float(grid[amb_mask].min())
        amb_hi = float(grid[amb_mask].max())
        amb_frac_grid = float(np.mean(amb_mask))
    else:
        amb_lo = float("nan")
        amb_hi = float("nan")
        amb_frac_grid = 0.0

    return {
        "ln_light_min": lo_l,
        "ln_light_max": hi_l,
        "ln_heavy_min": lo_h,
        "ln_heavy_max": hi_h,
        "span_overlap": raw_overlap,
        "span_jaccard": jaccard_span,
        "pdf_overlap_mass": overlap_mass,
        "amb_ln_lo": amb_lo,
        "amb_ln_hi": amb_hi,
        "amb_frac": amb_frac_grid,
    }


def map_regime_1_ratios(model: NMEModel, sigma_ref: float, out: list[str]) -> list[dict]:
    out.append("=" * 82)
    out.append("1. CROSS-ISOTOPE RATIO BANDS & MECHANISM DEGENERACY MAP")
    out.append("=" * 82)
    out.append(f"  Ensemble weights: {model.weight_scheme} | Reference resolution sigma = {sigma_ref:.0%}")
    out.append("")

    isos = ["76Ge", "136Xe", "130Te", "100Mo"]
    rows: list[dict] = []

    for a, b in combinations(isos, 2):
        idx_l, _ = model.usable_sets([a, b], "ml")
        idx_h, _ = model.usable_sets([a, b], "mh")
        if len(idx_l) < 2 or len(idx_h) < 2:
            out.append(f"  Pair {a}/{b}: insufficient joint sets (light={len(idx_l)}, heavy={len(idx_h)})")
            continue

        rl, wl, fl = ratio_samples(model, a, b, "light")
        rh, wh, fh = ratio_samples(model, a, b, "heavy")
        st = band_overlap_stats(rl, wl, rh, wh, sigma=sigma_ref)

        # Also inspect per-family mean ln(T_a/T_b) shifts
        fam_shifts = {}
        for f in FAMILIES:
            ml_f = [v for v, fam in zip(rl, fl) if fam == f]
            mh_f = [v for v, fam in zip(rh, fh) if fam == f]
            if ml_f and mh_f:
                fam_shifts[f] = float(np.mean(mh_f) - np.mean(ml_f))

        amb_str = (
            f"[{st['amb_ln_lo']:+.2f}, {st['amb_ln_hi']:+.2f}] ({st['amb_frac']:.0%})"
            if not math.isnan(st["amb_ln_lo"])
            else "none"
        )

        out.append(
            f"  {a}/{b:<5s} | L: [{st['ln_light_min']:+.2f}, {st['ln_light_max']:+.2f}] "
            f"({math.exp(st['ln_light_min']):.2f}x-{math.exp(st['ln_light_max']):.2f}x) | "
            f"H: [{st['ln_heavy_min']:+.2f}, {st['ln_heavy_max']:+.2f}] "
            f"({math.exp(st['ln_heavy_min']):.2f}x-{math.exp(st['ln_heavy_max']):.2f}x)"
        )
        out.append(
            f"           overlap_mass={st['pdf_overlap_mass']:.3f} | "
            f"span_jaccard={st['span_jaccard']:.3f} | ambiguous_band={amb_str}"
        )
        if fam_shifts:
            shift_txt = ", ".join(f"{k}:{v:+.2f}" for k, v in fam_shifts.items())
            out.append(f"           mean(lnR_heavy - lnR_light) by family: {shift_txt}")

        rows.append({
            "pair": f"{a}/{b}",
            "n_sets_light": len(idx_l),
            "n_sets_heavy": len(idx_h),
            "ln_light_min": round(st["ln_light_min"], 4),
            "ln_light_max": round(st["ln_light_max"], 4),
            "ratio_light_min": round(math.exp(st["ln_light_min"]), 4),
            "ratio_light_max": round(math.exp(st["ln_light_max"]), 4),
            "ln_heavy_min": round(st["ln_heavy_min"], 4),
            "ln_heavy_max": round(st["ln_heavy_max"], 4),
            "ratio_heavy_min": round(math.exp(st["ln_heavy_min"]), 4),
            "ratio_heavy_max": round(math.exp(st["ln_heavy_max"]), 4),
            "span_overlap": round(st["span_overlap"], 4),
            "span_jaccard": round(st["span_jaccard"], 4),
            "pdf_overlap_mass": round(st["pdf_overlap_mass"], 4),
            "amb_ln_lo": round(st["amb_ln_lo"], 4) if not math.isnan(st["amb_ln_lo"]) else None,
            "amb_ln_hi": round(st["amb_ln_hi"], 4) if not math.isnan(st["amb_ln_hi"]) else None,
            "amb_frac": round(st["amb_frac"], 4),
            **{f"dlnR_mh_minus_ml_{k}": round(v, 4) for k, v in fam_shifts.items()},
        })

    out.append("")
    return rows


def map_regime_2_mass_model_ridges(model: NMEModel, out: list[str]) -> list[dict]:
    """Map degenerate m_bb values across families for a fixed target T1/2."""
    out.append("=" * 82)
    out.append("2. MASS-MODEL DEGENERACY RIDGES (EQUAL T1/2 ACROSS FAMILIES)")
    out.append("=" * 82)
    out.append("  For a fixed reference mass m_ref (20 meV in EDF set 13), shows what")
    out.append("  effective mass m_bb each family requires to match the exact same T1/2.")
    out.append("")

    ref_set = next(s for s in model.sets if s["id"] == 13)
    m_ref_mev = 20.0
    rows: list[dict] = []

    for iso in ("76Ge", "136Xe", "130Te", "100Mo"):
        t_target = t12_from_mbb(m_ref_mev * 1e-3, iso, ref_set["ml"][iso])
        fs = model.family_stats(iso, "ml")
        line_parts = [f"  {iso}:"]
        row = {"isotope": iso, "m_ref_mev": m_ref_mev, "t12_target_yr": t_target}
        for f in FAMILIES:
            if f not in fs:
                continue
            m_mean_req = (m_ref_mev * ref_set["ml"][iso]) / fs[f]["mean"]
            m_lo_req = (m_ref_mev * ref_set["ml"][iso]) / fs[f]["hi"]
            m_hi_req = (m_ref_mev * ref_set["ml"][iso]) / fs[f]["lo"]
            line_parts.append(f"{f}={m_mean_req:.1f}meV[{m_lo_req:.1f}-{m_hi_req:.1f}]")
            row[f"mbb_mean_mev_{f}"] = round(m_mean_req, 3)
            row[f"mbb_span_mev_{f}"] = f"{m_lo_req:.2f}-{m_hi_req:.2f}"
        out.append("  ".join(line_parts))
        rows.append(row)

    out.append("")
    return rows


def map_regime_3_interference_and_tension(model: NMEModel, out: list[str]) -> list[dict]:
    """Scan light + heavy amplitude interference and single-channel model tension."""
    out.append("=" * 82)
    out.append("3. TWO-CHANNEL INTERFERENCE & SINGLE-CHANNEL TENSION MAP")
    out.append("=" * 82)
    out.append("  Models coherent/incoherent amplitude mixing parameter alpha in [0, 1]")
    out.append("  where rate ~ (1 - alpha) * R_light + alpha * R_heavy + interference")
    out.append("  with relative phase cos(phi) in {-1, 0, +1} at m_bb = 20 meV and")
    out.append("  heavy coupling eta_eff = 20e-3 / M_P_EV (calibrated to light scale).")
    out.append("  Also reports multi-isotope tension (min reduced chi2 across pure sets).")
    out.append("")

    base_set = next(s for s in model.sets if s["id"] == 13)
    m_bb_ev = 20.0e-3
    eta_cal = m_bb_ev / M_P_EV
    isos = ["76Ge", "136Xe", "130Te"]
    rows: list[dict] = []

    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    for alpha in alphas:
        for cosphi in (-1.0, 0.0, 1.0):
            # Generate pseudo-observed ln(T1/2) across isotopes under mixed channel
            # using reference NMEs (ml and mh)
            y_obs = {}
            for iso in isos:
                rate_l = 1.0 / t12_from_mbb(m_bb_ev, iso, base_set["ml"][iso])
                rate_h = 1.0 / t12_from_eta(eta_cal, iso, base_set["mh"][iso])
                # Cross term scaled geometrically so interference is non-trivial
                cross = 2.0 * cosphi * math.sqrt(max(0.0, (1.0 - alpha) * alpha * rate_l * rate_h))
                rate_tot = max(1e-40, (1.0 - alpha) * rate_l + alpha * rate_h + cross)
                y_obs[iso] = math.log(1.0 / rate_tot)

            # Evaluate best-fit mass under each pure light set (with sigma = 0.10)
            sig = 0.10
            best_chi2_light = float("inf")
            best_set_id = -1
            for s in model.sets:
                if not all(iso in s["ml"] for iso in isos):
                    continue
                # Optimal log-mass shift minimizing sum_i ((y_i - (c_i - 2 ln m)) / sig)^2
                # where t12(m) ~ const / m^2 => ln T12 = const_0 - 2 ln m
                res = []
                for iso in isos:
                    ln_t_1mev = math.log(t12_from_mbb(1e-3, iso, s["ml"][iso]))
                    # ln T(m) = ln_t_1mev - 2 * ln(m_mev)
                    res.append(y_obs[iso] - ln_t_1mev)
                # ln(m_mev)_hat = -0.5 * mean(res)
                ln_m_hat = -0.5 * float(np.mean(res))
                chi2 = sum(((res[k] + 2.0 * ln_m_hat) / sig) ** 2 for k in range(len(isos)))
                if chi2 < best_chi2_light:
                    best_chi2_light = chi2
                    best_set_id = s["id"]

            dof = max(1, len(isos) - 1)
            red_chi2 = best_chi2_light / dof
            flag = "ANOMALY/TENSION" if red_chi2 > 4.0 else ("PARTIAL" if red_chi2 > 1.5 else "DEGENERATE")
            out.append(
                f"  alpha={alpha:4.2f}, cos(phi)={cosphi:+4.1f} | "
                f"best_pure_light_set={best_set_id:2d} | "
                f"min_chi2={best_chi2_light:6.2f} (red_chi2={red_chi2:5.2f}) -> {flag}"
            )
            rows.append({
                "alpha_heavy": alpha,
                "cos_phi": cosphi,
                "best_pure_light_set_id": best_set_id,
                "min_chi2": round(best_chi2_light, 4),
                "dof": dof,
                "reduced_chi2": round(red_chi2, 4),
                "regime": flag,
            })

    out.append("")
    return rows


def map_regime_4_precision_grid(out: list[str]) -> list[dict]:
    """Sweep sigma and family weights to map discrimination & identifiability."""
    out.append("=" * 82)
    out.append("4. PRECISION (SIGMA) x WEIGHTING DEGENERACY PHASE MAP")
    out.append("=" * 82)
    out.append("  Maps mechanism classification accuracy (Ge+Xe+Te) and Stage-5 EDF")
    out.append("  posterior lift across measurement precisions sigma.")
    out.append("")

    # Import discrimination_power and posterior_over_mass from nme_audit
    from nme_audit import discrimination_power, posterior_over_mass

    rows: list[dict] = []
    ref_set = next(s for s in NMEModel("equal").sets if s["id"] == 13)
    m_true = 20.0
    isos_3 = ["76Ge", "136Xe", "130Te"]

    for weights in ("equal", "empirical"):
        model = NMEModel(weights)
        prior_edf = model.family_probability("76Ge").get("EDF", 0.0)
        for sigma in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
            acc_3 = discrimination_power(model, [("76Ge", "136Xe"), ("76Ge", "130Te")],
                                         sigma=sigma, n_toys=1500, rng=np.random.default_rng(42))["accuracy"]

            # Average EDF posterior over 80 pseudo-experiments
            rng_p = np.random.default_rng(101)
            edf_post_sum = 0.0
            n_pe = 80
            for _ in range(n_pe):
                y = {
                    iso: math.log(t12_from_mbb(m_true * 1e-3, iso, ref_set["ml"][iso])) + rng_p.normal(0.0, sigma)
                    for iso in isos_3
                }
                fp = posterior_over_mass(y, sigma, model, isos_3)["family_posterior"]
                edf_post_sum += fp.get("EDF", 0.0)
            mean_edf_post = edf_post_sum / n_pe
            lift = (mean_edf_post / prior_edf) if prior_edf > 0 else float("nan")

            out.append(
                f"  weights={weights:<9s} sigma={sigma:4.0%} | "
                f"mech_acc(Ge+Xe+Te)={acc_3:.3f} | "
                f"P(EDF)={mean_edf_post:.3f} (lift={lift:4.2f}x)"
            )
            rows.append({
                "weights": weights,
                "sigma": sigma,
                "mech_acc_ge_xe_te": round(acc_3, 4),
                "prior_edf": round(prior_edf, 4),
                "mean_post_edf": round(mean_edf_post, 4),
                "edf_posterior_lift": round(lift, 4),
            })

    out.append("")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Full 0vbb degeneracy and anomaly mapper")
    ap.add_argument("--weights", default="equal", choices=("equal", "empirical"))
    ap.add_argument("--sigma", type=float, default=0.10, help="reference fractional error")
    ap.add_argument("--outdir", default="degeneracy_map_out")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    model = NMEModel(args.weights)
    out: list[str] = []

    r1 = map_regime_1_ratios(model, args.sigma, out)
    r2 = map_regime_2_mass_model_ridges(model, out)
    r3 = map_regime_3_interference_and_tension(model, out)
    r4 = map_regime_4_precision_grid(out)

    report = "\n".join(out)
    print(report)

    write_csv(os.path.join(args.outdir, "map_1_ratio_bands.csv"), r1)
    write_csv(os.path.join(args.outdir, "map_2_mass_model_ridges.csv"), r2)
    write_csv(os.path.join(args.outdir, "map_3_interference_tension.csv"), r3)
    write_csv(os.path.join(args.outdir, "map_4_precision_grid.csv"), r4)

    with open(os.path.join(args.outdir, "degeneracy_full_map.txt"), "w") as fh:
        fh.write(report + "\n")

    print(f"[wrote 4 CSV maps + degeneracy_full_map.txt to {args.outdir}/]")


if __name__ == "__main__":
    main()
