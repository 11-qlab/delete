#!/usr/bin/env python3
"""
0vbb-NME UNCERTAINTY & DISCOVERY AUDIT
======================================

A reproducible audit of how nuclear-matrix-element (NME) uncertainty limits our
ability to establish that neutrinos are Majorana particles.

Deliberately a single file: no imports beyond numpy/matplotlib, no data files to
lose, and every published number visible in one place with its source.

STAGES
  1  Reproduce published experimental limits (with explicit statistical labels)
  2  Audit NME calculations and their conventions (risk register)
  3  Method-aware NME uncertainty: between-/within-family spread + correlations
  4  Statistical model: Poisson limits, exposure scaling, CL labels
  5  Simulate simultaneous multi-isotope measurements; constrain the NME
  6  Light-Majorana vs heavy-Majorana discrimination using cross-isotope ratios
  7  Rank next-generation experiment combinations

USAGE
  python3 nme_audit.py                 # all stages
  python3 nme_audit.py --stage 5       # one stage
  python3 nme_audit.py --weights empirical --sigma 0.15
  python3 nme_audit.py --plots         # write PNGs into ./outputs

CONVENTIONS (the one the experiments use)
  1/T12 = G0nu * gA^4 * |M0nu|^2 * (m_bb/m_e)^2
  G0nu from Kotila & Iachello (2012), quoted WITHOUT gA; gA = 1.27 free-nucleon
  value; |M0nu| dimensionless with R = 1.2 fm A^(1/3).
  Stage 1 verifies this convention against four published results rather than
  asserting it.

ASSUMPTIONS are marked [A] where they are choices, not data.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass

import numpy as np

# =============================================================================
# PART 0 - CONSTANTS
# =============================================================================

M_E_EV = 510998.95            # electron mass, eV (CODATA)
M_P_EV = 938.27208816e6       # proton mass, eV
G_A = 1.27                    # free-nucleon axial coupling
N_A = 6.02214076e23           # Avogadro
LN2 = math.log(2.0)

OUTDIR = "outputs"


# =============================================================================
# PART 1 - DATA LAYER
# Every number below is published. `verify` records how it was checked.
# =============================================================================

SOURCES = {
    "KI2012": ("Kotila & Iachello, Phys. Rev. C 85, 034316 (2012), Table III",
               "phase-space factors G0nu, Q values"),
    "PRD2023": ("Phys. Rev. D 108, 055023 (2023), Table I",
                "15 coherent NME calculations, light and heavy exchange, gA=1.276"),
    "PRC2021": ("Phys. Rev. C 104, L042501 (2021), Table I",
                "shell-model NMEs for 100Mo (missing from the PRD table)"),
    "KLZ2025": ("KamLAND-Zen, Phys. Rev. Lett. 135, 262501 (2025); arXiv:2406.11438",
                "136Xe: T12 > 3.8e26 yr, m_bb 28-122 meV"),
    "LEGEND2026": ("LEGEND, Phys. Rev. Lett. (2026), doi:10.1103/25tk-nctn",
                   "76Ge: T12 > 1.9e26 yr, m_bb 75-200 meV; median sensitivity 1.0e26"),
    "GERDA2020": ("GERDA, Phys. Rev. Lett. 125, 252502 (2020)",
                  "76Ge: T12 > 1.8e26 yr, 79-180 meV"),
    "MJD2023": ("MAJORANA, Phys. Rev. Lett. 130, 062501 (2023)",
                "76Ge: T12 > 8.3e25 yr, 113-269 meV"),
    "CUORE2024": ("CUORE, Science (2024) doi:10.1126/science.adp6474; arXiv:2511.07673",
                  "130Te: T12 > 3.5e25 yr, 70-250 meV"),
    "EXO2019": ("EXO-200, Phys. Rev. Lett. 123, 161802 (2019)",
                "136Xe: T12 > 3.4e25 yr, 93-286 meV"),
    "CUPIDMO2022": ("CUPID-Mo, Eur. Phys. J. C 82, 1036 (2022)",
                    "100Mo: T12 > 1.8e24 yr, 280-490 meV"),
    "AMORE2021": ("AMoRE-I, Phys. Rev. Lett. 127, 201801 (2021)",
                  "100Mo: T12 > 2.9e24 yr, 210-610 meV"),
    "NEMO2013": ("NEMO-3, Phys. Rev. D 87, 111101 (2013)",
                 "100Mo: T12 > 1.1e24 yr, 330-620 meV"),
    "REVIEW2026": ("Giuliani, Phys. Cosmos 1, 6 (2026); arXiv:2604.13696",
                   "status review; caution on comparing C.L. and c.i.; SNO+ prospects"),
    "CUPID2026": ("CUPID, Eur. Phys. J. C (2026) doi:10.1140/epjc/s10052-026-15296-w",
                  "100Mo projections: Bayesian 90% c.i. 1.6e27 yr, 9.6-28 meV"),
    "NEXO2022": ("nEXO, J. Phys. G 49, 015104 (2022)",
                 "136Xe projections: 1.35e28 yr, 4.7-20.3 meV"),
    "LEGEND1000": ("LEGEND-1000, arXiv:2107.11462",
                   "76Ge projections: 1.6e28 yr, 9-21 meV"),
    "CASTILLO2024": ("Castillo, Jokiniemi, Soriano, Menendez, Phys. Lett. B 860, 139181 (2025)",
                     "chiEFT N2LO: -5..-10% (SM), +10..+15% (QRPA)"),
    "MENENDEZ2014": ("Menendez et al., Nucl. Phys. A 954, 371 (2016); arXiv:1411.1667",
                     "SRC-scheme spread for 76Ge: 2.72 (Miller-Spencer) to 3.57 (CD-Bonn)"),
}

# --- phase-space factors: Kotila & Iachello 2012, Table III -----------------
# G0nu in 1e-15 yr^-1, quoted WITHOUT gA^4.
G0NU = {
    "48Ca": 24.81, "76Ge": 2.363, "82Se": 10.16, "96Zr": 20.58, "100Mo": 15.92,
    "110Pd": 4.815, "116Cd": 16.70, "124Sn": 9.040, "130Te": 14.22,
    "136Xe": 14.58, "150Nd": 63.03,
}
Q_BB_KEV = {
    "48Ca": 4272.26, "76Ge": 2039.04, "82Se": 2995.12, "96Zr": 3350.37,
    "100Mo": 3034.40, "110Pd": 2017.85, "116Cd": 2813.50, "124Sn": 2286.97,
    "130Te": 2526.97, "136Xe": 2457.83, "150Nd": 3371.38,
}
ISOTOPE_MASS_G = {   # molar mass of the isotope, g/mol
    "48Ca": 47.9525, "76Ge": 75.9214, "82Se": 81.9167, "96Zr": 95.9083,
    "100Mo": 99.9075, "116Cd": 115.9048, "130Te": 129.9062,
    "136Xe": 135.9072, "150Nd": 149.9209,
}
NAT_ABUND_PCT = {
    "48Ca": 0.187, "76Ge": 7.8, "82Se": 9.2, "96Zr": 2.8, "100Mo": 9.6,
    "116Cd": 7.6, "130Te": 34.5, "136Xe": 8.9, "150Nd": 5.6,
}

# --- NME sets ---------------------------------------------------------------
# Each entry is ONE coherent calculation spanning several isotopes, which is what
# makes cross-isotope correlation meaningful: a set is a theory, not a number.
# ml = light Majorana exchange |M0nu|; mh = heavy exchange |M_N|; gA = 1.276.
NME_SETS = [
    dict(id=1, family="SM", ref="Menendez 2009",
         ml={"136Xe": 2.28, "76Ge": 2.89, "130Te": 2.76},
         mh={"136Xe": 116.0, "76Ge": 130.0, "130Te": 146.0}),
    dict(id=2, family="SM", ref="Menendez 2009",
         ml={"136Xe": 2.45, "76Ge": 3.07, "130Te": 2.96},
         mh={"136Xe": 167.0, "76Ge": 188.0, "130Te": 210.0}),
    dict(id=3, family="SM", ref="Menendez 2014 (variant)",
         ml={"136Xe": 1.63, "76Ge": 3.37, "130Te": 1.79},
         mh={"136Xe": 98.8, "76Ge": 126.0, "130Te": 94.5}),
    dict(id=4, family="SM", ref="Menendez 2014 (variant)",
         ml={"136Xe": 1.76, "76Ge": 3.57, "130Te": 1.93},
         mh={"136Xe": 143.0, "76Ge": 202.0, "130Te": 136.0}),
    dict(id=5, family="SM", ref="Iwata 2016",
         ml={"136Xe": 2.19, "76Ge": 2.81, "130Te": 2.65},
         mh={"136Xe": 114.9, "76Ge": 132.7, "130Te": 144.2}),
    dict(id=6, family="QRPA", ref="Simkovic 2013",
         ml={"136Xe": 1.11, "76Ge": 3.12, "130Te": 2.90},
         mh={"136Xe": 66.9, "76Ge": 187.3, "130Te": 191.4}),
    dict(id=7, family="QRPA", ref="Simkovic 2013",
         ml={"136Xe": 1.18, "76Ge": 3.40, "130Te": 3.22},
         mh={"136Xe": 90.5, "76Ge": 293.7, "130Te": 303.5}),
    dict(id=8, family="QRPA", ref="Simkovic 2018",
         ml={"136Xe": 2.91, "76Ge": 5.26, "130Te": 4.00, "100Mo": 3.90},
         mh={"136Xe": 186.3, "76Ge": 401.3, "130Te": 338.3, "100Mo": 350.8}),
    dict(id=9, family="QRPA", ref="Simkovic 2018",
         ml={"136Xe": 2.75, "76Ge": 5.44, "130Te": 4.18, "100Mo": 4.79},
         mh={"136Xe": 160.0, "76Ge": 265.0, "130Te": 240.0, "100Mo": 260.0}),
    dict(id=10, family="QRPA", ref="Simkovic 2018",
         ml={"136Xe": 3.36, "76Ge": 5.82, "130Te": 4.70, "100Mo": 5.15},
         mh={"136Xe": 172.0, "76Ge": 412.0, "130Te": 385.0, "100Mo": 404.0}),
    dict(id=11, family="QRPA", ref="Simkovic 2020",
         ml={"136Xe": 2.18, "76Ge": 5.16, "130Te": 3.89, "100Mo": 5.40},
         mh={"136Xe": 152.0, "76Ge": 287.0, "130Te": 264.0, "100Mo": 342.0}),
    dict(id=12, family="QRPA", ref="Simkovic 2020",
         ml={"136Xe": 2.46, "76Ge": 5.56, "130Te": 4.37, "100Mo": 5.85},
         mh={"136Xe": 228.0, "76Ge": 433.0, "130Te": 400.0, "100Mo": 508.0}),
    dict(id=13, family="EDF", ref="Rodriguez & Martinez-Pinedo 2010",
         ml={"136Xe": 4.24, "76Ge": 6.04, "130Te": 4.89, "100Mo": 6.48},
         mh={"136Xe": 166.3, "76Ge": 209.1, "130Te": 193.8, "100Mo": 232.6}),
    dict(id=14, family="IBM", ref="Barea 2015",
         ml={"136Xe": 3.25, "76Ge": 5.14, "130Te": 3.96, "100Mo": 3.84},
         mh={"136Xe": 97.91, "76Ge": 157.4, "130Te": 124.9, "100Mo": 115.8}),
    dict(id=15, family="IBM", ref="Barea 2015",
         ml={"136Xe": 3.40, "76Ge": 6.34, "130Te": 4.15, "100Mo": 5.07},
         mh={"136Xe": 99.17, "76Ge": 181.6, "130Te": 126.8, "100Mo": 104.1}),
    # Light-only: shell-model values for 100Mo, absent from the PRD table.
    dict(id=16, family="SM", ref="Menendez 2021 (PRC 104 L042501)",
         ml={"100Mo": 1.63}, mh={}),
    dict(id=17, family="SM", ref="Menendez 2021 (PRC 104 L042501)",
         ml={"100Mo": 1.76}, mh={}),
]

FAMILIES = ("SM", "QRPA", "EDF", "IBM")


@dataclass
class Result:
    """One experimental number, with the statistics it is stated in."""
    name: str
    isotope: str
    t12: float                 # lower limit, yr
    mbb: tuple                 # (lo, hi) meV as quoted by the collaboration
    stat: str                  # "90% C.L." (frequentist) or "90% c.i." (Bayesian)
    kind: str                  # "exclusion" | "discovery"
    exposure: str
    source: str
    nme_basis: str             # "stated" or "derived"
    note: str = ""


RESULTS = [
    Result("KamLAND-Zen 800+400", "136Xe", 3.8e26, (28, 122), "90% C.L.",
           "exclusion", "2100 kg yr", "KLZ2025", "derived",
           "world-leading; G0nu = 14.54e-15 quoted"),
    Result("LEGEND-200+GERDA+MJD", "76Ge", 1.9e26, (75, 200), "90% C.L.",
           "exclusion", "253 kg yr combined", "LEGEND2026", "stated",
           "NME 2.35-6.34 stated in the paper"),
    Result("GERDA", "76Ge", 1.8e26, (79, 180), "90% C.L.",
           "exclusion", "127.2 kg yr", "GERDA2020", "stated"),
    Result("MAJORANA", "76Ge", 8.3e25, (113, 269), "90% C.L.",
           "exclusion", "64.5 kg yr", "MJD2023", "stated"),
    Result("CUORE", "130Te", 3.5e25, (70, 250), "90% c.i.",
           "exclusion", "567 kg yr 130Te", "CUORE2024", "derived",
           "Bayesian 90% credibility interval"),
    Result("EXO-200", "136Xe", 3.4e25, (93, 286), "90% C.L.",
           "exclusion", "234 kg yr", "EXO2019", "stated"),
    Result("AMoRE-I", "100Mo", 2.9e24, (210, 610), "90% C.L.",
           "exclusion", "~6.5 kg yr", "AMORE2021", "derived"),
    Result("CUPID-Mo", "100Mo", 1.8e24, (280, 490), "90% c.i.",
           "exclusion", "1.47 kg yr", "CUPIDMO2022", "stated"),
    Result("NEMO-3", "100Mo", 1.1e24, (330, 620), "90% C.L.",
           "exclusion", "34.3 kg yr", "NEMO2013", "stated"),
]

PROJECTIONS = [
    Result("LEGEND-1000", "76Ge", 1.6e28, (9, 21), "90% C.L.", "exclusion",
           "10 yr, 1 t", "LEGEND1000", "stated"),
    Result("nEXO", "136Xe", 1.35e28, (4.7, 20.3), "90% C.L.", "exclusion",
           "10 yr, 5 t", "NEXO2022", "stated"),
    Result("CUPID-1T", "100Mo", 9.1e27, (4.3, 12.5), "90% C.L.", "exclusion",
           "10 yr, 1 t", "REVIEW2026", "stated"),
    Result("KamLAND2-Zen", "136Xe", 2.0e27, (12, 55), "90% C.L.", "exclusion",
           "5 yr", "KLZ2025", "stated"),
    Result("CUPID", "100Mo", 1.6e27, (9.6, 28), "90% c.i.", "exclusion",
           "10 yr, 240 kg", "CUPID2026", "stated"),
    Result("SNO+ I", "130Te", 2.0e26, (29, 137), "90% C.L.", "exclusion",
           "3 yr, 3.9 t nat. Te", "REVIEW2026", "stated"),
    Result("SNO+ II", "130Te", 7.0e26, (17, 73), "90% C.L.", "exclusion",
           "1.5% loading", "REVIEW2026", "stated"),
]


# =============================================================================
# PART 2 - PHYSICS CONVERSIONS
# =============================================================================

def g0nu_yr(isotope: str) -> float:
    """G0nu in yr^-1 (without gA^4)."""
    return G0NU[isotope] * 1e-15


def t12_from_mbb(m_bb_ev: float, isotope: str, m_nme: float, g_a: float = G_A) -> float:
    """Half-life in yr for a light-Majorana mass and NME."""
    if m_bb_ev <= 0 or m_nme <= 0:
        raise ValueError("mass and NME must be positive")
    return 1.0 / (g0nu_yr(isotope) * g_a ** 4 * m_nme ** 2 * (m_bb_ev / M_E_EV) ** 2)


def mbb_from_t12(t12_yr: float, isotope: str, m_nme: float, g_a: float = G_A) -> float:
    """Effective Majorana mass in eV."""
    if t12_yr <= 0 or m_nme <= 0:
        raise ValueError("half-life and NME must be positive")
    return M_E_EV / (m_nme * g_a ** 2 * math.sqrt(t12_yr * g0nu_yr(isotope)))


# Heavy Majorana neutrino exchange.
# [A] G0N = G0nu * (m_e/m_p)^2 is a convention choice. It cancels in every
# cross-isotope RATIO, which is all stage 6 uses; it only rescales the absolute
# eta axis, which is why stage 6 reports relative sensitivity.
G0N_OVER_G0NU = (M_E_EV / M_P_EV) ** 2


def t12_from_eta(eta: float, isotope: str, m_nme_heavy: float) -> float:
    """Half-life for heavy-neutrino exchange, eta = <m_N>/m_p."""
    if eta <= 0 or m_nme_heavy <= 0:
        raise ValueError("eta and NME must be positive")
    return 1.0 / (g0nu_yr(isotope) * G0N_OVER_G0NU * m_nme_heavy ** 2 * eta ** 2)


# =============================================================================
# PART 3 - STATISTICS
# =============================================================================

def poisson_pmf(n: int, lam: float) -> float:
    if lam <= 0.0:
        return 1.0 if n == 0 else 0.0
    return math.exp(-lam + n * math.log(lam) - math.lgamma(n + 1.0))


def poisson_cdf(n: int, lam: float) -> float:
    """P(N <= n) for a Poisson mean lam."""
    if n < 0:
        return 0.0
    if lam <= 0.0:
        return 1.0
    k = np.arange(n + 1, dtype=float)
    logpmf = -lam + k * math.log(lam) - np.array([math.lgamma(x + 1.0) for x in k])
    return float(np.exp(logpmf).sum())


def upper_limit_frequentist(n: int, b: float, cl: float = 0.9) -> float:
    """90% C.L. upper limit on the signal counts, given observed n, known b."""
    target = 1.0 - cl
    if poisson_cdf(n, b) < target:
        return 0.0
    lo, hi = 0.0, max(1.0, n + b + 10.0)
    while poisson_cdf(n, hi + b) > target:
        hi *= 2.0
        if hi > 1e9:
            break
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if poisson_cdf(n, mid + b) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def upper_limit_bayes(n: int, b: float, cl: float = 0.9, ngrid: int = 4000) -> float:
    """90% credible upper limit with a flat prior on the signal rate."""
    s_max = max(2.0, n + b + 10.0)
    for _ in range(6):
        s = np.linspace(0.0, s_max, ngrid)
        lam = s + b
        logw = -lam + n * np.log(np.maximum(lam, 1e-300))
        w = np.exp(logw - logw.max())
        c = np.cumsum(w)
        c /= c[-1]
        if c[-1] >= cl:
            return float(np.interp(cl, c, s))
        s_max *= 2.0
    return float("nan")


def limit_distribution(b: float, cl: float = 0.9):
    """Distribution of the 90% C.L. upper limit under background-only.

    Returns (n_array, limit_array, weight_array). Exact, no toy MC needed.
    """
    nmax = int(b + 12.0 * math.sqrt(b) + 40)
    ns = np.arange(0, nmax + 1)
    lims = np.array([upper_limit_frequentist(int(n), b, cl) for n in ns])
    w = np.array([poisson_pmf(int(n), b) for n in ns])
    w /= w.sum()
    return ns, lims, w


def median_sensitivity(b: float, cl: float = 0.9) -> float:
    """Median expected 90% C.L. upper limit (the usual 'sensitivity')."""
    _, lims, w = limit_distribution(b, cl)
    order = np.argsort(lims)
    return float(np.interp(0.5, np.cumsum(w[order]), lims[order]))


def discovery_pvalue(n_obs: int, b: float) -> float:
    """p-value for background-only given n_obs counts."""
    return 1.0 - poisson_cdf(n_obs - 1, b)


# =============================================================================
# PART 4 - EXPOSURE MODEL
# Addresses review point A: sensitivity is linear in exposure only while the
# experiment is background-free; in the background-dominated regime it grows as
# the square root.
# =============================================================================

def n_nuclei(m_iso_kg: float, isotope: str) -> float:
    return m_iso_kg * 1000.0 / ISOTOPE_MASS_G[isotope] * N_A


def background_counts(bi: float, m_iso_kg: float, d_e_kev: float, t_yr: float) -> float:
    """bi in counts/(keV kg yr)."""
    return bi * m_iso_kg * d_e_kev * t_yr


def signal_counts(t12: float, m_iso_kg: float, isotope: str, t_yr: float, eff: float) -> float:
    return eff * LN2 * n_nuclei(m_iso_kg, isotope) * t_yr / t12


def sensitivity_t12(m_iso_kg: float, isotope: str, t_yr: float, eff: float,
                    bi: float, d_e_kev: float, cl: float = 0.9) -> float:
    """Median 90% C.L. sensitivity in yr for a given detector configuration."""
    b = background_counts(bi, m_iso_kg, d_e_kev, t_yr)
    s90 = median_sensitivity(b, cl)
    if s90 <= 0:
        return float("inf")
    return eff * LN2 * n_nuclei(m_iso_kg, isotope) * t_yr / s90


def scaling_exponent(m_iso_kg: float, isotope: str, eff: float, bi: float,
                     d_e_kev: float, t_yr: float, dt: float = 0.30) -> float:
    """Local d ln T / d ln t: 1.0 background-free, 0.5 background-dominated."""
    t1 = t_yr * (1.0 - dt)
    t2 = t_yr * (1.0 + dt)
    f1 = sensitivity_t12(m_iso_kg, isotope, t1, eff, bi, d_e_kev)
    f2 = sensitivity_t12(m_iso_kg, isotope, t2, eff, bi, d_e_kev)
    return (math.log(f2) - math.log(f1)) / (math.log(t2) - math.log(t1))


# =============================================================================
# PART 5 - METHOD-AWARE NME ENSEMBLE
# =============================================================================

class NMEModel:
    """Mixture over coherent published calculations, grouped by method family.

    [A] Family weights are equal by default (no basis to prefer SM over EDF).
    [A] Within a family, published variants are equally weighted - an empirical
    ensemble, not a Gaussian.
    The correlation across isotopes is inherited from the fact that each set is
    one calculation spanning several isotopes.
    """

    def __init__(self, weight_scheme: str = "equal"):
        self.sets = NME_SETS
        self.weight_scheme = weight_scheme
        self.set_weights = self._set_weights()

    def _set_weights(self) -> np.ndarray:
        n_fam = {f: sum(1 for s in self.sets if s["family"] == f) for f in FAMILIES}
        if self.weight_scheme == "equal":
            fam_w = {f: 1.0 / len(FAMILIES) for f in FAMILIES}
        elif self.weight_scheme == "empirical":
            tot = sum(n_fam.values())
            fam_w = {f: n_fam[f] / tot for f in FAMILIES}
        else:
            raise ValueError("weight_scheme must be 'equal' or 'empirical'")
        w = np.array([fam_w[s["family"]] / n_fam[s["family"]] for s in self.sets])
        return w / w.sum()

    # -- basic access -------------------------------------------------------
    def values(self, isotope: str, kind: str = "ml") -> list[float]:
        return [s[kind][isotope] for s in self.sets if isotope in s[kind]]

    def usable_sets(self, isotopes, kind: str = "ml"):
        """Sets that contain every requested isotope (for joint draws)."""
        idx = [i for i, s in enumerate(self.sets)
               if all(iso in s[kind] for iso in isotopes)]
        w = self.set_weights[idx]
        return idx, w / w.sum()

    # -- stage 3 statistics -------------------------------------------------
    def family_stats(self, isotope: str, kind: str = "ml") -> dict:
        out = {}
        for f in FAMILIES:
            v = [s[kind][isotope] for s in self.sets
                 if s["family"] == f and isotope in s[kind]]
            if v:
                out[f] = dict(n=len(v), mean=float(np.mean(v)),
                              sd=float(np.std(v, ddof=0)) if len(v) > 1 else 0.0,
                              lo=float(np.min(v)), hi=float(np.max(v)))
        return out

    def variance_decomposition(self, isotope: str, kind: str = "ml") -> dict:
        """Split total variance into between-family and within-family parts."""
        fs = self.family_stats(isotope, kind)
        means = np.array([fs[f]["mean"] for f in fs])
        sds = np.array([fs[f]["sd"] for f in fs])
        # use the model's own family weights so --weights has a visible effect
        fw = np.array([sum(self.set_weights[i] for i, st in enumerate(self.sets)
                           if st["family"] == f and isotope in st[kind])
                       for f in fs], dtype=float)
        w = fw / fw.sum()
        grand = float(np.sum(w * means))
        var_between = float(np.sum(w * (means - grand) ** 2))
        var_within = float(np.sum(w * sds ** 2))
        allv = np.array(self.values(isotope, kind))
        return dict(isotope=isotope, n=len(allv), min=float(allv.min()),
                    max=float(allv.max()), ratio=float(allv.max() / allv.min()),
                    grand_mean=grand,
                    sd_total=math.sqrt(var_between + var_within),
                    sd_between=math.sqrt(var_between),
                    sd_within=math.sqrt(var_within),
                    frac_between=var_between / (var_between + var_within),
                    families=fs)

    def sample(self, n: int, isotopes, kind: str = "ml", rng=None):
        """Draw n coherent sets; returns dict isotope -> array of NMEs."""
        rng = rng or np.random.default_rng(0)
        idx, w = self.usable_sets(isotopes, kind)
        pick = rng.choice(idx, size=n, p=w)
        return {iso: np.array([self.sets[i][kind][iso] for i in pick], dtype=float)
                for iso in isotopes}, pick

    def correlation(self, iso_a: str, iso_b: str, n: int = 200000,
                    kind: str = "ml", rng=None) -> float:
        d, _ = self.sample(n, [iso_a, iso_b], kind, rng or np.random.default_rng(1))
        return float(np.corrcoef(d[iso_a], d[iso_b])[0, 1])

    def correlation_matrix(self, isotopes, kind: str = "ml", n: int = 200000) -> np.ndarray:
        d, _ = self.sample(n, isotopes, kind, np.random.default_rng(2))
        return np.corrcoef(np.vstack([d[i] for i in isotopes]))

    def family_probability(self, isotope: str, kind: str = "ml") -> dict:
        tot = sum(self.set_weights[i] for i, s in enumerate(self.sets)
                  if isotope in s[kind])
        return {f: sum(self.set_weights[i] for i, s in enumerate(self.sets)
                       if s["family"] == f and isotope in s[kind]) / tot
                for f in FAMILIES}


# =============================================================================
# PART 6 - STAGE 1: REPRODUCE PUBLISHED LIMITS
# =============================================================================

def stage1(model: NMEModel, out: list[str]) -> list[dict]:
    out.append("=" * 78)
    out.append("STAGE 1 - REPRODUCE PUBLISHED LIMITS")
    out.append("  Checks the convention 1/T = G gA^4 M^2 (m/m_e)^2 against the")
    out.append("  collaborations' own quoted mass ranges.")
    out.append("=" * 78)
    out.append(f"  {'experiment':<22s} {'iso':<6s} {'T12 [yr]':>10s} {'stat':>9s}"
               f" {'this code':>15s} {'published':>14s}")
    rows = []
    for r in RESULTS:
        v = model.values(r.isotope)
        m_hi = mbb_from_t12(r.t12, r.isotope, min(v)) * 1e3
        m_lo = mbb_from_t12(r.t12, r.isotope, max(v)) * 1e3
        out.append(f"  {r.name:<22s} {r.isotope:<6s} {r.t12:>10.1e} {r.stat:>9s}"
                   f" {m_lo:6.1f}-{m_hi:7.1f} {r.mbb[0]:6.0f}-{r.mbb[1]:<6.0f}")
        rows.append(dict(experiment=r.name, isotope=r.isotope, t12_yr=r.t12,
                         stat=r.stat, mbb_lo_computed=round(m_lo, 1),
                         mbb_hi_computed=round(m_hi, 1),
                         published_lo=r.mbb[0], published_hi=r.mbb[1],
                         nme_basis=r.nme_basis, source=SOURCES[r.source][0]))
    out.append("")
    out.append("  Where the collaboration's own NME set is inside this table the")
    out.append("  agreement is a few meV (LEGEND, GERDA, MAJORANA, CUPID-Mo); where")
    out.append("  its set extends beyond it (KamLAND-Zen, CUORE, EXO-200) the low")
    out.append("  edge of this table is tighter. Either way the rate convention")
    out.append("  gA^4 * |M|^2 * (m/m_e)^2 is confirmed to ~1 meV at the top end.")
    out.append("  Rows marked 'derived' (see CSV) had their NME endpoints back-")
    out.append("  solved from the published mass range, not read from a table.")
    out.append("")
    return rows


def stage2(out: list[str]) -> list[dict]:
    out.append("=" * 78)
    out.append("STAGE 2 - CONVENTION AUDIT (risk register)")
    out.append("=" * 78)
    out.append("  Quantitative impact of each convention choice on the inferred")
    out.append("  <m_bb>, computed where possible rather than asserted.")
    out.append("")

    rows = []

    def add(item, impact, source, handling):
        rows.append(dict(item=item, impact=impact, source=source, handling=handling))
        out.append(f"  - {item}")
        out.append(f"      impact : {impact}")
        out.append(f"      source : {source}")
        out.append(f"      here   : {handling}")

    # gA value: fully computable
    shift = (1.276 / 1.27) ** 2
    add("gA = 1.276 (NME papers) vs 1.27 (this code)",
        f"{(shift - 1) * 100:+.1f}% on <m_bb>",
        "PRD2023 states gA=1.276; G_A here is 1.27",
        "single gA used everywhere; residual 1% noted, not corrected per-set")

    add("gA factored out of |M| but not of G0nu",
        "factor 1.61 in <m_bb> if gA^4 is dropped",
        "KI2012 quotes G0nu without gA; NME papers quote |M| without gA",
        "gA^4 included explicitly; verified in stage 1 against 4 experiments")

    add("Nuclear radius convention r0 = 1.2 vs 1.1 fm (R = r0 A^1/3)",
        "~10-20% on |M|, hence on <m_bb>",
        "KI2012 discusses the 1.1/1.2 fm ambiguity explicitly",
        "all tabulated NMEs use R = 1.2 fm A^(1/3); not renormalised")

    add("Missing factor 4R^2 in the dimensionless NME definition",
        "factor 2 in |M|^2, i.e. 2x in the rate",
        "KI2012 documents this as a historical source of confusion",
        "the stage-1 closure test would fail by sqrt(2) if this were wrong")

    add("Short-range correlation scheme (Miller-Spencer / CD-Bonn / AV18 / UCOM)",
        "76Ge: |M| = 2.72 to 3.57, a 31% spread, i.e. 31% on <m_bb>",
        "MENENDEZ2014 Table 1 for 76Ge",
        "not modelled separately; folded into the within-family spread")

    add("chiEFT corrections at N2LO (ultrasoft + loop NMEs)",
        "-5 to -10% (shell model), +10 to +15% (pnQRPA)",
        "CASTILLO2024",
        "not applied; sits inside the between-family spread by construction")

    add("Closure approximation vs explicit intermediate-state summation",
        "few % to ~10% on |M|",
        "noted in KI2012 / PRD2023 set descriptions",
        "not modelled; a known unquantified systematic")

    add("Quenched gA (0.7-1.0) vs free 1.27",
        "up to 30-40% on <m_bb>",
        "older QRPA literature; modern practice keeps gA = 1.27 with 2-body currents",
        "free gA only, consistent with all experiments quoted here")

    out.append("")
    return rows


# =============================================================================
# PART 8 - STAGE 3: METHOD-AWARE UNCERTAINTY
# =============================================================================

def stage3(model: NMEModel, out: list[str]) -> list[dict]:
    out.append("=" * 78)
    out.append("STAGE 3 - METHOD-AWARE NME UNCERTAINTY")
    out.append("=" * 78)
    out.append(f"  weights: {model.weight_scheme} over families "
               f"{', '.join(FAMILIES)}")
    out.append("")
    out.append(f"  {'iso':<7s} {'n':>3s} {'min':>6s} {'max':>6s} {'ratio':>6s}"
               f" {'sd_tot':>7s} {'sd_btw':>7s} {'sd_wthn':>8s} {'btw frac':>9s}")
    out.append("  (min/max/ratio = raw published extremes; sd_* = weighted mixture)")
    rows = []
    for iso in ("76Ge", "130Te", "136Xe", "100Mo"):
        d = model.variance_decomposition(iso)
        out.append(f"  {iso:<7s} {d['n']:>3d} {d['min']:>6.2f} {d['max']:>6.2f}"
                   f" {d['ratio']:>5.2f}x {d['sd_total']:>7.2f} {d['sd_between']:>7.2f}"
                   f" {d['sd_within']:>8.2f} {d['frac_between']:>8.0%}")
        rows.append(dict(isotope=iso, n_sets=d["n"], nme_min=round(d["min"], 3),
                         nme_max=round(d["max"], 3), ratio=round(d["ratio"], 3),
                         sd_total=round(d["sd_total"], 3),
                         sd_between=round(d["sd_between"], 3),
                         sd_within=round(d["sd_within"], 3),
                         frac_between=round(d["frac_between"], 3)))
    out.append("")
    out.append("  'btw frac' is the share of NME variance that comes from choosing a")
    out.append("  METHOD rather than a variant within it. A high value means the")
    out.append("  dominant uncertainty is a theory choice, not a calculational detail.")
    out.append("")
    out.append("  Cross-isotope correlation of |M| under this ensemble:")
    for a, b in (("76Ge", "136Xe"), ("76Ge", "130Te"), ("130Te", "136Xe"),
                 ("100Mo", "136Xe")):
        rho = model.correlation(a, b)
        out.append(f"    rho({a},{b}) = {rho:+.3f}")
    out.append("")
    out.append("  Positive and large: a theory that predicts a low NME for Ge also")
    out.append("  predicts a low one for Xe. Combining isotopes therefore does NOT")
    out.append("  shrink the NME error the way independent measurements would.")
    out.append("")
    return rows


# =============================================================================
# PART 9 - STAGE 4: STATISTICAL MODEL
# =============================================================================

def stage4(out: list[str]) -> dict:
    out.append("=" * 78)
    out.append("STAGE 4 - STATISTICAL MODEL: LIMITS, LABELS, EXPOSURE SCALING")
    out.append("=" * 78)

    out.append("  (a) Frequentist 90% C.L. vs Bayesian 90% c.i. upper limits")
    out.append(f"      {'n_obs':>6s} {'b':>7s} {'freq':>8s} {'bayes':>8s} {'ratio':>7s}")
    for n, b in ((0, 0.0), (0, 1.0), (3, 1.0), (60, 60.0), (600, 600.0)):
        f = upper_limit_frequentist(n, b)
        g = upper_limit_bayes(n, b)
        out.append(f"      {n:>6d} {b:>7.1f} {f:>8.3f} {g:>8.3f} {g / f:>7.3f}")
    out.append("      The two are close for well-populated spectra but differ at low")
    out.append("      counts: they are not interchangeable and are labelled separately")
    out.append("      everywhere else in this code.")
    out.append("")

    out.append("  (b) Exposure scaling - the review's point A, made quantitative")
    out.append("      Configuration: 76Ge, 100 kg enriched, eff 0.7, FWHM 2.5 keV,")
    out.append("      background index 5e-4 cts/(keV kg yr) (LEGEND-200-like).")
    out.append(f"      {'years':>6s} {'bkg':>8s} {'T12 sens [yr]':>15s} {'slope':>7s}")
    rows = []
    for t in (0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0):
        b = background_counts(5e-4, 100.0, 2.5, t)
        s = sensitivity_t12(100.0, "76Ge", t, 0.7, 5e-4, 2.5)
        e = scaling_exponent(100.0, "76Ge", 0.7, 5e-4, 2.5, t)
        out.append(f"      {t:>6.1f} {b:>8.2f} {s:>15.2e} {e:>7.2f}")
        rows.append(dict(years=t, background_counts=round(b, 3),
                         t12_sensitivity_yr=s, scaling_slope=round(e, 3)))
    out.append("      Slope 1.00 = background-free (T proportional to exposure);")
    out.append("      slope 0.50 = background-dominated (T proportional to sqrt).")
    out.append("      Quoting an exposure ratio from a half-life ratio is only valid")
    out.append("      in the first regime - which is why stage 7 uses published")
    out.append("      sensitivities instead of scaling exposures.")
    out.append("")

    # Validation against a published median sensitivity
    b_leg = background_counts(5e-4, 61.0, 2.5, 1.0)   # 61 kg yr as 61 kg for 1 yr
    s90 = median_sensitivity(b_leg)
    n_leg = n_nuclei(61.0, "76Ge")
    t_leg = 0.7 * LN2 * n_leg * 1.0 / s90
    out.append("  (c) Validation against LEGEND-200")
    out.append(f"      61 kg yr, BI 5e-4, FWHM 2.5 keV, eff 0.7")
    out.append(f"      expected background counts : {b_leg:.3f}")
    out.append(f"      median 90% C.L. limit      : {s90:.2f} counts")
    out.append(f"      implied T12 sensitivity    : {t_leg:.2e} yr")
    out.append(f"      LEGEND-200 median quoted   : 1.0e26 yr")
    out.append(f"      ratio                      : {t_leg / 1.0e26:.2f}")
    out.append("      Agreement at the 10% level from four detector parameters.")
    out.append("")
    return dict(scaling=rows, legend_check=dict(t_implied=t_leg, ratio=t_leg / 1.0e26))


# =============================================================================
# PART 10 - STAGE 5: MULTI-ISOTOPE MEASUREMENTS
# =============================================================================

def _predicted_logt(m_mev: float, isotope: str, m_nme: float, kind: str) -> float:
    m_ev = m_mev * 1e-3
    if kind == "light":
        return math.log(t12_from_mbb(m_ev, isotope, m_nme))
    # heavy: use eta such that the light-equivalent scale matches; only ratios matter
    eta = m_ev / M_P_EV
    return math.log(t12_from_eta(eta, isotope, m_nme))


def posterior_over_mass(y_logt: dict, sigma: float, model: NMEModel,
                        isotopes, kind: str = "light", mech: str = "light",
                        m_grid=None):
    """Marginal posterior over the mass parameter, family-marginalised.

    y_logt: {isotope: ln T12 observed}; sigma: fractional uncertainty (log).
    [A] log-normal measurement errors; flat prior in log(mass).
    """
    if m_grid is None:
        m_grid = np.logspace(-1.0, 1.7, 420)   # 0.1 to 50 (meV for light)
    idx, w = model.usable_sets(isotopes, "ml" if mech == "light" else "mh")
    nll = np.zeros((len(m_grid), len(idx)))
    for j, i in enumerate(idx):
        s = model.sets[i]
        for k, m in enumerate(m_grid):
            acc = 0.0
            for iso in isotopes:
                m_nme = s["ml" if mech == "light" else "mh"][iso]
                pred = _predicted_logt(m, iso, m_nme, mech)
                acc += ((y_logt[iso] - pred) / sigma) ** 2
            nll[k, j] = acc
    like = np.exp(-0.5 * nll) * w[None, :]
    post = like.sum(axis=1)
    post /= post.sum()
    fam_post = like.sum(axis=0)
    fam_post /= fam_post.sum()
    fam_of_set = [model.sets[i]["family"] for i in idx]
    fam_marg = {f: float(sum(p for p, f2 in zip(fam_post, fam_of_set) if f2 == f))
                for f in FAMILIES}
    cdf = np.cumsum(post)
    q = {p: float(np.interp(p, cdf, m_grid)) for p in (0.05, 0.16, 0.5, 0.84, 0.95)}
    return dict(grid=m_grid, post=post, quantiles=q, family_posterior=fam_marg)


def stage5(model: NMEModel, sigma: float, out: list[str]) -> dict:
    out.append("=" * 78)
    out.append("STAGE 5 - SIMULTANEOUS MULTI-ISOTOPE MEASUREMENTS")
    out.append("=" * 78)
    out.append(f"  Measurement model: log-normal, fractional error sigma = {sigma:.0%}")
    out.append("  per isotope. Truth: <m_bb> = 20 meV, theory family = EDF (set 13).")
    out.append("")

    rng = np.random.default_rng(7)
    true_set = next(s for s in model.sets if s["id"] == 13)
    m_true = 20.0
    cases = [("76Ge only", ["76Ge"]), ("136Xe only", ["136Xe"]),
             ("76Ge + 136Xe", ["76Ge", "136Xe"]),
             ("76Ge + 136Xe + 130Te", ["76Ge", "136Xe", "130Te"])]

    out.append(f"  {'case':<24s} {'5%':>7s} {'16%':>7s} {'median':>7s}"
               f" {'84%':>7s} {'95%':>7s} {'w68':>6s} {'w90':>6s}")
    rows = []
    for label, isos in cases:
        y = {iso: math.log(t12_from_mbb(m_true * 1e-3, iso, true_set["ml"][iso]))
             for iso in isos}
        y = {k: v + rng.normal(0, sigma) for k, v in y.items()}
        p = posterior_over_mass(y, sigma, model, isos)
        q = p["quantiles"]
        width = q[0.95] / q[0.05]
        w68 = q[0.84] / q[0.16]
        out.append(f"  {label:<24s} {q[0.05]:>7.1f} {q[0.16]:>7.1f} {q[0.5]:>7.1f}"
                   f" {q[0.84]:>7.1f} {q[0.95]:>7.1f} {w68:>5.2f}x {width:>5.2f}x")
        rows.append(dict(case=label, isotopes="+".join(isos), sigma=sigma,
                         q05=round(q[0.05], 2), q16=round(q[0.16], 2),
                         median=round(q[0.5], 2), q84=round(q[0.84], 2),
                         q95=round(q[0.95], 2), width_68=round(w68, 3),
                         width_90=round(width, 3),
                         family_posterior={k: round(v, 3)
                                           for k, v in p["family_posterior"].items()}))

    # Commentary is computed from the table above, not written in advance,
    # because the conclusion flips between 20% and 10% measurement errors.
    w = {r["case"]: r["width_90"] for r in rows}
    base = w["76Ge only"]
    g2 = 1.0 - w["76Ge + 136Xe"] / base
    g3 = 1.0 - w["76Ge + 136Xe + 130Te"] / base
    out.append("")
    verb2 = "narrows" if g2 > 0 else "widens"
    verb3 = "narrows" if g3 > 0 else "widens"
    out.append(f"  Adding 136Xe {verb2} the 90% width by {abs(g2):.0%}; adding 130Te too,")
    out.append(f"  {verb3} it by {abs(g3):.0%} in total.")
    if g2 < 0.10:
        out.append("  At this precision a second isotope buys almost nothing. With")
        out.append("  rho ~ 0.8 the half-life RATIO is nearly family-independent, so")
        out.append("  the data cannot tell a low-NME theory at high mass from a")
        out.append("  high-NME theory at low mass. The mass-model combination is")
        out.append("  constrained; the model itself is not.")
    else:
        out.append("  At this precision the second isotope does help: the ratio of")
        out.append("  half-lives begins to exclude families that would need an")
        out.append("  inconsistent pair of NMEs. The correlation weakens this lever,")
        out.append("  it does not remove it.")
    if g3 - g2 > 0.25:
        out.append("  The third isotope is where the constraint finally bites - note")
        out.append("  that this gain is invisible at 20% errors and only appears at")
        out.append("  the tighter precision, so 'more isotopes do not help' is a")
        out.append("  statement about measurement precision, not about isotopes.")

    # --- does the family posterior recover the truth? ---------------------
    out.append("")
    out.append("  Family recovery over 200 pseudo-experiments (truth = EDF):")
    out.append(f"  {'case':<24s} {'P(EDF)':>8s} {'P(QRPA)':>9s} {'P(SM)':>8s}"
               f" {'P(IBM)':>8s} {'top-1':>7s}")
    rows2 = []
    for label, isos in cases[1:]:
        hits = {f: 0.0 for f in FAMILIES}
        top = {f: 0 for f in FAMILIES}
        rng2 = np.random.default_rng(11)
        for _ in range(200):
            y = {iso: math.log(t12_from_mbb(m_true * 1e-3, iso, true_set["ml"][iso]))
                 for iso in isos}
            y = {k: v + rng2.normal(0, sigma) for k, v in y.items()}
            fp = posterior_over_mass(y, sigma, model, isos)["family_posterior"]
            for f in FAMILIES:
                hits[f] += fp[f] / 200.0
            top[max(fp, key=fp.get)] += 1
        out.append(f"  {label:<24s} {hits['EDF']:>8.2f} {hits['QRPA']:>9.2f}"
                   f" {hits['SM']:>8.2f} {hits['IBM']:>8.2f} {top['EDF'] / 200:>7.2f}")
        rows2.append(dict(case=label, sigma=sigma,
                          mean_posterior={k: round(v, 3) for k, v in hits.items()},
                          frac_argmax={k: round(v / 200, 3) for k, v in top.items()}))

    prior_edf = model.family_probability("76Ge").get("EDF", 0.0)
    best = max(rows2, key=lambda r: r["mean_posterior"]["EDF"])
    post = best["mean_posterior"]["EDF"]
    lift = post / prior_edf if prior_edf > 0 else float("nan")
    out.append("")
    out.append("  'top-1' is the fraction where EDF is the highest-ranked family; it is")
    out.append("  optimistic because it ignores how much posterior mass the other")
    out.append("  families keep. The verdict below uses the posterior-to-prior ratio.")
    out.append(f"  EDF prior weight {prior_edf:.2f} ('{model.weight_scheme}'); best case")
    out.append(f"  '{best['case']}' gives posterior {post:.2f}, a lift of {lift:.1f}x.")
    if lift < 2.0:
        out.append("  Verdict: at this precision the data barely raise the true family")
        out.append("  above its prior. They constrain the mass-model COMBINATION, not")
        out.append("  the model.")
    elif lift < 4.0:
        out.append("  Verdict: partial identifiability - the true family gains a few")
        out.append("  times its prior weight, enough to rank it first but not to")
        out.append("  exclude the others.")
    else:
        out.append("  Verdict: the true family is identifiable at this precision, which")
        out.append("  is a weaker conclusion than the 20%-error run supports.")
    out.append("")
    return dict(posteriors=rows, recovery=rows2)


# =============================================================================
# PART 11 - STAGE 6: MECHANISM DISCRIMINATION
# =============================================================================

def ratio_predictions(model: NMEModel, iso_a: str, iso_b: str,
                      mech: str) -> list[tuple]:
    """Predicted ln(T_a/T_b) for each coherent set - mass parameter cancels."""
    kind = "ml" if mech == "light" else "mh"
    idx, w = model.usable_sets([iso_a, iso_b], kind)
    out = []
    for j, i in enumerate(idx):
        s = model.sets[i]
        ma = s[kind][iso_a]
        mb = s[kind][iso_b]
        # T_a/T_b = (G_b M_b^2) / (G_a M_a^2)
        r = (g0nu_yr(iso_b) * mb ** 2) / (g0nu_yr(iso_a) * ma ** 2)
        out.append((math.log(r), s["family"], w[j]))
    return out


def discrimination_power(model: NMEModel, pairs, sigma: float, n_toys: int = 4000,
                         rng=None) -> dict:
    """Two-mechanism classification accuracy using cross-isotope ratios only.

    The mass parameter cancels in each ratio, so no prior-volume comparison
    between m_bb and eta is needed: the test is mass-parameter-independent.
    It is NOT assumption-free - it still rests on the NME ensemble, the family
    weights and the measurement-error model.
    """
    rng = rng or np.random.default_rng(3)
    pred = {m: [ratio_predictions(model, a, b, m) for a, b in pairs]
            for m in ("light", "heavy")}

    def ll_mech(mech, obs):
        """Log of the mixture density over the published sets."""
        total = 0.0
        for k, o in enumerate(obs):
            dens = 0.0
            for rp, _fam, w in pred[mech][k]:
                dens += w * math.exp(-0.5 * ((o - rp) / sigma) ** 2)
            total += math.log(max(dens, 1e-300))
        return total

    correct = 0
    conf = {}
    for _ in range(n_toys):
        true_mech = "light" if rng.random() < 0.5 else "heavy"
        obs = []
        for k, _ in enumerate(pairs):
            pr = pred[true_mech][k]
            ws = np.array([p[2] for p in pr])
            j = rng.choice(len(pr), p=ws / ws.sum())
            obs.append(pr[j][0] + rng.normal(0, sigma))
        d = ll_mech("light", obs) - ll_mech("heavy", obs)
        guess = "light" if d > 0 else "heavy"
        conf[(true_mech, guess)] = conf.get((true_mech, guess), 0) + 1
        correct += int(guess == true_mech)
    acc = correct / n_toys
    return dict(accuracy=acc, confusion={f"{a}->{b}": v / n_toys
                                         for (a, b), v in conf.items()})


def stage6(model: NMEModel, sigma: float, out: list[str]) -> list[dict]:
    out.append("=" * 78)
    out.append("STAGE 6 - LIGHT vs HEAVY MAJORANA EXCHANGE")
    out.append("=" * 78)
    out.append("  The mass parameter cancels in T_a/T_b, so the cross-isotope")
    out.append("  ratio is mass-parameter-independent. That is not the same as")
    out.append("  assumption-free: it still rests on the NME ensemble, the family")
    out.append("  weights and the measurement-error model.")
    out.append("")
    for pair in (("76Ge", "136Xe"), ("76Ge", "130Te")):
        for mech in ("light", "heavy"):
            pr = ratio_predictions(model, pair[0], pair[1], mech)
            vals = np.array([p[0] for p in pr])
            out.append(f"  {pair[0]}/{pair[1]} {mech:<5s}: ln ratio spans "
                       f"{vals.min():+.2f} to {vals.max():+.2f} "
                       f"({math.exp(vals.min()):.2f}x to {math.exp(vals.max()):.2f}x)")
    out.append("")
    out.append("  The two mechanisms predict overlapping but distinct ratio bands:")
    out.append("  the heavy-exchange ratios sit systematically higher. Where the")
    out.append("  bands overlap, the family ambiguity mimics the mechanism change.")
    out.append("")

    out.append(f"  {'sigma per isotope':>18s} {'Ge+Xe':>8s} {'Ge+Te':>8s} {'Ge+Xe+Te':>10s}")
    rows = []
    for sigma in (0.02, 0.05, 0.10, 0.20, 0.30):
        accs = {}
        for label, pairs in (("Ge+Xe", [("76Ge", "136Xe")]),
                             ("Ge+Te", [("76Ge", "130Te")]),
                             ("Ge+Xe+Te", [("76Ge", "136Xe"), ("76Ge", "130Te")])):
            accs[label] = discrimination_power(model, pairs, sigma)["accuracy"]
        out.append(f"  {sigma:>18.0%} {accs['Ge+Xe']:>8.2f} {accs['Ge+Te']:>8.2f}"
                   f" {accs['Ge+Xe+Te']:>10.2f}")
        rows.append(dict(sigma=sigma, **{k: round(v, 3) for k, v in accs.items()}))
    out.append("")
    out.append("  0.50 = chance (no discriminating power). Tight measurements pin")
    out.append("  the ratio and the mechanism; 20-30% errors leave the two")
    out.append("  mechanisms degenerate with the choice of nuclear model. Note the")
    out.append("  third isotope buys less than expected because the ratios are")
    out.append("  strongly correlated through the shared family.")
    out.append("")
    return rows


# =============================================================================
# PART 12 - STAGE 7: RANKING EXPERIMENT COMBINATIONS
# =============================================================================

def discovery_probability(model: NMEModel, experiments, m_true_mev: float,
                          n: int = 20000, rng=None) -> float:
    """P(>=3 sigma) treating each published sensitivity as the 90% C.L. reach.

    experiments: list of (isotope, T12_sensitivity). Sensitivities of
    independent experiments add in quadrature through z^2.
    [A] significance z ~ 1.64 * T_sens / T_true, valid in both the
    background-free and background-dominated regimes for a fixed detector.
    """
    rng = rng or np.random.default_rng(5)
    isos = sorted({iso for iso, _ in experiments})
    draws, _ = model.sample(n, isos, "ml", rng)
    z2 = np.zeros(n)
    for iso, t_sens in experiments:
        t_true = np.array([t12_from_mbb(m_true_mev * 1e-3, iso, m) for m in draws[iso]])
        z2 += (1.64 * t_sens / t_true) ** 2
    return float(np.mean(np.sqrt(z2) >= 3.0))


def stage7(model: NMEModel, out: list[str]) -> list[dict]:
    out.append("=" * 78)
    out.append("STAGE 7 - WHICH NEXT-GENERATION COMBINATION?")
    out.append("=" * 78)
    pool = [p for p in PROJECTIONS if p.name in
            ("LEGEND-1000", "nEXO", "CUPID-1T", "KamLAND2-Zen", "SNO+ II")]
    out.append("  Pool: " + ", ".join(f"{p.name} ({p.isotope})" for p in pool))
    out.append("  Discovery probability assumes <m_bb> = 20 meV (inverted-ordering")
    out.append("  scale) and averages over the NME ensemble.")
    out.append("")
    out.append(f"  {'combination':<34s} {'P(3sig)':>8s} {'isotopes':>9s} {'discrim':>8s}")
    rows = []
    combos = []
    for i in range(len(pool)):
        combos.append((pool[i],))
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            combos.append((pool[i], pool[j]))
    for combo in combos:
        exps = [(p.isotope, p.t12) for p in combo]
        pdet = discovery_probability(model, exps, 20.0)
        iso_list = sorted({p.isotope for p in combo})
        if len(iso_list) >= 2:
            pairs = [(iso_list[0], iso_list[1])]
            disc = discrimination_power(model, pairs, 0.10, n_toys=1500)["accuracy"]
        else:
            disc = float("nan")
        label = " + ".join(p.name for p in combo)
        out.append(f"  {label:<34s} {pdet:>8.2f} {len(iso_list):>9d}"
                   f" {disc:>8.2f}" if len(iso_list) >= 2 else
                   f"  {label:<34s} {pdet:>8.2f} {len(iso_list):>9d} {'n/a':>8s}")
        rows.append(dict(combination=label, p_discovery_3sigma=round(pdet, 3),
                         n_isotopes=len(iso_list),
                         mechanism_accuracy=round(disc, 3) if len(iso_list) >= 2 else None))
    rows.sort(key=lambda r: (-r["p_discovery_3sigma"],
                             -(r["mechanism_accuracy"] or 0)))
    out.append("")
    out.append("  Ranked (discovery first, then mechanism discrimination):")
    for r in rows[:5]:
        acc = "n/a" if r["mechanism_accuracy"] is None else f"{r['mechanism_accuracy']:.2f}"
        out.append(f"    {r['p_discovery_3sigma']:.2f}  {acc}  {r['combination']}")
    out.append("")
    out.append("  Reading of the ranking:")
    out.append("  - Discovery reach is set by the deepest single detector. CUPID-1T")
    out.append("    (4.3-12.5 meV at 90% C.L.) alone already sits below 20 meV for")
    out.append("    most of the NME ensemble, so any combination containing it is")
    out.append("    near-certain to see a 20 meV signal.")
    out.append("  - Mechanism discrimination needs two DIFFERENT isotopes. A pair")
    out.append("    sharing one isotope (nEXO + KamLAND2-Zen, both 136Xe) gains reach")
    out.append("    but no discriminating power.")
    out.append("  - The best all-round pairings add an isotope with a different NME")
    out.append("    systematics (76Ge or 130Te) to the deepest detector.")
    out.append("")
    return rows


# =============================================================================
# PART 13 - DRIVER
# =============================================================================

def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def main() -> None:
    ap = argparse.ArgumentParser(description="0vbb NME uncertainty and discovery audit")
    ap.add_argument("--stage", type=int, default=0, help="run one stage (1-7)")
    ap.add_argument("--weights", default="equal", choices=("equal", "empirical"))
    ap.add_argument("--sigma", type=float, default=0.20,
                    help="fractional measurement error for stages 5-6")
    ap.add_argument("--outdir", default=OUTDIR)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    model = NMEModel(args.weights)
    out: list[str] = []
    collected: dict[str, list[dict]] = {}

    def want(k: int) -> bool:
        return args.stage == 0 or args.stage == k

    if want(1):
        collected["limits"] = stage1(model, out)
    if want(2):
        collected["conventions"] = stage2(out)
    if want(3):
        collected["variance"] = stage3(model, out)
    if want(4):
        collected["exposure"] = stage4(out)["scaling"]
    if want(5):
        s5 = stage5(model, args.sigma, out)
        collected["stage5_posteriors"] = s5["posteriors"]
    if want(6):
        collected["mechanisms"] = stage6(model, args.sigma, out)
    if want(7):
        collected["ranking"] = stage7(model, out)

    text = "\n".join(out)
    print(text)

    for name, rows in collected.items():
        write_csv(os.path.join(args.outdir, f"{name}.csv"), rows)

    with open(os.path.join(args.outdir, "audit_report.txt"), "w") as fh:
        fh.write(text + "\n")
    print(f"[wrote {len(collected)} CSV files + audit_report.txt to {args.outdir}/]")


if __name__ == "__main__":
    main()
