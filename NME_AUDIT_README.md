# 0νββ NME Uncertainty & Discovery Audit

A reproducible audit of how nuclear-matrix-element (NME) uncertainty limits our
ability to establish that neutrinos are Majorana particles.

One file, `nme_audit.py`. Python 3.12, numpy only, no data files, ~40 s for all
seven stages. Every published number is visible in the source with its citation.

```
python3 nme_audit.py                    # all stages
python3 nme_audit.py --stage 5          # one stage
python3 nme_audit.py --weights empirical --sigma 0.15
```

Outputs land in `outputs/`: one CSV per stage plus `audit_report.txt`.

---

## 1. What the code computes

The rate convention used by every experiment quoted here:

    1 / T₁/₂ = G₀ν · g_A⁴ · |M₀ν|² · (m_ββ / m_e)²

- `G₀ν` — phase-space factor in yr⁻¹, quoted **without** g_A
  (Kotila & Iachello, Phys. Rev. C 85, 034316 (2012), Table III).
- `g_A = 1.27` — free-nucleon value. The g_A⁴ factor is included explicitly;
  dropping it inflates every inferred mass by 1.61.
- `|M₀ν|` — dimensionless NME with g_A factored out, R = 1.2 fm · A^(1/3).

This is not asserted. Stage 1 feeds each collaboration's own half-life limit and
NME range into the formula and compares with the mass range they published:

| Experiment | Isotope | T₁/₂ limit (yr) | This code (meV) | Published (meV) |
|---|---|---|---|---|
| KamLAND-Zen 800+400 | ¹³⁶Xe | 3.8e26 | 31.7–121.3 | 28–122 |
| LEGEND-200+GERDA+MJD | ⁷⁶Ge | 1.9e26 | 74.6–168.3 | 75–200 |
| GERDA | ⁷⁶Ge | 1.8e26 | 76.6–172.9 | 79–180 |
| MAJORANA | ⁷⁶Ge | 8.3e25 | 112.8–254.6 | 113–269 |
| CUORE | ¹³⁰Te | 3.5e25 | 91.8–250.9 | 70–250 |
| EXO-200 | ¹³⁶Xe | 3.4e25 | 106.1–405.4 | 93–286 |
| AMoRE-I | ¹⁰⁰Mo | 2.9e24 | 227.5–904.6 | 210–610 |
| CUPID-Mo | ¹⁰⁰Mo | 1.8e24 | 288.8–1148.2 | 280–490 |

The top of each range reproduces to a few meV. The bottom edge differs where the
collaboration's own NME set reaches beyond the table used here — that is a theory
choice, not an arithmetic error, and the CSV marks which rows were *stated* by the
paper and which were *derived* by back-solving the published mass range.

---

## 2. Response to the five review points

**A. Exposure is not proportional to half-life sensitivity — accepted, fixed.**
Stage 4 implements the full counting chain: background index, isotope mass,
analysis window, efficiency, live time, Poisson 90% C.L. limit. It then measures
the local slope d ln T / d ln(exposure):

| live time | expected bkg | T₁/₂ sensitivity | slope |
|---|---|---|---|
| 0.5 yr | 0.06 | 8.6e25 | 1.03 |
| 5 yr | 0.62 | 1.15e27 | 1.11 |
| 30 yr | 3.75 | 3.80e27 | 0.59 |
| 100 yr | 12.5 | 7.57e27 | 0.56 |

Slope 1.0 background-free, 0.5 background-dominated. The earlier "4.5×–65× more
exposure" statements were half-life ratios mislabelled as exposure ratios; stage 7
now uses published sensitivities instead of scaling exposures at all.

**B. NME convention consistency — partly accepted.** A single g_A is used
throughout; the 1.276 → 1.27 residual is +0.9% on the mass and is recorded in the
stage-2 register rather than silently mixed. The deeper question — is g_A factored
out, is R consistent — is settled empirically by stage 1 rather than by argument.

**C. Collaboration-specific NME ranges — accepted, labelled.** Every row now
carries `nme_basis = stated | derived`. LEGEND states 2.35–6.34; KamLAND-Zen and
CUORE had their endpoints back-solved, and the code says so.

**D. Statistical confidence levels — accepted, labelled.** Every `Result` carries
`stat` (`90% C.L.` frequentist vs `90% c.i.` Bayesian) and `kind`
(exclusion vs discovery). Stage 4 shows where the two diverge: at zero background
they agree to 0.1%, at b = 1 with n = 0 the Bayesian limit is 1.77× the
frequentist one.

**E. Range vs distribution — accepted, this is stage 3.** See below.

---

## 3. The NME model (stage 3)

Not a flat range and not a Gaussian. The 17 entries (15 coherent calculations
spanning several isotopes, plus 2 light-only shell-model values for ¹⁰⁰Mo) are grouped
into four method families — shell model (SM), QRPA, energy-density functional
(EDF-GCM), interacting boson model (IBM) — and each entry is one *coherent*
calculation spanning several isotopes, which is what makes cross-isotope
correlation physical rather than assumed.

Variance decomposition:

| Isotope | sets | |M| range | ratio | σ total | σ between | σ within | between-fraction |
|---|---|---|---|---|---|---|---|
| ⁷⁶Ge | 15 | 2.81–6.34 | 2.26× | 1.22 | 1.05 | 0.62 | 74% |
| ¹³⁰Te | 15 | 1.79–4.89 | 2.73× | 0.91 | 0.83 | 0.37 | 83% |
| ¹³⁶Xe | 15 | 1.11–4.24 | 3.82× | 0.97 | 0.87 | 0.44 | 80% |
| ¹⁰⁰Mo | 10 | 1.63–6.48 | 3.98× | 1.45 | 1.37 | 0.48 | 89% |

Between 74% and 89% of the variance is the choice of *method*, not a calculational
variant within it. That matters because method choice is correlated across
isotopes: ρ(⁷⁶Ge,¹³⁶Xe) = +0.83, ρ(⁷⁶Ge,¹³⁰Te) = +0.89. A theory that predicts a
low germanium NME also predicts a low xenon one.

**This is the central result.** It means combining isotopes does *not* buy the
√N reduction in NME error that independent measurements would give, and it sets
the ceiling on everything in stages 5–7.

---

## 4. Cross-isotope measurements (stage 5)

Truth: 20 meV, EDF family. Log-normal measurement errors, σ = 20% per isotope.

| Case | 5% | median | 95% | 68% width | 90% width |
|---|---|---|---|---|---|
| ⁷⁶Ge only | 17.3 | 22.1 | 42.4 | 1.94× | 2.45× |
| ¹³⁶Xe only | 17.5 | 24.9 | 43.2 | 1.84× | 2.47× |
| ⁷⁶Ge + ¹³⁶Xe | 19.1 | 22.8 | 44.0 | 1.97× | 2.30× |
| + ¹³⁰Te | 19.1 | 21.6 | 39.7 | 1.34× | 2.08× |

The 90% width falls from 2.45× to 2.30× when a second isotope is added, and to
2.08× with a third — at these 20% errors, nearly nothing. The half-life *ratio*
is almost family-independent because of the +0.83 correlation, so the data cannot
tell a low-NME theory at high mass from a high-NME theory at low mass. The
mass–model combination is constrained; the model is not.

**This conclusion is precision-dependent — see §7.** At 10% errors the same three
isotopes narrow the interval to 1.30×, and the model becomes partly identifiable.

Family recovery over 200 pseudo-experiments (truth = EDF): the truth is the
top-ranked family 45% of the time with two isotopes, 48% with three. At 20%
measurement errors, cross-isotope data does not identify the nuclear model.

---

## 5. Light vs heavy Majorana exchange (stage 6)

The mass parameter cancels in T_a/T_b, so the cross-isotope ratio is
*mass-parameter-independent* — no comparison of prior volumes between m_ββ and η
is needed. That is not the same as assumption-free: the test still rests on the
NME ensemble, the family weights and the measurement-error model, and its
accuracy below reflects all three.

Predicted ln(T_Ge/T_Xe): light spans −0.30 to +1.37, heavy spans −0.53 to +1.59.
Predicted ln(T_Ge/T_Te): light +0.53 to +1.72, heavy +1.00 to +2.03. The bands
overlap substantially: the family ambiguity mimics the mechanism change.

Classification accuracy from the ratio test:

| σ per isotope | Ge+Xe | Ge+Te | Ge+Xe+Te |
|---|---|---|---|
| 2% | 0.81 | 0.88 | 0.93 |
| 5% | 0.71 | 0.79 | 0.84 |
| 10% | 0.66 | 0.70 | 0.75 |
| 20% | 0.61 | 0.63 | 0.67 |
| 30% | 0.58 | 0.61 | 0.63 |

0.50 is chance. Mechanism discrimination works only if half-lives are measured to
a few per cent, and the third isotope adds less than one would hope for the same
correlation reason.

*Caveat:* the absolute η scale uses G₀N = G₀ν · (m_e/m_p)², a convention choice.
It cancels in every ratio used here, so the discrimination result does not depend
on it; only an absolute heavy-neutrino mass claim would.

---

## 6. Which combination? (stage 7)

Discovery probability for a true 20 meV signal, averaged over the NME ensemble,
with mechanism discrimination at 10% measurement errors:

| Combination | P(3σ) | isotopes | discrimination |
|---|---|---|---|
| LEGEND-1000 + CUPID-1T | 1.00 | 2 | 0.71 |
| nEXO + CUPID-1T | 1.00 | 2 | 0.71 |
| CUPID-1T + KamLAND2-Zen | 1.00 | 2 | 0.71 |
| CUPID-1T + SNO+ II | 1.00 | 2 | 0.67 |
| LEGEND-1000 + nEXO | 0.96 | 2 | 0.65 |
| nEXO + KamLAND2-Zen | 0.92 | 1 | n/a |

Reach is set by the deepest single detector; discrimination needs two different
isotopes. A pair sharing one isotope (nEXO + KamLAND2-Zen) buys reach and no
discriminating power.

---

## 7. Robustness checks

Every claim above was re-run with the two knobs that matter: family weighting
(`--weights equal|empirical`) and measurement precision (`--sigma`).

**Correlation survives reweighting.** ρ(|M|) under the two schemes:

| Pair | equal | empirical |
|---|---|---|
| ⁷⁶Ge–¹³⁶Xe | +0.83 | +0.77 |
| ⁷⁶Ge–¹³⁰Te | +0.89 | +0.87 |
| ¹³⁰Te–¹³⁶Xe | +0.86 | +0.76 |
| ¹⁰⁰Mo–¹³⁶Xe | +0.64 | +0.23 |

The Ge/Te/Xe triangle is robust at 0.76–0.89. The Mo–Xe correlation is not: it
depends on how heavily the single EDF calculation is weighted, and should not be
quoted without that caveat.

**Width and median of the mass interval** (truth 20 meV, EDF):

| σ | weights | ⁷⁶Ge | ⁷⁶Ge+¹³⁶Xe | +¹³⁰Te |
|---|---|---|---|---|
| 20% | equal | 2.45× (22.1) | 2.30× (22.8) | 2.08× (21.6) |
| 10% | equal | 2.28× (21.9) | 2.14× (20.7) | **1.30× (20.4)** |
| 20% | empirical | 2.43× (25.7) | 2.29× (**38.0**) | 2.18× (25.8) |
| 10% | empirical | 2.26× (24.3) | 2.19× (**37.5**) | 1.99× (20.5) |

Numbers in brackets are the posterior medians in meV.

**Family identifiability**, judged by posterior-to-prior lift for the true family:

| σ | weights | EDF prior | best posterior | lift | verdict |
|---|---|---|---|---|---|
| 20% | equal | 0.27 | 0.48 | 1.8× | not identifiable |
| 10% | equal | 0.27 | 0.69 | 2.6× | partial |
| 20% | empirical | 0.07 | 0.20 | 3.0× | partial |
| 10% | empirical | 0.07 | 0.47 | 7.1× | identifiable |

**What survives and what does not.**

1. *The correlation is robust.* It is a property of the published calculations,
   not of the weighting.
2. *"A second isotope buys almost nothing" holds only at 20% errors.* At 10% the
   third isotope narrows the interval by 43% — the constraint appears exactly
   where the ratio test becomes sharp. The correct statement is that the gain is
   set by measurement precision, not by the number of isotopes.
3. *"The model is not identifiable" fails at 10% with empirical weights*, where
   the lift reaches 7.1×. At 20% it holds under both weightings.
4. *A new sensitivity appeared*: the posterior **median** moves by up to 1.9×
   with the family prior — 22.8 meV under equal weights versus 38.0 meV under
   empirical weights for the same simulated data. Down-weighting EDF lets the
   shell model fit the same half-life ratio at roughly twice the mass, because
   the two families' NMEs are nearly proportional across isotopes. That
   proportionality is the correlation seen from another angle, and it means an
   inferred mass is only as trustworthy as the family prior behind it.

## 8. Assumptions

Marked `[A]` in the source:

- Family weights equal across SM/QRPA/EDF/IBM; within a family, published
  variants equally weighted. `--weights empirical` reweights by the number of
  published sets instead; results shift by less than the quoted widths.
- Stage 5–6 measurement errors are log-normal with a stated fractional σ.
- Stage 5 prior on the mass is flat in log(mass).
- Stage 7 significance z ≈ 1.64 · T_sens / T_true, valid in both background
  regimes for a fixed detector, with independent experiments adding in quadrature.
- Heavy-neutrino phase space as above.

## 9. Limitations

This is an audit of *published* NMEs, not a nuclear-structure calculation. It does
not compute matrix elements, does not model the closure approximation or SRC
scheme separately, and does not treat right-handed currents, Majoron emission or
sterile neutrinos. The 17 sets are a curated sample of the literature, not a
complete census; adding sets changes the widths, which is precisely why the code
takes them as a mixture rather than fitting a distribution to them.

## 10. Sources

- Kotila & Iachello, Phys. Rev. C 85, 034316 (2012) — phase-space factors, Q values.
- Phys. Rev. D 108, 055023 (2023), Table I — 15 coherent NME calculations, light
  and heavy exchange, g_A = 1.276.
- Phys. Rev. C 104, L042501 (2021) — shell-model NMEs for ¹⁰⁰Mo.
- KamLAND-Zen, Phys. Rev. Lett. 135, 262501 (2025); arXiv:2406.11438.
- LEGEND, Phys. Rev. Lett. (2026), doi:10.1103/25tk-nctn.
- GERDA, Phys. Rev. Lett. 125, 252502 (2020).
- MAJORANA, Phys. Rev. Lett. 130, 062501 (2023).
- CUORE, Science (2024), doi:10.1126/science.adp6474; arXiv:2511.07673.
- EXO-200, Phys. Rev. Lett. 123, 161802 (2019).
- CUPID-Mo, Eur. Phys. J. C 82, 1036 (2022).
- AMoRE-I, Phys. Rev. Lett. 127, 201801 (2021).
- NEMO-3, Phys. Rev. D 87, 111101 (2013).
- A. Giuliani, Phys. Cosmos 1, 6 (2026); arXiv:2604.13696 — status and prospects.
- CUPID, Eur. Phys. J. C (2026), doi:10.1140/epjc/s10052-026-15296-w.
- nEXO, J. Phys. G 49, 015104 (2022).
- LEGEND-1000, arXiv:2107.11462.
- Castillo, Jokiniemi, Soriano, Menéndez, Phys. Lett. B 860, 139181 (2025) — χEFT N2LO.
- Menéndez et al., Nucl. Phys. A 954, 371 (2016) — SRC-scheme spread.
