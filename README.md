# Redes cuánticas de activos para predicción financiera

> Quantum Network Analysis (QNA) and Quantum Reservoir Computing (QRC) for systemic-event prediction on NASDAQ-100 financial time series.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Abstract

This repository implements a four-phase pipeline that applies quantum information theory to financial time series prediction. We construct a **quantum network of assets** from the NASDAQ-100 universe and derive two novel signals — the *Entanglement-like Richness Index* (ERI) and the *Quantum Early Warning Signal* (QEWS) — that anticipate systemic market events by several trading days. These signals feed both a classical Next-Generation Reservoir Computer (NG-RC) and a Quantum Reservoir Computer (QRC), forming an end-to-end pipeline for binary event classification. An ablation study with bootstrap confidence intervals and paired permutation tests confirms that QNA features provide statistically significant lift over classical technical indicators.

---

## Pipeline

```
Phase 0 — Data & Quantum States
  NASDAQ-100 adjusted close / volume (94 tickers, 2015–2026)
  → per-asset quantum state |ψᵢ(t)⟩ = [rᵢ, σᵢ, vᵢ, Δvᵢ] / ‖·‖

Phase 1 — QNA Signal Validation
  density matrix  ρ(t) = (1/N) Σ |ψᵢ(t)⟩⟨ψᵢ(t)|
  → ERI(t)  = 1 − Tr(ρ²)         (purity-based richness)
  → QEWS(t) = (ERI − μ) / σ      (z-scored early warning)
  checkpoints: stationarity, anticipation, cross-correlation with volatility

Phase 2 — Feature Engineering & Selection
  Group A: price & volume indicators     (9 features)
  Group B: network correlation features  (4 features)
  Group C: structural entropy            (3 features)
  Group D: QNA signals (ERI, QEWS, ρ eigenvalues) (7 features)
  Group F: RQA on returns / QEWS         (8 features)
  → Spearman-rank selection → 31 candidate features

Phase 3 — NG-RC Baseline
  Nonlinear Vector AutoRegression (NVAR) with ridge readout
  regression targets:    S = 1, 5, 20-day ahead returns
  classification target: event onset within lead window [lead_min, lead_max]
  threshold calibration: F1-optimal on validation set

Phase 4 — QRC Classification
  Ising Hamiltonian reservoir  H = Σᵢ<ⱼ Jᵢⱼ XᵢXⱼ + v Σᵢ Zᵢ
  evolution operator           U(τ) = exp(−i H τ),   n = 8 qubits
  readout observables:         ⟨Zᵢ⟩ and ⟨ZᵢZⱼ⟩  (n + C(n,2) per step)
  τ-grid search, feature subset via quadratic proxy + cross-validation
```

---

## Installation

```bash
git clone https://github.com/mpg133/Redes-cu-nticas-de-activos-para-predicci-n-financiera.git
cd Redes-cu-nticas-de-activos-para-predicci-n-financiera
pip install -r requirements.txt
```

**Requires Python ≥ 3.11** and internet access for the initial data download.

---

## Quick Start

```bash
# Download NASDAQ-100 data and run the full pipeline (phases 0–4)
python main.py

# Skip interactive plots (useful on headless servers)
python main.py --no-plots

# Use cached phases 0–2 output (re-run phases 3–4 only)
python main.py --cache

# Use cached phases 0–3.5 output (re-run phase 4 only)
python main.py --cache3

# Run ablation study: QNA vs. Classical features
python ablation.py

# Run scikit-learn ML baselines for comparison
python run_ml_baselines.py

# Analyse QRC sensitivity to evolution time τ
python run_tau_sensitivity.py
```

Key outputs written to `results/`:

| File | Content |
|------|---------|
| `signals.parquet` | ERI, QEWS, event mask (daily, all tickers) |
| `phase3_summary.json` | NG-RC regression and classification metrics |
| `phase4_summary.json` | QRC classification metrics |
| `ablation_summary.json` | AUC bootstrap CIs, permutation p-values |
| `ml_baselines_summary.json` | LR / SVM / RF / GB benchmark results |
| `feature_spearman.csv` | Spearman-rank importance (train set) |

---

## Project Structure

```
qrc_qna/
├── config.py                  # Global constants (windows, thresholds, RNG seed)
├── main.py                    # Pipeline orchestrator (phases 0–4, caching)
├── ablation.py                # Ablation study: QNA vs. Classical features
├── run_ml_baselines.py        # Scikit-learn baselines
├── run_tau_sensitivity.py     # QRC τ sensitivity analysis
├── plot_figures_theory.py     # Theoretical visualisations
├── plot_figures_development.py
├── plot_spearman_compact.py
├── plot_threshold_sensitivity.py
├── visualize_qrc_circuit.py   # QRC Hamiltonian & circuit diagrams
│
├── data/
│   └── download_data.py       # NASDAQ-100 acquisition via yfinance (cached to Parquet)
│
├── models/
│   ├── qrc.py                 # Quantum Reservoir Computer (Ising Hamiltonian, 8 qubits)
│   ├── ngrc.py                # Next-Generation RC / NVAR (Gauthier et al. 2021)
│   └── baselines.py           # Naïve, MA(5), base-rate predictors
│
├── qna/
│   └── qna.py                 # ρ(t) density matrix, ERI, QEWS, event detection
│
├── preprocessing/
│   ├── features.py            # Quantum state construction |ψᵢ(t)⟩
│   ├── feature_selection.py
│   ├── feature_matrix.py
│   ├── group_a.py             # Price & volume features
│   ├── group_b.py             # Network correlation features
│   ├── group_c.py             # Structural entropy features
│   ├── group_d.py             # QNA signals
│   └── group_f.py             # Recurrence Quantification Analysis features
│
├── events/
│   └── catalog.py             # Event clustering, labeling, direction prediction
│
├── phases/
│   ├── phase0.py              # Data integrity, quantum states, event catalog
│   ├── phase1.py              # QNA/QEWS signal validation  (CP1.1–CP1.6)
│   ├── phase2.py              # Feature engineering & selection (CP2.1–CP2.12)
│   ├── phase3.py              # NG-RC baseline + classification (CP3.1–CP3.12)
│   ├── phase35.py             # Model diagnostics
│   └── phase4.py              # QRC training & evaluation (CP4.0–CP4.7)
│
└── validation/
    ├── feature_validation.py
    ├── ngrc_checks.py
    ├── ngrc_classification.py
    ├── ngrc_regression.py
    ├── ngrc_validation.py
    └── qews_validation.py
```

---

## Key Results

Ablation study — NASDAQ-100, train 2015–2022 / test 2023–2026:

| Feature configuration | NG-RC AUC (test) |
|-----------------------|-----------------|
| Classical only (A + B + C) | 0.414 |
| QNA only (D) | 0.543 |
| QNA + RQA (D + F) | see `ablation_summary.json` |
| Full (A + B + C + D + F) | see `ablation_summary.json` |

Statistical validation: 1 000-sample bootstrap 95% CI + 1 000-permutation paired test.

---

## References

- Gong, Sharma, Medda (2025). *Quantum Network of Assets for Systemic Risk Detection.*
- Gauthier, Bollt, Griffith, Barbosa (2021). *Next generation reservoir computing.* Nature Communications 12, 5564.
- Li, Mukhopadhyay, Bayat, Habibnia (2026). *Quantum reservoir computing for financial forecasting.*
- Almog & Shmueli (2019). *Structural entropy: Monitoring correlation-based networks over time with application to the U.S. stock market.* PLOS ONE.

---

## Citation

```bibtex
@thesis{perezgimenez2026qrcqna,
  title   = {Redes cuánticas de activos para predicción financiera},
  author  = {Pérez Giménez, Miguel},
  school  = {Universidad de Alicante},
  year    = {2026},
  type    = {Trabajo de Fin de Grado},
  advisor = {Mora Mora, Higinio}
}
```

---

## License

MIT License — see [LICENSE](LICENSE).
