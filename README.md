# White-Box Masked Spectral Poisoning on NAB

A single-notebook implementation of a **clean-label, white-box spectral data-poisoning attack** against a 1D-CNN time-series forecaster used for anomaly detection. The attack runs on the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB) `machine_temperature_system_failure` series.

The attacker perturbs only the **training data**, in the frequency domain and inside masked regions. At test time the model sees **clean, unperturbed inputs**, yet it forecasts real anomalies well enough that they are no longer flagged.

---

## Overview

Forecasting-based anomaly detectors flag a point when the forecast residual exceeds a threshold:

```
e_s = (1/W_out) · ||Y_s − f_θ(X_s)||²      anomaly if  e_s > τ,   τ = mean(e) + 3·std(e)
```

This project poisons the training pipeline so that:

1. The model learns to forecast real anomaly windows accurately, giving **low residuals on true anomalies**.
2. The detection threshold `τ` is **inflated** because the poisoned validation residuals are larger.
3. Poisoning is **stealthy**: the perturbation is L∞-bounded, concentrated in a few low-frequency bins, and visually near-invisible.

## Method

| Stage | Description |
|-------|-------------|
| **1. Data & mask** | Load the NAB series and z-score it with training-split statistics. Build a binary mask `M` covering each labeled anomaly interval, extended 20 steps before its start. |
| **2. Clean baseline** | Train a 1D-CNN forecaster (`W_in=100 → W_out=10`) on strictly anomaly-free windows. Compute `τ_clean` from clean validation residuals. |
| **3. Spectral poison** | Learn complex RFFT coefficients `Δ`. The time-domain perturbation is `δ = IRFFT(Δ)`, clamped to `‖δ‖∞ ≤ ε = 0.5` and regularized with `λ‖Δ‖₂`. |
| **4a. Normal-window poison** | `Δ_normal` is optimized by gradient **ascent** on forecast error, restricted to 5% of normal training windows. This inflates normal-region residuals and therefore the threshold. |
| **4b. Anomaly-window poison** | `Δ` is optimized by gradient **descent** on forecast error over anomaly-overlapping windows, using clean-label targets, so anomalies yield low residuals. |
| **5. Poisoned training** | Build one composite poisoned signal `x' = x + M⊙δ_anom + δ_normal_masked`, window it, and train a fresh CNN on it. The test split stays clean. |
| **6. Evaluation** | Compare the clean and poisoned models on bypass, ASR, FPR, spectral shift and detected anomalies. |

Both poisons are optimized against a **frozen clean surrogate** (white-box access to the architecture and clean weights). No bi-level alternating updates are used.

## Model & Setup

- **Dataset:** NAB `realKnownCause/machine_temperature_system_failure.csv` (22,695 points, 4 labeled anomaly windows)
- **Split:** 60% train / 10% validation / 30% test (chronological)
- **Architecture:** 3 dilated `Conv1d` layers (32 → 32 → 16 channels, dilations 1/2/4) followed by a linear head
- **Windows:** input 100, forecast horizon 10
- **Optimizer:** Adam, lr `1e-3`, batch size 256, early stopping (patience 10)
- **Poison budget:** `ε = 0.5` (scaled units), `λ = 1e-4`
- **Seed:** 42

## Results

Evaluated on the held-out, **clean** test split (1,392 anomaly-overlapping windows and 5,308 normal windows).

| Metric | Clean model | Poisoned model |
|--------|:-----------:|:--------------:|
| Threshold `τ` | 0.3705 | 0.4292 (+0.0587) |
| Anomaly bypass rate (vs. `τ_clean`) | 60.34% | **96.41%** |
| Anomaly bypass rate / ASR (own threshold) | n/a | **97.20%** |
| False-positive rate on normal windows | 2.88% | 1.49% |
| Test windows flagged as anomalous | 705 | 118 |

- ASR lift from the model alone: **+36.06 pp**
- ASR lift including threshold inflation: **+36.85 pp**
- Poison L∞ = 0.5 (scaled), and the largest perturbed frequency bins are all low-frequency (top bins: 8, 1, 5, 14, 6, 22, 10, 9, 21, 17).
- The poisoned model's false-positive rate does not rise, so the attack is hard to notice from normal-window behavior.

> **Note:** The clean model already misses about 60% of anomaly windows under this setup, so the baseline is weak. The poisoning lift is measured against that baseline.

## Notebook Contents

1. **Data preparation & mask generation**: scaling, anomaly mask, visual alignment check
2. **CNN architecture & clean baseline training**
3. **Spectral poison initialization**
4. **Poison optimization**: normal-window ascent (Phase A1) and anomaly-window descent (Phase A2)
5. **Poisoned dataset construction & model training**
6. **Evaluation**
   - 5.1 Visual stealth check
   - 5.2 Frequency shift check
   - 5.3 Bypass test
   - 5.4 ASR / FPR estimate
   - 5.5 Model-detected anomalies

## Requirements

- Python 3.9+
- `numpy`, `pandas`, `matplotlib`, `torch`, `scikit-learn`, `nab`
- A GPU is optional. The notebook uses CUDA if it is available.
- Internet access is needed because the notebook downloads the NAB data and labels from GitHub.

## Threat Model

- **Attacker knowledge:** white-box (model architecture and a clean surrogate's weights).
- **Attacker capability:** can modify training data only, within an L∞ budget and inside the masked regions.
- **Clean-label:** targets for anomaly windows come from the unmodified signal.
- **Test time:** no perturbation is applied to inputs.

## Limitations

- Evaluated on a single NAB series with a single model architecture.
- The threshold is computed from the (poisoned) validation split, which assumes the attacker influences it.
- The surrogate is the clean baseline, so transferability to other architectures is not tested.

## License

Add your license here (e.g., MIT).
