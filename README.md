# `uglmhmm`

**Unbalanced Exponential-Family Hidden Markov Models with Terminal Exit (Reference Implementation)**

`uglmhmm` is the pure-Python (`NumPy` / `SciPy` / `pandas`) reference implementation of the **Unbalanced Generalized Linear Model–Hidden Markov Model (U-GLM-HMM)** framework introduced in:

> Özalp, M. A. (2026). *Unbalanced Exponential-Family Hidden Markov Models with Terminal Exit*. Submitted to *AStA Advances in Statistical Analysis*.

For large-scale panels (e.g., the full 40,284-policy Spanish motor insurance portfolio), see the companion Numba-accelerated and safeguarded quasi-Newton EM package **`uglmhmm_qnem`** in this repository.

---

## Key Capabilities

- **Unbalanced Longitudinal Panels ($T_i \ge 1$):** Native support for staggered entry, administrative right-censoring, single-observation entities ($T_i = 1$), exposure offsets ($o_{i,t}$), irregular inter-observation intervals ($\log \Delta_{i,t}$), and cubic B-spline covariate expansions.
- **Seven Univariate Emission Families:**
  - Count: Poisson, Negative Binomial (NB2), Binomial
  - Continuous: Gaussian, Gamma, Inverse Gaussian
  - Semi-continuous: Compound Poisson–Gamma Tweedie ($1 < p < 2$)
- **Transition Structures ($K \ge 2$):**
  - Homogeneous Markov transitions
  - Label-invariant **Diagonal-Reference (Stay-vs-Switch)** multinomial logit
  - Unrestricted **Extended (Source–Target)** multinomial logit
  - Optional autoregressive lagged-outcome terms and $\log \Delta_{i,t}$ gap terms
- **Shared-Parameter Terminal Exit:** Optional state-dependent logistic submodel for informative terminal exit (e.g., policy non-renewal, death, or transplantation).
- **Estimation & Diagnostics:**
  - Penalized log-space Expectation–Maximization (**U-EM**) with Armijo-safeguarded block M-steps and $L_2$ ridge regularization on non-intercept slopes
  - Non-anticipating (causal) one-step-ahead filtering incorporating past survival ($D_{i,s} = 0$, $s < t$)
  - Causal quantile pseudo-residuals and entity-level cluster bootstrap diagnostics

---

## Relation to `uglmhmm_qnem`

| Package | Backend | Primary Solver | Recommended Use |
| :--- | :--- | :--- | :--- |
| **`uglmhmm`** | Pure `NumPy` / `SciPy` / `pandas` | Penalized log-space **U-EM** | Reference implementation, small-to-moderate panels, didactic inspection |
| **`uglmhmm_qnem`** | `NumPy` / `SciPy` / `pandas` + optional `Numba` JIT | **U-EM**, monotone **SQUAREM**, safeguarded $1/N$-scaled **U-QNEM** | Large panels, multi-start benchmarks, entity-clustered sandwich SEs (`sandwich_se()`) |

---

## Requirements

- Python $\ge 3.9$
- `numpy`
- `scipy`
- `pandas`

Install dependencies with:

```bash
pip install numpy scipy pandas