# Column-LM Lifting for Conserved Chemical Reaction Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24925360.svg)](https://doi.org/10.5281/zenodo.24925360)

**Companion Software, CLI Tool, Reproducibility Suite, and Manuscript Source (v2.1.1)**

This repository accompanies the manuscript:

> **Weida Liu**, *"Column-LM Lifting for Conserved Chemical Reaction Networks: Buffering Lattices, Structural Sensitivity, and Flux Adaptation"* (`paper/main.pdf`, `paper/main.tex`).
> Correspondence: `liuweid95@gmail.com` · Zenodo Concept DOI: [`10.5281/zenodo.24925360`](https://doi.org/10.5281/zenodo.24925360)

It provides:
1. A standalone **command-line SBML analyzer** (`lm_ccf_cli.py`) implementing Algorithm 1 (universal column-LM lifting $\mathbf{L}_{\mathrm{univ}}(N)$ and Combinatorial Canonical Form) for SBML L2/L3 chemical reaction networks with linear conservation laws ($d = m - \operatorname{rank} S \ge 0$), offering:
   - Strict entry-point rejection of unsupported SBML dynamic constructs (`rateRule`, `algebraicRule`, `event`, fractional stoichiometries);
   - Exact-$\mathbb{Q}$ $\operatorname{rank}_{\mathbb{Q}}(S)$ fail-closed guard against dual-prime rank collisions;
   - Independent exact-$\mathbb{Q}$ verification of output-completeness (OC) and $\lambda_{\mathbb{Q}}(M'_{\mathrm{wit}}, E'_{\mathrm{wit}}) < 0$ for singularity certificates;
   - Explicit machine-readable certification metadata (`arithmetic_mode`, `exact_Q_rank_S_verified`, `certified_over_Q`) in JSON output, plus full exact-$\mathbb{Q}$ execution via `--exact-q`.
2. A **3-tier computational corroboration suite** (`p1_gold_verification.py`, `verify_019_exact_witnesses.py`, `sprint2_biomedical_atlas.py`, `sprint1_adversarial_audit.py`, `tests/test_cli_regression.py`) covering:
   - Minimal regression suite `R1`–`R5` and CLI fail-closed / dual-prime-collision regression suite (`tests/test_cli_regression.py`);
   - $2{,}359$-network adversarial stress audit (`seed=2026120618`, $1{,}912$ regular + $447$ singular, $0$ failures across $12$ invariant checks);
   - $12$-pathway curated BioModels signaling atlas with exact-$\mathbb{Q}$ LP/Farkas positive-flux feasibility certification (`biomodels/`);
   - Dual-prime ($\mathbb{F}_{p_1}\times\mathbb{F}_{p_2}$) and shared-basis four-matrix comparison against a Python/LAPACK reimplementation of the core dense-inversion step of `RPAFinder` (Hirono–Gupta–Khammash, *PRX Life* **3**, 013017, 2025, App. A4; distinct from the original Mathematica package);
   - Deterministic exact-$\mathbb{Q}$ specialization nonzero witnesses (`verify_019_exact_witnesses.py`) for all $14$ threshold-dependent false zeros at $\mathrm{tol}=10^{-9}$ on `BIOMD0000000019*` (`seed=20261206`, exact modular residues identical across ARM64 and x86\_64);
   - Strict SBML ODE steady-state verification with pre-specified CCF zero sets and SPD flux-preconditioned Newton polishing on Wnt/$\beta$-catenin (`BIOMD0000000658`, frozen autonomous $W(40)=1$) and PI3K/AKT/mTORC2 (`BIOMD0000000581`, unmodified parameters), plus a Layer-3 finite-horizon diagnostic on PD-1/TCR (`BIOMD0000000724`).
3. Complete LaTeX manuscript sources (`paper/`), vector figure generator (`paper/generate_figures.py`), full proof dossier (`docs/PROOFS_P0.md`), and cryptographic integrity manifest (`SHA256SUMS.txt`).

---

## Quick Start

### 1. Environment Setup (Python $\ge 3.11$)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: editable package install providing the `lm-ccf` command
pip install -e .
```

Or directly with [`uv`](https://docs.astral.sh/uv/):

```bash
uv run --with-requirements requirements.txt python lm_ccf_cli.py biomodels/BIOMD0000000658.xml
```

### 2. Run Algorithm 1 on Any Supported SBML L2/L3 Pathway

```bash
# Fast dual-prime candidate mode with exact-Q rank(S) guard (Wnt/beta-catenin, d=4)
python lm_ccf_cli.py biomodels/BIOMD0000000658.xml

# Full exact-Q deterministic certification (`certified_over_Q = true`)
python lm_ccf_cli.py biomodels/BIOMD0000000658.xml --exact-q --json wnt_exact_q.json

# Diagnose structural singularity (Theorem 7 exact-Q certified OC & lambda_Q = -3 < 0)
python lm_ccf_cli.py biomodels/BIOMD0000000019.xml

# Prune the certified waste sinks (x13, x86, x87) and export JSON
python lm_ccf_cli.py biomodels/BIOMD0000000019.xml \
  --exclude-species x13,x86,x87 \
  --json biomd019_pruned_ccf.json
```

Supported SBML subset: standard reaction-network models with integer stoichiometries and optional `<assignmentRule>` / `<listOfModifiers>` dependencies. SBML L2 default `reversible="true"` is split into forward/reverse steps via a MathML binary-subtraction heuristic. Unsupported dynamic constructs (`rateRule`, `algebraicRule`, `event`, fractional stoichiometries) are explicitly rejected by both the structural CLI and the strict ODE compiler.

---

## Reproducing All Paper Results

```bash
# 1. Verify cryptographic integrity of all bundled files
shasum -a 256 -c SHA256SUMS.txt   # Linux: sha256sum -c SHA256SUMS.txt

# 2. CLI fail-closed & dual-prime collision regression tests
python tests/test_cli_regression.py

# 3. Tier-1/2/3 gold-standard verification suite (R1-R5, 8 BioModels benchmarks,
#    dual-prime P1xP2 4/4 RPAFinder core check, exact-Q LP/Farkas, strict SBML ODEs)
python p1_gold_verification.py

# 4. Deterministic exact-Q -> F_p2 & F_p1 nonzero witnesses for all 14 false zeros
#    on BIOMD0000000019* (reproduces Appendix A, Table 6 modular residues digit-for-digit)
python verify_019_exact_witnesses.py

# 5. Complete 12-pathway curated BioModels signaling atlas (Table 3)
python sprint2_biomedical_atlas.py

# 6. 2,359-network adversarial stress suite (seed=2026120618, 12 invariant assertions)
python sprint1_adversarial_audit.py

# 7. Regenerate Figure 4 vector PDF/PNG from live BioModels computations (requires matplotlib)
python paper/generate_figures.py
```

---

## Repository Layout

| Path | Description |
|---|---|
| `lm_ccf_cli.py` | Standalone CLI running Algorithm 1 (fail-closed dual-prime mode + `--exact-q` mode + exact-$\mathbb{Q}$ LP/Farkas) |
| `tests/` | CLI fail-closed regression suite (`test_cli_regression.py`, `dual_prime_collision.xml`, `unsupported_event.xml`) |
| `p1_gold_verification.py` | 3-tier verification suite (`R1`–`R5`, dual-prime 4-matrix `RPAFinder` core comparison, Tier-3 ODEs) |
| `verify_019_exact_witnesses.py` | Exact-$\mathbb{Q}$ specialization mod-$p_2$/$p_1$ witness verifier for all 14 `BIOMD0000000019*` false zeros |
| `sprint2_biomedical_atlas.py` | Fast universal LM-CCF engine, SBML L2/L3 parser, and 12-pathway BioModels atlas runner |
| `sprint1_adversarial_audit.py` | 2,359-network adversarial generator (`seed=2026120618`) and 12-invariant audit |
| `verify_universal_lm.py` | Exact SymPy/$\mathbb{Q}$ verification of Theorems 1–6 and brute-force Birkhoff poset comparison |
| `probe_conserved_ccf.py` | Reference exploratory conserved-CCF script |
| `sprint2_hero_deepdive.py` | Detailed block-level inspection for hero BioModels pathways |
| `inspect_sbml_audit.py` | SBML semantic-tag audit utility |
| `biomodels/` | 12 curated BioModels SBML XML files (`BIOMD0000000009` through `BIOMD0000000724`) |
| `docs/PROOFS_P0.md` | Standalone self-contained proof dossier for Theorems 1–7, Lemmas, and Proposition 5.5 |
| `paper/` | Manuscript v2.1 (`main.tex`, `references.bib`, `generate_figures.py`, `fig_empirical_validation.pdf`, `main.pdf`) |
| `SHA256SUMS.txt` | SHA-256 checksums for every content file in this release |

---

## Scope, Precision & Attribution Notes

- **Dual-prime candidate mode vs. exact $\mathbb{Q}$ certification:** Algorithm 1 is exact and deterministic over $\mathbb{Q}$ (available via `lm_ccf_cli.py --exact-q`). By default, `lm_ccf_cli.py` verifies exact $\operatorname{rank}_{\mathbb{Q}}(S)$ (failing closed on prime-rank collisions such as `tests/dual_prime_collision.xml`) and cross-checks over two $30$-bit primes ($p_1 = 10^9+7, p_2 = 10^9+9$), labeling regular outputs honestly as `modular_dual_prime_candidate` (`certified_over_Q: false`). Any singularity witness reported by the CLI is independently verified over $\mathbb{Q}$ (output-completeness and $\lambda_{\mathbb{Q}} < 0$).
- **`RPAFinder` baseline:** The baseline in `p1_gold_verification.py` is a Python/LAPACK reimplementation of the core dense-inversion routine described in Hirono, Gupta, and Khammash (*PRX Life* **3**, 013017, 2025, Appendix A4), not the original Wolfram Mathematica package.
- **Note on Computational and Drafting Assistance:** AI-assisted drafting, software-engineering, and independent cross-checking tools—specifically Gemini, GPT 6.2 sol, Muse (Muse Spark 1.3), and Grok Bot (Grok 4.7)—were used during manuscript preparation, code development, and computational verification. The author reviewed and approved all mathematical proofs, code, and computational outputs and takes full responsibility for this release.

## License & Third-Party Data Attribution

- **Original code, scripts, and documentation:** MIT License — see [`LICENSE`](LICENSE).
- **Curated SBML pathway files (`biomodels/*.xml`):** Retrieved verbatim from the public EMBL-EBI BioModels repository (distributed under CC0 1.0 Public Domain Dedication by BioModels, retaining their original literature citations listed in `paper/references.bib`).
- Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
