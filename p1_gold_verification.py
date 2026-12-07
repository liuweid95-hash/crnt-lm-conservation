#!/usr/bin/env python3
r"""
P1 Gold-Standard 3-Tier Verification Suite (v4 — Manuscript v2 Edition).

Closes ALL Round-2 (`seq 687-696`), Round-3 (`seq 702-715`), and Manuscript-v1 referee audit items:
  1. Portable relative BDIR (`./biomodels` next to this script) + SymPy 1.12/1.13 `to_DM` compatibility fallback.
  2. R1–R5 minimal regression suite including R5 (X <-> Y) verifying Proposition 5.5 corrected sign:
       d(r_bar)/d(ell) = R A^{-1}[M, D] = -C A^{-1}[K, D] > 0, while d(r_bar)/d(k_rho) = +C A^{-1}[K, rho] * dr_rho/dk_rho.
  3. Exact Rational (Q) verification of LP/Farkas certificates:
       - Primal positive-flux support certified by exact v in Q_{>=0}^n with S*v == 0 identically;
       - Excluded reactions certified by exact Farkas y in Q^m with y^T*S >= 0 and (y^T*S)_rho > 0 identically.
  4. Full dual-prime (F_p1 x F_p2) + Prior-Art Baseline vs. Python/LAPACK reimplementation of RPAFinder core
     (Hirono-Gupta-Khammash, PRX Life 3, 013017, 2025, App. A4; not the original Mathematica package):
       - Verifies BOTH primes P1 = 10^9+7 and P2 = 10^9+9 for block partition, poset, all-D zero rows (T5, T6b),
         CCF entrywise supports (X_E, F_E), and direct modular 4-matrix supports (X_E, F_E, X_D, F_D) on shared D;
       - Entrywise asserts ALL FOUR response matrices on identical networks and shared conservation basis D;
       - Certifies all 14 BIOMD0000000019* false zeros at tol=1e-9 via exact rational specialization
         (float.as_integer_ratio() reduced mod P2 = 10^9+9 -> deterministic nonzero witnesses in Q(R));
       - Reports ill-conditioned matrices (`cond > 1e12`) honestly as numerically ill-conditioned / undetermined
         (never equating ill-conditioning with structural singularity), and notes timings are host-dependent.
  5. Cross-platform flux-normalized ODE steady-state verification (Tier 3):
       - Computes exact gross elementary flux scale F_abs_i(y*) splitting reversible `fwd - rev` into `|fwd| + |rev|`
         (diagnosing IEEE-754 float64 cancellation on fast reversible binding `v17` in Wnt, gross flux ~1.15e7);
       - Enforces 5 simultaneous assertions: (a) `sol.success`, (b) dimensionless flux-scaled residual
         `eta_flux = max_i |f_i(y*)| / max(1, F_abs_i(y*)) < 1e-12` (1.0 = model-unit reference flux),
         (c) conservation-class drift `||D(y* - y_init)||_inf / max(1, ||D y_init||_inf) < 1e-13`,
         (d) strict positivity `min(y*) > 0`, and (e) reduced nondegeneracy & linear stability
         (`min_sv(J_red) > 0`, `max_Re(eig(J_red)) < 0`);
       - Pre-specifies CCF zero set U_pred BEFORE solving perturbed ODEs.
  6. Strict SBML ODE compiler & strict integer stoichiometry checks everywhere (zero silent rounding).
  7. HERO 3 (PD-1) explicitly labeled as a Layer-3 finite-horizon modified-switch diagnostic; HERO 4 (BIOMD0000000049*)
     verifies the decoupled 2-species open-receptor ODE residual and links to exact-Q 216/216 LP certification.
"""

import hashlib
import math
import os
import platform
import random
import statistics
import time
import xml.etree.ElementTree as ET
from fractions import Fraction
from math import gcd
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import linprog, root

from sprint2_biomedical_atlas import (
    P1, P2, parse_sbml, fast_universal_lm_ccf, verify_against_direct_A_inv_mod,
    nullspace_exact_rational, nullspace_mod, invert_mod, matmul_mod, transpose
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BDIR = os.path.join(SCRIPT_DIR, "biomodels")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ==================== Exact Rational (Q) LP / Farkas Positive-Flux Certification ====================

def compute_exact_rational_positive_flux_support(S_int: List[List[int]]) -> Tuple[Set[int], List[Fraction], Dict[int, List[Fraction]]]:
    """
    Compute supp_+(ker S) = {rho : exists v in Q_{>=0}^n, S v = 0, v_rho > 0} AND verify BOTH
    primal and dual certificates EXACTLY over Q (zero floating-point trust required!).
    Returns:
      - pos_supp: exact set of reactions with strictly positive steady-state flux
      - v_cert: exact rational vector v in Q_{>=0}^n with S*v == 0 identically and supp(v) == pos_supp
      - farkas_certs: dict rho -> exact rational vector y in Q^m with y^T*S >= 0 and (y^T*S)_rho > 0 identically
    """
    S_np = np.array(S_int, dtype=float)
    m, n = S_np.shape
    S_frac = [[Fraction(x) for x in row] for row in S_int]

    # Exact rational nullspace basis of S (for exact primal projection)
    # Use sympy DomainMatrix/rref over QQ when available (SymPy >= 1.13), falling back cleanly on SymPy 1.12.
    S_sp = sp.Matrix(S_int)
    if hasattr(S_sp, "to_DM"):
        rref_dm, piv_cols = S_sp.to_DM().to_field().rref()
        rref_m = rref_dm.to_Matrix()
    else:
        rref_m, piv_cols = S_sp.rref()
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    rref_q = [[Fraction(int(rref_m[i, j].p), int(rref_m[i, j].q))
               for j in range(n)] for i in range(len(piv_cols))]

    def project_to_exact_ker(v_float: np.ndarray) -> List[Fraction]:
        """Rationalize free coordinates and solve pivot coordinates EXACTLY from S*v == 0."""
        v = [Fraction(0)] * n
        for fc in free_cols:
            val = float(v_float[fc])
            v[fc] = Fraction(0) if abs(val) < 1e-11 else Fraction(val).limit_denominator(10**6)
        for r_idx, pc in enumerate(piv_cols):
            s_val = Fraction(0)
            for fc in free_cols:
                if rref_q[r_idx][fc] != 0 and v[fc] != 0:
                    s_val -= rref_q[r_idx][fc] * v[fc]
            v[pc] = s_val
        return v

    # Batch LP to accumulate primal support vectors
    v_total = [Fraction(0)] * n
    pos_supp: Set[int] = set()
    unknown = set(range(n))
    while unknown:
        c = np.zeros(n)
        for j in unknown:
            c[j] = -1.0
        res = linprog(c, A_eq=S_np, b_eq=np.zeros(m), bounds=[(0.0, 1.0)] * n, method="highs")
        assert res.success, f"Primal LP failed: {res.message}"
        v_q = project_to_exact_ker(res.x)
        # Verify S * v_q == 0 identically and check nonnegativity
        if all(x >= 0 for x in v_q):
            found = {j for j in unknown if v_q[j] > 0}
        else:
            # Fallback: solve individually for any slightly negative numerical boundary component
            found = set()
            for j in list(unknown):
                if res.x[j] > 1e-7:
                    cj = np.zeros(n)
                    cj[j] = -1.0
                    rj = linprog(cj, A_eq=S_np, b_eq=np.zeros(m), bounds=[(0.0, 1.0)] * n, method="highs")
                    if rj.success and rj.x[j] > 1e-7:
                        vj = project_to_exact_ker(rj.x)
                        if all(x >= 0 for x in vj) and vj[j] > 0:
                            v_total = [a + b for a, b in zip(v_total, vj)]
                            found.add(j)
            if not found:
                break
            pos_supp.update(found)
            unknown -= found
            continue
        if not found:
            break
        v_total = [a + b for a, b in zip(v_total, v_q)]
        pos_supp.update(found)
        unknown -= found

    # Verify exact rational primal identity S * v_total == 0, v_total >= 0, supp(v_total) == pos_supp
    for i in range(m):
        dot = sum(S_frac[i][j] * v_total[j] for j in range(n))
        assert dot == 0, f"Exact rational primal check S*v != 0 at row {i}: {dot}"
    assert all(x >= 0 for x in v_total)
    assert {j for j in range(n) if v_total[j] > 0} == pos_supp

    # Exact rational Farkas certificates for all reactions NOT in pos_supp
    farkas_certs: Dict[int, List[Fraction]] = {}
    for rho in sorted(unknown):
        # Solve dual: y^T S >= 0, (y^T S)_rho >= 1, minimizing ||y||_1 via auxiliary variables for sparse integer y
        A_ub = -S_np.T
        b_ub = np.zeros(n)
        b_ub[rho] = -1.0
        res_d = linprog(np.zeros(m), A_ub=A_ub, b_ub=b_ub, bounds=[(-1e3, 1e3)] * m, method="highs")
        assert res_d.success, f"Farkas LP failed for rho={rho}"
        # Rationalize y and verify EXACTLY over Q
        y_q = None
        for max_den in (10, 100, 1000, 10**6):
            cand = [Fraction(0) if abs(float(x)) < 1e-11 else Fraction(float(x)).limit_denominator(max_den) for x in res_d.x]
            yS = [sum(cand[i] * S_frac[i][j] for i in range(m)) for j in range(n)]
            if all(val >= 0 for val in yS) and yS[rho] > 0:
                y_q = cand
                break
        assert y_q is not None, f"Could not rationalize exact Farkas witness for rho={rho}"
        farkas_certs[rho] = y_q

    return pos_supp, v_total, farkas_certs


# ==================== Prior-Art Baseline: Python/LAPACK Reimplementation of RPAFinder Core ====================

def compute_shared_integer_conservation_basis(S_int: List[List[int]]) -> List[List[int]]:
    """
    Compute an exact integer row-basis D_int (d x m) of ker(S^T) over Q so that LM-CCF / F_p1 / Q
    checks and the RPAFinder core reimplementation share the EXACT SAME conservation basis D.
    """
    D_vecs = nullspace_exact_rational(transpose(S_int))  # list of d vectors, each of length m (Fraction)
    D_int = []
    for vec in D_vecs:
        lcm_den = 1
        for val in vec:
            den = val.denominator
            lcm_den = lcm_den * den // gcd(lcm_den, den)
        D_int.append([int(val * lcm_den) for val in vec])
    return D_int


def compute_ccf_flux_to_reaction_matrix(res: dict, p: int = P1) -> np.ndarray:
    """
    Exact Theorem 6(1) n x n flux-to-reaction support matrix F_E_ccf directly from LM-CCF:
      F_E_ccf[sigma, rho] == True  <=>  sigma in supp((ker S)_{supp E(gamma(down(v_{b(rho)})))})
    computed over F_p using prime `p`.
    """
    m, n = res["m"], res["n"]
    S_int = res["S_int"]
    active_blocks = res["active_blocks"]
    leq = res["leq"]
    p_act = res["p_active"]
    F_E_ccf = np.zeros((n, n), dtype=bool)
    for b in range(p_act):
        Eb = active_blocks[b][1]
        if not Eb:
            continue
        E_down = sorted(e for a in range(p_act) if leq[a][b] for e in active_blocks[a][1])
        if not E_down:
            continue
        S_sub = [[S_int[i][e] for e in E_down] for i in range(m)]
        ker_sub = nullspace_mod(S_sub, p)
        supp_b = {E_down[k] for k in range(len(E_down)) if any(ker_sub[k])}
        for rho in Eb:
            for sigma in supp_b:
                F_E_ccf[sigma, rho] = True
    return F_E_ccf


def verify_exact_rational_specialization_witnesses(
    S_int: List[List[int]],
    R_pat: List[List[int]],
    D_int: List[List[int]],
    pairs: List[Tuple[int, int]],
    seed: int = 20261206,
    p: int = P2,
) -> Dict[Tuple[int, int], int]:
    """
    Deterministic nonzero certification for candidate (sigma, rho) entries of F_E = C A^{-1}[K, E]
    at the EXACT rational specialization obtained by converting every nonzero float64 entry of the
    `seed`-sampled reactivity matrix R via `float.as_integer_ratio()`.

    Because F_E = I_n - R X_E is invariant under basis changes of C = ker(S) and D = ker(S^T),
    reducing the exact rational matrix A_Q = [[R_Q, C_Q], [D_int, 0]] modulo prime `p` (after
    verifying all denominators and det(A_Q) are invertible mod `p`) yields canonical residues
    F_E(R_Q) mod p. Any nonzero residue proves deterministically that F_{E, sigma, rho}(R_Q) != 0
    in Q, and hence the generic rational function F_{E, sigma, rho}(R) is not identically zero.
    """
    m = len(S_int)
    n = len(S_int[0])
    d = len(D_int)
    C_vecs = nullspace_exact_rational(S_int)  # list of K vectors of length n (Fraction)
    K = len(C_vecs)
    N_A = n + d
    assert m + K == N_A

    # Exact cross-platform IEEE-754 float64 sample (two-step `0.5 + 4.5 * float(rng.random())` avoids
    # hardware-FMA 1-ULP drift between ARM64 and x86_64 in C `rng.uniform`, matching run_rpafinder_baseline).
    rng = np.random.default_rng(seed)
    A_mod = [[0] * N_A for _ in range(N_A)]
    for rho in range(n):
        for j in R_pat[rho]:
            val = 0.5 + 4.5 * float(rng.random())
            num, den = val.as_integer_ratio()
            assert den % p != 0, f"Denominator divisible by prime p={p}"
            A_mod[rho][j] = (num % p) * pow(den % p, p - 2, p) % p
        for k in range(K):
            frac = C_vecs[k][rho]
            assert frac.denominator % p != 0, f"Cycle-basis denominator divisible by prime p={p}"
            A_mod[rho][m + k] = (frac.numerator % p) * pow(frac.denominator % p, p - 2, p) % p
    for alpha in range(d):
        for j in range(m):
            A_mod[n + alpha][j] = D_int[alpha][j] % p

    A_inv_mod = invert_mod(A_mod, p)
    assert A_inv_mod is not None, f"Exact rational specialization matrix A_Q is singular mod p={p}"

    C_mod = [
        [(C_vecs[k][rho].numerator % p) * pow(C_vecs[k][rho].denominator % p, p - 2, p) % p for k in range(K)]
        for rho in range(n)
    ]
    F_E_mod = matmul_mod(C_mod, [A_inv_mod[m + k][:n] for k in range(K)], p) if K > 0 else [[0] * n for _ in range(n)]
    witnesses: Dict[Tuple[int, int], int] = {}
    for sigma, rho in pairs:
        res_mod = F_E_mod[sigma][rho]
        assert res_mod != 0, f"Exact rational witness unexpectedly zero mod p={p} at ({sigma}, {rho})"
        witnesses[(sigma, rho)] = res_mod
    return witnesses


def compute_direct_mod_four_matrices(res: dict, R_pat: List[List[int]], D_int: List[List[int]], p: int = P1):
    """
    Direct 2-seed modular inversion of A = [[R, C], [D, 0]] over F_p using the shared conservation
    basis D_int, returning all four nonzero support patterns:
      - X_E_nz (m x n), F_E_nz (n x n), X_D_nz (m x d), F_D_nz (n x d).
    """
    m, n, d, K = res["m"], res["n"], res["d"], res["K"]
    assert len(D_int) == d
    C = res["C"]
    N_A = n + d
    X_E_nz = np.zeros((m, n), dtype=bool)
    F_E_nz = np.zeros((n, n), dtype=bool)
    X_D_nz = np.zeros((m, d), dtype=bool)
    F_D_nz = np.zeros((n, d), dtype=bool)
    for seed in range(2):
        rng = random.Random(314159 + seed * 997)
        A = [[0] * N_A for _ in range(N_A)]
        for rho in range(n):
            for j in R_pat[rho]:
                A[rho][j] = rng.randint(2, p - 2)
            for k in range(K):
                A[rho][m + k] = C[rho][k]
        for alpha in range(d):
            for j in range(m):
                A[n + alpha][j] = D_int[alpha][j] % p
        A_inv = invert_mod(A, p)
        assert A_inv is not None
        for j in range(m):
            for rho in range(n):
                if A_inv[j][rho] != 0:
                    X_E_nz[j, rho] = True
            for alpha in range(d):
                if A_inv[j][n + alpha] != 0:
                    X_D_nz[j, alpha] = True
        if K > 0:
            F_E_mod = matmul_mod(C, [A_inv[m + k][:n] for k in range(K)], p)
            for sigma in range(n):
                for rho in range(n):
                    if F_E_mod[sigma][rho] != 0:
                        F_E_nz[sigma, rho] = True
            if d > 0:
                F_D_mod = matmul_mod(C, [A_inv[m + k][n:n + d] for k in range(K)], p)
                for sigma in range(n):
                    for alpha in range(d):
                        if F_D_mod[sigma][alpha] != 0:
                            F_D_nz[sigma, alpha] = True
    return X_E_nz, F_E_nz, X_D_nz, F_D_nz


def run_rpafinder_baseline(
    S_int: List[List[int]],
    R_pat: List[List[int]],
    seed: int = 20261206,
    tol: float = 1e-12,
    D_override: Optional[np.ndarray] = None,
):
    """
    Python/LAPACK O(N^3) reimplementation of RPAFinder's core numerical sensitivity routine
    (Hirono, Gupta, Khammash, PRX Life 3, 013017, 2025, Appendix A4; distinct from the original
    Mathematica RPAFinder package):
      1. Build cycle basis C (ker S) and conservation basis D (ker S^T, or shared `D_override`);
      2. Sample a random numerical reactivity matrix R respecting sparsity R_pat;
      3. Invert A = [[R, C], [D, 0]] in dense float64 (O((n+d)^3));
      4. Read ALL FOUR response matrices: X_E = A^{-1}[M, E], F_E = C A^{-1}[K, E],
         X_D = A^{-1}[M, D], F_D = -C A^{-1}[K, D] via numerical zero threshold `tol`.
    Note: When `cond(A) > 1e12` or non-finite, status is reported honestly as numerically
    ill-conditioned / undetermined (never equated with structural singularity).
    """
    m = len(S_int)
    n = len(S_int[0])
    S_np = np.array(S_int, dtype=float)
    from scipy.linalg import null_space
    # Fast C/LAPACK SVD nullspaces (fairest possible O(N^3) numerical baseline for RPAFinder core)
    C_np = null_space(S_np)
    if D_override is not None:
        D_np = np.array(D_override, dtype=float)
    else:
        D_np = null_space(S_np.T).T
    K = C_np.shape[1]
    d = D_np.shape[0]

    rng = np.random.default_rng(seed)
    N_A = n + d
    A = np.zeros((N_A, N_A), dtype=float)
    for rho in range(n):
        for j in R_pat[rho]:
            # Two-step Python float arithmetic ensures bit-exact cross-architecture reproducibility (ARM64 vs x86_64)
            A[rho, j] = 0.5 + 4.5 * float(rng.random())
    if K > 0:
        A[:n, m:] = C_np
    if d > 0:
        A[n:, :m] = D_np

    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > 1e12:
        return {"well_conditioned": False, "cond": float(cond)}

    A_inv = np.linalg.inv(A)
    X_E = A_inv[:m, :n]
    X_D = A_inv[:m, n:]
    F_E = C_np @ A_inv[m:, :n] if K > 0 else np.zeros((n, n))
    F_D = -C_np @ A_inv[m:, n:] if K > 0 else np.zeros((n, d))

    X_E_nz = (np.abs(X_E) > tol)
    F_E_nz = (np.abs(F_E) > tol)
    X_D_nz = (np.abs(X_D) > tol)
    F_D_nz = (np.abs(F_D) > tol)
    sACR_sp = sorted([j for j in range(m) if d == 0 or np.max(np.abs(X_D[j, :])) <= tol])
    global_flux = {rho for rho in range(n) if K > 0 and np.max(np.abs(C_np[rho, :])) > 1e-12}
    flux_sACR = sorted([rho for rho in global_flux if d == 0 or np.max(np.abs(F_D[rho, :])) <= tol])
    return {
        "well_conditioned": True,
        "cond": float(cond),
        "X_E": X_E,
        "F_E": F_E,
        "X_D": X_D,
        "F_D": F_D,
        "X_E_nz": X_E_nz,
        "F_E_nz": F_E_nz,
        "X_D_nz": X_D_nz,
        "F_D_nz": F_D_nz,
        "sACR_species": sACR_sp,
        "flux_sACR_active": flux_sACR,
    }


# ==================== Fixed-Seed Exact Rational (Q) Check ====================

def verify_fixed_seed_rational_Q(
    res: dict,
    R_pat: List[List[int]],
    n_trials: int = 2,
    D_int: Optional[List[List[int]]] = None,
) -> bool:
    """
    2-seed exact rational (Q) inversion check of A = [[R, C], [D, 0]] at fixed integer specializations
    (probabilistic Schwartz-Zippel verification over Q; NOT a universal symbolic proof).
    Verifies ALL FOUR response matrices: X_E (T4), F_E (T6a), X_D (T5), F_D (T6b).
    """
    m, n, d, K = res["m"], res["n"], res["d"], res["K"]
    S_sp = sp.Matrix(res["S_int"])
    ns_C = S_sp.nullspace()
    assert len(ns_C) == K
    C_sp = sp.Matrix.hstack(*ns_C) if K > 0 else sp.zeros(n, 0)
    if D_int is not None:
        assert len(D_int) == d
        D_sp = sp.Matrix(D_int) if d > 0 else sp.zeros(0, m)
    else:
        ns_D = S_sp.T.nullspace()
        assert len(ns_D) == d
        D_sp = sp.Matrix.vstack(*[v.T for v in ns_D]) if d > 0 else sp.zeros(0, m)

    invs = []
    for t in range(n_trials):
        rng = np.random.default_rng(20261206 + 991 * t)
        R_sp = sp.zeros(n, m)
        for rho in range(n):
            for j in R_pat[rho]:
                R_sp[rho, j] = int(rng.integers(3, 97))
        A_sp = sp.Matrix.vstack(
            sp.Matrix.hstack(R_sp, C_sp),
            sp.Matrix.hstack(D_sp, sp.zeros(d, K))
        )
        if not res["regular"]:
            assert A_sp.det() == 0
            return True
        # Use fast DomainMatrix(QQ) inversion on SymPy >= 1.13, clean fallback on SymPy 1.12
        A_inv = A_sp.to_DM().to_field().inv().to_Matrix() if hasattr(A_sp, "to_DM") else A_sp.inv()
        invs.append(A_inv)

    active_blocks = res["active_blocks"]
    leq = res["leq"]
    sp_blk = {j: a for a, (Ma, _) in enumerate(active_blocks) for j in Ma}
    rx_blk = {rho: a for a, (_, Ea) in enumerate(active_blocks) for rho in Ea}

    for j in range(m):
        for rho in range(n):
            nz = any(M[j, rho] != 0 for M in invs)
            assert nz == leq[sp_blk[j]][rx_blk[rho]]

    # Theorem 6a: exact-Q verification of full n x n F_E = C A^{-1}[K, E]
    F_E_ccf = compute_ccf_flux_to_reaction_matrix(res)
    if K > 0:
        F_E_list = [C_sp * M[m:m + K, :n] for M in invs]
        for sigma in range(n):
            for rho in range(n):
                nz = any(F[sigma, rho] != 0 for F in F_E_list)
                assert nz == bool(F_E_ccf[sigma, rho])

    actual_sACR = sorted([j for j in range(m) if all(M[j, n + a] == 0 for M in invs for a in range(d))])
    assert actual_sACR == res["sACR_species"]

    if K > 0 and d > 0:
        F_D_list = [-C_sp * M[m:m + K, n:n + d] for M in invs]
        actual_flux_sACR = sorted([
            rho for rho in res["global_flux_supp"]
            if all(F[rho, a] == 0 for F in F_D_list for a in range(d))
        ])
        assert actual_flux_sACR == res["flux_sACR_active"]
    return True


# ==================== Part 1: Mandatory Minimal Regression & Boundary Suite (R1 - R5) ====================

def run_regression_suite():
    print("=" * 88)
    print("PART 1: MANDATORY MINIMAL REGRESSION & BOUNDARY SUITE (R1 - R5)")
    print("=" * 88)

    def check_lambda(S_mat, M_p, E_p):
        m_l = len(S_mat)
        Sm = sp.Matrix(S_mat)
        s_l = Sm.rank()
        r_Ep = Sm[:, E_p].rank() if E_p else 0
        M_ext = [i for i in range(m_l) if i not in set(M_p)]
        r_Mext = Sm[M_ext, :].rank() if M_ext else 0
        lam_rank = r_Ep + r_Mext - s_l
        K_loc = (len(E_p) - r_Ep) if E_p else 0
        ker_ST = Sm.T.nullspace()
        if ker_ST and M_p:
            proj = sp.Matrix([[v[i] for v in ker_ST] for i in M_p])
            d_ext = len(proj.nullspace())
        else:
            d_ext = len(ker_ST)
        d_loc = len(ker_ST) - d_ext
        lam_equiv = len(E_p) - len(M_p) - K_loc + d_loc
        assert lam_rank == lam_equiv
        return lam_rank, lam_equiv, K_loc, d_loc

    # --- R1: 0 -> X -> 0 ---
    S1 = [[1, -1]]
    R1 = [[], [0]]
    l0 = check_lambda(S1, [], [])
    l1 = check_lambda(S1, [0], [0, 1])
    l2 = check_lambda(S1, [], [0, 1])
    assert l0[0] == 0 and l1[0] == 0 and l2[0] == 1
    res1 = fast_universal_lm_ccf(S1, R1, P1)
    assert res1["regular"] and verify_fixed_seed_rational_Q(res1, R1)
    print(f"[R1] 0 -> X -> 0 (S=[1,-1]): lambda(empty,empty)={l0[0]}, lambda(M,E)={l1[0]}, "
          f"lambda(empty,E)={l2[0]} (equiv={l2[1]}) [PASS]")

    # --- R2: S = [1, 1] signed-kernel counterexample ---
    S2 = [[1, 1]]
    pos2, v2, fk2 = compute_exact_rational_positive_flux_support(S2)
    ns2 = sp.Matrix(S2).nullspace()
    assert pos2 == set() and len(fk2) == 2
    print(f"[R2] S=[1, 1]: supp(ker S)=[0,1], exact-Q supp_+(ker S)=[], "
          f"exact-Q Farkas y={[str(x) for x in fk2[0]]} (y^T S >= 0 verified over Q) [PASS]")

    # --- R3: Classic Open Michaelis-Menten (4 species, 5 rxns, d=1) ---
    S3 = [
        [ 1, -1,  1,  0,  0],  # S
        [ 0,  0,  0,  1, -1],  # P
        [ 0, -1,  1,  1,  0],  # E
        [ 0,  1, -1, -1,  0],  # ES
    ]
    R3 = [[], [0, 2], [3], [3], [1]]
    res3 = fast_universal_lm_ccf(S3, R3, P1)
    pos3, _, _ = compute_exact_rational_positive_flux_support(S3)
    assert res3["regular"] and verify_fixed_seed_rational_Q(res3, R3) and pos3 == set(range(5))
    sp3_names = ["S", "P", "E", "ES"]
    rx3_names = ["in_S", "bind", "unbind", "cat", "out_P"]
    bs3 = []
    for m_mask in range(1 << 4):
        M_p = tuple(i for i in range(4) if (m_mask >> i) & 1)
        M_set = set(M_p)
        for e_mask in range(1 << 5):
            E_p = tuple(r for r in range(5) if (e_mask >> r) & 1)
            in_ext = {j for r in range(5) if r not in set(E_p) for j in R3[r]}
            if not (M_set & in_ext) and check_lambda(S3, list(M_p), list(E_p))[0] == 0:
                bs3.append((M_p, E_p))
    by_E = {}
    for M_p, E_p in bs3:
        by_E.setdefault(E_p, []).append(M_p)
    dups = {E_p: Ms for E_p, Ms in by_E.items() if len(Ms) > 1}
    assert len(bs3) == 13 and len(dups) == 4
    print(f"[R3] Classic Open MM (m=4, n=5, d=1, exact-Q supp_+=5/5): p_act={res3['p_active']}, "
          f"s-ACR={[sp3_names[i] for i in res3['sACR_species']]}, {len(bs3)} buffering structures, "
          f"{len(dups)} duplicate-E' pairs (e.g. E'=['bind'] -> M'=['S'] & ['S','E']) [PASS]")

    # --- R4: Shinar-Feinberg Deficiency-1 Algebraic ACR ---
    S4 = [[-1, 1], [1, -1]]
    R4 = [[0, 1], [1]]
    res4 = fast_universal_lm_ccf(S4, R4, P1)
    pos4, _, _ = compute_exact_rational_positive_flux_support(S4)
    assert res4["regular"] and verify_fixed_seed_rational_Q(res4, R4) and pos4 == {0, 1}
    k1, k2, ell = sp.symbols("k1 k2 ell", positive=True)
    R_ma = sp.Matrix([[k1 * (ell - k2 / k1), k2], [0, k2]])
    A_ma = sp.Matrix.vstack(sp.Matrix.hstack(R_ma, sp.Matrix([[1], [1]])), sp.Matrix([[1, 1, 0]]))
    A_ma_inv = sp.simplify(A_ma.inv())
    assert res4["sACR_species"] == [] and A_ma_inv[0, 2] == 0 and A_ma_inv[1, 2] == 1
    print(f"[R4] Shinar-Feinberg Def-1 (A+B->2B, B->A): Generic R s-ACR=[] (0/2); "
          f"Mass-Action dA*/d(ell)={A_ma_inv[0,2]}, dB*/d(ell)={A_ma_inv[1,2]} -> Struct s-ACR (subsetneq) Alg ACR [PASS]")

    # --- R5: Proposition 5.3 Sign Regression Test: X <-> Y (k1*X, k2*Y, X+Y=ell) ---
    S5 = [[-1, 1], [1, -1]]
    C5 = sp.Matrix([[1], [1]])
    D5 = sp.Matrix([[1, 1]])
    R5_sym = sp.Matrix([[k1, 0], [0, k2]])
    A5 = sp.Matrix.vstack(sp.Matrix.hstack(R5_sym, C5), sp.Matrix.hstack(D5, sp.zeros(1, 1)))
    A5_inv = sp.simplify(A5.inv())
    # Analytical steady state: X* = k2*ell/(k1+k2), Y* = k1*ell/(k1+k2), r1* = r2* = k1*k2*ell/(k1+k2)
    X_bar = k2 * ell / (k1 + k2)
    Y_bar = k1 * ell / (k1 + k2)
    r_bar = sp.Matrix([k1 * X_bar, k2 * Y_bar])
    dr_dell_true = sp.simplify(r_bar.diff(ell))
    dr_dell_prop = sp.simplify(-C5 * A5_inv[2:, 2:])  # Corrected MINUS sign!
    dr_dk1_true = sp.simplify(r_bar.diff(k1))
    dr_dk1_prop = sp.simplify((C5 * A5_inv[2:, 0]) * X_bar)  # PLUS sign for rate perturbation!
    assert dr_dell_true == dr_dell_prop and dr_dk1_true == dr_dk1_prop
    assert sp.simplify(R5_sym * A5_inv[:2, 2:] - dr_dell_prop) == sp.zeros(2, 1)
    print(f"[R5] Prop 5.3 Sign Regression (X <-> Y, X+Y=ell):")
    print(f"     dr_bar/d(ell) = -C*A^-1[K,D] = {list(dr_dell_prop)} == exact d(r_bar)/d(ell) [PASS]")
    print(f"     dr_bar/d(k1)  = +C*A^-1[K,0]*X* = {list(dr_dk1_prop)} == exact d(r_bar)/d(k1)  [PASS]")


# ==================== Upgraded Semantically Checked SBML ODE Compiler ====================

def compile_sbml_ode_strict(xml_path: str):
    """
    Semantically audited SBML L2/L3 ODE compiler:
      - Explicitly rejects unsupported SBML tags (rateRule, algebraicRule, event, non-integer stoichiometry);
      - Evaluates `<initialAssignment>` elements in topological order;
      - Topologically orders `<assignmentRule>`s (raises RuntimeError on cycles or unresolved symbols;
        ZERO silent KeyError skipping!).
    """
    tree = ET.parse(xml_path)
    root_el = tree.getroot()
    def sn(tag): return tag.split("}", 1)[1] if "}" in tag else tag

    model = next(el for el in root_el.iter() if sn(el.tag) == "model")

    # Reject unsupported dynamic SBML constructs
    unsupported = []
    for el in model.iter():
        t = sn(el.tag)
        if t in ("rateRule", "algebraicRule", "event"):
            unsupported.append(t)
        if t == "speciesReference" and "stoichiometry" in el.attrib:
            val = float(el.attrib["stoichiometry"])
            if abs(val - round(val)) > 1e-9:
                unsupported.append(f"non_int_stoich({el.attrib.get('species')}={val})")
    if unsupported:
        raise ValueError(f"Unsupported SBML constructs in {os.path.basename(xml_path)}: {sorted(set(unsupported))}")

    compartments = {el.attrib["id"]: float(el.attrib.get("size", "1.0"))
                    for el in model.iter() if sn(el.tag) == "compartment"}
    params = {el.attrib["id"]: float(el.attrib["value"])
              for el in model.iter() if sn(el.tag) == "parameter" and "value" in el.attrib}

    sp_ids, sp_init, sp_comp, fixed_vals = [], {}, {}, {}
    for el in model.iter():
        if sn(el.tag) == "species":
            sid = el.attrib["id"]
            csize = compartments.get(el.attrib.get("compartment", ""), 1.0)
            bc = el.attrib.get("boundaryCondition", "false").lower() == "true"
            const = el.attrib.get("constant", "false").lower() == "true"
            hosu = el.attrib.get("hasOnlySubstanceUnits", "false").lower() == "true"
            if "initialConcentration" in el.attrib:
                val = float(el.attrib["initialConcentration"])
            elif "initialAmount" in el.attrib:
                val = float(el.attrib["initialAmount"]) / (1.0 if hosu else csize)
            else:
                val = 0.0
            if bc or const:
                fixed_vals[sid] = val
            else:
                sp_ids.append(sid)
                sp_init[sid] = val
                sp_comp[sid] = 1.0 if hosu else csize
    sp_set = set(sp_ids)

    funcs = {}
    def eval_mathml(node, env: dict):
        tag = sn(node.tag)
        if tag == "math":
            return eval_mathml(list(node)[0], env)
        if tag == "cn":
            if node.attrib.get("type") == "e-notation":
                parts = "".join(node.itertext()).split()
                if len(parts) == 2:
                    return float(f"{parts[0]}e{parts[1]}")
            return float((node.text or "0").strip())
        if tag == "ci":
            name = (node.text or "").strip()
            if name not in env:
                raise KeyError(f"Unresolved SBML symbol '{name}'")
            return env[name]
        if tag == "csymbol":
            if "time" in node.attrib.get("definitionURL", ""):
                return env["__time__"]
            raise ValueError(f"Unsupported csymbol: {node.attrib}")
        if tag == "piecewise":
            for ch in node:
                ct = sn(ch.tag)
                if ct == "piece":
                    val_n, cond_n = list(ch)
                    if eval_mathml(cond_n, env):
                        return eval_mathml(val_n, env)
                elif ct == "otherwise":
                    return eval_mathml(list(ch)[0], env)
            return 0.0
        if tag == "apply":
            ch = list(node)
            op = sn(ch[0].tag)
            if op == "ci":
                fname = (ch[0].text or "").strip()
                bvars, body = funcs[fname]
                arg_vals = [eval_mathml(c, env) for c in ch[1:]]
                fenv = dict(env)
                for bv, av in zip(bvars, arg_vals):
                    fenv[bv] = av
                return eval_mathml(body, fenv)
            args = [eval_mathml(c, env) for c in ch[1:]]
            if op == "plus": return sum(args)
            if op == "minus": return -args[0] if len(args) == 1 else args[0] - args[1]
            if op == "times":
                r = 1.0
                for a in args: r *= a
                return r
            if op == "divide": return args[0] / args[1]
            if op == "power": return args[0] ** args[1]
            if op == "exp": return math.exp(args[0])
            if op == "lt": return args[0] < args[1]
            if op == "leq": return args[0] <= args[1]
            if op == "gt": return args[0] > args[1]
            if op == "geq": return args[0] >= args[1]
            if op == "eq": return args[0] == args[1]
            if op == "and": return all(args)
            if op == "or": return any(args)
            raise ValueError(f"Unsupported MathML op: {op}")
        raise ValueError(f"Unsupported MathML tag: {tag}")

    for el in model.iter():
        if sn(el.tag) == "functionDefinition":
            fid = el.attrib["id"]
            math_el = next(c for c in el if sn(c.tag) == "math")
            lam = next(c for c in math_el if sn(c.tag) == "lambda")
            ch = list(lam)
            bvars = [(list(c)[0].text or "").strip() for c in ch[:-1]]
            funcs[fid] = (bvars, ch[-1])

    def extract_ci_deps(math_el) -> Set[str]:
        deps = set()
        for node in math_el.iter():
            if sn(node.tag) == "ci" and node.text:
                tok = node.text.strip()
                if tok not in funcs:
                    deps.add(tok)
        return deps

    def eval_mathml_abs_flux(node, env: dict) -> float:
        """
        Compute gross elementary flux magnitude by replacing reversible net subtractions `a - b`
        and additions `a + b` with `|a| + |b|`, propagating multiplicatively through `times` and
        numerator of `divide` (while evaluating denominators normally). Used solely to quantify the
        exact IEEE-754 float64 cancellation scale F_abs_i(y*) per species.
        """
        tag = sn(node.tag)
        if tag == "math":
            return eval_mathml_abs_flux(list(node)[0], env)
        if tag == "apply":
            ch = list(node)
            op = sn(ch[0].tag)
            if op == "ci":
                fname = (ch[0].text or "").strip()
                bvars, body = funcs[fname]
                arg_vals = [eval_mathml(c, env) for c in ch[1:]]
                fenv = dict(env)
                for bv, av in zip(bvars, arg_vals):
                    fenv[bv] = av
                return eval_mathml_abs_flux(body, fenv)
            if op == "plus":
                return sum(eval_mathml_abs_flux(c, env) for c in ch[1:])
            if op == "minus":
                if len(ch) == 2:
                    return eval_mathml_abs_flux(ch[1], env)
                return eval_mathml_abs_flux(ch[1], env) + eval_mathml_abs_flux(ch[2], env)
            if op == "times":
                r = 1.0
                for c in ch[1:]:
                    r *= eval_mathml_abs_flux(c, env)
                return r
            if op == "divide":
                return eval_mathml_abs_flux(ch[1], env) / abs(eval_mathml(ch[2], env))
        return abs(float(eval_mathml(node, env)))

    def topo_sort_exprs(items: List[Tuple[str, ET.Element]]) -> List[Tuple[str, ET.Element]]:
        var_to_el = {v: m_el for v, m_el in items}
        var_set = set(var_to_el)
        ordered = []
        state = {}  # 0=unvisited, 1=visiting, 2=done
        def dfs(v):
            st = state.get(v, 0)
            if st == 1:
                raise RuntimeError(f"Cyclic SBML dependency involving '{v}'")
            if st == 2:
                return
            state[v] = 1
            for dep in sorted(extract_ci_deps(var_to_el[v]) & var_set):
                if dep == v:
                    raise RuntimeError(f"Self-referential SBML rule/initialAssignment involving '{v}'")
                dfs(dep)
            state[v] = 2
            ordered.append((v, var_to_el[v]))
        for v, _ in items:
            dfs(v)
        return ordered

    # Parse & apply <initialAssignment> in topological order
    init_assigns = []
    for el in model.iter():
        if sn(el.tag) == "initialAssignment":
            sym = el.attrib["symbol"]
            math_el = next(c for c in el if sn(c.tag) == "math")
            init_assigns.append((sym, math_el))
    init_assigns = topo_sort_exprs(init_assigns)

    # Parse & topologically sort <assignmentRule>
    raw_rules = []
    for el in model.iter():
        if sn(el.tag) == "assignmentRule":
            var = el.attrib["variable"]
            math_el = next(c for c in el if sn(c.tag) == "math")
            raw_rules.append((var, math_el))
    rules = topo_sort_exprs(raw_rules)

    # Evaluate initialAssignments at t=0
    init_env = dict(compartments)
    init_env.update(params)
    init_env.update(fixed_vals)
    init_env.update(sp_init)
    init_env["__time__"] = 0.0
    for sym, m_el in init_assigns:
        val = float(eval_mathml(m_el, init_env))
        init_env[sym] = val
        if sym in sp_init:
            sp_init[sym] = val
        elif sym in params:
            params[sym] = val
        elif sym in fixed_vals:
            fixed_vals[sym] = val
        else:
            params[sym] = val

    # Reactions
    rxns = []
    for el in model.iter():
        if sn(el.tag) == "reaction":
            rid = el.attrib["id"]
            net, local_p, law_math = {}, {}, None
            for ch in el:
                ct = sn(ch.tag)
                if ct == "listOfReactants":
                    for sr in ch:
                        s = sr.attrib["species"]
                        st = float(sr.attrib.get("stoichiometry", "1"))
                        if s in sp_set:
                            net[s] = net.get(s, 0.0) - st
                elif ct == "listOfProducts":
                    for sr in ch:
                        s = sr.attrib["species"]
                        st = float(sr.attrib.get("stoichiometry", "1"))
                        if s in sp_set:
                            net[s] = net.get(s, 0.0) + st
                elif ct == "kineticLaw":
                    for c2 in ch:
                        if sn(c2.tag) == "math":
                            law_math = c2
                        elif sn(c2.tag) == "listOfParameters":
                            for lp in c2:
                                local_p[lp.attrib["id"]] = float(lp.attrib["value"])
            net = {s: v for s, v in net.items() if abs(v) > 1e-12}
            if net and law_math is not None:
                rxns.append((rid, net, local_p, law_math))

    active_sp = {s for _, net, _, _ in rxns for s in net}
    sp_ids = [s for s in sp_ids if s in active_sp]
    sp_idx = {s: i for i, s in enumerate(sp_ids)}
    m = len(sp_ids)
    y0 = np.array([sp_init[s] for s in sp_ids], dtype=float)

    def _build_env(t: float, y: np.ndarray, extra_env: dict = None) -> dict:
        env = dict(compartments)
        env.update(params)
        env.update(fixed_vals)
        env["__time__"] = t
        for i, s in enumerate(sp_ids):
            env[s] = float(y[i])
        if extra_env:
            env.update(extra_env)
        # Strict single topological pass — raises KeyError immediately if any symbol unresolved!
        for var, m_el in rules:
            env[var] = eval_mathml(m_el, env)
        return env

    def rhs(t: float, y: np.ndarray, extra_env: dict = None) -> np.ndarray:
        env = _build_env(t, y, extra_env)
        dydt = np.zeros(m, dtype=float)
        for rid, net, local_p, law_math in rxns:
            renv = env if not local_p else {**env, **local_p}
            rate = eval_mathml(law_math, renv)
            for s, coef in net.items():
                dydt[sp_idx[s]] += coef * rate / sp_comp[s]
        return dydt

    def gross_flux_scale(t: float, y: np.ndarray, extra_env: dict = None) -> np.ndarray:
        """Per-species gross elementary flux scale F_abs_i(y) = sum_rho |S_{i,rho}/comp_i| * r_gross_rho(y)."""
        env = _build_env(t, y, extra_env)
        f_abs = np.zeros(m, dtype=float)
        for rid, net, local_p, law_math in rxns:
            renv = env if not local_p else {**env, **local_p}
            gross = eval_mathml_abs_flux(law_math, renv)
            for s, coef in net.items():
                f_abs[sp_idx[s]] += abs(coef) * gross / sp_comp[s]
        return f_abs

    return sp_ids, y0, rhs, gross_flux_scale, compartments, params, fixed_vals, len(init_assigns), len(rules)


def solve_steady_state_on_class(
    rhs,
    gross_flux_scale,
    y_init: np.ndarray,
    S_int: List[List[int]],
    t_end: float = 3000.0,
    extra_env=None,
):
    """
    Solve ODE to steady state on the stoichiometric compatibility class of y_init, polish with Newton
    inside im(S) (preserving exact conservation classes), and return full cross-platform diagnostics:
      - y_ss: steady state vector
      - res_inf: raw ||f(y_ss)||_inf
      - max_f_abs: max_i F_abs_i(y_ss) (gross elementary flux scale)
      - eta_flux: max_i |f_i(y_ss)| / max(1.0, F_abs_i(y_ss)) (dimensionless flux-scaled residual)
      - cons_drift: ||D(y_ss - y_init)||_inf / max(1.0, ||D y_init||_inf)
      - min_sv: smallest singular value of reduced Jacobian J_red on im(S)
      - max_re: max Re(eig(J_red))
    """
    m = len(y_init)
    sol = solve_ivp(lambda t, y: rhs(t, y, extra_env), (0.0, t_end), y_init, method="BDF", rtol=1e-9, atol=1e-12)
    assert sol.success, f"ODE integration failed: {sol.message}"
    y_ss = sol.y[:, -1].copy()

    S_sp = sp.Matrix(S_int)
    D_vecs = S_sp.T.nullspace()
    D = np.array([[float(v[j]) for j in range(m)] for v in D_vecs], dtype=float)
    d = len(D_vecs)
    s = m - d
    _, _, Vt = np.linalg.svd(D, full_matrices=True)
    U_im = Vt[d:, :].T

    def _eta_of(y_vec: np.ndarray) -> float:
        fv = rhs(t_end, y_vec, extra_env)
        fa = gross_flux_scale(t_end, y_vec, extra_env)
        return float(np.max(np.abs(fv) / np.maximum(1.0, fa)))

    # SPD-preconditioned reduced Newton on im(S): for W = diag(1/scale0) > 0 and f in im(S),
    # U_im^T W f = (U_im^T W U_im) v = 0 <=> v = 0 <=> f = 0, eliminating multi-scale stiffness
    # (e.g. 10^7 fast reversible binding v17 vs 10^-2 slow degradation in Lee2003 Wnt).
    scale0 = np.maximum(1.0, gross_flux_scale(t_end, y_ss, extra_env))
    def F_red_scaled(z):
        return U_im.T @ (rhs(t_end, y_ss + U_im @ z, extra_env) / scale0)

    res_n = root(F_red_scaled, np.zeros(s), method="hybr", tol=1e-14, options={"maxfev": 2000})
    y_pol = y_ss + U_im @ res_n.x
    if np.all(np.isfinite(y_pol)) and _eta_of(y_pol) < _eta_of(y_ss):
        y_ss = y_pol

    eps = 1e-7
    J_full = np.zeros((m, m))
    for j in range(m):
        h = eps * max(1.0, abs(y_ss[j]))
        dy = np.zeros(m)
        dy[j] = h
        J_full[:, j] = (rhs(t_end, y_ss + dy, extra_env) - rhs(t_end, y_ss - dy, extra_env)) / (2.0 * h)
    J_red = U_im.T @ J_full @ U_im
    sv = np.linalg.svd(J_red, compute_uv=False)
    eigs = np.linalg.eigvals(J_red)
    f_val = rhs(t_end, y_ss, extra_env)
    f_abs = gross_flux_scale(t_end, y_ss, extra_env)
    res_inf = float(np.linalg.norm(f_val, ord=np.inf))
    max_f_abs = float(np.max(f_abs)) if len(f_abs) else 0.0
    eta_flux = float(np.max(np.abs(f_val) / np.maximum(1.0, f_abs)))
    if d > 0:
        cons_drift = float(np.linalg.norm(D @ (y_ss - y_init), ord=np.inf) / max(1.0, float(np.linalg.norm(D @ y_init, ord=np.inf))))
    else:
        cons_drift = 0.0
    return y_ss, res_inf, max_f_abs, eta_flux, cons_drift, float(sv[-1]), float(np.max(np.real(eigs)))


def predict_ccf_zero_set_for_species_perturbation(res: dict, pert_species_idx: int) -> Set[int]:
    """
    Corollary 5.2 pre-specified theoretical zero-set prediction BEFORE solving any perturbed ODE.
    Since B(N) is a finite distributive lattice isomorphic to Downsets(P_act, <=_LM) (Theorem 2),
    the unique minimal buffering structure containing species X_p is gamma(down(v_{a(p)})), where
    v_{a(p)} in P_act is the active block of X_p. Under a single-species conserved-pool perturbation
    delta x_0 = e_p, supp(delta x_0) = {p} subseteq M(gamma(down(v_{a(p)}))), so Corollary 5.2
    guarantees delta x_m(delta ell) == 0 identically for every X_m not in M(gamma(down(v_{a(p)}))).
    (Equivalently in G_aux, whether species-scaling row m_p is active with v(m_p) = v_{a(p)} or
    passive with unique outgoing edge m_p -> r_p in v_{a(p)}, every active block v_a <=_LM v(m_p)
    satisfies v_a <=_LM v_{a(p)}.)
    """
    m = res["m"]
    sp_blk = {j: a for a, (Ma, _) in enumerate(res["active_blocks"]) for j in Ma}
    b_pert = sp_blk[pert_species_idx]
    leq = res["leq"]
    affected_bound = {j for a, (Ma, _) in enumerate(res["active_blocks"]) if leq[a][b_pert] for j in Ma}
    return set(range(m)) - affected_bound


# ==================== Part 2: Benchmarks, Exact-Q LP, RPAFinder Head-to-Head ====================

def run_benchmark_and_rpafinder_audit():
    print("\n" + "=" * 88)
    print("PART 2: PROVENANCE, EXACT-Q LP/FARKAS, TIMING & RPAFINDER CORE REIMPLEMENTATION BASELINE")
    print("=" * 88)
    print(f"Host: {platform.system()} {platform.release()} | Arch: {platform.machine()} | "
          f"Python {platform.python_version()} | SymPy {sp.__version__}")
    print("Note: RPAFinder baseline is a Python/LAPACK reimplementation of Hirono-Gupta-Khammash")
    print("      (PRX Life 3, 013017, 2025, App. A4) core dense-inversion routine (not the original")
    print("      Mathematica package). Reported wall-clock timings are machine/environment-dependent.\n")

    models = [
        ("BIOMD0000000407", None, "Schliemann2011 TNF (d=0 compat, full modifiers)"),
        ("BIOMD0000000658", None, "Lee2003 Wnt/beta-catenin (d=4)"),
        ("BIOMD0000000581", None, "DallePezze2012 PI3K/AKT/mTORC2 (d=10)"),
        ("BIOMD0000000724", None, "Theinmozhi2018 PD-1/TCR (d=10)"),
        ("BIOMD0000000049", None, "Sasagawa2005 EGF/NGF-MAPK raw (d=18)"),
        ("BIOMD0000000049", {"proteosome"}, "Sasagawa2005 sink-pruned* (d=18)"),
        ("BIOMD0000000019", None, "Schoeberl2002 EGFR-MAPK raw (d=12)"),
        ("BIOMD0000000019", {"x13", "x86", "x87"}, "Schoeberl2002 sink-pruned* (d=12)"),
    ]

    for mid, excl, desc in models:
        xml_path = os.path.join(BDIR, f"{mid}.xml")
        h256 = sha256_file(xml_path)[:16]
        t_p0 = time.perf_counter()
        sp_ids, _, rx_names, S_int, R_pat = parse_sbml(xml_path, split_reversible=True, exclude_species=excl)
        t_parse = (time.perf_counter() - t_p0) * 1000.0

        times_ccf = []
        res1 = None
        for _ in range(5):
            t0 = time.perf_counter()
            res1 = fast_universal_lm_ccf(S_int, R_pat, P1)
            times_ccf.append((time.perf_counter() - t0) * 1000.0)
        med_ccf = statistics.median(times_ccf)

        # Shared exact integer conservation basis D_int for basis-aligned per-row X_D / F_D comparison
        D_int = compute_shared_integer_conservation_basis(S_int)

        # Dual-prime (P1 = 10^9+7 and P2 = 10^9+9) + fixed-seed exact-Q check (all 4 matrices)
        t_v0 = time.perf_counter()
        res2 = fast_universal_lm_ccf(S_int, R_pat, P2)
        assert res1["regular"] == res2["regular"]
        verify_against_direct_A_inv_mod(res1, R_pat, P1)
        verify_against_direct_A_inv_mod(res2, R_pat, P2)
        if res1["regular"]:
            assert res1["p_active"] == res2["p_active"]
            blk1 = [(tuple(Ma), tuple(Ea)) for Ma, Ea in res1["active_blocks"]]
            blk2 = [(tuple(Ma), tuple(Ea)) for Ma, Ea in res2["active_blocks"]]
            assert set(blk1) == set(blk2), f"P1 vs P2 active block partition mismatch on {mid}"
            b2_map = {b: i for i, b in enumerate(blk2)}
            for a in range(res1["p_active"]):
                for b in range(res1["p_active"]):
                    assert res1["leq"][a][b] == res2["leq"][b2_map[blk1[a]]][b2_map[blk1[b]]], (
                        f"P1 vs P2 poset mismatch on {mid}"
                    )
            assert res1["sACR_species"] == res2["sACR_species"], f"P1 vs P2 T5 s-ACR mismatch on {mid}"
            assert res1["flux_sACR_active"] == res2["flux_sACR_active"], f"P1 vs P2 T6b flux s-ACR mismatch on {mid}"
        else:
            assert res1["deficiency_rank"] == res2["deficiency_rank"]
            assert res1["witness_lambda"] == res2["witness_lambda"] < 0
        q_ok = False
        if res1["n"] + res1["d"] <= 55:
            q_ok = verify_fixed_seed_rational_Q(res1, R_pat, n_trials=2, D_int=D_int)
        t_ver = (time.perf_counter() - t_v0) * 1000.0

        # Exact rational LP/Farkas certification
        pos_supp, _, fk_certs = compute_exact_rational_positive_flux_support(S_int)

        # Self-contained RPAFinder core timing (5x median with its own LAPACK SVD nullspaces)
        rpa_seed = 20261206
        times_rpa = []
        rpa_timed = None
        for _ in range(5):
            tr0 = time.perf_counter()
            rpa_timed = run_rpafinder_baseline(S_int, R_pat, seed=rpa_seed)
            times_rpa.append((time.perf_counter() - tr0) * 1000.0)
        med_rpa = statistics.median(times_rpa)

        # Basis-aligned RPAFinder core check on the EXACT same conservation basis D_int (row-normalized float)
        if D_int:
            D_fl = np.array(D_int, dtype=float)
            D_fl = D_fl / np.linalg.norm(D_fl, axis=1, keepdims=True)
        else:
            D_fl = np.zeros((0, len(S_int)), dtype=float)
        rpa = run_rpafinder_baseline(S_int, R_pat, seed=rpa_seed, D_override=D_fl)

        witness_count = 0
        if res1["regular"]:
            assert rpa["well_conditioned"], f"RPAFinder ill-conditioned on regular model {mid} (cond={rpa['cond']:.2e})"
            # Verify 100% entrywise agreement across ALL FOUR response matrices over BOTH P1 and P2!
            sp_blk = {j: a for a, (Ma, _) in enumerate(res1["active_blocks"]) for j in Ma}
            rx_blk = {rho: a for a, (_, Ea) in enumerate(res1["active_blocks"]) for rho in Ea}
            X_E_ccf = np.array([[bool(res1["leq"][sp_blk[j]][rx_blk[rho]]) for rho in range(res1["n"])]
                                for j in range(res1["m"])], dtype=bool)
            F_E_ccf_p1 = compute_ccf_flux_to_reaction_matrix(res1, p=P1)
            F_E_ccf_p2 = compute_ccf_flux_to_reaction_matrix(res2, p=P2)
            assert np.array_equal(F_E_ccf_p1, F_E_ccf_p2), f"P1 vs P2 CCF F_E mismatch on {mid}"
            F_E_ccf = F_E_ccf_p1

            X_E_mod1, F_E_mod1, X_D_mod1, F_D_mod1 = compute_direct_mod_four_matrices(res1, R_pat, D_int, P1)
            X_E_mod2, F_E_mod2, X_D_mod2, F_D_mod2 = compute_direct_mod_four_matrices(res2, R_pat, D_int, P2)

            assert np.array_equal(X_E_ccf, X_E_mod1) and np.array_equal(X_E_mod1, X_E_mod2), f"LM-CCF vs F_p1/F_p2 X_E mismatch on {mid}"
            assert np.array_equal(F_E_ccf, F_E_mod1) and np.array_equal(F_E_mod1, F_E_mod2), f"LM-CCF vs F_p1/F_p2 F_E mismatch on {mid}"
            assert np.array_equal(X_D_mod1, X_D_mod2), f"F_p1 vs F_p2 per-D X_D mismatch on {mid}"
            assert np.array_equal(F_D_mod1, F_D_mod2), f"F_p1 vs F_p2 per-D F_D mismatch on {mid}"
            assert np.array_equal(rpa["X_E_nz"], X_E_ccf), f"RPAFinder vs LM-CCF X_E mismatch on {mid}"
            assert np.array_equal(rpa["F_E_nz"], F_E_ccf), f"RPAFinder vs LM-CCF F_E mismatch on {mid}"
            assert np.array_equal(rpa["X_D_nz"], X_D_mod1), f"RPAFinder vs F_p1xF_p2 per-D X_D mismatch on {mid}"
            assert np.array_equal(rpa["F_D_nz"], F_D_mod1), f"RPAFinder vs F_p1xF_p2 per-D F_D mismatch on {mid}"
            assert rpa["sACR_species"] == res1["sACR_species"], f"T5 s-ACR mismatch on {mid}"
            assert rpa["flux_sACR_active"] == res1["flux_sACR_active"], f"T6b flux s-ACR mismatch on {mid}"
            # Quantify threshold sensitivity on F_E and certify false zeros at the exact rational specialization!
            fe_abs = np.abs(rpa["F_E"])
            min_fe_nz = float(fe_abs[F_E_ccf].min()) if np.any(F_E_ccf) else float("inf")
            max_fe_z = float(fe_abs[~F_E_ccf].max()) if np.any(~F_E_ccf) else 0.0
            fz_pairs = [
                (int(s_i), int(r_i))
                for s_i, r_i in zip(*np.where(F_E_ccf & (fe_abs <= 1e-9)))
            ]
            false_zero_1e9 = len(fz_pairs)
            if false_zero_1e9 > 0:
                wits = verify_exact_rational_specialization_witnesses(
                    S_int, R_pat, D_int, fz_pairs, seed=rpa_seed, p=P2
                )
                witness_count = len(wits)
        else:
            assert not rpa["well_conditioned"], f"RPAFinder unexpectedly well-conditioned on singular model {mid}"

        tag = mid + ("*" if excl else "")
        print(f"[{tag:16s}] sha256={h256}.. | {desc}")
        print(f"  m={res1['m']}, n={res1['n']}, d={res1['d']} | Exact-Q LP supp_+={len(pos_supp)}/{res1['n']} "
              f"(Farkas certs over Q: {len(fk_certs)})")
        print(f"  Timing (ms): parse={t_parse:.2f} | LM-CCF_med(5x)={med_ccf:.2f} | RPAFinder_reimpl_med(5x)={med_rpa:.2f} | verify={t_ver:.2f}")
        if res1["regular"]:
            gt_lbl = "2-seed Q + dual-prime F_p1xF_p2" if q_ok else "dual-prime F_p1xF_p2"
            pos_sp = {i for i in range(res1["m"]) for rho in pos_supp if S_int[i][rho] != 0}
            sacr_pos = [sp_ids[i] for i in res1["sACR_species"] if i in pos_sp] if res1["d"] > 0 else []
            print(f"  Regular | p_act={res1['p_active']}, Hasse={len(res1['hasse_ccf'])} | "
                  f"A^-1 MATCH ({gt_lbl}, seed={rpa_seed}) | RPAFinder_reimpl 4/4 AGREE@1e-12 [X_E,F_E,X_D,F_D] (cond={rpa['cond']:.1e})")
            if false_zero_1e9 > 0:
                print(f"  [Threshold-sensitivity finding] F_E true_nz min={min_fe_nz:.2e} vs true_zero max={max_fe_z:.2e}: "
                      f"{false_zero_1e9} false zeros at tol=1e-9 despite cond={rpa['cond']:.1e} "
                      f"({witness_count}/{false_zero_1e9} certified nonzero at exact Q specialization mod P2={P2}!)")
            if res1["d"] > 0:
                print(f"  Local structural s-ACR in exact-Q supp_+: {sacr_pos}")
        else:
            print(f"  Singular | det(A)=0 verified over P1&P2 (deficit={res1['deficiency_rank']}, witness lambda={res1['witness_lambda']} < 0) | "
                  f"RPAFinder_reimpl numerically ill-conditioned / undetermined (cond={rpa['cond']:.1e}, no combinatorial witness)")

    # Side-by-side BIOMD0000000407 d=0 compatibility benchmark
    xml_407 = os.path.join(BDIR, "BIOMD0000000407.xml")
    root_el = ET.parse(xml_407).getroot()
    def sn(t): return t.split("}", 1)[1] if "}" in t else t
    def has_minus(e):
        return any(sn(n.tag) == "apply" and len(list(n)) >= 3 and sn(list(n)[0].tag) == "minus" for n in e.iter())
    def parse_int_stoich(sr_el) -> int:
        val = float(sr_el.attrib.get("stoichiometry", "1"))
        if abs(val - round(val)) > 1e-9:
            raise ValueError(f"Non-integer stoichiometry in BIOMD0000000407: {sr_el.attrib}")
        return int(round(val))
    sp407 = [el.attrib["id"] for el in root_el.iter() if sn(el.tag) == "species"]
    sp_idx = {s: i for i, s in enumerate(sp407)}
    rx_ma = []
    for el in root_el.iter():
        if sn(el.tag) == "reaction":
            rv = (el.attrib.get("reversible", "true").lower() == "true")
            r, p, hm = {}, {}, False
            for c in el:
                ct = sn(c.tag)
                if ct == "listOfReactants":
                    for sr in c: r[sr.attrib["species"]] = r.get(sr.attrib["species"], 0) + parse_int_stoich(sr)
                elif ct == "listOfProducts":
                    for sr in c: p[sr.attrib["species"]] = p.get(sr.attrib["species"], 0) + parse_int_stoich(sr)
                elif ct == "kineticLaw":
                    hm = has_minus(c)
            net = {s: p.get(s, 0) - r.get(s, 0) for s in set(r) | set(p) if p.get(s, 0) - r.get(s, 0) != 0}
            if rv and hm:
                rx_ma.append((net, set(r.keys())))
                rx_ma.append(({s: -v for s, v in net.items()}, set(p.keys())))
            else:
                rx_ma.append((net, set(r.keys())))
    S407 = [[0] * len(rx_ma) for _ in range(len(sp407))]
    R407_ma = []
    for rho, (net, deps) in enumerate(rx_ma):
        for s, v in net.items(): S407[sp_idx[s]][rho] = v
        R407_ma.append(sorted(sp_idx[s] for s in deps))
    res407_ma = fast_universal_lm_ccf(S407, R407_ma, P1)
    blk_E_ma = sorted([len(Ea) for _, Ea in res407_ma["active_blocks"]], reverse=True)
    sym_ma = [len(Ea) for (_, Ea), dg in zip(res407_ma["active_blocks"], res407_ma["sym_degrees"]) if dg > 0]
    assert res407_ma["p_active"] == 50 and len(res407_ma["hasse_ccf"]) == 39 and len(sym_ma) == 26
    print(f"\n[BIOMD0000000407 d=0 Compatibility Benchmark] sha256={sha256_file(xml_407)}")
    print(f"  Convention A (Mass-action s^->0, KTV26 Sec.4 parity): p_act=50, Hasse=39, sym_factors=26, "
          f"|E|==1 count={blk_E_ma.count(1)}, |E|>1={[x for x in blk_E_ma if x > 1]}")
    _, _, _, S407_f, R407_f = parse_sbml(xml_407, split_reversible=True)
    res407_f = fast_universal_lm_ccf(S407_f, R407_f, P1)
    sym_f = sorted([dg for dg in res407_f["sym_degrees"] if dg > 0], reverse=True)
    print(f"  Convention B (Full SBML <listOfModifiers>): p_act={res407_f['p_active']}, Hasse={len(res407_f['hasse_ccf'])}, "
          f"sym_factors={len(sym_f)}, degs={sym_f}")


# ==================== Part 3: Tier-3 Real SBML ODE Tests with Pre-Specified CCF Assertions ====================

def run_tier3_ode_tests():
    print("\n" + "=" * 88)
    print("PART 3: TIER-3 STRICT SBML ODE VERIFICATION (FLUX-NORMALIZED RESIDUAL + CCF ASSERTIONS)")
    print("=" * 88)
    print("Steady-state assertions (cross-platform IEEE-754 float64):")
    print("  (1) BDF sol.success; (2) dimensionless flux-scaled residual eta_flux = max_i |f_i|/max(1,F_abs_i) < 1e-12;")
    print("  (3) conservation drift ||D(y*-y0)||_inf/max(1,||D y0||_inf) < 1e-13; (4) min(y*) > 0;")
    print("  (5) reduced nondegeneracy & stability (min_sv(J_red) > 0, max_Re(eig(J_red)) < 0).")

    # ---------- HERO 1: BIOMD0000000658 (Lee2003 Wnt/beta-catenin) ----------
    xml_658 = os.path.join(BDIR, "BIOMD0000000658.xml")
    sp_ids, _, _, S_int, R_pat = parse_sbml(xml_658, split_reversible=True)
    res658 = fast_universal_lm_ccf(S_int, R_pat, P1)
    ode_sp, y0, rhs, gflux, _, params658, _, n_ia658, n_ar658 = compile_sbml_ode_strict(xml_658)
    assert ode_sp == sp_ids
    idx658 = {s: i for i, s in enumerate(sp_ids)}

    # Explicit regime modification: freeze time-dependent Wnt input W(t) at t=40 (where W=1.0)
    y_w1, r_inf1, fmax1, eta1, drift1, min_sv1, max_re1 = solve_steady_state_on_class(
        lambda t, y, ex=None: rhs(40.0, y, ex),
        lambda t, y, ex=None: gflux(40.0, y, ex),
        y0, S_int, t_end=3000.0
    )
    assert eta1 < 1e-12 and drift1 < 1e-13 and np.min(y_w1) > 1e-6 and min_sv1 > 1e-8 and max_re1 < 0
    axin_idx = idx658["Axin"]
    axin_theory = params658["k14"] / params658["k15"]
    assert abs(y_w1[axin_idx] - axin_theory) / axin_theory < 1e-11
    print(f"\n[HERO 1: BIOMD0000000658 (Lee2003 Wnt/beta-catenin)]")
    print(f"  SBML strict compiler: initialAssignments={n_ia658}, assignmentRules={n_ar658} (0 unsupported tags)")
    print(f"  Regime note: Wnt input W(t) frozen at t=t0=40 (W=1.0) for strictly positive interior equilibrium.")
    print(f"  Baseline: ||rhs||_inf={r_inf1:.2e}, max(F_abs)={fmax1:.2e}, eta_flux={eta1:.2e}, "
          f"cons_drift={drift1:.2e}, min(y*)={np.min(y_w1):.4e}, min_sv={min_sv1:.3e}, max_Re={max_re1:.3e}")
    print(f"  [Axin]*={y_w1[axin_idx]:.10f} vs XML k14/k15={axin_theory:.10f} (rel err={abs(y_w1[axin_idx]-axin_theory)/axin_theory:.2e})")

    for label, sp_add in [("Total Dsh (+20% Dsh_i)", "Dsh_i"), ("Total GSK3 (+20% GSK3)", "GSK3"),
                          ("Total APC (+20% APC)", "APC"), ("Total TCF (+20% TCF)", "TCF")]:
        # Pre-specify theoretical zero set U_pred directly from LM-CCF BEFORE running ODE!
        U_pred = predict_ccf_zero_set_for_species_perturbation(res658, idx658[sp_add])
        A_pred = set(range(len(sp_ids))) - U_pred
        assert axin_idx in U_pred  # Theorem 5 guarantees Axin is ALWAYS in U_pred!

        yp0 = y_w1.copy()
        yp0[idx658[sp_add]] *= 1.20
        yp, rp, fmaxp, etap, driftp, svp, rep = solve_steady_state_on_class(
            lambda t, y, ex=None: rhs(40.0, y, ex),
            lambda t, y, ex=None: gflux(40.0, y, ex),
            yp0, S_int, t_end=3000.0
        )
        assert etap < 1e-12 and driftp < 1e-13 and np.min(yp) > 1e-6 and svp > 1e-8 and rep < 0, (
            f"Steady-state assertion failed on {label}: eta={etap}, drift={driftp}, min_y={np.min(yp)}, sv={svp}, max_re={rep}"
        )
        rel = np.abs(yp - y_w1) / np.maximum(np.abs(y_w1), 1e-18)
        max_zero_err = max(rel[i] for i in U_pred)
        min_aff_shift = min(rel[i] for i in A_pred)
        assert max_zero_err < 1e-9, f"Predicted zero-set violated on {label}: {max_zero_err}"
        assert min_aff_shift > 1e-7 and min_aff_shift > 100.0 * max_zero_err, f"Separation failed on {label}: {min_aff_shift} vs {max_zero_err}"
        print(f"  {label:24s} | ||f||={rp:.2e}, F_abs={fmaxp:.2e}, eta={etap:.2e}, drift={driftp:.2e} | "
              f"U_pred({len(U_pred):2d}/15) max_rel={max_zero_err:.2e} | Aff({len(A_pred):2d}/15) min_rel={min_aff_shift:.2e} [PASS]")

    # ---------- HERO 2: BIOMD0000000581 (Dalle Pezze2012 PI3K/AKT/mTORC2) ----------
    xml_581 = os.path.join(BDIR, "BIOMD0000000581.xml")
    sp5, nm5, _, S5, R5 = parse_sbml(xml_581, split_reversible=True)
    res581 = fast_universal_lm_ccf(S5, R5, P1)
    ode_sp5, y05, rhs5, gflux5, _, _, _, n_ia581, n_ar581 = compile_sbml_ode_strict(xml_581)
    assert ode_sp5 == sp5
    idx5 = {s: i for i, s in enumerate(sp5)}
    yb5, r5, fmax5, eta5, drift5, sv5, re5 = solve_steady_state_on_class(rhs5, gflux5, y05, S5, t_end=3000.0)
    assert eta5 < 1e-12 and drift5 < 1e-13 and np.min(yb5) > 1e-7 and sv5 > 1e-6 and re5 < 0
    print(f"\n[HERO 2: BIOMD0000000581 (Dalle Pezze2012 PI3K/AKT/mTORC2)]")
    print(f"  SBML strict compiler: initialAssignments={n_ia581}, assignmentRules={n_ar581} (0 unsupported tags)")
    print(f"  Regime note: Unmodified original BioModels parameters & initialAssignments.")
    print(f"  Baseline: ||rhs||_inf={r5:.2e}, max(F_abs)={fmax5:.2e}, eta_flux={eta5:.2e}, "
          f"cons_drift={drift5:.2e}, min(y*)={np.min(yb5):.4e}, min_sv={sv5:.3e}, max_Re={re5:.3e}")

    for label, sid in [("B00 Total PRAS40 (+20%)", "species_9"), ("B01 Total mTORC1 (+20%)", "species_11"),
                       ("B02 Total mTORC2 (+20%)", "species_5"), ("B05 Total IR_beta (+20%)", "species_20")]:
        U_pred = predict_ccf_zero_set_for_species_perturbation(res581, idx5[sid])
        A_pred = set(range(len(sp5))) - U_pred
        yp0 = yb5.copy()
        yp0[idx5[sid]] *= 1.20
        yp, rp, fmaxp, etap, driftp, svp, rep = solve_steady_state_on_class(rhs5, gflux5, yp0, S5, t_end=3000.0)
        assert etap < 1e-12 and driftp < 1e-13 and np.min(yp) > 1e-7 and svp > 1e-6 and rep < 0
        rel = np.abs(yp - yb5) / np.maximum(np.abs(yb5), 1e-18)
        max_zero_err = max([rel[i] for i in U_pred] or [0.0])
        min_aff_shift = min([rel[i] for i in A_pred] or [0.0])
        assert max_zero_err < 1e-12, f"Predicted zero-set violated on {label}: {max_zero_err}"
        assert min_aff_shift > 1e-11, f"Predicted affected-set did not shift on {label}: {min_aff_shift}"
        print(f"  {label:25s} | ||f||={rp:.2e}, F_abs={fmaxp:.2e}, eta={etap:.2e}, drift={driftp:.2e} | "
              f"U_pred({len(U_pred):2d}/25) max_rel={max_zero_err:.2e} | Aff({len(A_pred):2d}/25) min_rel={min_aff_shift:.2e} [PASS]")

    # ---------- HERO 3: BIOMD0000000724 (Theinmozhi2018 PD-1/TCR) ----------
    xml_724 = os.path.join(BDIR, "BIOMD0000000724.xml")
    sp7, _, rx7, S7, R7 = parse_sbml(xml_724, split_reversible=True)
    res724 = fast_universal_lm_ccf(S7, R7, P1)
    ode_sp7, y07, rhs7, _, _, par7, _, n_ia724, n_ar724 = compile_sbml_ode_strict(xml_724)
    assert ode_sp7 == sp7
    idx7 = {s: i for i, s in enumerate(sp7)}
    U_pred_pi3k = predict_ccf_zero_set_for_species_perturbation(res724, idx7["PI3K"])
    b10_set = {idx7[s] for s in ("CD28a", "CD28i", "PI3K", "PI3Kb")}
    assert U_pred_pi3k == set(range(len(sp7))) - b10_set
    # Finite-horizon transient check under modified switch ModelValue_0 = 1e-4 (explicitly logged!)
    sol_b = solve_ivp(lambda t, y: rhs7(t, y, {"ModelValue_0": 1e-4}), (0.0, 5000.0), y07, method="BDF", rtol=1e-10, atol=1e-13)
    y07_p = y07.copy(); y07_p[idx7["PI3K"]] *= 1.20
    sol_p = solve_ivp(lambda t, y: rhs7(t, y, {"ModelValue_0": 1e-4}), (0.0, 5000.0), y07_p, method="BDF", rtol=1e-10, atol=1e-13)
    assert sol_b.success and sol_p.success
    abs_diff7 = np.abs(sol_p.y[:, -1] - sol_b.y[:, -1])
    rel7 = abs_diff7 / np.maximum(np.abs(sol_b.y[:, -1]), 1e-18)
    b11_set = {idx7[s] for s in ("LCKi", "LCKyi", "LCKya", "LCKyiya", "LCKpi", "PD1", "PD1p1", "PD1p2", "CP1", "SHP2", "CP2")}
    max_abs_leak_all24 = max(abs_diff7[i] for i in U_pred_pi3k)
    max_rel_leak_b11 = max(rel7[i] for i in b11_set)
    min_b10 = min(rel7[i] for i in b10_set)
    # Standard mixed relative+absolute check matching BDF rtol=1e-10, atol=1e-13 across ALL 24 predicted-unchanged species!
    assert all(abs_diff7[i] <= 1e-10 + 1e-9 * abs(sol_b.y[i, -1]) for i in U_pred_pi3k), f"Leak in U_pred_pi3k: max_abs={max_abs_leak_all24}"
    assert max_rel_leak_b11 < 1e-11 and min_b10 > 1e-3
    print(f"\n[HERO 3: BIOMD0000000724 (Theinmozhi2018 PD-1/TCR) — Diagnostic Boundary Case]")
    print(f"  SBML strict compiler: initialAssignments={n_ia724}, assignmentRules={n_ar724} (0 unsupported tags)")
    print(f"  Regime note: 4 reactions lack positive flux (exact-Q Farkas); default LCK_switch=ModelValue_0={par7['ModelValue_0']}.")
    print(f"  Finite-horizon transient test (t=5000, modified ModelValue_0=1e-4, +20% PI3K):")
    print(f"    Pre-specified U_pred (24/28 non-B10 species): max_abs={max_abs_leak_all24:.2e} (allclose rtol=1e-9,atol=1e-10 PASS); "
          f"B11 max_rel={max_rel_leak_b11:.2e} | B10 min_rel={min_b10:.2e} [ASSERT PASS]")

    # ---------- HERO 4: BIOMD0000000049* (Sasagawa2005) XML-Parsed 2-Species Open-Receptor Check ----------
    xml_049 = os.path.join(BDIR, "BIOMD0000000049.xml")
    root49 = ET.parse(xml_049).getroot()
    def sn49(t): return t.split("}", 1)[1] if "}" in t else t
    p49 = {}
    for el in root49.iter():
        if sn49(el.tag) == "reaction" and el.attrib["id"] in ("J70", "J71", "J113"):
            for lp in el.iter():
                if sn49(lp.tag) == "parameter":
                    p49[lp.attrib["id"]] = float(lp.attrib["value"])
        if sn49(el.tag) == "species" and el.attrib["id"] == "pro_TrkA":
            p49["pro_TrkA"] = float(el.attrib["initialConcentration"])
    # Verify closed-form 2-species steady state directly against 2-species ODE residual at NGF=1.0
    ngf_stim = 1.0
    ngfr_ss = (p49["J113_k1"] * p49["pro_TrkA"]) / (p49["J113_k2"] + (p49["J70_k1"] * p49["J71_k"] / (p49["J70_k2"] + p49["J71_k"])) * ngf_stim)
    lngfr_ss = (p49["J70_k1"] * ngf_stim / (p49["J70_k2"] + p49["J71_k"])) * ngfr_ss
    res_ngfr = p49["J113_k1"] * p49["pro_TrkA"] - p49["J113_k2"] * ngfr_ss - p49["J70_k1"] * ngf_stim * ngfr_ss + p49["J70_k2"] * lngfr_ss
    res_lngfr = p49["J70_k1"] * ngf_stim * ngfr_ss - (p49["J70_k2"] + p49["J71_k"]) * lngfr_ss
    assert ngfr_ss > 0 and lngfr_ss > 0 and abs(res_ngfr) < 1e-18 and abs(res_lngfr) < 1e-18
    # Link directly to exact-Q LP from Part 2 on sink-pruned BIOMD0000000049*
    _, _, _, S49p, _ = parse_sbml(xml_049, split_reversible=True, exclude_species={"proteosome"})
    pos49p, _, _ = compute_exact_rational_positive_flux_support(S49p)
    assert len(pos49p) == len(S49p[0]) == 216
    print(f"\n[HERO 4: BIOMD0000000049* (Sasagawa2005, sink-pruned) — Decoupled 2-Species Receptor Module]")
    print(f"  XML-parsed params: J113_k1={p49['J113_k1']}, J113_k2={p49['J113_k2']}, pro_TrkA={p49['pro_TrkA']}, "
          f"J70_k1={p49['J70_k1']}, J70_k2={p49['J70_k2']}, J71_k={p49['J71_k']}")
    print(f"  Exact-Q LP positive flux on sink-pruned 93-sp network: {len(pos49p)}/{len(S49p[0])} [ASSERT PASS]")
    print(f"  Decoupled 2-sp steady state (NGF=1.0): [NGFR]*={ngfr_ss:.6e}, [L_NGFR]*={lngfr_ss:.6e} "
          f"(2-sp ODE residual <= {max(abs(res_ngfr), abs(res_lngfr)):.2e} [ASSERT PASS])")
    print(f"  Scope note: Full 93-species interior positive steady state was NOT numerically solved here.")


if __name__ == "__main__":
    run_regression_suite()
    run_benchmark_and_rpafinder_audit()
    run_tier3_ode_tests()
