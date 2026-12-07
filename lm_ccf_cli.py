#!/usr/bin/env python3
r"""
lm_ccf_cli.py — Standalone Command-Line Interface for Algorithm 1
(Universal Column-LM Lifting & Combinatorial Canonical Form for Conserved CRNs).

Usage:
  python lm_ccf_cli.py biomodels/BIOMD0000000658.xml
  python lm_ccf_cli.py biomodels/BIOMD0000000019.xml --exclude-species x13,x86,x87 --json out.json
  python lm_ccf_cli.py tests/dual_prime_collision.xml --exact-q --no-lp

Arithmetic Modes & Certification Guarantees:
  - Default mode (`arithmetic_mode = "modular_dual_prime_candidate"`):
      1. Strictly rejects unsupported SBML dynamic constructs (rateRule, algebraicRule, event,
         non-integer stoichiometry) before structural analysis.
      2. Computes exact rational rank_Q(S) over Q and fails closed (exit code 2) if either
         prime P1=10^9+7 or P2=10^9+9 drops rank (e.g. adversarial dual-prime collisions).
      3. Runs Algorithm 1 independently over both P1 and P2 and asserts full consistency.
      4. If singular, independently verifies output-completeness (OC) and exact rational
         lambda_Q(M'_wit, E'_wit) < 0 over Q (fail closed if invalid).
      5. Reports regular outputs transparently as modular candidates (`certified_over_Q = false`),
         since agreement on global rank_Q(S) and two primes does not certify every submatrix
         rank or rational zero identity over Q.
  - Exact rational mode (`--exact-q`, `arithmetic_mode = "exact_Q"`):
      Executes the full universal column-LM lifting, matroid intersection, auxiliary digraph
      SCC condensation, and flux-support nullspaces directly in exact Q arithmetic (Fraction),
      setting `certified_over_Q = true`.
"""

import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import deque
from fractions import Fraction
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import sympy as sp

from sprint2_biomedical_atlas import P1, P2, parse_sbml, fast_universal_lm_ccf
from p1_gold_verification import (
    compute_ccf_flux_to_reaction_matrix,
    compute_exact_rational_positive_flux_support,
)


class UnsupportedSBMLConstructError(ValueError):
    """Raised when an SBML file uses constructs outside the supported reaction-network subset."""


class DualPrimeRankCollisionError(RuntimeError):
    """Raised when modular rank over P1 or P2 disagrees with exact rational rank_Q(S)."""


# ==================== Strict Structural SBML Pre-Check ====================

def audit_sbml_supported_subset(xml_path: str) -> None:
    """
    Explicitly reject unsupported SBML constructs at the structural CLI boundary:
      - <rateRule>, <algebraicRule>, <event>
      - non-integer stoichiometry on <speciesReference>
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    def sn(tag: str) -> str:
        return tag.split("}", 1)[1] if "}" in tag else tag

    unsupported: List[str] = []
    for el in root.iter():
        t = sn(el.tag)
        if t in ("rateRule", "algebraicRule", "event"):
            unsupported.append(t)
        elif t == "speciesReference" and "stoichiometry" in el.attrib:
            val = float(el.attrib["stoichiometry"])
            if abs(val - round(val)) > 1e-9:
                unsupported.append(f"non_int_stoich({el.attrib.get('species')}={val})")
    if unsupported:
        raise UnsupportedSBMLConstructError(
            f"Unsupported SBML constructs in {os.path.basename(xml_path)}: {sorted(set(unsupported))}. "
            "Supported subset: reaction-network models with integer stoichiometries and optional "
            "<assignmentRule>/<listOfModifiers> dependencies (no rateRule, algebraicRule, or event)."
        )


# ==================== Exact Rational (Q) Rank & Singularity Verification ====================

def exact_q_rank(mat: List[List[int]]) -> int:
    """Compute exact rank over Q via SymPy DomainMatrix (SymPy >= 1.13) or rref fallback (1.12)."""
    if not mat or not mat[0]:
        return 0
    M = sp.Matrix(mat)
    if hasattr(M, "to_DM"):
        _, pivs = M.to_DM().to_field().rref()
        return len(pivs)
    return int(M.rank())


def verify_singular_witness_exact_q(
    S_int: List[List[int]],
    R_pat: List[List[int]],
    M_wit: List[int],
    E_wit: List[int],
    rank_q_S: int,
) -> Tuple[bool, int]:
    """
    Independently verify over exact Q that (M_wit, E_wit) is:
      1. Output-complete: M_wit cap in(E \\ E_wit) == empty;
      2. Negative-surplus: lambda_Q(M_wit, E_wit) = rank_Q(S[:, E_wit]) + rank_Q(S[M\\M_wit, :]) - rank_Q(S) < 0.
    Returns (is_valid, lambda_q).
    """
    m = len(S_int)
    n = len(S_int[0]) if m else 0
    M_set = set(M_wit)
    E_set = set(E_wit)
    in_ext = {j for rho in range(n) if rho not in E_set for j in R_pat[rho]}
    if M_set & in_ext:
        return False, 0
    r_Ep = exact_q_rank([[S_int[i][rho] for rho in E_wit] for i in range(m)]) if E_wit else 0
    M_ext = [i for i in range(m) if i not in M_set]
    r_Mext = exact_q_rank([S_int[i] for i in M_ext]) if M_ext else 0
    lam_q = r_Ep + r_Mext - rank_q_S
    return (lam_q < 0), lam_q


# ==================== Full Exact Rational (Q) LM-CCF Engine (--exact-q) ====================

def _rref_q(mat: List[List[Fraction]]) -> Tuple[List[List[Fraction]], List[int]]:
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    M = [list(row) for row in mat]
    pivots: List[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = -1
        for i in range(r, rows):
            if M[i][c] != 0:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            M[r], M[piv] = M[piv], M[r]
        pv = M[r][c]
        row_r = [x / pv for x in M[r]]
        M[r] = row_r
        for i in range(rows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [M[i][j] - f * row_r[j] for j in range(cols)]
        pivots.append(c)
        r += 1
    return M, pivots


def _nullspace_q(mat: List[List[Fraction]]) -> List[List[Fraction]]:
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    R, pivots = _rref_q(mat)
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    K = len(free_cols)
    basis = [[Fraction(0)] * K for _ in range(cols)]
    for k, fc in enumerate(free_cols):
        basis[fc][k] = Fraction(1)
        for r_idx, pc in enumerate(pivots):
            basis[pc][k] = -R[r_idx][fc]
    return basis


def _invert_q(mat: List[List[Fraction]]) -> Optional[List[List[Fraction]]]:
    n = len(mat)
    if n == 0:
        return []
    aug = [list(mat[i]) + [Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = -1
        for i in range(c, n):
            if aug[i][c] != 0:
                piv = i
                break
        if piv == -1:
            return None
        if piv != c:
            aug[c], aug[piv] = aug[piv], aug[c]
        pv = aug[c][c]
        row_c = [x / pv for x in aug[c]]
        aug[c] = row_c
        for i in range(n):
            if i != c and aug[i][c] != 0:
                f = aug[i][c]
                aug[i] = [aug[i][j] - f * row_c[j] for j in range(2 * n)]
    return [row[n:] for row in aug]


def _matmul_q(A: List[List[Fraction]], B: List[List[Fraction]]) -> List[List[Fraction]]:
    r = len(A)
    k = len(A[0]) if r else 0
    c = len(B[0]) if B else 0
    out = [[Fraction(0)] * c for _ in range(r)]
    for i in range(r):
        Ai = A[i]
        oi = out[i]
        for t in range(k):
            a = Ai[t]
            if a != 0:
                Bt = B[t]
                for j in range(c):
                    if Bt[j] != 0:
                        oi[j] += a * Bt[j]
    return out


def _transpose_q(M: List[List[Fraction]]) -> List[List[Fraction]]:
    if not M:
        return []
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]


def exact_q_universal_lm_ccf(S_int: List[List[int]], R_pat: List[List[int]]) -> Tuple[dict, Optional[np.ndarray]]:
    """
    100% deterministic Algorithm 1 executed entirely in exact rational arithmetic (Q).
    Returns (res_dict, F_E_ccf_bool_array or None if singular).
    """
    m = len(S_int)
    n = len(S_int[0]) if m else 0
    N = n + m
    S_q = [[Fraction(x) for x in row] for row in S_int]

    C = _nullspace_q(S_q)
    D_T = _nullspace_q(_transpose_q(S_q))
    D = _transpose_q(D_T)
    _, piv_cols_S = _rref_q(S_q)
    s = len(piv_cols_S)
    V = [[S_q[i][c] for c in piv_cols_S] for i in range(m)]
    K = len(C[0]) if n and C else 0
    d = len(D)
    assert s + d == m and s + K == n

    nQ = K + s
    nT = m
    Q = [[Fraction(0)] * nQ for _ in range(N)]
    for rho in range(n):
        for k in range(K):
            Q[rho][k] = C[rho][k]
    for j in range(m):
        for col in range(s):
            Q[n + j][K + col] = -V[j][col]

    T_pat = [list(R_pat[rho]) for rho in range(n)] + [[j] for j in range(m)]
    col_to_rows: List[List[int]] = [[] for _ in range(nT)]
    for i, cols in enumerate(T_pat):
        for j in cols:
            col_to_rows[j].append(i)

    _, piv_rows = _rref_q(_transpose_q(Q)) if nQ > 0 else ([], [])
    assert len(piv_rows) == nQ
    B_Q = list(piv_rows)
    B_Q_pos = {r: k for k, r in enumerate(B_Q)}
    Q_sub = [Q[r] for r in B_Q]
    Q_sub_inv = _invert_q(Q_sub) if nQ > 0 else []
    assert Q_sub_inv is not None
    Q_hat = _matmul_q(Q, Q_sub_inv) if nQ > 0 else [[] for _ in range(N)]

    match_row = [-1] * N
    match_col = [-1] * nT
    for i in range(N):
        if i in B_Q_pos:
            continue
        for j in T_pat[i]:
            if match_col[j] == -1:
                match_row[i] = j
                match_col[j] = i
                break
    matched_count = sum(1 for x in match_row if x != -1)

    def pivot_Q_hat(a_in: int, k_col: int) -> None:
        piv = Q_hat[a_in][k_col]
        assert piv != 0
        for i in range(N):
            if Q_hat[i][k_col] != 0:
                Q_hat[i][k_col] /= piv
        row_a = Q_hat[a_in]
        for k2 in range(nQ):
            if k2 != k_col and row_a[k2] != 0:
                factor = row_a[k2]
                for i in range(N):
                    v_ik = Q_hat[i][k_col]
                    if v_ik != 0:
                        Q_hat[i][k2] -= factor * v_ik

    while matched_count < nT:
        parent: Dict[int, Optional[int]] = {}
        queue: deque = deque()
        for r in range(N):
            if match_row[r] == -1 and r not in B_Q_pos:
                parent[r] = None
                queue.append(r)
        target_node = None
        while queue and target_node is None:
            u = queue.popleft()
            if u < N:
                if u not in B_Q_pos:
                    row_u = Q_hat[u]
                    for k, q in enumerate(B_Q):
                        if q not in parent and row_u[k] != 0:
                            parent[q] = u
                            queue.append(q)
                for j in T_pat[u]:
                    if match_row[u] != j:
                        v = N + j
                        if v not in parent:
                            parent[v] = u
                            if match_col[j] == -1:
                                target_node = v
                                break
                            queue.append(v)
            else:
                j = u - N
                r = match_col[j]
                if r != -1 and r not in parent:
                    parent[r] = u
                    queue.append(r)

        if target_node is None:
            I_wit = sorted(u for u in parent if u < N)
            IE = [r for r in I_wit if r < n]
            IM = [r - n for r in I_wit if r >= n]
            in_IE = {j for rho in IE for j in R_pat[rho]}
            IM_oc = sorted(set(IM).union(in_IE))
            E_prime = sorted(rho for rho in range(n) if rho not in set(IE))
            M_prime = sorted(j for j in range(m) if j not in set(IM_oc))
            valid_oc, lam_q = verify_singular_witness_exact_q(S_int, R_pat, M_prime, E_prime, s)
            assert valid_oc and lam_q <= -(nT - matched_count) < 0
            return {
                "regular": False,
                "m": m, "n": n, "s": s, "d": d, "K": K,
                "max_matching": matched_count,
                "deficiency_rank": nT - matched_count,
                "witness_M_prime": M_prime,
                "witness_E_prime": E_prime,
                "witness_lambda": lam_q,
                "S_int": S_int,
            }, None

        path = []
        cur: Optional[int] = target_node
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()

        for idx in range(len(path) - 1):
            a, b = path[idx], path[idx + 1]
            if a < N and b < N:
                k = B_Q_pos[b]
                pivot_Q_hat(a, k)
                del B_Q_pos[b]
                B_Q[k] = a
                B_Q_pos[a] = k
        for idx in range(len(path) - 1):
            a, b = path[idx], path[idx + 1]
            if a >= N and b < N:
                j = a - N
                if match_row[b] == j:
                    match_row[b] = -1
                if match_col[j] == b:
                    match_col[j] = -1
        for idx in range(len(path) - 1):
            a, b = path[idx], path[idx + 1]
            if a < N and b >= N:
                j = b - N
                match_row[a] = j
                match_col[j] = a
        matched_count += 1

    # Auxiliary digraph G_aux
    adj = [set() for _ in range(N)]
    for i in range(N):
        if match_row[i] != -1:
            row_i = Q_hat[i]
            for k, q in enumerate(B_Q):
                if row_i[k] != 0:
                    adj[i].add(q)
            j = match_row[i]
            for ip in col_to_rows[j]:
                if ip != i:
                    adj[ip].add(i)

    # Iterative Tarjan SCC
    index_counter = 0
    indices = [-1] * N
    lowlink = [0] * N
    on_stack = [False] * N
    tarjan_stack: List[int] = []
    sccs_all: List[List[int]] = []
    for start in range(N):
        if indices[start] != -1:
            continue
        call_stack = [(start, iter(sorted(adj[start])))]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, iter(sorted(adj[w]))))
                elif on_stack[w]:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    pv = call_stack[-1][0]
                    if lowlink[v] < lowlink[pv]:
                        lowlink[pv] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    sccs_all.append(sorted(comp))

    sccs_all.reverse()
    num_all = len(sccs_all)
    node_to_scc = [0] * N
    for cid, comp in enumerate(sccs_all):
        for u in comp:
            node_to_scc[u] = cid

    dag = [set() for _ in range(num_all)]
    for u in range(N):
        cu = node_to_scc[u]
        for w in adj[u]:
            cw = node_to_scc[w]
            if cu != cw:
                dag[cu].add(cw)

    leq_all = [[False] * num_all for _ in range(num_all)]
    for a in range(num_all):
        vis = [False] * num_all
        q_bfs = deque([a])
        vis[a] = True
        while q_bfs:
            u = q_bfs.popleft()
            leq_all[a][u] = True
            for w in dag[u]:
                if not vis[w]:
                    vis[w] = True
                    q_bfs.append(w)

    active_idx, active_blocks, d_per_block, k_per_block = [], [], [], []
    for cid, comp in enumerate(sccs_all):
        Ea = sorted(u for u in comp if u < n)
        Ma = sorted(match_row[u] for u in comp if match_row[u] != -1)
        da = sum(1 for u in comp if u >= n and match_row[u] != -1)
        ka = sum(1 for u in comp if u < n and u in B_Q_pos)
        if Ea or Ma:
            active_idx.append(cid)
            active_blocks.append((Ma, Ea))
            d_per_block.append(da)
            k_per_block.append(ka)
        else:
            assert da == 0 and ka == 0 and len(comp) == 1 and comp[0] >= n

    p_act = len(active_blocks)
    leq = [[leq_all[active_idx[a]][active_idx[b]] for b in range(p_act)] for a in range(p_act)]
    hasse_ccf = [
        (a, b)
        for a in range(p_act)
        for b in range(p_act)
        if a != b and leq[a][b] and not any(c != a and c != b and leq[a][c] and leq[c][b] for c in range(p_act))
    ]
    blocks_with_D = {b for b in range(p_act) if d_per_block[b] > 0}
    sACR_species = sorted(
        j for a in range(p_act) for j in active_blocks[a][0]
        if all(not leq[a][b] for b in blocks_with_D)
    )
    E_cons = sorted(r for c in range(p_act) if any(leq[c][b] for b in blocks_with_D) for r in active_blocks[c][1])
    if E_cons:
        S_Econs = [[S_q[i][rho] for rho in E_cons] for i in range(m)]
        ns_cons = _nullspace_q(S_Econs)
        cons_flux_supp = {
            E_cons[idx_l] for idx_l in range(len(E_cons))
            if any(ns_cons[idx_l][col] != 0 for col in range(len(ns_cons[0])))
        }
    else:
        cons_flux_supp = set()
    global_flux_supp = {rho for rho in range(n) if K > 0 and any(C[rho][col] != 0 for col in range(K))}
    flux_sACR_active = sorted(global_flux_supp - cons_flux_supp)
    sym_degrees = [len(active_blocks[a][0]) - d_per_block[a] for a in range(p_act)]
    assert sum(sym_degrees) == s

    # Exact-Q Theorem 6(1) F_E matrix
    F_E_ccf = np.zeros((n, n), dtype=bool)
    for b in range(p_act):
        Eb = active_blocks[b][1]
        if not Eb:
            continue
        E_down = sorted(e for a in range(p_act) if leq[a][b] for e in active_blocks[a][1])
        if not E_down:
            continue
        S_sub = [[S_q[i][e] for e in E_down] for i in range(m)]
        ker_sub = _nullspace_q(S_sub)
        supp_b = {E_down[k] for k in range(len(E_down)) if any(ker_sub[k])}
        for rho in Eb:
            for sigma in supp_b:
                F_E_ccf[sigma, rho] = True

    res = {
        "regular": True,
        "m": m, "n": n, "s": s, "d": d, "K": K,
        "p_active": p_act,
        "active_blocks": active_blocks,
        "d_per_block": d_per_block,
        "k_per_block": k_per_block,
        "sym_degrees": sym_degrees,
        "leq": leq,
        "hasse_ccf": hasse_ccf,
        "sACR_species": sACR_species,
        "flux_sACR_active": flux_sACR_active,
        "global_flux_supp": global_flux_supp,
        "S_int": S_int,
    }
    return res, F_E_ccf


# ==================== Main CLI Analysis Orchestrator ====================

def _assert_dual_prime_agreement(res1: dict, res2: dict) -> None:
    if res1["regular"] != res2["regular"]:
        raise DualPrimeRankCollisionError("Dual-prime regularity disagreement between P1 and P2!")
    if not res1["regular"]:
        if res1["deficiency_rank"] != res2["deficiency_rank"] or res1["witness_lambda"] != res2["witness_lambda"]:
            raise DualPrimeRankCollisionError("Dual-prime singularity invariant disagreement between P1 and P2!")
        return
    blk1 = [(tuple(Ma), tuple(Ea)) for Ma, Ea in res1["active_blocks"]]
    blk2 = [(tuple(Ma), tuple(Ea)) for Ma, Ea in res2["active_blocks"]]
    if set(blk1) != set(blk2):
        raise DualPrimeRankCollisionError("Dual-prime active block partition disagreement between P1 and P2!")
    b2_map = {b: i for i, b in enumerate(blk2)}
    for a in range(res1["p_active"]):
        for b in range(res1["p_active"]):
            if res1["leq"][a][b] != res2["leq"][b2_map[blk1[a]]][b2_map[blk1[b]]]:
                raise DualPrimeRankCollisionError("Dual-prime poset disagreement between P1 and P2!")
    if res1["sACR_species"] != res2["sACR_species"] or res1["flux_sACR_active"] != res2["flux_sACR_active"]:
        raise DualPrimeRankCollisionError("Dual-prime s-ACR disagreement between P1 and P2!")


def analyze_sbml(
    xml_path: str,
    exclude_species: Set[str] = None,
    split_reversible: bool = True,
    run_lp: bool = True,
    exact_q: bool = False,
) -> Dict:
    # 1. Strictly audit supported SBML subset at the structural CLI boundary
    audit_sbml_supported_subset(xml_path)

    t0 = time.perf_counter()
    sp_ids, sp_names, rx_names, S_int, R_pat = parse_sbml(
        xml_path, split_reversible=split_reversible, exclude_species=exclude_species or set()
    )
    t_parse_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Always verify exact rational rank_Q(S) over Q (fail-closed guard against prime collisions!)
    t_rk0 = time.perf_counter()
    rank_q_S = exact_q_rank(S_int)
    t_rankq_ms = (time.perf_counter() - t_rk0) * 1000.0

    t1 = time.perf_counter()
    if exact_q:
        res_main, F_E_mat = exact_q_universal_lm_ccf(S_int, R_pat)
        t_ccf_ms = (time.perf_counter() - t1) * 1000.0
        arithmetic_mode = "exact_Q"
        certified_over_Q = True
        dual_primes: Optional[List[int]] = None
    else:
        res1 = fast_universal_lm_ccf(S_int, R_pat, P1)
        t_ccf_ms = (time.perf_counter() - t1) * 1000.0
        res2 = fast_universal_lm_ccf(S_int, R_pat, P2)

        # Fail-closed check against exact rational rank_Q(S)
        if res1["s"] != rank_q_S or res2["s"] != rank_q_S:
            raise DualPrimeRankCollisionError(
                f"FAIL CLOSED: Modular rank collision detected on {os.path.basename(xml_path)}! "
                f"Exact rank_Q(S) = {rank_q_S}, whereas rank_F_P1(S) = {res1['s']} (P1={P1}) "
                f"and rank_F_P2(S) = {res2['s']} (P2={P2}). "
                "Re-run with `--exact-q` for full exact rational (Q) certification."
            )
        _assert_dual_prime_agreement(res1, res2)
        res_main = res1
        arithmetic_mode = "modular_dual_prime_candidate"
        dual_primes = [P1, P2]
        if res_main["regular"]:
            F_E_p1 = compute_ccf_flux_to_reaction_matrix(res1, p=P1)
            F_E_p2 = compute_ccf_flux_to_reaction_matrix(res2, p=P2)
            if not np.array_equal(F_E_p1, F_E_p2):
                raise DualPrimeRankCollisionError("Dual-prime CCF F_E support disagreement between P1 and P2!")
            F_E_mat = F_E_p1
            # Global rank_Q(S) agreement + two primes do NOT certify all submatrix ranks/supports over Q!
            certified_over_Q = False
        else:
            F_E_mat = None
            # Independently certify the singular witness over exact Q (OC + lambda_Q < 0)
            valid_oc, lam_q = verify_singular_witness_exact_q(
                S_int, R_pat, res_main["witness_M_prime"], res_main["witness_E_prime"], rank_q_S
            )
            if not valid_oc:
                raise DualPrimeRankCollisionError(
                    f"FAIL CLOSED: Modular singularity witness failed exact-Q OC / lambda_Q < 0 check "
                    f"(lambda_Q = {lam_q}). Re-run with `--exact-q`."
                )
            res_main["witness_lambda_Q"] = lam_q
            # An exact-Q-verified OC witness with lambda_Q < 0 deterministically certifies singularity
            # (Theorem 7), though rank deficit nu is certified exact only under --exact-q.
            certified_over_Q = False

    m, n, s, d, K = res_main["m"], res_main["n"], res_main["s"], res_main["d"], res_main["K"]
    out: Dict = {
        "file": os.path.abspath(xml_path),
        "exclude_species": sorted(exclude_species or set()),
        "split_reversible": split_reversible,
        "arithmetic_mode": arithmetic_mode,
        "exact_Q_rank_S_verified": True,
        "certified_over_Q": certified_over_Q,
        "dual_prime_checked": dual_primes,
        "dimensions": {"m": m, "n": n, "s": s, "d": d, "K": K},
        "timing_ms": {
            "parse": round(t_parse_ms, 3),
            "exact_Q_rank_S": round(t_rankq_ms, 3),
            "lm_ccf": round(t_ccf_ms, 3),
        },
        "regular": bool(res_main["regular"]),
    }

    if run_lp:
        pos_supp, _, fk_certs = compute_exact_rational_positive_flux_support(S_int)
        pos_sp = {i for i in range(m) for rho in pos_supp if S_int[i][rho] != 0}
        out["exact_Q_positive_flux"] = {
            "certified_over_Q": True,
            "supported_reactions": len(pos_supp),
            "total_reactions": n,
            "farkas_excluded_reactions": [rx_names[r] for r in sorted(fk_certs.keys())],
        }
    else:
        pos_supp = None
        pos_sp = None

    if not res_main["regular"]:
        M_wit = res_main["witness_M_prime"]
        E_wit = res_main["witness_E_prime"]
        lam_q_val = res_main.get("witness_lambda_Q", res_main["witness_lambda"])
        out["singularity_certificate"] = {
            "singularity_witness_certified_over_Q": True,
            "output_complete_verified": True,
            "rank_deficit_nu": int(res_main["deficiency_rank"]),
            "witness_lambda_Q": int(lam_q_val),
            "M_wit": [sp_ids[i] for i in M_wit],
            "E_wit": [rx_names[r] for r in E_wit],
        }
        return out

    assert F_E_mat is not None
    sp_blk = {j: a for a, (Ma, _) in enumerate(res_main["active_blocks"]) for j in Ma}
    rx_blk = {rho: a for a, (_, Ea) in enumerate(res_main["active_blocks"]) for rho in Ea}
    X_E_ccf = [
        [bool(res_main["leq"][sp_blk[j]][rx_blk[rho]]) for rho in range(n)]
        for j in range(m)
    ]

    blocks_info = []
    for a, (Ma, Ea) in enumerate(res_main["active_blocks"]):
        blocks_info.append({
            "block_id": a,
            "d_a": int(res_main["d_per_block"][a]),
            "k_a": int(res_main["k_per_block"][a]),
            "deg_a": int(res_main["sym_degrees"][a]),
            "species": [sp_ids[i] for i in Ma],
            "reactions": [rx_names[r] for r in Ea],
        })

    jac_degrees = sorted([int(dg) for dg in res_main["sym_degrees"] if dg > 0], reverse=True)
    sacr_all = [sp_ids[i] for i in res_main["sACR_species"]] if d > 0 else []
    sacr_pos = [sp_ids[i] for i in res_main["sACR_species"] if pos_sp is not None and i in pos_sp] if d > 0 else []
    fsacr = [rx_names[r] for r in res_main["flux_sACR_active"]] if d > 0 else []

    out.update({
        "p_active": int(res_main["p_active"]),
        "hasse_edges": [[int(a), int(b)] for a, b in res_main["hasse_ccf"]],
        "jacobian_irreducible_degrees": jac_degrees,
        "blocks": blocks_info,
        "conservation_bearing_blocks": [a for a, da in enumerate(res_main["d_per_block"]) if da > 0],
        "species_sACR": None if d == 0 else {
            "all_structural": sacr_all,
            "in_exact_Q_positive_flux_support": sacr_pos if run_lp else None,
        },
        "flux_sACR": None if d == 0 else {
            "in_algebraic_ker_S": fsacr,
        },
        "X_E_nonzero_count": int(sum(sum(1 for v in row if v) for row in X_E_ccf)),
        "F_E_nonzero_count": int(F_E_mat.sum()),
        "species_ids": sp_ids,
        "reaction_names": rx_names,
        "X_E_support": X_E_ccf,
        "F_E_support": F_E_mat.tolist(),
    })
    return out


def print_summary(result: Dict) -> None:
    dim = result["dimensions"]
    print("=" * 88)
    print(f"LM-CCF Analysis: {os.path.basename(result['file'])}")
    print("=" * 88)
    if result["exclude_species"]:
        print(f"Excluded species: {result['exclude_species']}")
    mode_lbl = (
        "EXACT Q (certified_over_Q=true)"
        if result["arithmetic_mode"] == "exact_Q"
        else f"MODULAR CANDIDATE over F_{P1} x F_{P2} (exact rank_Q(S) verified; certified_over_Q=false — pass --exact-q for full Q proof)"
    )
    print(f"Arithmetic mode: {mode_lbl}")
    print(
        f"Dimensions: m={dim['m']} species, n={dim['n']} reactions, "
        f"s=rank_Q(S)={dim['s']}, d={dim['d']} conservation laws, K={dim['K']} cycles"
    )
    tm = result["timing_ms"]
    print(f"Timing: parse={tm['parse']:.2f} ms | exact_Q_rank_S={tm['exact_Q_rank_S']:.2f} ms | LM-CCF={tm['lm_ccf']:.2f} ms")
    if "exact_Q_positive_flux" in result:
        pf = result["exact_Q_positive_flux"]
        print(
            f"Exact-Q positive-flux cone supp_+(ker S): "
            f"{pf['supported_reactions']}/{pf['total_reactions']} reactions "
            f"(Farkas-excluded: {len(pf['farkas_excluded_reactions'])})"
        )

    if not result["regular"]:
        cert = result["singularity_certificate"]
        print("\nStatus: STRUCTURALLY SINGULAR (Theorem 7 exact-Q witness verified)")
        print(
            f"  Rank deficit nu = {cert['rank_deficit_nu']}, "
            f"exact-Q witness lambda_Q(M'_wit, E'_wit) = {cert['witness_lambda_Q']} < 0 (OC verified)"
        )
        print(f"  Witness species M'_wit ({len(cert['M_wit'])}): {cert['M_wit'][:12]}{' ...' if len(cert['M_wit']) > 12 else ''}")
        print(f"  Witness reactions E'_wit ({len(cert['E_wit'])}): {len(cert['E_wit'])} reactions")
        return

    status_tag = "CERTIFIED OVER Q" if result["certified_over_Q"] else "MODULAR CANDIDATE (NOT Q-CERTIFIED)"
    print(
        f"\nStatus: STRUCTURALLY REGULAR [{status_tag}] | p_act={result['p_active']} active blocks, "
        f"{len(result['hasse_edges'])} Hasse edges"
    )
    print(
        f"Theorem 3 Jacobian irreducible factors ({len(result['jacobian_irreducible_degrees'])}): "
        f"degrees = {result['jacobian_irreducible_degrees']}"
    )
    print(
        f"Entrywise reaction-perturbation nonzeros: "
        f"X_E={result['X_E_nonzero_count']}/{dim['m']*dim['n']}, "
        f"F_E={result['F_E_nonzero_count']}/{dim['n']*dim['n']}"
    )
    if dim["d"] == 0:
        print("Conservation-law adaptation (T5/T6b): vacuous (d = 0)")
    else:
        print(f"Conservation-bearing blocks P_D: {result['conservation_bearing_blocks']}")
        s_acr = result["species_sACR"]
        print(f"Theorem 5 structural species s-ACR (all): {s_acr['all_structural']}")
        if s_acr["in_exact_Q_positive_flux_support"] is not None:
            print(f"  Filtered to exact-Q supp_+(ker S):     {s_acr['in_exact_Q_positive_flux_support']}")
        f_acr = result["flux_sACR"]["in_algebraic_ker_S"]
        print(f"Theorem 6(2) structural flux s-ACR ({len(f_acr)}): {f_acr[:10]}{' ...' if len(f_acr) > 10 else ''}")

    print("\nActive CCF Blocks (P_act):")
    for blk in result["blocks"]:
        sp_preview = ", ".join(blk["species"][:6]) + (" ..." if len(blk["species"]) > 6 else "")
        print(
            f"  B{blk['block_id']:02d} (|M|={len(blk['species']):2d}, |E|={len(blk['reactions']):3d}, "
            f"d={blk['d_a']:2d}, k={blk['k_a']:3d}, deg={blk['deg_a']:2d}): [{sp_preview}]"
        )
    if result["hasse_edges"]:
        edges_str = ", ".join(f"B{a}->B{b}" for a, b in result["hasse_edges"][:20])
        if len(result["hasse_edges"]) > 20:
            edges_str += f" ... (+{len(result['hasse_edges']) - 20} more)"
        print(f"Hasse covering edges (u <=_LM w): {edges_str}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Universal Column-LM Lifting & CCF Analyzer for Conserved Chemical Reaction Networks (SBML L2/L3)."
    )
    parser.add_argument("sbml_xml", help="Path to an SBML L2/L3 XML file.")
    parser.add_argument(
        "--exclude-species",
        default="",
        help="Comma-separated SBML species IDs to exclude (e.g. certified waste sinks x13,x86,x87).",
    )
    parser.add_argument(
        "--no-split-reversible",
        action="store_true",
        help="Do not split reversible reactions with binary subtraction into forward/reverse steps.",
    )
    parser.add_argument(
        "--no-lp",
        action="store_true",
        help="Skip exact-Q LP/Farkas positive-flux feasibility certification.",
    )
    parser.add_argument(
        "--exact-q",
        action="store_true",
        help="Execute the full Algorithm 1 pipeline in exact rational (Q) arithmetic (certified_over_Q=true).",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional path to export full JSON results (including arithmetic_mode and certified_over_Q).",
    )
    args = parser.parse_args(argv)

    excl = {s.strip() for s in args.exclude_species.split(",") if s.strip()}
    try:
        result = analyze_sbml(
            args.sbml_xml,
            exclude_species=excl,
            split_reversible=not args.no_split_reversible,
            run_lp=not args.no_lp,
            exact_q=args.exact_q,
        )
    except (UnsupportedSBMLConstructError, DualPrimeRankCollisionError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print_summary(result)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\nExported JSON report to: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
