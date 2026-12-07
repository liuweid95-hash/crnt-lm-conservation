#!/usr/bin/env python3
"""
Sprint 2 (v2 - Full SBML L2/L3 + AssignmentRule Compliant):
High-Speed Exact Universal LM-CCF Engine for Curated BioModels Signaling Pathways
WITH Linear Conservation Laws.

Upgrades from v1 audit:
  1. SBML Level 2 default `reversible="true"` when attribute is omitted (verified against MathML
     binary `minus` so strictly unidirectional omitted-attr reactions are NOT falsely split).
     -> Achieves exact m=47, n=106 parity on BIOMD0000000407 (Schliemann2011) with [KTV26]!
  2. Recursive expansion of SBML `<assignmentRule>` variables appearing in `<kineticLaw>`
     (e.g., `LCKactive = LCKya + LCKyiya`, `CPactive = CP1 + CP2` in BIOMD0000000724 PD-1/TCR).
  3. Distinguishes genuine positive-steady-state s-ACR (species participating in reactions
     within supp(ker S)) from transient exhaustion s-ACR (irreversible drain intermediates).
  4. Automatic singularity repair check on BIOMD0000000019 & BIOMD0000000049 after pruning
     the exact Theorem-7-certified waste-sink species (`x13, x86, x87` and `proteosome`).
"""

import glob
import os
import random
import time
import xml.etree.ElementTree as ET
from collections import deque
from fractions import Fraction
from math import gcd
from typing import Dict, List, Set, Tuple

P1 = 1000000007
P2 = 1000000009


# ==================== Exact Modular Linear Algebra over F_p ====================

def mod_inv(a: int, p: int) -> int:
    return pow(a % p, p - 2, p)


def rref_mod(mat: List[List[int]], p: int) -> Tuple[List[List[int]], List[int]]:
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    M = [[x % p for x in row] for row in mat]
    pivots = []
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
        inv_val = mod_inv(M[r][c], p)
        row_r = M[r]
        for j in range(c, cols):
            row_r[j] = (row_r[j] * inv_val) % p
        for i in range(rows):
            if i != r and M[i][c] != 0:
                factor = M[i][c]
                row_i = M[i]
                for j in range(c, cols):
                    row_i[j] = (row_i[j] - factor * row_r[j]) % p
        pivots.append(c)
        r += 1
    return M, pivots


def nullspace_mod(mat: List[List[int]], p: int) -> List[List[int]]:
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    R, pivots = rref_mod(mat, p)
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    K = len(free_cols)
    basis = [[0] * K for _ in range(cols)]
    for k, fc in enumerate(free_cols):
        basis[fc][k] = 1
        for r_idx, pc in enumerate(pivots):
            basis[pc][k] = (-R[r_idx][fc]) % p
    return basis


def transpose(M: List[List[int]]) -> List[List[int]]:
    if not M:
        return []
    return [[M[i][j] for i in range(len(M))] for j in range(len(M[0]))]


def invert_mod(mat: List[List[int]], p: int):
    n = len(mat)
    aug = [[mat[i][j] % p for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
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
        inv_val = mod_inv(aug[c][c], p)
        row_c = aug[c]
        for j in range(c, 2 * n):
            row_c[j] = (row_c[j] * inv_val) % p
        for i in range(n):
            if i != c and aug[i][c] != 0:
                factor = aug[i][c]
                row_i = aug[i]
                for j in range(c, 2 * n):
                    row_i[j] = (row_i[j] - factor * row_c[j]) % p
    return [row[n:] for row in aug]


def matmul_mod(A: List[List[int]], B: List[List[int]], p: int) -> List[List[int]]:
    r, k = len(A), len(A[0]) if A else 0
    c = len(B[0]) if B else 0
    out = [[0] * c for _ in range(r)]
    for i in range(r):
        Ai = A[i]
        oi = out[i]
        for t in range(k):
            a = Ai[t]
            if a:
                Bt = B[t]
                for j in range(c):
                    oi[j] = (oi[j] + a * Bt[j]) % p
    return out


def nullspace_exact_rational(mat: List[List[int]]) -> List[List[Fraction]]:
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    M = [[Fraction(x) for x in row] for row in mat]
    pivots = []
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
        M[r] = [x / pv for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [M[i][j] - f * M[r][j] for j in range(cols)]
        pivots.append(c)
        r += 1
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    vecs = []
    for fc in free_cols:
        v = [Fraction(0)] * cols
        v[fc] = Fraction(1)
        for r_idx, pc in enumerate(pivots):
            v[pc] = -M[r_idx][fc]
        vecs.append(v)
    return vecs


# ==================== Fast Universal LM-CCF Algorithm over F_p ====================

def fast_universal_lm_ccf(S_int: List[List[int]], R_pat: List[List[int]], p: int):
    m = len(S_int)
    n = len(S_int[0]) if m else 0
    N = n + m

    C = nullspace_mod(S_int, p)
    D_T = nullspace_mod(transpose(S_int), p)
    D = transpose(D_T)
    _, piv_cols_S = rref_mod(S_int, p)
    s = len(piv_cols_S)
    V = [[S_int[i][c] % p for c in piv_cols_S] for i in range(m)]
    K = len(C[0]) if n else 0
    d = len(D)
    assert s + d == m and s + K == n

    nQ = K + s
    nT = m
    Q = [[0] * nQ for _ in range(N)]
    for rho in range(n):
        for k in range(K):
            Q[rho][k] = C[rho][k]
    for j in range(m):
        for col in range(s):
            Q[n + j][K + col] = (-V[j][col]) % p

    T_pat = [list(R_pat[rho]) for rho in range(n)] + [[j] for j in range(m)]
    col_to_rows = [[] for _ in range(nT)]
    for i, cols in enumerate(T_pat):
        for j in cols:
            col_to_rows[j].append(i)

    _, piv_rows = rref_mod(transpose(Q), p)
    assert len(piv_rows) == nQ
    B_Q = list(piv_rows)
    B_Q_pos = {r: k for k, r in enumerate(B_Q)}
    Q_sub = [Q[r] for r in B_Q]
    Q_sub_inv = invert_mod(Q_sub, p) if nQ > 0 else []
    Q_hat = matmul_mod(Q, Q_sub_inv, p) if nQ > 0 else [[] for _ in range(N)]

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

    def pivot_Q_hat(a_in: int, k_col: int):
        piv = Q_hat[a_in][k_col]
        assert piv != 0
        inv_p = mod_inv(piv, p)
        for i in range(N):
            if Q_hat[i][k_col]:
                Q_hat[i][k_col] = (Q_hat[i][k_col] * inv_p) % p
        row_a = Q_hat[a_in]
        for k2 in range(nQ):
            if k2 != k_col and row_a[k2] != 0:
                factor = row_a[k2]
                for i in range(N):
                    v_ik = Q_hat[i][k_col]
                    if v_ik:
                        Q_hat[i][k2] = (Q_hat[i][k2] - factor * v_ik) % p

    while matched_count < nT:
        parent = {}
        queue = deque()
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
                        if row_u[k] != 0 and q not in parent:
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
            I_wit = sorted([u for u in parent if u < N])
            IE = [r for r in I_wit if r < n]
            IM = [r - n for r in I_wit if r >= n]
            in_IE = {j for rho in IE for j in R_pat[rho]}
            IM_oc = sorted(set(IM).union(in_IE))
            E_prime = sorted([rho for rho in range(n) if rho not in set(IE)])
            M_prime = sorted([j for j in range(m) if j not in set(IM_oc)])
            rS_Ep = len(rref_mod([[S_int[i][rho] for rho in E_prime] for i in range(m)], p)[1]) if E_prime else 0
            rS_Mext = len(rref_mod([S_int[i] for i in IM_oc], p)[1]) if IM_oc else 0
            lam_oc = rS_Ep + rS_Mext - s
            return {
                "regular": False,
                "m": m, "n": n, "s": s, "d": d, "K": K,
                "max_matching": matched_count,
                "deficiency_rank": nT - matched_count,
                "witness_M_prime": M_prime,
                "witness_E_prime": E_prime,
                "witness_lambda": lam_oc,
                "C": C, "D": D, "S_int": S_int,
            }

        path = []
        cur = target_node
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

    index_counter = 0
    stack, on_stack = [], [False] * N
    index, lowlink = [-1] * N, [0] * N
    sccs = []
    for start in range(N):
        if index[start] != -1:
            continue
        call_stack = [(start, iter(adj[start]))]
        index[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            v, it = call_stack[-1]
            try:
                w = next(it)
                if index[w] == -1:
                    index[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, iter(adj[w])))
                elif on_stack[w]:
                    if index[w] < lowlink[v]:
                        lowlink[v] = index[w]
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    pv = call_stack[-1][0]
                    if lowlink[v] < lowlink[pv]:
                        lowlink[pv] = lowlink[v]
                if lowlink[v] == index[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))

    sccs.reverse()
    num_all = len(sccs)
    comp_of = {v: a for a, comp in enumerate(sccs) for v in comp}
    cond_adj = [set() for _ in range(num_all)]
    for u in range(N):
        cu = comp_of[u]
        for w in adj[u]:
            cw = comp_of[w]
            if cu != cw:
                cond_adj[cu].add(cw)

    leq_all = [[False] * num_all for _ in range(num_all)]
    for a in range(num_all):
        seen, st = {a}, [a]
        while st:
            x = st.pop()
            leq_all[a][x] = True
            for y in cond_adj[x]:
                if y not in seen:
                    seen.add(y)
                    st.append(y)

    active_idx = []
    active_blocks = []
    d_per_block = []
    k_per_block = []
    for idx, comp in enumerate(sccs):
        Ea = tuple(sorted(r for r in comp if r < n))
        Ma = tuple(sorted(match_row[r] for r in comp if match_row[r] != -1))
        da = sum(1 for r in comp if r >= n and match_row[r] != -1)
        ka = sum(1 for r in comp if r < n and match_row[r] == -1)
        if Ea or Ma:
            assert len(Ea) + da == len(Ma) + ka
            active_idx.append(idx)
            active_blocks.append((Ma, Ea))
            d_per_block.append(da)
            k_per_block.append(ka)
        else:
            assert da == 0 and ka == 0 and len(comp) == 1 and comp[0] >= n

    p_act = len(active_blocks)
    leq = [[leq_all[active_idx[a]][active_idx[b]] for b in range(p_act)] for a in range(p_act)]

    hasse_ccf = []
    for a in range(p_act):
        for b in range(p_act):
            if a != b and leq[a][b]:
                if not any(c != a and c != b and leq[a][c] and leq[c][b] for c in range(p_act)):
                    hasse_ccf.append((a, b))

    blocks_with_D = {b for b in range(p_act) if d_per_block[b] > 0}
    sACR_species = sorted([
        j for a in range(p_act) for j in active_blocks[a][0]
        if all(not leq[a][b] for b in blocks_with_D)
    ])

    E_cons = sorted([r for c in range(p_act) if any(leq[c][b] for b in blocks_with_D) for r in active_blocks[c][1]])
    if E_cons:
        S_Econs = [[S_int[i][rho] for rho in E_cons] for i in range(m)]
        ns_cons = nullspace_mod(S_Econs, p)
        cons_flux_supp = {E_cons[idx_l] for idx_l in range(len(E_cons)) if any(ns_cons[idx_l][col] != 0 for col in range(len(ns_cons[0])))}
    else:
        cons_flux_supp = set()
    global_flux_supp = {rho for rho in range(n) if any(C[rho][col] != 0 for col in range(K))}
    flux_sACR_active = sorted(global_flux_supp - cons_flux_supp)

    # Check which sACR species participate in active steady-state flux (non-dead-end)
    active_sp_in_flux = {i for i in range(m) for rho in global_flux_supp if S_int[i][rho] != 0}
    sACR_nontrivial = [j for j in sACR_species if j in active_sp_in_flux]

    sym_degrees = [len(active_blocks[a][0]) - d_per_block[a] for a in range(p_act)]
    assert sum(sym_degrees) == s

    return {
        "regular": True,
        "m": m, "n": n, "s": s, "d": d, "K": K,
        "p_all": num_all,
        "p_active": p_act,
        "active_blocks": active_blocks,
        "d_per_block": d_per_block,
        "k_per_block": k_per_block,
        "sym_degrees": sym_degrees,
        "leq": leq,
        "hasse_ccf": hasse_ccf,
        "sACR_species": sACR_species,
        "sACR_nontrivial": sACR_nontrivial,
        "flux_sACR_active": flux_sACR_active,
        "global_flux_supp": global_flux_supp,
        "C": C, "D": D, "S_int": S_int,
    }


def verify_against_direct_A_inv_mod(res: dict, R_pat: List[List[int]], p: int):
    m, n, d, K = res["m"], res["n"], res["d"], res["K"]
    C, D = res["C"], res["D"]
    N_A = n + d
    invs = []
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
                A[n + alpha][j] = D[alpha][j]
        A_inv = invert_mod(A, p)
        if not res["regular"]:
            assert A_inv is None
            return True
        assert A_inv is not None
        invs.append(A_inv)

    active_blocks = res["active_blocks"]
    leq = res["leq"]
    sp_blk = {j: a for a, (Ma, _) in enumerate(active_blocks) for j in Ma}
    rx_blk = {rho: a for a, (_, Ea) in enumerate(active_blocks) for rho in Ea}

    for j in range(m):
        for rho in range(n):
            nz = any(M[j][rho] != 0 for M in invs)
            assert nz == leq[sp_blk[j]][rx_blk[rho]], f"T4 mismatch at sp={j}, rxn={rho}"

    actual_sACR = sorted([j for j in range(m) if all(M[j][n + alpha] == 0 for M in invs for alpha in range(d))])
    assert actual_sACR == res["sACR_species"], f"T5 mismatch"

    if K > 0 and d > 0:
        F_rl_list = [matmul_mod(C, [M[m + k][n:n + d] for k in range(K)], p) for M in invs]
        actual_flux_sACR = sorted([
            rho for rho in res["global_flux_supp"]
            if all(F[rho][alpha] == 0 for F in F_rl_list for alpha in range(d))
        ])
        assert actual_flux_sACR == res["flux_sACR_active"], f"T6b mismatch"
    return True


# ==================== Spec-Compliant SBML L2/L3 + AssignmentRule Parser ====================

def _has_binary_minus(elem, strip_ns) -> bool:
    for node in elem.iter():
        if strip_ns(node.tag) == "apply":
            ch = list(node)
            if len(ch) >= 3 and strip_ns(ch[0].tag) == "minus":
                return True
    return False


def parse_sbml(xml_path: str, split_reversible: bool = True, exclude_species: Set[str] = None):
    """
    Spec-compliant SBML parser:
      - Respects SBML L2 default reversible="true" when omitted, splitting iff the kineticLaw
        actually contains a binary subtraction (reversible mass-action `v_fwd - v_rev`).
      - Recursively resolves `<assignmentRule>` variables referenced in `<kineticLaw>` into their
        dynamic species dependencies.
      - Optional `exclude_species` set (e.g. to prune diagnosed waste-sink species).
    """
    exclude_species = exclude_species or set()
    tree = ET.parse(xml_path)
    root = tree.getroot()
    sbml_level = int(root.attrib.get("level", "2"))

    def strip_ns(tag):
        return tag.split("}", 1)[1] if "}" in tag else tag

    model = None
    for elem in root.iter():
        if strip_ns(elem.tag) == "model":
            model = elem
            break
    assert model is not None

    # 1. Dynamic species
    sp_ids = []
    sp_names = {}
    for elem in model.iter():
        if strip_ns(elem.tag) == "species":
            sid = elem.attrib["id"]
            sname = elem.attrib.get("name", sid) or sid
            bc = elem.attrib.get("boundaryCondition", "false").lower() == "true"
            const = elem.attrib.get("constant", "false").lower() == "true"
            if not bc and not const and sid not in exclude_species:
                sp_ids.append(sid)
                sp_names[sid] = sname
    sp_set = set(sp_ids)

    # 2. Assignment rules (recursive transitive closure to dynamic species)
    raw_rules: Dict[str, Set[str]] = {}
    for elem in model.iter():
        if strip_ns(elem.tag) == "assignmentRule":
            var = elem.attrib.get("variable", "")
            cis = {ci.text.strip() for ci in elem.iter() if strip_ns(ci.tag) == "ci" and ci.text}
            raw_rules[var] = cis

    def resolve_to_species(tokens: Set[str]) -> Set[str]:
        out = set()
        seen = set()
        stack = list(tokens)
        while stack:
            t = stack.pop()
            if t in seen:
                continue
            seen.add(t)
            if t in sp_set:
                out.add(t)
            elif t in raw_rules:
                stack.extend(raw_rules[t])
        return out

    # 3. Reactions
    raw_rxns = []
    for elem in model.iter():
        if strip_ns(elem.tag) == "reaction":
            rid = elem.attrib["id"]
            rname = elem.attrib.get("name", rid) or rid
            if "reversible" in elem.attrib:
                rev_flag = elem.attrib["reversible"].lower() == "true"
            else:
                rev_flag = (sbml_level < 3)  # SBML L2 default is true!

            reactants, products, modifiers = {}, {}, set()
            kinetic_tokens = set()
            has_minus = False
            for child in elem:
                ctag = strip_ns(child.tag)
                if ctag == "listOfReactants":
                    for sr in child:
                        s = sr.attrib["species"]
                        st_f = float(sr.attrib.get("stoichiometry", "1"))
                        if abs(st_f - round(st_f)) > 1e-9:
                            raise ValueError(f"Non-integer reactant stoichiometry {st_f} for {s} in {rid}")
                        st = int(round(st_f))
                        if s in sp_set:
                            reactants[s] = reactants.get(s, 0) + st
                elif ctag == "listOfProducts":
                    for sr in child:
                        s = sr.attrib["species"]
                        st_f = float(sr.attrib.get("stoichiometry", "1"))
                        if abs(st_f - round(st_f)) > 1e-9:
                            raise ValueError(f"Non-integer product stoichiometry {st_f} for {s} in {rid}")
                        st = int(round(st_f))
                        if s in sp_set:
                            products[s] = products.get(s, 0) + st
                elif ctag == "listOfModifiers":
                    for mr in child:
                        s = mr.attrib["species"]
                        if s in sp_set:
                            modifiers.add(s)
                        elif s in raw_rules:
                            modifiers.update(resolve_to_species({s}))
                elif ctag == "kineticLaw":
                    has_minus = _has_binary_minus(child, strip_ns)
                    for ci in child.iter():
                        if strip_ns(ci.tag) == "ci" and ci.text:
                            kinetic_tokens.add(ci.text.strip())

            kinetic_sp = resolve_to_species(kinetic_tokens)

            net_fwd = {}
            for s in set(reactants) | set(products):
                diff = products.get(s, 0) - reactants.get(s, 0)
                if diff != 0:
                    net_fwd[s] = diff
            if not net_fwd:
                continue

            # Split reversible reaction iff rev_flag AND kineticLaw actually has binary minus
            if split_reversible and rev_flag and has_minus:
                extra_mods = modifiers | (kinetic_sp - set(reactants.keys()) - set(products.keys()))
                deps_f = set(reactants.keys()) | extra_mods
                deps_r = set(products.keys()) | extra_mods
                raw_rxns.append((f"{rid}_f", f"{rname} [fwd]", net_fwd, deps_f))
                net_rev = {s: -v for s, v in net_fwd.items()}
                raw_rxns.append((f"{rid}_r", f"{rname} [rev]", net_rev, deps_r))
            else:
                deps = kinetic_sp if kinetic_sp else (set(reactants.keys()) | modifiers)
                # Note: if kinetic_sp is empty (0-order synthesis like k12), keep empty!
                # Check if kineticLaw actually existed:
                if not kinetic_tokens:
                    deps = set(reactants.keys()) | modifiers
                raw_rxns.append((rid, rname, net_fwd, deps))

    active_sp = set()
    for _, _, net, deps in raw_rxns:
        active_sp.update(net.keys())
        active_sp.update(deps)
    sp_ids = [s for s in sp_ids if s in active_sp]
    sp_idx = {s: i for i, s in enumerate(sp_ids)}
    m = len(sp_ids)
    n = len(raw_rxns)

    S_int = [[0] * n for _ in range(m)]
    R_pat = []
    rxn_names = []
    for rho, (rid, rname, net, deps) in enumerate(raw_rxns):
        rxn_names.append(f"{rid}:{rname}")
        for s, val in net.items():
            S_int[sp_idx[s]][rho] = val
        R_pat.append(sorted([sp_idx[s] for s in deps if s in sp_idx]))

    return sp_ids, [sp_names[s] for s in sp_ids], rxn_names, S_int, R_pat


def format_conservation_laws(S_int: List[List[int]], sp_ids: List[str], max_show: int = 8) -> List[str]:
    vecs = nullspace_exact_rational(transpose(S_int))
    out = []
    for v in vecs[:max_show]:
        denoms = [x.denominator for x in v if x != 0]
        lcm = 1
        for dn in denoms:
            lcm = lcm * dn // gcd(lcm, dn)
        ints = [int(x * lcm) for x in v]
        for val in ints:
            if val != 0:
                if val < 0:
                    ints = [-x for x in ints]
                break
        terms = []
        for i, val in enumerate(ints):
            if val != 0:
                if val == 1:
                    terms.append(sp_ids[i])
                elif val == -1:
                    terms.append(f"-{sp_ids[i]}")
                else:
                    terms.append(f"{val}*{sp_ids[i]}")
        out.append(" + ".join(terms).replace("+ -", "- "))
    return out


def analyze_model(mid: str, xml_path: str, exclude_species: Set[str] = None, label_suffix: str = ""):
    sp_ids, sp_names, rxn_names, S_int, R_pat = parse_sbml(xml_path, split_reversible=True, exclude_species=exclude_species)

    t0 = time.perf_counter()
    res1 = fast_universal_lm_ccf(S_int, R_pat, P1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    res2 = fast_universal_lm_ccf(S_int, R_pat, P2)

    assert res1["regular"] == res2["regular"]
    if res1["regular"]:
        assert res1["active_blocks"] == res2["active_blocks"]
        assert res1["hasse_ccf"] == res2["hasse_ccf"]
        assert res1["d_per_block"] == res2["d_per_block"]
        assert res1["sACR_species"] == res2["sACR_species"]
        assert res1["flux_sACR_active"] == res2["flux_sACR_active"]

    gt_verified = False
    if res1["n"] + res1["d"] <= 260:
        verify_against_direct_A_inv_mod(res1, R_pat, P1)
        gt_verified = True

    m, n, s, d, K = res1["m"], res1["n"], res1["s"], res1["d"], res1["K"]
    tag = f"{mid}{label_suffix}"
    print(f"======================================================================")
    print(f"[{tag}] m={m}, n={n} | s={s}, d={d} cons, K={K} cyc | time={dt_ms:.2f} ms | GT A^-1={gt_verified}")

    if not res1["regular"]:
        wit_M = [sp_ids[i] for i in res1["witness_M_prime"]]
        wit_E = [rxn_names[r].split(":")[0] for r in res1["witness_E_prime"]]
        print(f"  STATUS: STRUCTURALLY SINGULAR (rank deficit={res1['deficiency_rank']}, witness lambda={res1['witness_lambda']} < 0)")
        print(f"    Witness M' ({len(wit_M)}): {wit_M[:12]}")
        print(f"    Witness E' ({len(wit_E)}): {wit_E[:12]}")
        return (tag, m, n, d, "SINGULAR", dt_ms, "-", "-", wit_M, res1)

    p_act = res1["p_active"]
    sym_degs = sorted([dg for dg in res1["sym_degrees"] if dg > 0], reverse=True)
    n_pure_cons = sum(1 for (Ma, Ea), da in zip(res1["active_blocks"], res1["d_per_block"]) if not Ea and da > 0)
    n_pure_cyc = sum(1 for (Ma, Ea), ka in zip(res1["active_blocks"], res1["k_per_block"]) if not Ma and ka > 0)

    print(f"  STATUS: REGULAR | Active CCF blocks p={p_act}, Hasse edges={len(res1['hasse_ccf'])} "
          f"(pure-cons={n_pure_cons}, pure-cycle={n_pure_cyc})")
    print(f"  Irreducible det(J_aug) factor degrees ({len(sym_degs)} factors, sum={sum(sym_degs)}): {sym_degs[:15]}")
    if d > 0:
        print(f"  Structural Species ACR ({len(res1['sACR_species'])}/{m}; in active flux={len(res1['sACR_nontrivial'])}): "
              f"{[sp_ids[i] for i in res1['sACR_species'][:12]]}")
        print(f"  Structural Active-Flux ACR ({len(res1['flux_sACR_active'])}/{len(res1['global_flux_supp'])}): "
              f"{[rxn_names[r].split(':')[0] for r in res1['flux_sACR_active'][:10]]}")

    in_deg = [0] * p_act
    for a, b in res1["hasse_ccf"]:
        in_deg[b] += 1
    sources = [a for a in range(p_act) if in_deg[a] == 0]
    print(f"  Minimal Buffering Modules (sources, {len(sources)} total):")
    for a in sources[:5]:
        Ma, Ea = res1["active_blocks"][a]
        print(f"    - Blk {a} (|M|={len(Ma)}, |E|={len(Ea)}, d={res1['d_per_block'][a]}, k={res1['k_per_block'][a]}, deg={res1['sym_degrees'][a]}): "
              f"M={[sp_ids[i] for i in Ma[:6]]}, E={[rxn_names[r].split(':')[0] for r in Ea[:6]]}")

    if sym_degs:
        max_deg = max(res1["sym_degrees"])
        core_a = res1["sym_degrees"].index(max_deg)
        Ma, Ea = res1["active_blocks"][core_a]
        print(f"  Largest Irreducible Bifurcation Core: Blk {core_a} "
              f"(deg={max_deg}, |M|={len(Ma)}, |E|={len(Ea)}, d={res1['d_per_block'][core_a]}, k={res1['k_per_block'][core_a]})")
        print(f"    Species (first 10): {[sp_ids[i] for i in Ma[:10]]}")

    return (tag, m, n, d, f"p={p_act}, E={len(res1['hasse_ccf'])}", dt_ms,
            f"{len(res1['sACR_species'])}/{m}", f"{len(sym_degs)} (max {sym_degs[0] if sym_degs else 0})", [], res1)


def main():
    bdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "biomodels")
    files = sorted(glob.glob(os.path.join(bdir, "BIOMD*.xml")))
    print(f"======== SPRINT 2 (v2 SPEC-COMPLIANT): CURATED BIOMODELS SIGNALING ATLAS ({len(files)} models) ========\n")
    rows = []
    for xml_path in files:
        mid = os.path.basename(xml_path).replace(".xml", "")
        row = analyze_model(mid, xml_path)
        rows.append(row[:8])
        # If singular with E'==empty (pure sink species!), immediately test sink-pruned repair!
        if row[4] == "SINGULAR" and row[8] and not row[9]["witness_E_prime"]:
            sink_set = set(row[8])
            print(f"  --> [Theorem 7 Auto-Repair Test] Pruning diagnosed pure-sink species {sorted(sink_set)}...")
            rep = analyze_model(mid, xml_path, exclude_species=sink_set, label_suffix="*")
            rows.append(rep[:8])

    print("\n\n================ SUMMARY TABLE (v2 SPEC-COMPLIANT) ================")
    print(f"{'Model':17s} | {'m':>3s} | {'n':>3s} | {'d':>2s} | {'Active Poset':16s} | {'Time(ms)':>8s} | {'s-ACR':>7s} | {'det(J) Factors':16s}")
    print("-" * 94)
    for r in rows:
        print(f"{r[0]:17s} | {r[1]:3d} | {r[2]:3d} | {r[3]:2d} | {r[4]:16s} | {r[5]:8.2f} | {r[6]:>7s} | {r[7]:16s}")


if __name__ == "__main__":
    main()
