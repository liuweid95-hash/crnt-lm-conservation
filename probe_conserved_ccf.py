#!/usr/bin/env python3
"""
Phase 1 Exact Symbolic Probe:
Doubly-Layered Mixed Matrices (A = [[R, C], [D, 0]]) & Okada-Mochizuki Buffering Lattices
for Chemical Reaction Networks WITH Linear Conservation Laws.

Tests four fundamental conjectures on biological benchmarks + random regular conserved networks:
  (T1) Determinant irreducibility: Does det(A) factor into EXACTLY the symbolic diagonal blocks
       of the Birkhoff poset of buffering structures (or can a buffering-irreducible block be reducible)?
  (T2) Inverse block density (Generalized Theorem A & B):
       For A_bar in Birkhoff block-upper-triangular form, is A_bar^{-1}[a, b] ALWAYS fully dense
       when v_a <= v_b? Specifically, check ALL FOUR sub-blocks (M<-E, M<-D, K<-E, K<-D),
       with special attention to whether species-to-reaction sensitivity S_xk (M<-E) is ALWAYS
       all-or-none between blocks v_a <= v_b!
  (T3) Reaction-set uniqueness: Can two distinct buffering structures share the same reaction set E'?
  (T4) Structural ACR characterization: Does species X_m have (A^{-1})_{m, D} == 0 iff no block
       with d_b > 0 satisfies v_a <= v_b?
"""

import itertools
import random
from typing import Dict, List, Set, Tuple
import sympy as sp


def nullspace_matrix(M: sp.Matrix) -> sp.Matrix:
    """Return matrix whose columns form a basis of ker(M) over Q."""
    ns = M.nullspace()
    if not ns:
        return sp.zeros(M.cols, 0)
    return sp.Matrix.hstack(*ns)


def left_nullspace_matrix(M: sp.Matrix) -> sp.Matrix:
    """Return matrix whose rows form a basis of ker(M^T) over Q."""
    ns = M.T.nullspace()
    if not ns:
        return sp.zeros(0, M.rows)
    return sp.Matrix.vstack(*[v.T for v in ns])


def build_symbolic_A(S_minus: sp.Matrix, S_plus: sp.Matrix):
    """Build S, R, C, D, and augmented sensitivity matrix A = [[R, C], [D, 0]]."""
    m, n = S_minus.shape
    S = S_plus - S_minus
    C = nullspace_matrix(S)          # n x K
    D = left_nullspace_matrix(S)     # d x m
    K = C.cols
    d = D.rows
    assert n + d == m + K

    syms = {}
    R = sp.zeros(n, m)
    for rho in range(n):
        for i in range(m):
            if S_minus[i, rho] != 0:
                s = sp.Symbol(f"r_{rho}_{i}")
                syms[(rho, i)] = s
                R[rho, i] = s

    A = sp.Matrix.vstack(
        sp.Matrix.hstack(R, C),
        sp.Matrix.hstack(D, sp.zeros(d, K))
    )
    return S, R, C, D, A, syms


def is_regular_fast(A: sp.Matrix, syms: dict, trials: int = 3) -> bool:
    """Fast randomized polynomial identity test for det(A) != 0, confirmed over Z."""
    for seed in range(trials):
        rng = random.Random(1000 + seed)
        sub = {s: rng.randint(2, 97) for s in syms.values()}
        if A.subs(sub).det() != 0:
            return True
    return False


def enumerate_buffering_structures(S_minus: sp.Matrix, S: sp.Matrix, C: sp.Matrix, D: sp.Matrix):
    """
    Brute-force exact enumeration of all output-complete subnetworks gamma = (M', E')
    with influence index lambda(M', E') = -|M'| + |E'| - kappa(E') + rank(D[:, M']) == 0.
    Suitable for small/medium networks (m + n <= 16).
    """
    m, n = S.shape
    K = C.cols
    d = D.rows

    # Precompute for each species i the set of reactions consuming i
    out_rxns = [frozenset(rho for rho in range(n) if S_minus[i, rho] != 0) for i in range(m)]

    # Precompute rank(D[:, M']) for all subsets M'
    rank_D = {}
    for mask in range(1 << m):
        cols = [i for i in range(m) if (mask >> i) & 1]
        if not cols or d == 0:
            rank_D[mask] = 0
        else:
            rank_D[mask] = D[:, cols].rank()

    # Precompute |E'| - kappa(E') = rank(S[:, E']) for all subsets E'
    rank_S = {}
    for mask in range(1 << n):
        cols = [rho for rho in range(n) if (mask >> rho) & 1]
        if not cols:
            rank_S[mask] = 0
        else:
            rank_S[mask] = S[:, cols].rank()

    buffering = []
    min_lambda = 10**9
    for emask in range(1 << n):
        e_set = frozenset(rho for rho in range(n) if (emask >> rho) & 1)
        # Largest output-complete species set M_oc(E')
        m_oc = [i for i in range(m) if out_rxns[i].issubset(e_set)]
        rS = rank_S[emask]
        # Iterate over all subsets of m_oc
        for r in range(len(m_oc) + 1):
            for comb in itertools.combinations(m_oc, r):
                mmask = 0
                for i in comb:
                    mmask |= (1 << i)
                lam = rS - len(comb) + rank_D[mmask]
                if lam < min_lambda:
                    min_lambda = lam
                if lam == 0:
                    buffering.append((frozenset(comb), e_set))
    return buffering, min_lambda


def birkhoff_poset_from_lattice(buffering: List[Tuple[frozenset, frozenset]], m: int, n: int):
    r"""
    Given distributive lattice B(N) of buffering structures (M', E') in 2^(M U E),
    extract the unique Birkhoff partition M U E = v_1 U ... U v_p and partial order <=
    where v_a <= v_b iff (for all gamma in B(N): v_b subset gamma => v_a subset gamma).
    Note orientation:
      If gamma is a buffering structure, it is a DOWN-SET (order ideal) of (P, <=):
      v_b in J and v_a <= v_b => v_a in J.
      Then A_bar with blocks ordered in topological order (v_1, ..., v_p where v_a <= v_b => a <= b)
      is UPPER block-triangular: A_bar[a, b] = 0 for a > b!
      Wait: check carefully!
      In gamma_1 (smallest non-empty buffering structure), rows/cols of gamma_1 go in TOP-LEFT block (index 1).
      For bottom-left to be ZERO: rows OUTSIDE gamma_1 (indices > 1) must have ZERO in columns INSIDE gamma_1 (index 1)!
      Let's double check:
        If gamma = (M', E') is in TOP-LEFT:
        - Bottom-left R block is R[E \ E', M'] = 0 (output-completeness!) -> YES!
        - Bottom-left C block is C[E \ E', K_int] = 0 (cycles supported in E'!) -> YES!
        - Bottom-left D block is D[D_ext, M'] = 0 (conservation laws vanishing on M'!) -> YES!
      Therefore: top-left = down-set (order ideal J)!
      So if v_a <= v_b (meaning every buffering structure containing v_b also contains v_a),
      then v_a appears BEFORE v_b (a <= b), so A_bar is UPPER block-triangular!
      AND A_bar^{-1}[a, b] != 0 ONLY WHEN v_a <= v_b!
    """
    # Represent each buffering structure as a subset of tagged elements ('M', i) and ('E', rho)
    univ = frozenset([('M', i) for i in range(m)] + [('E', rho) for rho in range(n)])
    lat = sorted(
        [frozenset([('M', i) for i in M_] + [('E', rho) for rho in E_]) for M_, E_ in buffering],
        key=len
    )
    assert frozenset() in lat and univ in lat, "Lattice must contain empty and full network!"

    # Build a maximal ascending chain empty = g_0 < g_1 < ... < g_p = univ
    chain = [frozenset()]
    cur = frozenset()
    lat_set = set(lat)
    while cur != univ:
        # Find minimal element strictly containing cur
        cands = [g for g in lat if cur < g]
        nxt = min(cands, key=len)
        chain.append(nxt)
        cur = nxt

    blocks = []
    for a in range(1, len(chain)):
        diff = chain[a] - chain[a - 1]
        Ma = sorted([x[1] for x in diff if x[0] == 'M'])
        Ea = sorted([x[1] for x in diff if x[0] == 'E'])
        blocks.append((Ma, Ea, diff))

    p = len(blocks)
    # Partial order: v_a <= v_b iff every g in lat containing v_b also contains v_a
    leq = [[False] * p for _ in range(p)]
    for a in range(p):
        for b in range(p):
            ba, bb = blocks[a][2], blocks[b][2]
            if all((not bb.issubset(g)) or ba.issubset(g) for g in lat):
                leq[a][b] = True

    return blocks, leq, chain


def build_canonical_block_A(S: sp.Matrix, R: sp.Matrix, C: sp.Matrix, D: sp.Matrix,
                            blocks, leq):
    """
    Construct the canonical upper block-triangular representative A_bar obtained by:
      - permuting reactions E along blocks E_1, ..., E_p
      - permuting species M along blocks M_1, ..., M_p
      - choosing a basis of ker(S) adapted to the Birkhoff chain (and reduced to minimize off-diagonal fill)
      - choosing a basis of coker(S) adapted to the Birkhoff chain (and reduced to minimize off-diagonal fill)
    Also returns exact block index metadata.
    """
    m, n = S.shape
    K = C.cols
    d = D.rows
    p = len(blocks)

    # Adapted basis for C = ker(S):
    # For each a, find cycles supported in E(gamma_a) that extend those in E(gamma_{a-1})
    # Better yet: find cycles supported in E(down-set(v_a))!
    E_down = []
    M_down = []
    for a in range(p):
        Ed = sorted([rho for c in range(p) if leq[c][a] for rho in blocks[c][1]])
        Md = sorted([i for c in range(p) if leq[c][a] for i in blocks[c][0]])
        E_down.append(Ed)
        M_down.append(Md)

    # Build basis columns of C block-by-block respecting down-sets!
    # A cycle in block a should be supported inside E_down[a] (so zero on all blocks c NOT <= a!).
    C_cols = []
    C_block_owner = []
    cur_C_mat = sp.zeros(n, 0)
    for a in range(p):
        # Compute ker(S[:, E_down[a]]) embedded into R^n
        Ed = E_down[a]
        if Ed:
            ns = S[:, Ed].nullspace()
            for v in ns:
                full_v = sp.zeros(n, 1)
                for idx_local, rho in enumerate(Ed):
                    full_v[rho, 0] = v[idx_local, 0]
                test = sp.Matrix.hstack(cur_C_mat, full_v) if cur_C_mat.cols > 0 else full_v
                if test.rank() > cur_C_mat.rank():
                    cur_C_mat = test
                    C_cols.append(full_v)
                    C_block_owner.append(a)
    assert len(C_cols) == K, f"Expected {K} cycle basis vectors, got {len(C_cols)}"
    C_adapted = sp.Matrix.hstack(*C_cols) if K > 0 else sp.zeros(n, 0)

    # Build basis rows of D block-by-block respecting UP-sets!
    # Wait: a conservation row in block a must vanish on all M_c with c < a (in fact all c NOT >= a!).
    # So its support must be contained in M_up[a] = Union_{c >= a} M_c!
    # Process in REVERSE order a = p-1 down to 0 so we capture conservation laws supported in M_up[a]!
    M_up = []
    for a in range(p):
        Mu = sorted([i for c in range(p) if leq[a][c] for i in blocks[c][0]])
        M_up.append(Mu)

    D_rows_per_block = [[] for _ in range(p)]
    cur_D_mat = sp.zeros(0, m)
    for a in range(p - 1, -1, -1):
        Mu = M_up[a]
        # Conservation laws w in ker(S^T) supported in Mu:
        # i.e. w[j] = 0 for j not in Mu, and S[Mu, :]^T w_Mu = 0!
        if Mu:
            ns = S[Mu, :].T.nullspace()
            for v in ns:
                full_w = sp.zeros(1, m)
                for idx_local, i in enumerate(Mu):
                    full_w[0, i] = v[idx_local, 0]
                test = sp.Matrix.vstack(cur_D_mat, full_w) if cur_D_mat.rows > 0 else full_w
                if test.rank() > cur_D_mat.rank():
                    cur_D_mat = test
                    D_rows_per_block[a].append(full_w)
    D_rows = []
    D_block_owner = []
    for a in range(p):
        for w in D_rows_per_block[a]:
            D_rows.append(w)
            D_block_owner.append(a)
    assert len(D_rows) == d, f"Expected {d} conservation basis vectors, got {len(D_rows)}"
    D_adapted = sp.Matrix.vstack(*D_rows) if d > 0 else sp.zeros(0, m)

    # Assemble A_bar with rows and columns grouped by block a = 0..p-1
    row_labels = []   # ('E', rho) or ('D', d_idx)
    col_labels = []   # ('M', i) or ('C', c_idx)
    block_row_slices = []
    block_col_slices = []

    row_order_A = []  # indices in adapted [[R, C_adapted], [D_adapted, 0]]
    col_order_A = []

    for a in range(p):
        r0 = len(row_order_A)
        c0 = len(col_order_A)
        for rho in blocks[a][1]:
            row_order_A.append(rho)
            row_labels.append(('E', rho))
        for d_idx, owner in enumerate(D_block_owner):
            if owner == a:
                row_order_A.append(n + d_idx)
                row_labels.append(('D', d_idx))
        for i in blocks[a][0]:
            col_order_A.append(i)
            col_labels.append(('M', i))
        for c_idx, owner in enumerate(C_block_owner):
            if owner == a:
                col_order_A.append(m + c_idx)
                col_labels.append(('C', c_idx))
        r1 = len(row_order_A)
        c1 = len(col_order_A)
        assert (r1 - r0) == (c1 - c0), f"Block {a} not square: {r1-r0} vs {c1-c0}"
        block_row_slices.append((r0, r1))
        block_col_slices.append((c0, c1))

    A_full = sp.Matrix.vstack(
        sp.Matrix.hstack(R, C_adapted),
        sp.Matrix.hstack(D_adapted, sp.zeros(d, K))
    )
    A_bar = A_full[row_order_A, col_order_A]

    # Verify CCF1 & CCF2 (zero below diagonal and between incomparable blocks!)
    for a in range(p):
        ra0, ra1 = block_row_slices[a]
        for b in range(p):
            cb0, cb1 = block_col_slices[b]
            sub = A_bar[ra0:ra1, cb0:cb1]
            if not leq[a][b]:
                assert sub == sp.zeros(ra1 - ra0, cb1 - cb0), \
                    f"Nonzero block ({a},{b}) despite not v_{a} <= v_{b}!\n{sub}"

    return A_bar, block_row_slices, row_labels, col_labels, C_adapted, D_adapted


def analyze_network(name: str, S_minus: sp.Matrix, S_plus: sp.Matrix, verbose: bool = True, exact_inv: bool = True):
    m, n = S_minus.shape
    S, R, C, D, A, syms = build_symbolic_A(S_minus, S_plus)
    d, K = D.rows, C.cols
    if not is_regular_fast(A, syms):
        if verbose:
            print(f"[{name}] SKIP: Singular (det(A) == 0)")
        return None

    buffering, min_lam = enumerate_buffering_structures(S_minus, S, C, D)
    assert min_lam == 0, f"[{name}] min_lambda = {min_lam} != 0!"

    # Check T3: multiple buffering structures with same E'?
    by_E = {}
    for M_, E_ in buffering:
        by_E.setdefault(E_, []).append(M_)
    dup_E = {E_: Ms for E_, Ms in by_E.items() if len(Ms) > 1}

    blocks, leq, chain = birkhoff_poset_from_lattice(buffering, m, n)
    p = len(blocks)
    A_bar, slices, rlabels, clabels, C_ad, D_ad = build_canonical_block_A(S, R, C, D, blocks, leq)

    res = {
        "name": name, "m": m, "n": n, "d": d, "K": K, "p": p,
        "num_buffering": len(buffering),
        "dup_E_count": len(dup_E),
        "dup_E": dup_E,
        "reducible_diag_blocks": [],
        "sparse_diag_blocks": [],
        "sparse_offdiag_ME": [],     # M<-E (species sensitivity to reaction rate!)
        "sparse_offdiag_MD": [],     # M<-D (species sensitivity to conserved total!)
        "sparse_offdiag_CE": [],     # C<-E
        "sparse_offdiag_CD": [],     # C<-D
        "unexpected_nonzero": [],
        "sACR_species_actual": [],
        "sACR_species_poset": [],
    }

    # Check T1: irreducibility of each diagonal block determinant (only if size <= 7; else note)
    for a in range(p):
        r0, r1 = slices[a]
        blk = A_bar[r0:r1, r0:r1]
        if blk.free_symbols and blk.rows <= 7:
            det_poly = blk.det()
            factors = sp.factor_list(det_poly)[1]
            nonconst = [(f, mult) for f, mult in factors if f.free_symbols]
            total_deg_factors = sum(mult for _, mult in nonconst)
            if total_deg_factors > 1:
                res["reducible_diag_blocks"].append((a, blk.shape[0], str(sp.factor(det_poly))))

    # Check T2 & T4: fast exact rational Schwartz-Zippel over Q (6 independent random prime points)
    # Any suspected zero entry inside leq[a][b] can be symbolically double-checked!
    if exact_inv and A_bar.rows <= 5:
        A_inv = A_bar.inv()
        is_nonzero = lambda i, j: sp.simplify(A_inv[i, j]) != 0
    else:
        invs = []
        primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233]
        for seed in range(6):
            rng = random.Random(7777 + seed * 31)
            sub = {s: sp.Integer(rng.choice(primes) * rng.randint(1, 7) + seed) for s in syms.values()}
            Am = A_bar.subs(sub)
            if Am.det() != 0:
                invs.append(Am.inv())
        assert invs, f"[{name}] All 6 random evaluations were singular!"
        is_nonzero = lambda i, j: any(M[i, j] != 0 for M in invs)

    for a in range(p):
        ra0, ra1 = slices[a]
        for b in range(p):
            cb0, cb1 = slices[b]
            for i in range(ra0, ra1):
                for j in range(cb0, cb1):
                    nz = is_nonzero(i, j)
                    if not leq[a][b]:
                        if nz:
                            res["unexpected_nonzero"].append((a, b, clabels[i], rlabels[j]))
                    else:
                        if not nz:
                            ct, rt = clabels[i][0], rlabels[j][0]
                            info = (a, b, clabels[i], rlabels[j])
                            if a == b:
                                res["sparse_diag_blocks"].append(info)
                            else:
                                key = f"sparse_offdiag_{ct}{rt}"
                                res[key].append(info)

    # Check T4: Structural ACR species (species X_i whose entire D-row in A_bar^{-1} is zero)
    d_cols_inv = [j for j, (rt, _) in enumerate(rlabels) if rt == 'D']
    blocks_with_D = {b for b in range(p) if any(rlabels[j][0] == 'D' for j in range(*slices[b]))}
    for i, (ct, sp_idx) in enumerate(clabels):
        if ct == 'M':
            if all(not is_nonzero(i, j) for j in d_cols_inv):
                res["sACR_species_actual"].append(sp_idx)
            # Find block a of species sp_idx
            a_owner = next(a for a in range(p) if slices[a][0] <= i < slices[a][1])
            if all(not leq[a_owner][b] for b in blocks_with_D):
                res["sACR_species_poset"].append(sp_idx)

    res["sACR_species_actual"].sort()
    res["sACR_species_poset"].sort()

    if verbose:
        print(f"\n=== {name} (m={m}, n={n}, d={d}, K={K}) ===")
        print(f"  Buffering structures: {len(buffering)}, Birkhoff blocks p={p}, dup_E={len(dup_E)}")
        for a in range(p):
            r0, r1 = slices[a]
            print(f"    Block {a}: M={blocks[a][0]}, E={blocks[a][1]}, size={r1-r0}, "
                  f"rows={rlabels[r0:r1]}, cols={clabels[r0:r1]}")
        edges = [(a, b) for a in range(p) for b in range(p) if a != b and leq[a][b]]
        print(f"  Poset relations (v_a < v_b): {edges}")
        print(f"  [T1] Reducible diag blocks: {res['reducible_diag_blocks']}")
        print(f"  [T2] Sparse diag entries: {res['sparse_diag_blocks']}")
        print(f"  [T2] Sparse offdiag M<-E: {res['sparse_offdiag_ME']}")
        print(f"  [T2] Sparse offdiag M<-D: {res['sparse_offdiag_MD']}")
        print(f"  [T2] Sparse offdiag C<-E: {res['sparse_offdiag_CE']}")
        print(f"  [T2] Sparse offdiag C<-D: {res['sparse_offdiag_CD']}")
        print(f"  [T3] Duplicate E' buffering sets: {len(dup_E)}")
        print(f"  [T4] s-ACR actual={res['sACR_species_actual']} vs poset={res['sACR_species_poset']}")

    return res


def rxns_to_matrices(species: List[str], rxns: List[Tuple[Dict[str, int], Dict[str, int]]]):
    idx = {s: i for i, s in enumerate(species)}
    m, n = len(species), len(rxns)
    Sm = sp.zeros(m, n)
    Sp = sp.zeros(m, n)
    for rho, (lhs, rhs) in enumerate(rxns):
        for s, coeff in lhs.items():
            Sm[idx[s], rho] = coeff
        for s, coeff in rhs.items():
            Sp[idx[s], rho] = coeff
    return Sm, Sp


def run_benchmarks():
    print("################ PART 1: BIOLOGICAL BENCHMARKS ################")
    # 1. Hirono 2021 Example 4 (4 species, 5 rxns, d=1)
    # 0 -> v1, v1 -> v2, v2 -> 0, v1+v2 -> v1+v2+v3+v4? Check S: ker S = (1,1,1,0,0),(0,0,0,1,1); coker S = (0,0,1,-1)
    # e1: 0->v1, e2: v1->v2, e3: v2->0, e4: v1+v2 -> v1+v2+v3+v4, e5: v3+v4 -> 0
    Sm, Sp = rxns_to_matrices(
        ["v1", "v2", "v3", "v4"],
        [
            ({}, {"v1": 1}),
            ({"v1": 1}, {"v2": 1}),
            ({"v2": 1}, {}),
            ({"v1": 1, "v2": 1}, {"v1": 1, "v2": 1, "v3": 1, "v4": 1}),
            ({"v3": 1, "v4": 1}, {}),
        ]
    )
    analyze_network("Hirono-2021-Ex4", Sm, Sp)

    # 2. Open Michaelis-Menten (4 species, 5 rxns, d=1: E + ES = const)
    Sm, Sp = rxns_to_matrices(
        ["S", "P", "E", "ES"],
        [
            ({}, {"S": 1}),
            ({"S": 1, "E": 1}, {"ES": 1}),
            ({"ES": 1}, {"S": 1, "E": 1}),
            ({"ES": 1}, {"E": 1, "P": 1}),
            ({"P": 1}, {}),
        ]
    )
    analyze_network("Open-Michaelis-Menten", Sm, Sp)

    # 3. Single-site Phosphorylation / Goldbeter-Koshland Futile Cycle (6 species, 6 rxns, d=3!)
    Sm, Sp = rxns_to_matrices(
        ["S0", "S1", "E", "ES0", "F", "FS1"],
        [
            ({"S0": 1, "E": 1}, {"ES0": 1}),
            ({"ES0": 1}, {"S0": 1, "E": 1}),
            ({"ES0": 1}, {"S1": 1, "E": 1}),
            ({"S1": 1, "F": 1}, {"FS1": 1}),
            ({"FS1": 1}, {"S1": 1, "F": 1}),
            ({"FS1": 1}, {"S0": 1, "F": 1}),
        ]
    )
    analyze_network("1-Site-Phosphorylation-GK", Sm, Sp)

    # 4. Dual-site Distributive Phosphorylation (MAPK single layer: 9 species, 12 rxns, d=3!)
    # Note: m+n=21 -> too big for 2^21 brute force; test via 2-step cascade or smaller variant first!
    # Let's test EnvZ-OmpR core (Shinar-Feinberg 2010: X, XT, Xp, Y, Yp, XTY, XpY -> 7 species, 9 rxns?
    # Let's use the exact 6-species, 8-rxn core EnvZ-OmpR: X <-> XT -> Xp, Xp + Y <-> XpY -> X + Yp, XT + Yp <-> XTYp -> XT + Y)
    Sm, Sp = rxns_to_matrices(
        ["X", "XT", "Xp", "Y", "Yp", "XpY", "XTYp"],
        [
            ({"X": 1}, {"XT": 1}),
            ({"XT": 1}, {"X": 1}),
            ({"XT": 1}, {"Xp": 1}),
            ({"Xp": 1, "Y": 1}, {"XpY": 1}),
            ({"XpY": 1}, {"Xp": 1, "Y": 1}),
            ({"XpY": 1}, {"X": 1, "Yp": 1}),
            ({"XT": 1, "Yp": 1}, {"XTYp": 1}),
            ({"XTYp": 1}, {"XT": 1, "Yp": 1}),
            ({"XTYp": 1}, {"XT": 1, "Y": 1}),
        ]
    )
    analyze_network("EnvZ-OmpR-ShinarFeinberg", Sm, Sp, exact_inv=False)


def run_random_stress_test(num_trials: int = 400):
    print(f"\n################ PART 2: RANDOM CONSERVED STRESS TEST ({num_trials} trials) ################")
    rng = random.Random(20261206)
    tested = 0
    stats = {
        "reducible_diag": [],
        "sparse_diag": [],
        "sparse_offdiag_ME": [],
        "sparse_offdiag_MD": [],
        "sparse_offdiag_CE": [],
        "sparse_offdiag_CD": [],
        "unexpected_nonzero": [],
        "dup_E": [],
        "sACR_mismatch": [],
    }

    for t in range(num_trials):
        m = rng.choice([3, 4, 5, 6])
        n = rng.choice([3, 4, 5, 6, 7])
        d_target = rng.choice([1, 1, 2, 3])
        if d_target >= m:
            d_target = max(1, m - 2)
        # Alternate between dense conserved random networks and sparser modular networks (more likely p >= 2!)
        W = sp.zeros(d_target, m)
        for row in range(d_target):
            for col in range(m):
                W[row, col] = rng.choice([0, 0, 1, 1, 2]) if t % 2 == 0 else (1 if rng.random() < 0.45 else 0)
            if W[row, :] == sp.zeros(1, m):
                W[row, rng.randrange(m)] = 1

        # Build candidate complexes (stoichiometry 0,1,2) including empty complex 0 for open/semi-open modules!
        complexes = [(0,) * m] if t % 3 == 0 else []
        for _ in range(35):
            v = [rng.choice([0, 0, 0, 1, 1, 2]) for _ in range(m)]
            if sum(v) <= 3:
                complexes.append(tuple(v))
        complexes = list(set(complexes))

        # Group complexes by their conservation signature W * v
        by_sig = {}
        for v in complexes:
            sig = tuple((W * sp.Matrix(v))[:])
            by_sig.setdefault(sig, []).append(v)

        valid_pairs = []
        for sig, grp in by_sig.items():
            if len(grp) >= 2:
                for u in grp:
                    for w in grp:
                        if u != w:
                            valid_pairs.append((u, w))
        # For half the trials, also allow adding pure catalytic species (adds to both u and w!)
        if t % 2 == 1 and valid_pairs:
            extra = []
            for u, w in valid_pairs[:40]:
                cat = rng.randrange(m)
                u2 = list(u); w2 = list(w)
                u2[cat] += 1; w2[cat] += 1
                extra.append((tuple(u2), tuple(w2)))
            valid_pairs.extend(extra)
        if len(valid_pairs) < n:
            continue

        chosen = rng.sample(valid_pairs, n)
        Sm = sp.Matrix([[u[i] for u, _ in chosen] for i in range(m)])
        Sp = sp.Matrix([[w[i] for _, w in chosen] for i in range(m)])
        S = Sp - Sm
        d_actual = left_nullspace_matrix(S).rows
        if d_actual == 0:
            continue

        res = analyze_network(f"Rand_{t}", Sm, Sp, verbose=False, exact_inv=False)
        if res is None:
            continue
        tested += 1
        if res["reducible_diag_blocks"]:
            stats["reducible_diag"].append((res, Sm, Sp))
        if res["sparse_diag_blocks"]:
            stats["sparse_diag"].append((res, Sm, Sp))
        if res["sparse_offdiag_ME"]:
            stats["sparse_offdiag_ME"].append((res, Sm, Sp))
        if res["sparse_offdiag_MD"]:
            stats["sparse_offdiag_MD"].append((res, Sm, Sp))
        if res["sparse_offdiag_CE"]:
            stats["sparse_offdiag_CE"].append((res, Sm, Sp))
        if res["sparse_offdiag_CD"]:
            stats["sparse_offdiag_CD"].append((res, Sm, Sp))
        if res["unexpected_nonzero"]:
            stats["unexpected_nonzero"].append((res, Sm, Sp))
        if res["dup_E_count"] > 0:
            stats["dup_E"].append((res, Sm, Sp))
        if res["sACR_species_actual"] != res["sACR_species_poset"]:
            stats["sACR_mismatch"].append((res, Sm, Sp))

    print(f"Total REGULAR conserved networks exhaustively verified: {tested}")
    for k, v in stats.items():
        print(f"  {k:22s}: {len(v)} / {tested}")

    # Print first counterexample of each non-empty category!
    for k in ["reducible_diag", "sparse_diag", "sparse_offdiag_ME", "sparse_offdiag_MD",
              "sparse_offdiag_CE", "sparse_offdiag_CD", "dup_E", "sACR_mismatch", "unexpected_nonzero"]:
        if stats[k]:
            res, Sm, Sp = stats[k][0]
            print(f"\n>>> FIRST EXAMPLE OF [{k}]: {res['name']} (m={res['m']}, n={res['n']}, d={res['d']}, K={res['K']}, p={res['p']})")
            print("  S_minus =", Sm.tolist())
            print("  S_plus  =", Sp.tolist())
            print("  Details =", {kk: res[kk] for kk in ["reducible_diag_blocks", "sparse_diag_blocks",
                                                        "sparse_offdiag_ME", "sparse_offdiag_MD",
                                                        "sparse_offdiag_CE", "sparse_offdiag_CD",
                                                        "dup_E_count", "sACR_species_actual", "sACR_species_poset"]})


if __name__ == "__main__":
    run_benchmarks()
    run_random_stress_test(800)
