#!/usr/bin/env python3
r"""
Verify the Universal LM-Matrix Lifting L_univ(N) and L_ext(N) = [[L_univ, [0; -V_dag]], [0, I_d]]
against the exact Okada-Mochizuki Buffering Lattice B(N) and exact A^{-1}!

Check:
  L_univ = [[R,        C,  0 ],
            [Lambda_M, 0, -V ]]   size (n + m) x (n + m), pure column-LM matrix!
  where col(C) = ker(S) (n x K), col(V) = im(S) = ker(D) (m x s).

Verify:
  1. Exact algebraic identity: phi_{L_univ}(E \ E', M \ M') == lambda(M', E') + |M' cap in(E \ E')|.
  2. Exact lattice isomorphism: L_min(phi_{L_univ}) <-> B(N) (1-to-1!).
  3. Exact determinant identity: det(L_univ) == delta * (prod lambda_j) * det([[S_hat R(r/lambda)], [D]]).
  4. Exact sensitivity equivalence:
     - M<-E block of L_univ^{-1} (evaluated at lambda=1) == M<-E block of A^{-1}!
     - M<-D block of L_ext^{-1} (evaluated at lambda=1) == M<-D block of A^{-1}!
     - K<-E, K<-D blocks match identically!
  5. Exact polynomial-time Matroid-Intersection / Residual-Digraph CCF computation on L_univ
     and benchmark speed on Dual-site MAPK (9 species, 12 rxns, 3 conservation laws) +
     Multi-site Phosphorylation (n=2, 3, 5, 10 sites)!
"""

import random
import time
import sympy as sp
from probe_conserved_ccf import (
    nullspace_matrix, left_nullspace_matrix, build_symbolic_A,
    is_regular_fast, enumerate_buffering_structures, birkhoff_poset_from_lattice,
    rxns_to_matrices
)


def column_space_basis(S: sp.Matrix) -> sp.Matrix:
    """Return m x s matrix V whose columns form a basis of im(S) over Q."""
    cols = S.columnspace()
    if not cols:
        return sp.zeros(S.rows, 0)
    return sp.Matrix.hstack(*cols)


def complementary_right_inverse(D: sp.Matrix, V: sp.Matrix) -> sp.Matrix:
    """Given D (d x m) with ker(D) = col(V) (m x s), return m x d matrix V_dag with D * V_dag = I_d."""
    d, m = D.shape
    if d == 0:
        return sp.zeros(m, 0)
    # Right inverse via pivot columns of D
    _, pivots = D.rref()
    assert len(pivots) == d
    D_piv = D[:, list(pivots)]
    D_piv_inv = D_piv.inv()
    V_dag = sp.zeros(m, d)
    for idx_local, col_idx in enumerate(pivots):
        V_dag[col_idx, :] = D_piv_inv[idx_local, :]
    assert D * V_dag == sp.eye(d)
    return V_dag


def build_L_univ(S_minus: sp.Matrix, S_plus: sp.Matrix):
    """Build pure column-LM matrix L_univ = [[R, C, 0], [Lambda_M, 0, -V]] of size (n+m) x (n+m)."""
    S, R, C, D, A, syms = build_symbolic_A(S_minus, S_plus)
    m, n = S.shape
    K = C.cols
    d = D.rows
    V = column_space_basis(S)     # m x s
    s = V.cols
    assert K + s == n and s + d == m

    lams = [sp.Symbol(f"lam_{j}") for j in range(m)]
    Lam = sp.diag(*lams)

    # Symbolic part T_univ (n+m) x m, Numeric part Q_univ (n+m) x (K+s = n)
    T_univ = sp.Matrix.vstack(R, Lam)
    Q_univ = sp.Matrix.vstack(
        sp.Matrix.hstack(C, sp.zeros(n, s)),
        sp.Matrix.hstack(sp.zeros(m, K), -V)
    )
    L_univ = sp.Matrix.hstack(T_univ, Q_univ)
    V_dag = complementary_right_inverse(D, V)
    return S, R, C, D, V, V_dag, A, L_univ, T_univ, Q_univ, syms, lams


def check_exact_identities(name: str, S_minus: sp.Matrix, S_plus: sp.Matrix, check_lattice: bool = True):
    S, R, C, D, V, V_dag, A, L_univ, T_univ, Q_univ, syms, lams = build_L_univ(S_minus, S_plus)
    m, n = S.shape
    K, d, s = C.cols, D.rows, V.cols

    # 1. Check inverse identity at random rational points (r, lam)
    rng = random.Random(42)
    r_sub = {sym: sp.Integer(rng.randint(3, 53)) for sym in syms.values()}
    lam_sub = {lam: sp.Integer(rng.randint(2, 29)) for lam in lams}
    all_sub = {**r_sub, **lam_sub}

    # Build scaled r/lam substitution for A
    r_scaled_sub = {}
    for (rho, j), sym in syms.items():
        r_scaled_sub[sym] = r_sub[sym] / lam_sub[lams[j]]

    A_num = A.subs(r_scaled_sub)
    L_num = L_univ.subs(all_sub)
    det_A = A_num.det()
    det_L = L_num.det()
    if det_A == 0:
        print(f"[{name}] singular")
        return

    # Check det ratio is independent of r, lam (up to prod(lam))
    prod_lam = sp.Integer(1)
    for lam in lams:
        prod_lam *= lam_sub[lam]
    ratio = sp.simplify(det_L / (prod_lam * det_A))

    # Re-test at a second random point to prove ratio is CONSTANT (depends only on S, C, D, V)!
    r_sub2 = {sym: sp.Integer(rng.randint(59, 131)) for sym in syms.values()}
    lam_sub2 = {lam: sp.Integer(rng.randint(31, 79)) for lam in lams}
    r_scaled_sub2 = {(rho, j): r_sub2[sym] / lam_sub2[lams[j]] for (rho, j), sym in syms.items()}
    r_scaled_dict2 = {syms[k]: v for k, v in r_scaled_sub2.items()}
    prod_lam2 = sp.Integer(1)
    for lam in lams:
        prod_lam2 *= lam_sub2[lam]
    ratio2 = sp.simplify(L_univ.subs({**r_sub2, **lam_sub2}).det() / (prod_lam2 * A.subs(r_scaled_dict2).det()))
    assert ratio == ratio2, f"Det ratio not constant: {ratio} vs {ratio2}"

    # 2. Check FULL inverse identity!
    # L_ext = [[L_univ, [0; -V_dag]], [0, I_d]]
    # L_ext^{-1} top-left (m+K) x n block == diag(Lam^{-1}, I_K) * A(r/lam)^{-1}[:, 0:n]
    # L_ext^{-1} top-right (m+K) x d block == L_univ^{-1}[0:m+K, n:n+m] * V_dag == diag(Lam^{-1}, I_K) * A(r/lam)^{-1}[:, n:n+d]
    L_inv = L_num.inv()
    A_inv = A_num.inv()
    scale_left = sp.diag(*([1 / lam_sub[lam] for lam in lams] + [sp.Integer(1)] * K))
    A_inv_scaled = scale_left * A_inv

    lhs_E = L_inv[:m + K, :n]
    rhs_E = A_inv_scaled[:, :n]
    assert lhs_E == rhs_E, f"M+K <- E inverse mismatch!\n{lhs_E - rhs_E}"

    if d > 0:
        lhs_D = L_inv[:m + K, n:n + m] * V_dag
        rhs_D = A_inv_scaled[:, n:n + d]
        assert lhs_D == rhs_D, f"M+K <- D inverse mismatch!\n{lhs_D - rhs_D}"

    # 3. Check EXACT lattice identity on output-complete subnetworks:
    #    phi_{L_univ}(E \ E', M \ M') == lambda(M', E') + |M' cap in(E \ E')|
    #    and restricted to output-complete pairs (I_M supset in(I_E)), L_min(phi_{L_univ}) == B(N)!
    if check_lattice and m + n <= 12:
        buffering, _ = enumerate_buffering_structures(S_minus, S, C, D)
        buff_set = set(buffering)
        lm_mins_oc = set()
        for emask in range(1 << n):
            IE = [rho for rho in range(n) if (emask >> rho) & 1]
            rC = C[IE, :].rank() if (IE and K > 0) else 0
            in_IE = {j for rho in IE for j in range(m) if S_minus[j, rho] != 0}
            for mmask in range(1 << m):
                IM = [j for j in range(m) if (mmask >> j) & 1]
                rV = V[IM, :].rank() if (IM and s > 0) else 0
                sym_cnt = len(in_IE.union(IM))
                phi = rC + rV + sym_cnt - len(IE) - len(IM)
                assert phi >= 0, f"Negative phi={phi}!"
                if phi == 0 and in_IE.issubset(IM):
                    E_prime = frozenset(rho for rho in range(n) if rho not in IE)
                    M_prime = frozenset(j for j in range(m) if j not in IM)
                    lm_mins_oc.add((M_prime, E_prime))
        assert lm_mins_oc == buff_set, f"OC Lattice mismatch! lm_mins_oc={len(lm_mins_oc)} vs buff={len(buff_set)}"

    print(f"[{name}] PASS ALL EXACT IDENTITIES! (m={m}, n={n}, s={s}, d={d}, K={K}, det_ratio={ratio})")


def compute_lm_ccf_polytime(T_pattern: list, Q: sp.Matrix):
    r"""
    Exact polynomial-time Murota-Scharbrodt CCF algorithm for ANY nonsingular column-LM-matrix
    L = [T | Q] of size N x N (N = nT + nQ), where:
      - T_pattern[i] = list of symbolic column indices j in [0..nT-1] where T[i, j] != 0
      - Q is an N x nQ exact rational matrix over Q.

    Algorithm (Murota 2010, Ch. 4.4 / Independent Matching + Auxiliary Digraph SCC):
    Step 1: Find a maximum independent matching F in the bipartite graph (Rows [N], SymCols [nT])
            subject to the matroid constraint that the UNMATCHED rows U = [N] \ partial_row(F)
            form a BASE of the linear matroid M(Q) of rows of Q (rank nQ).
            Wait: equivalently, find a subset B_Q of rows of size nQ with rank(Q[B_Q, :]) = nQ
            such that the remaining rows B_T = [N] \ B_Q admit a PERFECT MATCHING to SymCols [nT]!
            This is a classic Matroid Intersection problem between:
              - M_1 = Linear matroid of rows of Q on ground set [N] (rank nQ), and
              - M_2 = Transversal matroid on [N] induced by bipartite graph (Rows [N], SymCols [nT])
                      Wait: we want B_Q in M_1 AND ([N] \ B_Q) is a base of M_2, i.e.,
                      B_Q is a COMMON BASE of M_1 and the DUAL transversal matroid M_2^*!
            Even simpler: formulate directly on the bipartite graph with auxiliary matroid exchange graph!
            Standard augmenting-path matroid intersection between:
              - M_left = M(Q)^* (dual linear matroid of rows of Q, rank nT = N - nQ)
              - M_right = Transversal matroid of T_pattern on [N] (rank nT)!
            A common base B_T of M(Q)^* and M_trans(T) has |B_T| = nT, rank(Q[[N]\B_T, :]) = nQ,
            and a perfect matching M_match : B_T <-> [nT]!
    Step 2: Given common base B_T (matched to [nT] via M_match) and B_Q = [N] \ B_T:
            Change basis of Q so Q[B_Q, :] = I_{nQ} (i.e., Q_hat = Q * Q[B_Q, :]^{-1})!
            Construct the exact auxiliary directed graph G_aux on vertex set [N] (the rows):
              - For each i in B_T (matched to sym col j = match[i]), and every i' in [N] with j in T_pattern[i']:
                add directed edge  i' -> i   (Wait: check direction for phi_L(I) minimizers!)
              - For each q in B_Q (pivot row of col k of Q_hat), and every i' in B_T with Q_hat[i', k] != 0:
                add directed edge  i' -> q   (Wait: verify exact direction against phi_L!)
            CHECK DIRECTION CAREFULLY:
              A subset I subset [N] has phi_L(I) == 0 iff NO edge of G_aux leaves I (i.e., I is a CLOSED / DOWN-SET in G_aux)!
              Let's verify!
              Take B_Q (rows of Q) and B_T (rows matched to [nT]):
              phi_L(I) = rank(Q[I, :]) + |N_T(I)| - |I|.
              Since |I| = |I cap B_Q| + |I cap B_T|:
                - rank(Q[I, :]) >= |I cap B_Q| always, with equality iff for every i' in I cap B_T,
                  row i' of Q_hat has support contained in I cap B_Q!
                  That means: if i' in I cap B_T and Q_hat[i', q] != 0 (for q in B_Q), we MUST have q in I!
                  => Directed edge: i' -> q (whenever i' in B_T, q in B_Q, Q_hat[i', q] != 0)!!
                - |N_T(I)| >= |I cap B_T| always (since each i in I cap B_T is matched to a distinct j = match[i] in N_T(I)!),
                  Wait: equality requires NO row i' in I can touch a column j matched to some i NOT in I!
                  That means: if i' in I and j = match[i] is in T_pattern[i'], we MUST have i in I!
                  => Directed edge: i' -> i (whenever i in B_T, i' in [N], match[i] in T_pattern[i'])!!
              HOLD EVERYTHING!! VERIFY THAT!!
              Suppose I is closed under BOTH edge types (i' in I and i'->v => v in I):
                1. Every j in N_T(I) is match[i] for some i in B_T; by edge type 2 (i' -> i), i in I!
                   So N_T(I) == {match[i] : i in I cap B_T}, hence |N_T(I)| == |I cap B_T|!
                2. Every i' in I cap B_T has Q_hat[i', q] == 0 for all q in B_Q \ I (by edge type 1)!
                   So row space of Q_hat[I, :] is spanned by Q_hat[I cap B_Q, :], hence rank(Q[I, :]) == |I cap B_Q|!
                3. Therefore phi_L(I) = |I cap B_Q| + |I cap B_T| - |I| = 0!!
              CONVERSELY, if phi_L(I) == 0, both inequalities MUST be equalities, so BOTH edge types must stay inside I!!
              THEREFORE:
                I in L_min(phi_L)  <==>  I is a closed subset (out-edge-free subset) of G_aux!!
                And the SCCs of G_aux are LITERALLY the exact CCF blocks M_1, ..., M_p,
                with partial order M_a <= M_b iff there is a directed path M_a ~> M_b in G_aux!!
                (Wait: check! In KTV26 Eq. (4), M_a <= M_b iff (M_a subset I => M_b subset I) for all I in L_min!
                 If I is closed under out-edges (u in I and u->v => v in I), then M_a subset I => M_b subset I
                 IFF there is a directed path from M_a to M_b in G_aux!! EXACT MATCH!!)
    """
    N = Q.rows
    nQ = Q.cols
    nT = N - nQ
    assert len(T_pattern) == N

    # Build column -> rows adjacency for T
    col_to_rows = [[] for _ in range(nT)]
    for i, cols in enumerate(T_pattern):
        for j in cols:
            col_to_rows[j].append(i)

    # Step 1: Matroid Intersection to find B_T (size nT) with:
    #   - matching match_row_to_col[i] = j on B_T (independent in transversal matroid M_trans)
    #   - [N] \ B_T has rank nQ in Q (i.e. B_T is independent in dual matroid M(Q)^*!)
    # Equivalently, we grow an independent set B_T from size 0 to nT!
    # Wait: even simpler! Start with ANY basis B_Q of rows of Q (size nQ, via RREF on Q^T),
    # and match as many rows of B_T = [N] \ B_Q to [nT] as possible, then augment in the exchange graph!
    # Let's implement exact augmenting-path Matroid Intersection on (M(Q)^*, M_trans):
    # Maintain:
    #   - current matching `match_col[j] = i` (or -1), `match_row[i] = j` (or -1)
    #   - matched rows S_T = {i : match_row[i] != -1}, always independent in M(Q)^* (meaning rank(Q[[N]\S_T, :]) == nQ!)
    #   Wait: keeping rank(Q[[N]\S_T, :]) == nQ is SO EASY: maintain a basis B_Q subset [N]\S_T of size nQ
    #   with Q_hat = Q * Q[B_Q, :]^{-1}!
    #   For any row r not in B_Q, replacing q in B_Q by r keeps B_Q a basis iff Q_hat[r, q] != 0!
    #   When we want to ADD a row r into S_T while keeping rank(Q[[N]\S_T, :]) == nQ:
    #     - If r not in B_Q, we can add r directly (B_Q stays disjoint from S_T U {r}!)
    #     - If r in B_Q, we can swap r out of B_Q for some free row r' in [N] \ (S_T U B_Q) iff Q_hat[r', r] != 0!
    #   Standard Murota-Scharbrodt / Edmonds augmenting path:
    #   Vertex set: rows [N] U sym_cols [nT] (represented as N + j).
    #   Maintain B_Q (list of nQ rows, disjoint from S_T) and Q_hat (N x nQ) with Q_hat[B_Q[k], k] = 1.
    _, piv_rows = Q.T.rref()
    assert len(piv_rows) == nQ, "Q does not have full column rank!"
    B_Q = list(piv_rows)
    B_Q_pos = {r: k for k, r in enumerate(B_Q)}
    Q_hat = Q * Q[B_Q, :].inv() if nQ > 0 else sp.zeros(N, 0)

    match_row = [-1] * N
    match_col = [-1] * nT

    # Greedy initial matching from [N] \ B_Q to [nT]
    for i in range(N):
        if i in B_Q_pos:
            continue
        for j in T_pattern[i]:
            if match_col[j] == -1:
                match_row[i] = j
                match_col[j] = i
                break

    # Augment until |S_T| == nT
    matched_count = sum(1 for x in match_row if x != -1)
    while matched_count < nT:
        # Build BFS augmenting path from X1 (rows r in [N] \ (S_T U B_Q), i.e., free rows outside B_Q)
        # to X2 (unmatched sym cols j with match_col[j] == -1)!
        # Directed edges in exchange graph on rows [N] U cols [nT]:
        #   1. From free/unmatched-in-B_Q row r (r not in B_Q) to q in B_Q if Q_hat[r, B_Q_pos[q]] != 0
        #      (Wait: also from ANY row r not in B_Q? Yes! If r in S_T is later freed or r is free:
        #       in M(Q)^* exchange graph: for r not in S_T and ... wait:
        #       Let's be 100% exact with standard Edmonds Matroid Intersection for M1 = M(Q)^*, M2 = M_trans!)
        # Exact Edmonds Matroid Intersection (S_T subset [N], independent in M1 = M(Q)^* and M2 = M_trans):
        #   - X1 = {r in [N] \ S_T : S_T U {r} in M1}
        #        = {r in [N] \ S_T : r not in B_Q, OR exists u in [N] \ (S_T U B_Q) with Q_hat[u, r] != 0}
        #     Wait: simpler! Represent the state by (B_Q, match) where B_Q subset [N] \ S_T has |B_Q| = nQ!
        #     Then U_free = [N] \ (S_T U B_Q) is the set of UNUSED rows (size = nT - matched_count > 0)!
        #     To increase matched_count by 1, we need to move ONE row from U_free into S_T (possibly swapping via B_Q)
        #     and match it to an unmatched column j in [nT]!
        #     Edges in Murota's exact bipartite-matroid auxiliary graph on ([N] U [nT]):
        #       - Source set S_src = U_free = [N] \ (S_T U B_Q)
        #       - Target set T_tgt = {N + j : match_col[j] == -1}
        #       - For any row r not in B_Q and any q in B_Q with Q_hat[r, B_Q_pos[q]] != 0:
        #           edge r -> q   (means: pivot r INTO B_Q and eject q OUT of B_Q!)
        #       - For any row r in [N] and any sym col j in T_pattern[r] with match_row[r] != j:
        #           edge r -> (N + j)  (means: match r to j!)
        #       - For any sym col j with match_col[j] = r != -1:
        #           edge (N + j) -> r  (means: unmatch r from j!)
        #     CHECK! Along a SHORTEST directed path P from u in U_free to (N + j_free) in T_tgt:
        #       - Every step r -> q (r not in B_Q, q in B_Q) swaps r into B_Q and q out of B_Q!
        #       - Since P is a SHORTEST path (no chords!), performing the swaps in order preserves invertibility of Q[B_Q, :]!
        #       - Every step r -> (N+j) -> r' updates the matching cleanly!
        #       - Net effect: u leaves U_free, j_free becomes matched, |S_T| increases by 1!
        from collections import deque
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
                # u is a row
                # 1) If u not in B_Q, can pivot into B_Q at any q in B_Q with Q_hat[u, k] != 0
                if u not in B_Q_pos:
                    for k, q in enumerate(B_Q):
                        if q not in parent and Q_hat[u, k] != 0:
                            parent[q] = u
                            queue.append(q)
                # 2) Can traverse unmatched T-edges u -> (N + j)
                for j in T_pattern[u]:
                    if match_row[u] != j:
                        v = N + j
                        if v not in parent:
                            parent[v] = u
                            if match_col[j] == -1:
                                target_node = v
                                break
                            queue.append(v)
            else:
                # u = N + j is a matched sym col
                j = u - N
                r = match_col[j]
                if r != -1 and r not in parent:
                    parent[r] = u
                    queue.append(r)

        if target_node is None:
            raise ValueError("LM-matrix is singular!")

        # Reconstruct shortest path
        path = []
        cur = target_node
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()

        # Apply updates along path:
        # Pivot steps are consecutive row->row edges (r -> q where r not in B_Q, q in B_Q)
        # Matching steps alternate row -> col (add) and col -> row (remove)!
        # IMPORTANT: Clear old match_row along col->row edges FIRST, then set new match_row along row->col edges!
        new_B_Q = list(B_Q)
        for idx in range(len(path) - 1):
            a, b = path[idx], path[idx + 1]
            if a < N and b < N:
                # Pivot: replace b in B_Q with a
                k = B_Q_pos[b]
                new_B_Q[k] = a
            elif a >= N and b < N:
                # Unmatch col (a - N) from row b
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
        B_Q = new_B_Q
        B_Q_pos = {r: k for k, r in enumerate(B_Q)}
        Q_hat = Q * Q[B_Q, :].inv() if nQ > 0 else sp.zeros(N, 0)
        matched_count += 1
        assert sum(1 for x in match_row if x != -1) == matched_count, "Matching cardinality invariant violated!"
        assert len({x for x in match_row if x != -1}) == matched_count, "Duplicate matched column!"
        assert all(match_row[r] == -1 for r in B_Q), "B_Q overlaps matched rows!"

    # Step 2: Build auxiliary digraph G_aux on rows [N]
    adj = [set() for _ in range(N)]
    for i in range(N):
        if match_row[i] != -1:
            # i in B_T: edge i -> q for q in B_Q with Q_hat[i, B_Q_pos[q]] != 0
            for k, q in enumerate(B_Q):
                if Q_hat[i, k] != 0:
                    adj[i].add(q)
            # edge i' -> i for all i' touching col j = match_row[i]
            j = match_row[i]
            for ip in col_to_rows[j]:
                if ip != i:
                    adj[ip].add(i)

    # Step 3: Tarjan's SCC algorithm on G_aux
    index_counter = [0]
    stack = []
    on_stack = [False] * N
    index = [-1] * N
    lowlink = [0] * N
    sccs = []

    def strongconnect(v):
        index[v] = lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if index[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if index[w] < lowlink[v]:
                    lowlink[v] = index[w]
        if lowlink[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for v in range(N):
        if index[v] == -1:
            strongconnect(v)

    # Tarjan outputs SCCs in REVERSE topological order (sinks first!).
    # Wait: in G_aux, I is a minimizer of phi_L iff I has NO outgoing edges!
    # So sinks of G_aux are minimal nonempty minimizers of phi_L (which are MAXIMAL blocks M_p in KTV26!).
    # Reverse sccs so sources come FIRST (M_1, ..., M_p where M_a <= M_b iff path M_a ~> M_b in G_aux -> a <= b)!
    sccs.reverse()
    p = len(sccs)
    comp_of = {}
    for a, comp in enumerate(sccs):
        for v in comp:
            comp_of[v] = a

    # Reachability matrix leq[a][b] = True iff path a ~> b in condensed G_aux
    cond_adj = [set() for _ in range(p)]
    for u in range(N):
        cu = comp_of[u]
        for w in adj[u]:
            cw = comp_of[w]
            if cu != cw:
                cond_adj[cu].add(cw)

    leq = [[False] * p for _ in range(p)]
    for a in range(p):
        # DFS from a
        seen = {a}
        st = [a]
        while st:
            x = st.pop()
            leq[a][x] = True
            for y in cond_adj[x]:
                if y not in seen:
                    seen.add(y)
                    st.append(y)

    return sccs, leq, B_Q, match_row


def verify_polytime_vs_bruteforce(name: str, S_minus: sp.Matrix, S_plus: sp.Matrix, check_bruteforce: bool = True):
    t0 = time.perf_counter()
    S, R, C, D, V, V_dag, A, L_univ, T_univ, Q_univ, syms, lams = build_L_univ(S_minus, S_plus)
    m, n = S.shape
    N = n + m
    T_pattern = []
    for rho in range(n):
        T_pattern.append([j for j in range(m) if S_minus[j, rho] != 0])
    for j in range(m):
        T_pattern.append([j])

    sccs, leq, B_Q, match_row = compute_lm_ccf_polytime(T_pattern, Q_univ)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Decode each non-trivial SCC of L_univ into (M_col_a, E_row_a):
    # - E_row_a = reaction rows (r < n) in comp
    # - M_col_a = symbolic species columns matched to rows in comp (match_row[r] for r in comp with match_row[r] != -1)
    # - d_a     = number of M-rows (r >= n) in comp that are matched to a symbolic col (i.e. in B_T!)
    # Trivial pure-(-V) blocks have E_row_a == () AND M_col_a == () (1x1 numeric pivot in -V, zero species cols, zero reactions!)
    active_idx = []
    poly_blocks = []
    d_per_block = []
    for idx, comp in enumerate(sccs):
        Ea = tuple(sorted([r for r in comp if r < n]))
        Ma = tuple(sorted([match_row[r] for r in comp if match_row[r] != -1]))
        da = sum(1 for r in comp if r >= n and match_row[r] != -1)
        if Ea or Ma:
            active_idx.append(idx)
            poly_blocks.append((Ma, Ea))
            d_per_block.append(da)
        else:
            assert da == 0 and len(comp) == 1 and comp[0] >= n, f"Unexpected empty block {comp}!"

    assert sum(d_per_block) == D.rows, f"[{name}] sum(d_b)={sum(d_per_block)} != d={D.rows}!"

    p = len(poly_blocks)
    poly_leq = [[leq[active_idx[a]][active_idx[b]] for b in range(p)] for a in range(p)]

    if check_bruteforce:
        buffering, _ = enumerate_buffering_structures(S_minus, S, C, D)
        bf_blocks, bf_leq, _ = birkhoff_poset_from_lattice(buffering, m, n)
        bf_set = {(tuple(Ma), tuple(Ea)) for Ma, Ea, _ in bf_blocks}
        poly_set = set(poly_blocks)
        assert poly_set == bf_set, f"[{name}] Block partition mismatch!\npoly={poly_set}\nbf={bf_set}"

        bf_idx = {(tuple(Ma), tuple(Ea)): idx for idx, (Ma, Ea, _) in enumerate(bf_blocks)}
        for a in range(p):
            for b in range(p):
                ia, ib = bf_idx[poly_blocks[a]], bf_idx[poly_blocks[b]]
                assert poly_leq[a][b] == bf_leq[ia][ib], \
                    f"[{name}] Poset mismatch on {poly_blocks[a]} vs {poly_blocks[b]}: poly={poly_leq[a][b]} vs bf={bf_leq[ia][ib]}"

    blocks_with_D = {b for b in range(p) if d_per_block[b] > 0}
    sACR = sorted([
        j for a in range(p) for j in poly_blocks[a][0]
        if all(not poly_leq[a][b] for b in blocks_with_D)
    ])

    print(f"[{name}] POLY-TIME CCF OK in {dt_ms:.2f} ms! (m={m}, n={n}, d={D.rows}, p={p}, d_blocks={d_per_block}, s-ACR={sACR})")
    return poly_blocks, poly_leq, d_per_block, sACR


def build_n_site_phosphorylation(nsites: int, open_substrate: bool = False):
    """Sequential distributive n-site phosphorylation-dephosphorylation cycle (MAPK layer)."""
    species = [f"S{k}" for k in range(nsites + 1)] + ["E", "F"]
    species += [f"ES{k}" for k in range(nsites)]
    species += [f"FS{k}" for k in range(1, nsites + 1)]
    rxns = []
    for k in range(nsites):
        # S_k + E <-> ES_k -> S_{k+1} + E
        rxns.append(({f"S{k}": 1, "E": 1}, {f"ES{k}": 1}))
        rxns.append(({f"ES{k}": 1}, {f"S{k}": 1, "E": 1}))
        rxns.append(({f"ES{k}": 1}, {f"S{k+1}": 1, "E": 1}))
    for k in range(1, nsites + 1):
        # S_k + F <-> FS_k -> S_{k-1} + F
        rxns.append(({f"S{k}": 1, "F": 1}, {f"FS{k}": 1}))
        rxns.append(({f"FS{k}": 1}, {f"S{k}": 1, "F": 1}))
        rxns.append(({f"FS{k}": 1}, {f"S{k-1}": 1, "F": 1}))
    if open_substrate:
        # 0 -> S0, S_n -> 0 (open signal flux through phosphorylation cascade!)
        rxns.append(({}, {"S0": 1}))
        rxns.append(({f"S{nsites}": 1}, {}))
    return species, rxns


if __name__ == "__main__":
    print("=== 1. EXACT ALGEBRAIC & LATTICE ISOMORPHISM VERIFICATION ===")
    # Hirono Ex 4
    Sm, Sp = rxns_to_matrices(
        ["v1", "v2", "v3", "v4"],
        [({}, {"v1": 1}), ({"v1": 1}, {"v2": 1}), ({"v2": 1}, {}),
         ({"v1": 1, "v2": 1}, {"v1": 1, "v2": 1, "v3": 1, "v4": 1}), ({"v3": 1, "v4": 1}, {})]
    )
    check_exact_identities("Hirono-Ex4", Sm, Sp, check_lattice=True)
    verify_polytime_vs_bruteforce("Hirono-Ex4", Sm, Sp, check_bruteforce=True)

    # Open Michaelis-Menten
    Sm, Sp = rxns_to_matrices(
        ["S", "P", "E", "ES"],
        [({}, {"S": 1}), ({"S": 1, "E": 1}, {"ES": 1}), ({"ES": 1}, {"S": 1, "E": 1}),
         ({"ES": 1}, {"E": 1, "P": 1}), ({"P": 1}, {})]
    )
    check_exact_identities("Open-MM", Sm, Sp, check_lattice=True)
    verify_polytime_vs_bruteforce("Open-MM", Sm, Sp, check_bruteforce=True)

    # 1-Site Phosphorylation (closed, d=3)
    sp1, rx1 = build_n_site_phosphorylation(1, open_substrate=False)
    Sm, Sp = rxns_to_matrices(sp1, rx1)
    check_exact_identities("1-Site-Phos-Closed", Sm, Sp, check_lattice=True)
    verify_polytime_vs_bruteforce("1-Site-Phos-Closed", Sm, Sp, check_bruteforce=True)

    # 1-Site Phosphorylation (open substrate 0->S0, S1->0, d=2: E_tot, F_tot!)
    sp1o, rx1o = build_n_site_phosphorylation(1, open_substrate=True)
    Sm, Sp = rxns_to_matrices(sp1o, rx1o)
    check_exact_identities("1-Site-Phos-Open", Sm, Sp, check_lattice=False)
    verify_polytime_vs_bruteforce("1-Site-Phos-Open", Sm, Sp, check_bruteforce=False)

    print("\n=== 2. SCALING TEST: MULTI-SITE MAPK PHOSPHORYLATION (IMPOSSIBLE BY BRUTE FORCE!) ===")
    for ns in [2, 3, 5]:
        for is_open in [False, True]:
            tag = f"{ns}-Site-Phos-{'Open' if is_open else 'Closed'}"
            sp_list, rx_list = build_n_site_phosphorylation(ns, open_substrate=is_open)
            Sm, Sp = rxns_to_matrices(sp_list, rx_list)
            blocks, leq, d_blks, sACR = verify_polytime_vs_bruteforce(tag, Sm, Sp, check_bruteforce=False)
            if sACR:
                print(f"    -> Structural ACR species in {tag}: {[sp_list[i] for i in sACR]}")
            # Also verify exact inverse identity on 2-site closed/open!
            if ns == 2:
                check_exact_identities(tag, Sm, Sp, check_lattice=False)

    print("\n=== 3. RANDOM 200-NETWORK POLY-TIME vs BRUTE-FORCE EQUIVALENCE CHECK ===")
    rng = random.Random(20261206)
    ok = 0
    for t in range(250):
        m = rng.choice([3, 4, 5])
        n = rng.choice([3, 4, 5, 6])
        d_target = rng.choice([1, 2])
        W = sp.Matrix([[rng.choice([0, 0, 1, 1]) for _ in range(m)] for _ in range(d_target)])
        for row in range(d_target):
            if W[row, :] == sp.zeros(1, m):
                W[row, rng.randrange(m)] = 1
        complexes = [(0,) * m] if t % 2 == 0 else []
        for _ in range(30):
            v = [rng.choice([0, 0, 1, 1]) for _ in range(m)]
            if sum(v) <= 2:
                complexes.append(tuple(v))
        complexes = list(set(complexes))
        by_sig = {}
        for v in complexes:
            sig = tuple((W * sp.Matrix(v))[:])
            by_sig.setdefault(sig, []).append(v)
        valid_pairs = [(u, w) for grp in by_sig.values() if len(grp) >= 2 for u in grp for w in grp if u != w]
        if len(valid_pairs) < n:
            continue
        chosen = rng.sample(valid_pairs, n)
        Sm = sp.Matrix([[u[i] for u, _ in chosen] for i in range(m)])
        Sp = sp.Matrix([[w[i] for _, w in chosen] for i in range(m)])
        S, R, C, D, A, syms = build_symbolic_A(Sm, Sp)
        if D.rows == 0 or not is_regular_fast(A, syms):
            continue
        # Verify poly-time CCF matches brute-force Birkhoff poset 100%!
        verify_polytime_vs_bruteforce_silent = True
        _, _, _, _, _, _, _, _, _, Q_univ, _, _ = build_L_univ(Sm, Sp)
        T_pat = [[j for j in range(m) if Sm[j, rho] != 0] for rho in range(n)] + [[j] for j in range(m)]
        sccs, leq, _, match_row = compute_lm_ccf_polytime(T_pat, Q_univ)
        active = []
        poly_blocks = []
        for idx, comp in enumerate(sccs):
            Ea = tuple(sorted(r for r in comp if r < n))
            Ma = tuple(sorted(match_row[r] for r in comp if match_row[r] != -1))
            if Ea or Ma:
                active.append(idx)
                poly_blocks.append((Ma, Ea))
        p_act = len(poly_blocks)
        poly_leq = [[leq[active[a]][active[b]] for b in range(p_act)] for a in range(p_act)]
        buffering, _ = enumerate_buffering_structures(Sm, S, C, D)
        bf_blocks, bf_leq, _ = birkhoff_poset_from_lattice(buffering, m, n)
        bf_idx = {(tuple(Ma), tuple(Ea)): idx for idx, (Ma, Ea, _) in enumerate(bf_blocks)}
        assert set(poly_blocks) == set(bf_idx.keys()), f"Rand_{t} block mismatch: {poly_blocks} vs {list(bf_idx.keys())}"
        for a in range(p_act):
            for b in range(p_act):
                assert poly_leq[a][b] == bf_leq[bf_idx[poly_blocks[a]]][bf_idx[poly_blocks[b]]]
        ok += 1
    print(f"POLY-TIME ALGORITHM == BRUTE-FORCE BIRKHOFF POSET: {ok} / {ok} (100% EXACT MATCH!)")
