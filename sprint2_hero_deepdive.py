#!/usr/bin/env python3
"""
Deep biological & mathematical inspection of the 5 hero conserved BioModels + BIOMD0000000407 parity check.
Prints full active CCF blocks (with human-readable SBML species names), Influence Graph Hasse DAG,
per-conservation-law sensitivity audit (via exact A^{-1}), and verifies non-triviality of every s-ACR claim!
"""
import os
import random
from fractions import Fraction
from sprint2_biomedical_atlas import (
    P1, P2, parse_sbml, fast_universal_lm_ccf, invert_mod, nullspace_exact_rational, transpose, format_conservation_laws
)

BDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "biomodels")


def dump_full_dag(mid: str, exclude_species=None, show_pool_influence=False):
    xml_path = os.path.join(BDIR, f"{mid}.xml")
    sp_ids, sp_names, rxn_names, S_int, R_pat = parse_sbml(xml_path, split_reversible=True, exclude_species=exclude_species)
    res = fast_universal_lm_ccf(S_int, R_pat, P1)
    assert res["regular"]
    m, n, s, d, K = res["m"], res["n"], res["s"], res["d"], res["K"]
    p_act = res["p_active"]

    # Pretty species label: use sp_names if sp_ids looks generic like species_1 or X1
    def sp_lbl(i):
        sid, sname = sp_ids[i], sp_names[i]
        if sid.startswith("species_") or (sid.startswith("X") and sid[1:].isdigit()):
            return f"{sid}({sname})"
        return sid

    print("=" * 84)
    print(f"HERO DEEP-DIVE: {mid}{'*' if exclude_species else ''} | m={m}, n={n}, s={s}, d={d}, K={K} | p_active={p_act}, Hasse={len(res['hasse_ccf'])}")
    print("=" * 84)

    print("Active CCF Blocks (sorted topologically; Influence flows DOWNSTREAM from higher to lower block):")
    for a in range(p_act):
        Ma, Ea = res["active_blocks"][a]
        da, ka, deg = res["d_per_block"][a], res["k_per_block"][a], res["sym_degrees"][a]
        m_list = [sp_lbl(i) for i in Ma]
        e_list = [rxn_names[r].split(":")[0] for r in Ea]
        if len(m_list) > 12:
            m_str = str(m_list[:10]) + f" ... (+{len(m_list)-10} more)"
        else:
            m_str = str(m_list)
        if len(e_list) > 10:
            e_str = str(e_list[:8]) + f" ... (+{len(e_list)-8} more)"
        else:
            e_str = str(e_list)
        tag = ""
        if not Ea and da > 0:
            tag = " [PURE-CONS]"
        elif not Ma and ka > 0:
            tag = " [PURE-CYCLE]"
        print(f"  B{a:02d} (|M|={len(Ma):2d}, |E|={len(Ea):3d}, d={da:2d}, k={ka:3d}, deg={deg:2d}){tag}")
        print(f"      M: {m_str}")
        print(f"      E: {e_str}")

    print("\nInfluence Graph Hasse Edges (UPSTREAM regulator block ==> DOWNSTREAM affected block):")
    # Remember: CCF edge a -> b means a <=_LM b, which means B_b influences B_a!
    inf_edges = sorted([(b, a) for (a, b) in res["hasse_ccf"]])
    for src, dst in inf_edges:
        print(f"  B{src:02d} ==> B{dst:02d}")

    if d > 0:
        print(f"\nConservation Laws ({d} total):")
        for idx, cl in enumerate(format_conservation_laws(S_int, [sp_lbl(i) for i in range(m)], max_show=20)):
            print(f"  L{idx+1}: {cl}")
        print(f"Structural Species ACR ({len(res['sACR_species'])}/{m}): {[sp_lbl(i) for i in res['sACR_species']]}")
        print(f"  -> of which participate in active steady-state flux: {[sp_lbl(i) for i in res['sACR_nontrivial']]}")
        print(f"Structural Active-Flux ACR ({len(res['flux_sACR_active'])}/{len(res['global_flux_supp'])}): "
              f"{[rxn_names[r].split(':')[0] for r in res['flux_sACR_active']]}")

    if show_pool_influence and d > 0:
        # Compute exact per-conservation-law influence using canonical biologically meaningful basis!
        # Wait: verify with A^{-1} which blocks are perturbed by each basis conservation law vector!
        vecs = nullspace_exact_rational(transpose(S_int))
        # Build D_rat mod P1
        D_mod = [[(v[j].numerator * pow(v[j].denominator, P1 - 2, P1)) % P1 for j in range(m)] for v in vecs]
        C = res["C"]
        N_A = n + d
        rng = random.Random(20261206)
        A = [[0] * N_A for _ in range(N_A)]
        for rho in range(n):
            for j in R_pat[rho]:
                A[rho][j] = rng.randint(2, P1 - 2)
            for k in range(K):
                A[rho][m + k] = C[rho][k]
        for alpha in range(d):
            for j in range(m):
                A[n + alpha][j] = D_mod[alpha][j]
        A_inv = invert_mod(A, P1)
        assert A_inv is not None
        print("\nPer-Conservation-Law Influence Check (which active blocks respond to perturbing L_alpha):")
        cl_strs = format_conservation_laws(S_int, [sp_lbl(i) for i in range(m)], max_show=20)
        for alpha in range(d):
            aff_blks = []
            for a in range(p_act):
                Ma = res["active_blocks"][a][0]
                if any(A_inv[j][n + alpha] != 0 for j in Ma):
                    aff_blks.append(f"B{a:02d}")
            print(f"  L{alpha+1} ({cl_strs[alpha][:60]}): affects blocks {aff_blks}")
    print()


def main():
    dump_full_dag("BIOMD0000000658", show_pool_influence=True)
    dump_full_dag("BIOMD0000000724", show_pool_influence=True)
    dump_full_dag("BIOMD0000000581", show_pool_influence=True)
    dump_full_dag("BIOMD0000000049", exclude_species={"proteosome"}, show_pool_influence=False)
    dump_full_dag("BIOMD0000000220", show_pool_influence=False)
    dump_full_dag("BIOMD0000000407", show_pool_influence=False)


if __name__ == "__main__":
    main()
