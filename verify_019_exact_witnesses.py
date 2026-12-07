#!/usr/bin/env python3
r"""
Standalone Deterministic Nonzero Witness Verification for the 14 Threshold-Dependent
False Zeros on BIOMD0000000019* (Schoeberl2002 EGFR-MAPK, sink-pruned {x13, x86, x87}).

Given the exact float64 reactivity specialization R sampled with seed=20261206
(cond(A) ~= 306.71):
  1. Converts every nonzero float64 entry of R to its exact rational value via
     `float.as_integer_ratio()`, pairs it with an exact-Q cycle basis C of ker(S) and
     the shared integer conservation basis D of ker(S^T), and reduces the resulting
     exact rational augmented matrix A_Q modulo P2 = 10^9+9 (and P1 = 10^9+7).
  2. Verifies that all denominators and A_Q itself are invertible modulo P2 (and P1).
  3. Computes the canonical basis-independent flux-response residues
       F_E(R_Q) = C_Q A_Q^{-1}[K, E] = I_n - R_Q X_E(R_Q)   (mod P2, and mod P1).
  4. Certifies deterministically that all 14 entries falling below tol = 1e-9 in float64
     (v10_f responding to forward/reverse reactions v52, v54, v56, v58, v88, v94, v98)
     have strictly nonzero exact rational values at THIS SAME specialization R_Q,
     and therefore cannot vanish identically as rational functions in Q(R).

Note: A nonzero residue mod p at a specialization R_Q is a deterministic mathematical
certificate that F_{E, sigma, rho}(R_Q) != 0 in Q (hence F_{E, sigma, rho} != 0 in Q(R)).
Conversely, a zero residue mod p does not by itself prove identical vanishing in Q(R).
"""

import os
import numpy as np

from sprint2_biomedical_atlas import P1, P2, parse_sbml, fast_universal_lm_ccf
from p1_gold_verification import (
    BDIR,
    compute_ccf_flux_to_reaction_matrix,
    compute_shared_integer_conservation_basis,
    run_rpafinder_baseline,
    verify_exact_rational_specialization_witnesses,
)


def main():
    xml_path = os.path.join(BDIR, "BIOMD0000000019.xml")
    excl = {"x13", "x86", "x87"}
    seed = 20261206
    tol_tight = 1e-12
    tol_false = 1e-9

    sp_ids, _, rx_names, S_int, R_pat = parse_sbml(
        xml_path, split_reversible=True, exclude_species=excl
    )
    res1 = fast_universal_lm_ccf(S_int, R_pat, P1)
    res2 = fast_universal_lm_ccf(S_int, R_pat, P2)
    assert res1["regular"] and res2["regular"]

    F_E_ccf_p1 = compute_ccf_flux_to_reaction_matrix(res1, p=P1)
    F_E_ccf_p2 = compute_ccf_flux_to_reaction_matrix(res2, p=P2)
    assert np.array_equal(F_E_ccf_p1, F_E_ccf_p2)
    F_E_ccf = F_E_ccf_p1

    D_int = compute_shared_integer_conservation_basis(S_int)
    D_fl = np.array(D_int, dtype=float)
    D_fl = D_fl / np.linalg.norm(D_fl, axis=1, keepdims=True)
    rpa = run_rpafinder_baseline(S_int, R_pat, seed=seed, tol=tol_tight, D_override=D_fl)
    assert rpa["well_conditioned"]
    assert np.array_equal(rpa["F_E_nz"], F_E_ccf)

    fe_abs = np.abs(rpa["F_E"])
    pairs = sorted(
        (int(s_i), int(r_i))
        for s_i, r_i in zip(*np.where(F_E_ccf & (fe_abs <= tol_false)))
    )
    assert len(pairs) == 14, f"Expected 14 false zeros at tol=1e-9, found {len(pairs)}"

    wits_p2 = verify_exact_rational_specialization_witnesses(
        S_int, R_pat, D_int, pairs, seed=seed, p=P2
    )
    wits_p1 = verify_exact_rational_specialization_witnesses(
        S_int, R_pat, D_int, pairs, seed=seed, p=P1
    )

    min_nz = float(fe_abs[F_E_ccf].min())
    max_z = float(fe_abs[~F_E_ccf].max())

    print("=" * 92)
    print("EXACT RATIONAL SPECIALIZATION WITNESSES FOR 14 FALSE ZEROS ON BIOMD0000000019*")
    print("=" * 92)
    print(f"Model: BIOMD0000000019* (exclude={sorted(excl)}) | m={res1['m']}, n={res1['n']}, d={res1['d']}")
    print(f"Specialization: seed={seed} (exact float.as_integer_ratio() -> Q) | cond(A)={rpa['cond']:.5f}")
    print(f"Float64 separation: min(|F_E| on CCF nonzeros)={min_nz:.5e} | max(|F_E| on CCF zeros)={max_z:.5e}")
    print(f"False zeros at tol={tol_false:.0e}: {len(pairs)} (all 14 certified nonzero over Q via P2={P2} & P1={P1})\n")

    print(f"{'Resp (sigma)':14s} {'Pert (rho)':14s} {'Float64 F_E':>15s} {'|F_E|':>13s} {'mod P2 (1e9+9)':>16s} {'mod P1 (1e9+7)':>16s}")
    print("-" * 92)
    for sigma, rho in pairs:
        val = rpa["F_E"][sigma, rho]
        s_short = rx_names[sigma].split(":", 1)[0]
        r_short = rx_names[rho].split(":", 1)[0]
        print(
            f"{s_short:14s} {r_short:14s} {val:15.5e} {abs(val):13.5e} "
            f"{wits_p2[(sigma, rho)]:16d} {wits_p1[(sigma, rho)]:16d}"
        )

    # Verify antisymmetry between forward and reverse members of each selected reversible pair:
    # Since S(e_f + e_r) = 0, A(0, c) = (e_f + e_r, 0) implies X_E[:, v_f] + X_E[:, v_r] = 0, and
    # hence F_E[:, v_f] + F_E[:, v_r] = e_f + e_r; on any row sigma not in {v_f, v_r} (such as v10_f),
    # the entries are strictly opposite: F_E[sigma, v_f] + F_E[sigma, v_r] == 0.
    by_base = {}
    for sigma, rho in pairs:
        s_short = rx_names[sigma].split(":", 1)[0]
        r_short = rx_names[rho].split(":", 1)[0]
        base, direction = r_short.rsplit("_", 1)
        by_base.setdefault((s_short, base), {})[direction] = (wits_p2[(sigma, rho)], wits_p1[(sigma, rho)])
    assert len(by_base) == 7
    for (sname, base), dmap in sorted(by_base.items()):
        assert set(dmap.keys()) == {"f", "r"}
        assert (dmap["f"][0] + dmap["r"][0]) % P2 == 0, f"Forward/reverse P2 sum != 0 for {base}"
        assert (dmap["f"][1] + dmap["r"][1]) % P1 == 0, f"Forward/reverse P1 sum != 0 for {base}"
    print("-" * 92)
    print("Antisymmetry check F_E[sigma, v_f] + F_E[sigma, v_r] == 0 (mod P1, P2) for all 7 pairs: [PASS]")
    print("ALL 14 EXACT RATIONAL SPECIALIZATION NONZERO WITNESSES VERIFIED [PASS]")


if __name__ == "__main__":
    main()
