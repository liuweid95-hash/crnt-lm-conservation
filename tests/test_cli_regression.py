#!/usr/bin/env python3
"""
CLI Regression & Fail-Closed Security/Soundness Suite for lm_ccf_cli.py:
  1. Dual-prime rank collision XML (S=[[p+q, p+2q],[p+2q, p+4q]]):
       - Default modular mode MUST fail closed (exit code 2, never return false PASS);
       - `--exact-q` mode MUST exit 0 with rank=2, d=0, K=0, F_E=0/4, certified_over_Q=True.
  2. Unsupported SBML construct (`<event>`):
       - Structural CLI MUST explicitly reject with exit code 2.
  3. Curated BioModels CLI checks (Wnt 658 regular, raw 019 singular with exact-Q witness,
     pruned 019* regular) verifying JSON arithmetic_mode & certification metadata.
"""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(ROOT, "lm_ccf_cli.py")
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
BDIR = os.path.join(ROOT, "biomodels")


def run_cli(*args):
    return subprocess.run(
        [sys.executable, CLI, *args],
        capture_output=True,
        text=True,
    )


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1a. Dual-prime collision: default mode MUST FAIL CLOSED
        coll_xml = os.path.join(TESTS_DIR, "dual_prime_collision.xml")
        proc_fail = run_cli(coll_xml, "--no-lp")
        assert proc_fail.returncode == 2, (
            f"Expected exit code 2 on dual-prime collision, got {proc_fail.returncode}\n"
            f"STDOUT:\n{proc_fail.stdout}\nSTDERR:\n{proc_fail.stderr}"
        )
        assert "FAIL CLOSED" in proc_fail.stderr and "rank_Q(S) = 2" in proc_fail.stderr
        print("[TEST 1a] Dual-prime collision default mode FAILS CLOSED (exit 2) [PASS]")

        # 1b. Dual-prime collision: --exact-q MUST return exact certified Q result
        coll_json = os.path.join(tmpdir, "coll_exact_q.json")
        proc_q = run_cli(coll_xml, "--exact-q", "--no-lp", "--json", coll_json)
        assert proc_q.returncode == 0, f"Exact-Q failed:\n{proc_q.stdout}\n{proc_q.stderr}"
        data_q = json.load(open(coll_json, encoding="utf-8"))
        assert data_q["arithmetic_mode"] == "exact_Q"
        assert data_q["certified_over_Q"] is True
        assert data_q["exact_Q_rank_S_verified"] is True
        assert data_q["regular"] is True
        assert data_q["dimensions"] == {"m": 2, "n": 2, "s": 2, "d": 0, "K": 0}
        assert data_q["F_E_nonzero_count"] == 0
        print("[TEST 1b] Dual-prime collision --exact-q certified over Q (s=2, d=0, K=0, F_E=0/4) [PASS]")

        # 2. Unsupported SBML <event>: CLI MUST reject at structural boundary
        ev_xml = os.path.join(TESTS_DIR, "unsupported_event.xml")
        proc_ev = run_cli(ev_xml, "--no-lp")
        assert proc_ev.returncode == 2, f"Expected exit code 2 on <event>, got {proc_ev.returncode}"
        assert "Unsupported SBML constructs" in proc_ev.stderr and "event" in proc_ev.stderr
        print("[TEST 2 ] Structural CLI explicitly rejects unsupported <event> construct [PASS]")

        # 3a. BioModels Wnt (BIOMD0000000658): default modular candidate + exact-Q parity!
        wnt_xml = os.path.join(BDIR, "BIOMD0000000658.xml")
        wnt_mod_json = os.path.join(tmpdir, "wnt_mod.json")
        wnt_q_json = os.path.join(tmpdir, "wnt_q.json")
        p_wm = run_cli(wnt_xml, "--json", wnt_mod_json)
        p_wq = run_cli(wnt_xml, "--exact-q", "--json", wnt_q_json)
        assert p_wm.returncode == 0 and p_wq.returncode == 0
        dm = json.load(open(wnt_mod_json, encoding="utf-8"))
        dq = json.load(open(wnt_q_json, encoding="utf-8"))
        assert dm["arithmetic_mode"] == "modular_dual_prime_candidate" and dm["certified_over_Q"] is False
        assert dq["arithmetic_mode"] == "exact_Q" and dq["certified_over_Q"] is True
        assert dm["dimensions"] == dq["dimensions"] == {"m": 15, "n": 22, "s": 11, "d": 4, "K": 11}
        assert dm["X_E_support"] == dq["X_E_support"] and dm["F_E_support"] == dq["F_E_support"]
        assert dm["species_sACR"]["in_exact_Q_positive_flux_support"] == ["Axin"]
        print("[TEST 3a] Wnt BIOMD0000000658 modular candidate == exact-Q full parity [PASS]")

        # 3b. BioModels raw singular 019: exact-Q independently verifies OC and lambda_Q = -3 < 0
        raw19_xml = os.path.join(BDIR, "BIOMD0000000019.xml")
        raw19_json = os.path.join(tmpdir, "raw19.json")
        p_r19 = run_cli(raw19_xml, "--no-lp", "--json", raw19_json)
        assert p_r19.returncode == 0, f"Raw 019 failed:\n{p_r19.stderr}"
        dr19 = json.load(open(raw19_json, encoding="utf-8"))
        assert dr19["regular"] is False
        cert = dr19["singularity_certificate"]
        assert cert["singularity_witness_certified_over_Q"] is True
        assert cert["output_complete_verified"] is True
        assert cert["witness_lambda_Q"] == -3
        assert cert["M_wit"] == ["x13", "x86", "x87"]
        print("[TEST 3b] Raw BIOMD0000000019 singular witness certified over Q (OC + lambda_Q=-3) [PASS]")

        # 3c. BioModels pruned 019*: regular modular candidate with exact_Q_rank_S_verified=True
        pr19_json = os.path.join(tmpdir, "pr19.json")
        p_p19 = run_cli(raw19_xml, "--exclude-species", "x13,x86,x87", "--json", pr19_json)
        assert p_p19.returncode == 0, f"Pruned 019* failed:\n{p_p19.stderr}"
        dp19 = json.load(open(pr19_json, encoding="utf-8"))
        assert dp19["regular"] is True and dp19["exact_Q_rank_S_verified"] is True
        assert dp19["arithmetic_mode"] == "modular_dual_prime_candidate" and dp19["certified_over_Q"] is False
        assert dp19["F_E_nonzero_count"] == 46441
        print("[TEST 3c] Pruned BIOMD0000000019* CLI & JSON schema [PASS]")

    print("ALL CLI REGRESSION & FAIL-CLOSED TESTS PASSED [PASS]")


if __name__ == "__main__":
    main()
