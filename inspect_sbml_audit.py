#!/usr/bin/env python3
"""
Audit SBML XML structure across all 12 curated BioModels:
- Check SBML level/version
- Check `reversible` attribute (explicit true, explicit false, omitted [SBML L2 default = true!])
- Inspect actual MathML `<kineticLaw>` structure (e.g. top-level minus / reversible vs irreversible,
  modifiers, actual species appearing in <ci>, zero-stoich or pure-sink species).
"""
import glob
import os
import xml.etree.ElementTree as ET


def strip_ns(tag):
    return tag.split("}", 1)[1] if "}" in tag else tag


def mathml_to_str(elem):
    tag = strip_ns(elem.tag)
    if tag == "math":
        return mathml_to_str(list(elem)[0]) if len(elem) else ""
    if tag == "ci":
        return (elem.text or "").strip()
    if tag == "cn":
        return (elem.text or "").strip()
    if tag == "apply":
        ch = list(elem)
        op = strip_ns(ch[0].tag)
        args = [mathml_to_str(c) for c in ch[1:]]
        op_map = {"plus": " + ", "minus": " - ", "times": "*", "divide": "/", "power": "^"}
        if op == "minus" and len(args) == 1:
            return f"(-{args[0]})"
        if op in op_map:
            return "(" + op_map[op].join(args) + ")"
        return f"{op}({', '.join(args)})"
    return tag


def audit_all():
    bdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "biomodels")
    for xml_path in sorted(glob.glob(os.path.join(bdir, "BIOMD*.xml"))):
        mid = os.path.basename(xml_path).replace(".xml", "")
        tree = ET.parse(xml_path)
        root = tree.getroot()
        level = root.attrib.get("level", "?")
        ver = root.attrib.get("version", "?")

        sp_ids = {}
        fixed = set()
        for el in root.iter():
            if strip_ns(el.tag) == "species":
                sid = el.attrib["id"]
                bc = el.attrib.get("boundaryCondition", "false").lower() == "true"
                const = el.attrib.get("constant", "false").lower() == "true"
                if bc or const:
                    fixed.add(sid)
                else:
                    sp_ids[sid] = el.attrib.get("name", sid)

        rev_true = rev_false = rev_omitted = 0
        has_minus = 0
        rxns = []
        for el in root.iter():
            if strip_ns(el.tag) == "reaction":
                rid = el.attrib["id"]
                if "reversible" not in el.attrib:
                    rev_omitted += 1
                    rev_attr = "OMITTED"
                elif el.attrib["reversible"].lower() == "true":
                    rev_true += 1
                    rev_attr = "true"
                else:
                    rev_false += 1
                    rev_attr = "false"
                reacts, prods, mods = [], [], []
                law_str = ""
                ci_sp = set()
                for ch in el:
                    ct = strip_ns(ch.tag)
                    if ct == "listOfReactants":
                        reacts = [sr.attrib["species"] for sr in ch]
                    elif ct == "listOfProducts":
                        prods = [sr.attrib["species"] for sr in ch]
                    elif ct == "listOfModifiers":
                        mods = [mr.attrib["species"] for mr in ch]
                    elif ct == "kineticLaw":
                        for m in ch:
                            if strip_ns(m.tag) == "math":
                                law_str = mathml_to_str(m)
                        for ci in ch.iter():
                            if strip_ns(ci.tag) == "ci" and ci.text:
                                t = ci.text.strip()
                                if t in sp_ids:
                                    ci_sp.add(t)
                if " - " in law_str:
                    has_minus += 1
                rxns.append((rid, rev_attr, reacts, prods, mods, sorted(ci_sp), law_str))

        print(f"[{mid}] SBML L{level}V{ver} | dynamic_sp={len(sp_ids)} fixed={len(fixed)} | "
              f"rxns={len(rxns)} (rev=true:{rev_true}, false:{rev_false}, OMITTED:{rev_omitted}, math_minus:{has_minus})")

        if mid in ("BIOMD0000000009", "BIOMD0000000019", "BIOMD0000000049", "BIOMD0000000220",
                   "BIOMD0000000407", "BIOMD0000000658", "BIOMD0000000724"):
            if mid in ("BIOMD0000000019", "BIOMD0000000049"):
                targets = {"x13", "x86", "x87", "proteosome"}
                for sid in targets:
                    if sid in sp_ids:
                        print(f"   SPECIES {sid}: name='{sp_ids[sid]}'")
                        for rid, ra, r, p, mo, ci, law in rxns:
                            if sid in r or sid in p or sid in mo or sid in ci:
                                print(f"     rxn {rid} (rev={ra}): {r} -> {p} | mods={mo} | ci={ci} | law={law[:90]}")
            elif mid in ("BIOMD0000000658", "BIOMD0000000724"):
                print(f"   --- ALL {len(rxns)} reactions of {mid} ---")
                for rid, ra, r, p, mo, ci, law in rxns:
                    print(f"     {rid:24s} rev={ra:7s} {r} -> {p} | ci={ci} | {law[:90]}")
            else:
                print(f"   --- First 10 reactions of {mid} ---")
                for rid, ra, r, p, mo, ci, law in rxns[:10]:
                    print(f"     {rid:24s} rev={ra:7s} {r} -> {p} | ci={ci} | {law[:90]}")


if __name__ == "__main__":
    audit_all()
