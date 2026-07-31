"""Experiment: what does RDKit's isomericSmiles=False actually remove?

Motivation: any analysis that groups molecules by their canonical NON-isomeric
SMILES - to find stereoisomer duplicates, label conflicts, or train/test
leakage - depends on knowing exactly what that flag strips. The documented
behaviour is "stereochemistry". The measured behaviour is broader.

Run:  python src/collapse_experiment.py
Writes results/collapse_experiment.csv
"""
import csv, pathlib
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = pathlib.Path(__file__).resolve().parent.parent

# (class, description, [smiles...]) - members that SHOULD or SHOULD NOT collapse
CASES = [
    ("enantiomers", "alanine R/S",
     ["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"]),
    ("enantiomers", "ibuprofen R/S",
     ["CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"]),
    ("diastereomers", "threonine, all four stereoisomers",
     ["C[C@H](O)[C@H](N)C(=O)O", "C[C@@H](O)[C@H](N)C(=O)O",
      "C[C@H](O)[C@@H](N)C(=O)O", "C[C@@H](O)[C@@H](N)C(=O)O"]),
    ("E/Z", "2-butene cis/trans",
     ["C/C=C/C", "C/C=C\\C"]),
    ("meso", "tartaric acid R,R / S,S / meso",
     ["O[C@H](C(=O)O)[C@H](O)C(=O)O", "O[C@@H](C(=O)O)[C@@H](O)C(=O)O",
      "O[C@H](C(=O)O)[C@@H](O)C(=O)O"]),
    ("mixed", "tetrahedral + double-bond in one molecule",
     ["C/C=C/[C@H](C)O", "C/C=C\\[C@H](C)O",
      "C/C=C/[C@@H](C)O", "C/C=C\\[C@@H](C)O"]),
    ("non-carbon", "sulfoxide S-stereocenter (omeprazole-like)",
     ["C[S@](=O)Cc1ncccc1", "C[S@@](=O)Cc1ncccc1"]),
    ("non-carbon", "phosphorus stereocenter",
     ["C[P@](CC)(=O)CCC", "C[P@@](CC)(=O)CCC"]),
    ("non-carbon", "quaternary ammonium N-stereocenter",
     ["C[N@+](CC)(CCC)CCCC", "C[N@@+](CC)(CCC)CCCC"]),
    ("isotopes", "acetic acid + 13C and 14C isotopologues",
     ["CC(=O)O", "[13CH3]C(=O)O", "[14CH3]C(=O)O"]),
    ("isotopes", "anisole + d3 isotopologue",
     ["COc1ccccc1", "[2H]C([2H])([2H])Oc1ccccc1"]),
    ("axial", "BINOL atropisomers",
     ["Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12",
      "Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12"]),
]


def flat(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=False)


def iso(smi):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else Chem.MolToSmiles(m)


def main():
    from rdkit import rdBase
    print(f"RDKit {rdBase.rdkitVersion}\n")
    rows = []
    for cls, desc, smis in CASES:
        isos = [iso(s) for s in smis]
        flats = [flat(s) for s in smis]
        n_iso, n_flat = len(set(isos)), len(set(flats))
        collapses = n_flat == 1 and n_iso > 1
        distinct_before = n_iso > 1
        rows.append(dict(
            stereo_class=cls, description=desc, n_members=len(smis),
            distinct_isomeric=n_iso, distinct_non_isomeric=n_flat,
            distinguishable_before_stripping=distinct_before,
            collapses_to_one=collapses, canonical_non_isomeric=flats[0]))
        flag = "" if distinct_before else "   <-- NOT distinguishable even WITH stereo"
        print(f"{cls:14s} {desc:48s} {n_iso} -> {n_flat}"
              f"{'  COLLAPSE' if collapses else ''}{flag}")

    out = ROOT / "results" / "collapse_experiment.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")

    print("\nFindings:")
    print("  1. Enantiomers, diastereomers, E/Z, meso and non-carbon stereocenters")
    print("     all collapse. Grouping by non-isomeric SMILES merges all of them.")
    print("  2. Isotopologues ALSO collapse. isomericSmiles=False strips isotope")
    print("     labels, not only stereochemistry - they are not stereoisomers and")
    print("     would silently inflate any stereoisomer-duplicate count.")
    print("  3. Deuterium behaves differently from 13C/14C: [2H] is an explicit")
    print("     hydrogen ATOM, so the node survives and the molecule does NOT merge")
    print("     with its unlabelled parent. Two chemically analogous cases, opposite")
    print("     outcomes.")
    print("  4. BINOL atropisomers are already identical as SMILES before stripping:")
    print("     axial chirality is invisible to this representation entirely.")


if __name__ == "__main__":
    main()
