"""Behavioural test: does a released model's PUBLIC API distinguish enantiomers?

The audit in this repo is static - it reads vocabularies and frequency tables.
This script is the dynamic counterpart: it calls each model the way its own
documentation tells a user to call it, on matched enantiomer pairs, and reports
whether the returned representations differ.

Calling the documented entry point is the point. A model whose vocabulary fully
supports stereochemistry can still return identical embeddings for two
enantiomers if its public encode() canonicalises the input internally.

Controls (without these the numbers mean nothing):
  * matched non-stereo perturbation - a single H->F substitution, a comparable
    edit that is NOT stereochemical. Establishes what "the model noticed a
    small change" looks like.
  * unrelated-molecule pair - establishes the scale of the distance metric.

Requires network access to HuggingFace. Run locally:
    pip install torch transformers rdkit
    python src/enantiomer_probe.py
Writes results/enantiomer_probe.csv
"""
import argparse, csv, itertools, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

PAIRS = [
    ("alanine",          "C[C@H](N)C(=O)O",                  "C[C@@H](N)C(=O)O"),
    ("1-phenylethanol",  "C[C@H](O)c1ccccc1",                "C[C@@H](O)c1ccccc1"),
    ("ibuprofen",        "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O",   "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"),
    ("lactic acid",      "C[C@H](O)C(=O)O",                  "C[C@@H](O)C(=O)O"),
    ("2-butanol",        "CC[C@H](C)O",                      "CC[C@@H](C)O"),
    ("threonine",        "C[C@H](O)[C@H](N)C(=O)O",          "C[C@@H](O)[C@H](N)C(=O)O"),
    ("naproxen-like",    "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1", "COc1ccc2cc([C@@H](C)C(=O)O)ccc2c1"),
]

CONTROL_PERTURB = [   # matched non-stereochemical single-atom edit
    ("toluene->fluorotoluene", "Cc1ccccc1", "Cc1ccccc1F"),
    ("phenol->fluorophenol",   "Oc1ccccc1", "Oc1ccc(F)cc1"),
]
CONTROL_UNRELATED = [
    ("caffeine vs aspirin", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(=O)Oc1ccccc1C(=O)O"),
]


def cosine(a, b):
    import torch
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def embed_molformer(smiles_list, model_id="ibm-research/MoLFormer-XL-both-10pct"):
    """Documented usage: AutoTokenizer + AutoModel, mean-pooled last hidden state."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(model_id, trust_remote_code=True).eval()
    out = []
    for s in smiles_list:
        enc = tok(s, return_tensors="pt")
        with torch.no_grad():
            h = mdl(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        out.append(((h * mask).sum(1) / mask.sum(1)).squeeze(0))
    return out, tok


def run(embed_fn, label, writer):
    rows = []
    for group, cases in (("enantiomer", PAIRS),
                         ("control_perturbation", CONTROL_PERTURB),
                         ("control_unrelated", CONTROL_UNRELATED)):
        for name, a, b in cases:
            embs, _ = embed_fn([a, b])
            ea, eb = embs[0], embs[1]
            import torch
            identical = bool(torch.equal(ea, eb))
            cos = cosine(ea, eb)
            l2 = float(torch.norm(ea - eb))
            rows.append(dict(model=label, group=group, case=name,
                             bit_identical=identical,
                             cosine_similarity=round(cos, 8),
                             l2_distance=round(l2, 8)))
            print(f"{label:16s} {group:22s} {name:26s} "
                  f"identical={str(identical):5s} cos={cos:.6f} L2={l2:.6f}")
    writer.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ibm-research/MoLFormer-XL-both-10pct")
    args = ap.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    out = ROOT / "results" / "enantiomer_probe.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "group", "case", "bit_identical",
                                          "cosine_similarity", "l2_distance"])
        w.writeheader()
        rows = run(lambda s: embed_molformer(s, args.model), args.model.split("/")[-1], w)

    ident = [r for r in rows if r["group"] == "enantiomer" and r["bit_identical"]]
    print(f"\nwrote {out}")
    print(f"\n{len(ident)}/{len(PAIRS)} enantiomer pairs returned bit-identical embeddings.")
    print("Interpretation: compare enantiomer distances against the control-perturbation")
    print("row. If enantiomer distance is ~0 while a single H->F edit moves the embedding,")
    print("the model is stereo-blind at this entry point regardless of its vocabulary.")


if __name__ == "__main__":
    main()
