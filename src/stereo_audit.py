"""Audit a chemical language model's vocabulary for stereochemical tokens.

Answers one question a model card usually does not: can this model represent
stereochemistry at all, and how common were those tokens in its corpus?

Usage:
    python src/stereo_audit.py data/molformer_token_counts.csv
    python src/stereo_audit.py path/to/bert_vocab.txt
    python src/stereo_audit.py path/to/tokenizer.json
    python src/stereo_audit.py path/to/vocab_counts.pth
"""
import csv, json, pathlib, sys

# '@'/'@@' carry tetrahedral (and extended) chirality; '/' and '\' carry
# double-bond (E/Z) geometry. RDKit's MolToSmiles(..., isomericSmiles=False)
# removes all of them - and isotope labels too, which is a common trap.
STEREO_EXACT = {"/", "\\"}


def is_stereo(token):
    return "@" in token or token in STEREO_EXACT


def read_tokens(path):
    """Return (tokens, counts_or_None). counts is a dict when available."""
    p = pathlib.Path(path)
    if p.suffix == ".pth":
        from vocab_counts import load_counts
        counts = load_counts(p)
        return list(counts), counts
    if p.suffix == ".csv":
        rows = list(csv.DictReader(open(p)))
        counts = {r["token"]: int(r["count"]) for r in rows}
        return list(counts), counts
    if p.suffix == ".json":
        obj = json.load(open(p))
        vocab = obj.get("model", {}).get("vocab", obj)
        return list(vocab), None
    # plain text vocab, one token per line.
    # Strip CR explicitly: a CRLF-terminated file silently breaks exact matching.
    text = p.read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return [ln for ln in text.split("\n") if ln != ""], None


def audit(path):
    tokens, counts = read_tokens(path)
    stereo = [t for t in tokens if is_stereo(t)]

    print(f"artifact          {path}")
    print(f"vocabulary size   {len(tokens)}")
    print(f"stereo types      {len(stereo)}"
          f"   ('@': {sum('@' in t for t in tokens)}, "
          f"'/': {'/' in tokens}, '\\\\': {chr(92) in tokens})")

    if not stereo:
        print("\nVERDICT  cannot represent stereochemistry - no stereo tokens in vocabulary.")
        return

    if counts:
        total = sum(counts.values())
        st = sum(counts[t] for t in stereo if t in counts)
        order = sorted(counts, key=counts.get, reverse=True)
        print(f"corpus total      {total:,} occurrences")
        print(f"stereo occurrences{st:>15,}  ({100*st/total:.4f}% of corpus)")
        print("\nrank  token          count            share")
        for t in sorted(stereo, key=lambda t: -counts.get(t, 0))[:12]:
            r = order.index(t) + 1
            print(f"{r:5d}  {t!r:13} {counts[t]:>14,}  {100*counts[t]/total:8.4f}%")
        print("\nVERDICT  stereochemistry was present in the corpus that built this "
              "vocabulary.\n         Any documentation claiming otherwise is "
              "contradicted by this artifact.")
    else:
        print("\nstereo tokens present (no corpus counts in this artifact):")
        print("  " + ", ".join(sorted(stereo)[:20]))
        print("\nVERDICT  stereochemistry is representable. Corpus presence "
              "UNRESOLVED -\n         a vocabulary can outlive the corpus that "
              "built it. Find a frequency table.")


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    audit(sys.argv[1])
