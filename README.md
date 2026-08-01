# What chemical foundation models actually do with stereochemistry

**A primary-artifact audit of MoLFormer, GP-MoLFormer and SMI-TED — plus a reusable tool, and a release of MoLFormer's pretraining token-frequency table, which we are not aware of being published before.**

---

## The finding in one sentence

The HuggingFace model card for IBM's MoLFormer states that *"isomeric information was removed"* from its training data. IBM's own shipped token-frequency table records `[C@H]` — the SMILES symbol for one handedness of a tetrahedral stereocentre — occurring **669,642,207 times**, making it the 12th most frequent token in the corpus, ahead of fluorine.

![MoLFormer token frequencies](figures/molformer_token_frequency.png)

Stereochemical tokens account for **1,495,080,848 of 47,163,650,949** occurrences — **3.17% of the entire pretraining corpus**.

## Why this matters

Roughly half of small-molecule pharmaceuticals are chiral, and for those, handedness often determines whether a compound is the drug or the impurity. A practitioner choosing an embedding model for a stereochemistry-sensitive task — virtual screening triage, similarity search, library deduplication — needs to know whether that model can tell two enantiomers apart.

Right now the only reliable way to answer that question is to read the model's source code. Most people read the model card. This repository is what happens when you read both.

## What is actually true

The stripping described on the card **is real** — it just happens somewhere else. It is hardcoded into the *fine-tuning* scripts and applied to the downstream benchmark data, not to pretraining:

```
finetune/finetune_pubchem_light.py:344
finetune/finetune_pubchem_light_classification.py:374
finetune/finetune_pubchem_light_classification_multitask.py:407

    normalize_smiles(smi, canonical=True, isomeric=False)
```

Not a flag. A literal, in three files, applied to every MoleculeNet dataset.

In the pretraining path, by contrast: `training/pubchem_encoder.py` makes no RDKit call at all (pure regex tokenisation, line 61); `normalize_smiles` is *defined* at `training/utils.py:50` and has **zero call sites** anywhere under `training/`; and `randomize_smiles`'s only call site, at `dataset_pubchem.py:91`, is inside a commented-out block.

This is a classic debugging shape — the report is accurate about the symptom and wrong about the location.

Two independent lines of evidence from IBM's own paper close the alternative reading, that the vocabulary might predate a stripping step:

> "All molecules from both PubChem and ZINC are converted to a canonical format utilizing RDKit then tokenized. **All unique tokens extracted from the resulting output** gives us a vocabulary of 2357 tokens plus 5 special tokens…"

and the paper's dataset-statistics table, which reports the PubChem+ZINC corpus exhibiting **2362** unique tokens — the entire vocabulary. Every stereochemical token was observed in training.

## Findings across models

| Model | Stereo in pretraining | Stereo tokens in vocab | Public API preserves it |
|---|---|---|---|
| MoLFormer-XL | **Yes** — 1.42B `@` occurrences | 56 `@` types + `/` + `\` | Pretraining yes; fine-tuning scripts strip |
| GP-MoLFormer-Uniq | Inherits MoLFormer corpus | Same | Card repeats the same claim verbatim |
| SMI-TED | **Yes** | 58 stereo types | **No** — `encode()` strips silently |
| MolBERT | **No** (GuacaMol builder: `include_stereocenters=False`) | Advertises `@`, `/`, `\` | Dead tokens |
| ChemGPT | No | **Zero** `@` tokens | Cannot represent chirality |
| MolGPT | No | **Zero** `@` tokens | Cannot represent chirality |
| Uni-Mol | n/a | n/a | **Reflection-invariant by construction** (distance-matrix input) |

Two further documentation–artifact divergences, both unreported elsewhere:

- **SMI-TED ships MoLFormer's frequency table.** All 2,357 shared tokens carry byte-identical counts; the totals differ by 437 occurrences across 31 added metal hydrides. SMI-TED's paper describes a different corpus — 91M PubChem molecules, ~4 billion tokens — against the shipped table's 47-billion-token PubChem+ZINC counts.
- **SMI-TED's vocabulary is 2,393 tokens**, not the 2,988 + 5 its paper reports and offers as evidence of an improved curation process.

## Repository contents

```
data/molformer_token_counts.csv     2,357 tokens with corpus occurrence counts
src/vocab_counts.py                 read a torch-saved count dict without torch
src/stereo_audit.py                 audit any vocabulary for stereochemical tokens
src/collapse_experiment.py          what isomericSmiles=False actually removes (RDKit)
src/enantiomer_probe.py             does a model's public API distinguish enantiomers?
src/make_figure.py                  regenerate the figure from the CSV
tests/                              20 tests; every published number is pinned
results/collapse_experiment.csv     output of the RDKit experiment
docs/FINDINGS.md                    every claim, evidence-tiered, with file:line
docs/VERIFICATION.md                reproduce all of it yourself, ~45 minutes
figures/                            rendered figure
```

### What `isomericSmiles=False` actually removes

`src/collapse_experiment.py` tests the assumption that grouping molecules by
canonical non-isomeric SMILES isolates stereochemistry. It does not:

| Class | Result |
|---|---|
| Enantiomers, diastereomers, E/Z, meso, non-carbon stereocenters (S, P, N⁺) | collapse, as expected |
| **¹³C / ¹⁴C isotopologues** | **also collapse** — isotope labels are stripped by the same flag, and they are not stereoisomers |
| Deuterated analogues (`[2H]`) | do **not** collapse — `[2H]` is an explicit hydrogen atom, so the node survives |
| BINOL atropisomers | identical *before* stripping — axial chirality is invisible to SMILES here |

The isotope result matters to anyone using non-isomeric canonicalisation to find
duplicates or stereoisomer pairs: it silently inflates the count, and the
deuterium case makes two chemically analogous situations behave in opposite ways.

### Does the public API distinguish enantiomers?

`src/enantiomer_probe.py` calls a model through the entry point its own
documentation specifies, on seven matched enantiomer pairs, with two controls: a
matched non-stereochemical single-atom edit (H→F), and an unrelated-molecule pair
to set the scale of the distance metric. Requires HuggingFace network access.

### Tests

```bash
pytest tests/ -q     # 20 passed
```

Every number published in this README is pinned by a test that regenerates it
from `data/molformer_token_counts.csv`. If the data changes, the claims fail.

### The dataset

`data/molformer_token_counts.csv` is, as far as I can determine, the first public release of MoLFormer's pretraining token frequencies: 2,357 token types over 47.2 billion occurrences from 1.1 billion molecules of PubChem and ZINC. Useful beyond this audit — for tokenizer design, vocabulary coverage work, and chemical-space statistics. Extracted directly from IBM's shipped `.pth`; the extraction is four lines and reproducible below.

### The tool

```bash
python src/stereo_audit.py data/molformer_token_counts.csv
python src/stereo_audit.py path/to/any/bert_vocab.txt
python src/stereo_audit.py path/to/tokenizer.json
```

Reports vocabulary size, stereochemical token census, and — where a frequency table exists — corpus share. Standard library only.

It distinguishes two verdicts that are easy to conflate: *"stereochemistry is representable"* (the vocabulary has the tokens) and *"stereochemistry was present in the corpus"* (a frequency table proves it). A vocabulary can outlive the corpus that built it, and the tool says UNRESOLVED rather than guessing.

## Reproduce it

```bash
git clone https://github.com/IBM/molformer.git
md5sum molformer/training/pubchem_canon_zinc_final_vocab_sorted.pth
# d0b89e35240b5b8c814c6bc4fe64b7cc

python - <<'EOF'
import zipfile, pickle, io
class Stub:
    def __init__(self, *a, **k): pass
class U(pickle.Unpickler):
    def find_class(self, m, n):
        return Stub if m.startswith(('torch','numpy')) else super().find_class(m,n)
    def persistent_load(self, pid): return None
z = zipfile.ZipFile('molformer/training/pubchem_canon_zinc_final_vocab_sorted.pth')
c = U(io.BytesIO(z.read('archive/data.pkl'))).load()
print(len(c), f"{sum(c.values()):,}", c['[C@H]'], c['[C@@H]'])
EOF
# 2357 47,163,650,949 669642207 659020658
```

`docs/VERIFICATION.md` walks every claim, with the exact strings to search for.

## Method, and four errors

The method is one sentence: **when documentation and a shipped artifact disagree, the artifact wins — so read the artifact.**

This project began with a briefing document that asserted, confidently and from a plausible source, that MoLFormer had never seen a stereochemical token. That claim came from the model card, which the document described as "a primary artifact and the strongest available evidence short of the training data itself." It is neither. The investigation that corrected it then produced three more errors of exactly the same shape — a plausible source, a convenient conclusion, no primary check. All four are logged in `docs/FINDINGS.md §3`, including one that was a *correction to an earlier error* and invented a forensic mechanism that never happened.

That log is the most transferable thing here. Corrections need verifying as much as claims do.

## Prior and related work

This is an audit, not a research contribution, and several groups have worked adjacent ground. [Smirk (Wadell et al.)](https://arxiv.org/abs/2409.15370) audited 34 molecular tokenizers for OpenSMILES coverage including chiral symbols — but never opened a frequency table or read a model card. [Jewitt et al. (KDD '26)](https://doi.org/10.1145/3770855.3818130) established the model-card-versus-repository audit for software *licenses*; this applies the same move to a technical preprocessing claim. [Kikuchi et al.](https://arxiv.org/abs/2505.07139) surveyed how CLM papers report canonicalisation. [Baimacheva et al.](https://doi.org/10.1186/s13321-025-01080-7) noted in passing that CDDD's vocabulary contains `@` despite stereo-free training.

## Verification status

All claims verified against primary artifacts on 31 July 2026, at `IBM/molformer` commit `3b9ac434db387fadf2cf99b99def654cbf193841` and `IBM/materials` commit `dc01519f434c0c10227a1d1955cd8a025b136151`.

Permanent commit pinned copies of the quoted model cards (HuggingFace model repositories are git repositories, so these URLs are immutable):

- [MoLFormer-XL-both-10pct @ 361063d](https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/blob/361063d0ad524ef77cf39b08469f6be770dc550f/README.md)
- [GP-MoLFormer-Uniq @ 6eca879](https://huggingface.co/ibm-research/GP-MoLFormer-Uniq/blob/6eca879581e2302b4e1ab07bb02908636bddb4a2/README.md)

Internet Archive snapshot of the MoLFormer-XL card, 31 July 2026: [web.archive.org](https://web.archive.org/web/20260731225802/https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct)

Archived release: [Zenodo DOI 10.5281/zenodo.21730466](https://doi.org/10.5281/zenodo.21730466)

Issues filed upstream:

- `IBM/molformer` — model-card pull request: [link once filed]
- `IBM/materials` — issue: [link once filed]

## Citing

If you use the token-frequency dataset or the audit tool:

```
Kaplan, N. (2026). clm-stereo-audit: a primary-artifact audit of stereochemistry
handling in pretrained chemical foundation models. https://github.com/natek0/clm-stereo-audit
```

## What this repository does NOT contain

No model weights, and no vendored copy of any audited model's source. Every claim
cites an upstream repository and line number so it can be checked against the
original rather than against a copy that may drift. `docs/VERIFICATION.md` gives
the exact clone commands and the MD5 of the one binary artifact the numbers come
from. Reproducing the audit means fetching those repositories yourself — which is
the point.

## License

MIT. The token-count data is derived from IBM's Apache-2.0-licensed release; attribute IBM if you use it.
