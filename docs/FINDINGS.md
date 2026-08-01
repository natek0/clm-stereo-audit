# Findings of Record — Stereochemistry in Chemical Foundation Models

**Closed 30 July 2026. Project not pursued to publication.**

This is the archive. Everything below was verified against a primary artifact by at least one independent pass. Tier marks: **[V1]** verified directly, twice where noted. **[V2]** single-source with file:line, unconfirmed. **[V3]** lead only.

---

## 1. The findings that are real and unpublished

### 1.1 MoLFormer's model card is false [V1, verified twice independently]

The HuggingFace card for `ibm-research/MoLFormer-XL-both-10pct` states, under Training Details → Data:

> "Molecules were canonicalized with RDKit prior to training and isomeric information was removed."

IBM's own shipped frequency table, `training/pubchem_canon_zinc_final_vocab_sorted.pth` in `github.com/IBM/molformer` (42,927 bytes, md5 `d0b89e35240b5b8c814c6bc4fe64b7cc`), records:

| rank | token | occurrences |
|---:|---|---:|
| 12 | `[C@H]` | 669,642,207 |
| 13 | `[C@@H]` | 659,020,658 |
| 23 | `/` | 56,839,798 |
| 25 | `[C@]` | 44,475,597 |
| 26 | `[C@@]` | 42,444,125 |
| 30 | `\` | 15,959,201 |
| 152 | `[N@+]` | 10,233 |

Corpus total **47,163,650,949** token occurrences. 56 `@`-bearing types totalling **1,422,281,849** occurrences = **3.0156%**; with `/` and `\`, **1,495,080,848** = **3.1700%**. `[C@H]` is 1.436× fluorine, 3.436× sulfur, 4.342× chlorine.

`training/bert_vocab.txt` reconstructs element-wise exactly as `['<bos>','<eos>','<pad>','<mask>'] + list(counts.keys()) + ['<unk>']` — verified byte-exact, 2,362 lines, zero CR bytes, 56 containing `@`.

**The card is not merely imprecise.** The MoLFormer paper (arXiv 2106.09553v3, §Datasets and Tokenization) defines the vocabulary as *"All unique tokens extracted from the resulting output"* — downstream of canonicalisation — and SI Table 3 reports the PubChem+ZINC corpus exhibiting **2362** unique tokens, i.e. the entire vocabulary. Every stereochemical token was observed in training.

The same false sentence appears character-for-character on the `ibm-research/GP-MoLFormer-Uniq` card. **[V2 — tool-reported, huggingface.co proxy-blocked]**

**Permanent records of the quoted model cards.** HuggingFace model repositories are git repositories, so a blob URL pinned to a commit SHA is immutable and cannot change even if the card is later edited. This is a stronger record than a third party mirror, because it is the canonical source under its own version control.

- MoLFormer-XL-both-10pct, commit `361063d0ad524ef77cf39b08469f6be770dc550f` (card last modified 2026-07-23):
  https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/blob/361063d0ad524ef77cf39b08469f6be770dc550f/README.md
- GP-MoLFormer-Uniq, commit `6eca879581e2302b4e1ab07bb02908636bddb4a2` (card last modified 2025-05-01):
  https://huggingface.co/ibm-research/GP-MoLFormer-Uniq/blob/6eca879581e2302b4e1ab07bb02908636bddb4a2/README.md

Both were confirmed on 1 August 2026 to contain, under Training Details → Data, the sentence: "Molecules were canonicalized with RDKit prior to training and isomeric information was removed."

Additionally, an Internet Archive snapshot of the MoLFormer-XL card was captured on 31 July 2026: https://web.archive.org/web/20260731225802/https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct. The Internet Archive currently reports limitations archiving huggingface.co, so the commit pinned URLs above are the primary record.

### 1.2 The stripping is real, but at fine-tuning [V1]

`normalize_smiles(smi, canonical=True, isomeric=False)` is hardcoded at `finetune/finetune_pubchem_light.py:344`, `finetune/finetune_pubchem_light_classification.py:374`, and `finetune/finetune_pubchem_light_classification_multitask.py:407`, applied to every MoleculeNet dataset. Not a flag.

In the pretraining path: `training/pubchem_encoder.py` makes no RDKit call (pure regex, line 61); `normalize_smiles` is defined at `training/utils.py:50` with **zero call sites** under `training/`; `randomize_smiles`'s only call site at `dataset_pubchem.py:91` is inside a commented-out block.

**Landmine for anyone revisiting this:** `training/pubchem_canon_script.py` is named exactly like a canonicalisation script and is not one — it is a HuggingFace `datasets.ArrowBasedBuilder` whose `_generate_tables` only does `f.read()` and `splitlines()`, with no RDKit import. "canon" names the corpus it consumes, not an operation it performs.

### 1.3 No corpus-prep script was ever published [V1]

`github.com/IBM/molformer`: 9 commits, one branch, zero tags, `git log --all --diff-filter=D --name-only` empty — no file ever deleted. All 29 issues and PRs enumerated; none concerns data preparation. The Box deposit `ibm.box.com/v/MoLFormer-data` returns HTTP 404 (independently reported in issue #29, opened 11 June 2026). `README.md:64` describes the step in the past tense: *"We took the raw Pubchem dataset and converted every smiles molecule into the canonical form, utilizing rdkit"* — with no mention of stereochemistry, and RDKit's `MolToSmiles` defaults to `isomericSmiles=True`.

### 1.4 SMI-TED ships MoLFormer's frequency table [V1] — the freshest finding here

`models/smi_ted/training/pubchem_canon_zinc_final_vocab_sorted_curated.pth` in `github.com/IBM/materials` totals **47,163,651,386** occurrences against MoLFormer's 47,163,650,949. All **2,357 shared tokens carry byte-identical counts** — tokens with differing counts: **zero**. Same 56 `@`-types, same 1,422,281,849 occurrences, same 3.0156%. The difference is 31 exotic metal hydrides worth 437 occurrences.

SMI-TED's paper states its corpus is 91M PubChem molecules ≈ 4 billion tokens and claims *"a vocabulary of 2988 tokens plus 5 special tokens"*, offering the gap against MoLFormer's 2362 as evidence of *"an improvement in the vocabulary model due to our curation process."* The shipped `bert_vocab_curated.txt` has **2,393 lines** — a 600-token shortfall against the published figure — and MoLFormer's 47-billion-token PubChem+ZINC counts.

### 1.5 SMI-TED destroys stereochemistry at inference [V1, scoped]

`models/smi_ted/inference/smi_ted_light/load.py:39` defines `normalize_smiles(smi, canonical=True, isomeric=False)`, identical in `smi_ted_large`. It is called at `:601`, inside `encode()` (defined at `:593`), via `smiles.apply(normalize_smiles)`.

**Scope carefully.** `:501` is inside `extract_all()` (defined `:488`), *not* `encode()`. And `extract_embeddings()` (`:571`–`591`) performs **no** normalisation — it goes straight to `self.tokenize(smiles)` at `:579`. A claim that "SMI-TED returns identical embeddings for enantiomers" is true for `encode()` and false for `extract_embeddings()`.

Users have already raised this publicly: `IBM/materials` issue #33, *"Does SMI-TED support isomeric SMILES (stereochemistry information)?"* **[V2 — read via summariser only]**

### 1.6 Other models, audited [V1 unless noted]

| Model | Finding | Citation |
|---|---|---|
| MolBERT | `@`, `/`, `\` hardcoded in `smiles_special_chars` | `BenevolentAI/MolBERT:molbert/utils/featurizer/molfeaturizer.py:1040,1043,1044` |
| GuacaMol (MolBERT's corpus) | `include_stereocenters=False` is the default, and the dataset builder passes `False` positionally | `BenevolentAI/guacamol:guacamol/utils/chemistry.py:156-157,190`; `guacamol/data/get_data.py:202-207` |
| CDDD | `REGEX_SML` contains `@` but no `/` or `\`; `remove_salt_stereo` strips via `isomericSmiles=False` | `jrwnter/cddd:cddd/input_pipeline.py:6`; `cddd/preprocessing.py:109-120` |
| ChemGPT | **Zero** `@` tokens. SELFIES vocab 669; SMILES vocab 684 | `ncfrey/litmatter:tokenizers/*/tokenizer.json` |
| MolGPT | **Zero** `@` tokens. 26 and 94 tokens | `devalab/molgpt:moses2_stoi.json`, `guacamol2_stoi.json` |
| Uni-Mol | Encoder consumes pairwise distance matrices, which are reflection-invariant — enantiomers are indistinguishable by construction, not by preprocessing | `deepmodeling/Uni-Mol:unimol/unimol/data/distance_dataset.py:20`; `unimol/unimol/models/unimol.py:202,213,220` |

MolBERT is the clean dead-embedding case: vocabulary advertises stereochemistry, corpus builder guarantees it never appeared.

### 1.7 Collapse-set behaviour, tested [V1, RDKit 2026.03.4]

Enantiomers, diastereomers, E/Z, meso, and combined tetrahedral+double-bond cases **all collapse** under `Chem.MolToSmiles(mol, isomericSmiles=False)`. Non-carbon stereocentres (S, P, N⁺, Si, Se) and extended classes `@TH1`/`@SP1`/`@TB1`/`@OH1` are all stripped, as are enhanced stereo groups (AND/OR/ABS) in CXSMILES.

Four defects any future use must handle:
1. **Isotopes are stripped too.** `isomericSmiles` controls isotopes *and* stereochemistry, so ¹³C/¹⁴C isotopologues enter collapse sets. They are not stereoisomers, and because a tracer shares its parent's properties they bias any reward-ceiling estimate *downward* — in the direction such a hypothesis would predict.
2. **Deuterium is inconsistent.** `[2H]` is an explicit hydrogen atom, so stripping removes the mass number but leaves the node; d₃ compounds do **not** merge with their parent while ¹³C compounds do.
3. **Atropisomers are invisible.** BINOL's two atropisomers have identical SMILES *before* stripping and `FindPotentialStereo` returns no stereo elements. Allene axial chirality does not round-trip in RDKit 2026.03.4 even with `isomericSmiles=True`.
4. **Racemate versus single enantiomer is invisible** to plain `MolToSmiles` — both `|a:1|` and `|&1:1|` render identically.

---

## 2. Why the project was not pursued

Two load-bearing novelty claims failed under adversarial search.

**"No systematic audit of stereochemistry handling across pretrained chemical language models exists" — WEAKENED.** Wadell, Bhutani & Viswanathan, *Tokenization for Molecular Foundation Models* (arXiv 2409.15370v3, JCIM) audited **34 tokenizers** for OpenSMILES coverage with chiral symbols as an explicit axis, quantified per-model information loss (MoLFormer: 0.1 nats/molecule on MoleculeNet, 40.3 on tmQM), and concluded that *"omitting the chiral marker would erase medically relevant stereochemical information."* Also: Pat Walters published the MoleculeNet BACE stereochemistry census in 2023 (28 stereoisomer sets; 71% of molecules with ≥1 undefined stereocentre).

**"No paper in any field verifies a model card's technical claims against the model's own repository" — BROKEN.** Jewitt, Rajbahadur, Li, Adams & Hassan, *Permissive-Washing in the Open AI Supply Chain* (KDD '26, DOI 10.1145/3770855.3818130) reads a claim in HuggingFace model-card metadata, checks the model's own repository for the artifact the claim requires, and reports divergence across 4,077 models with a released pipeline. Longpre et al. (*Nat. Mach. Intell.*, s42256-024-00878-8) found 66% of HF license labels in a different use category than ground truth. Plus SCICOQA (ACL 2026) and BioCon (arXiv 2603.22018) for paper-versus-code divergence.

**The benchmark half was overtaken.** Schuh, Daniluk & Sieber (ChemRxiv 10.26434/chemrxiv.15000559/v1, 3 March 2026) audited 51 dataset configurations across MoleculeNet, TDC, Polaris and DTI for cross-split contamination and label conflicts, and released an auditing toolkit.

**What still survives, for anyone who picks this up:** corpus token *frequencies* from shipped tables (Smirk never opened one); the pretraining/fine-tuning/inference code-path distinction; the behavioural test at each model's documented public API; the dead-embedding diagnostic (Land & Bartolo, EMNLP 2024 Outstanding Paper — no chemistry forward citation found); and §1.4 above, which nobody has. Estimated 55–65% for a narrow JCIM paper. Best venue is JCIM, not J. Cheminformatics or Digital Discovery. The generalisation — technical claims in model cards checked against repositories, at scale, across domains — belongs at MSR/ICSE/EMSE, where the licensing work proved the audience and left the technical half untouched.

**The competitor is published, not in flight.** OpenReview `iuU13T2BAz` is an accepted ICML 2026 Mechanistic Interpretability Workshop poster, submission 530, by Wanqing Hao, Zetong Xu, Zhiyuan Han, Xiaoyan Bai and Chenhao Tan. Its reported 0.795 majority-baseline figures were **not** verified and remain [V2].

---

## 3. Error log

Four errors occurred in this project, all of the same shape: a plausible source, a convenient conclusion, no primary check. This log is the most transferable thing here.

| # | Error | Source relied on | What killed it |
|---|---|---|---|
| 1 | "MoLFormer never encountered a handedness symbol during training" | HuggingFace model card, described as "a primary artifact" | The repo's own frequency table: 669,642,207 occurrences of `[C@H]` |
| 2 | "SMI-TED lost double-bond geometry — `/` and `\` absent from its vocab" | A summarising model's read of a vocab file | Both present at lines 27 and 34 |
| 3 | "That CRLF line endings caused error #2" | Invented to explain error #2 | **Zero CR bytes in all six copies.** `grep -x '/'` succeeds on the raw file. The mechanism never existed — and this was slated to appear in the manuscript as evidence of methodological rigour |
| 4 | "The competitor paper is under review at ICML" | The PDF footer | That string is the ICML LaTeX template's default, emitted whenever `accepted` is not passed. The paper is a published workshop poster |

Error 3 is the instructive one. It was a *correction* to error 2 — the correction was right, the explanation was fabricated — and it was headed into a paper whose entire thesis is that people publish plausible unverified claims. Corrections need verification as much as claims do.

---

## 4. Immediate actions still worth taking

1. Archive both HuggingFace model cards to the Wayback Machine **before** filing anything.
2. File the issues in `IBM_ISSUE_DRAFTS.md`. Twenty minutes; fixes infrastructure other people rely on.
3. Re-read the three proxy-blocked sources with a direct file handle if any of this is ever cited: arXiv 2106.09553v3 SI Table 3, and the two HuggingFace cards.
