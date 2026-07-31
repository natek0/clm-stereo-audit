# Verification checklist — do this yourself before publishing anything

Every item below is currently at tier **[V1-remote]**: I read it through WebFetch or alphaXiv text extraction, not with a direct file handle. That is good enough to plan with. It is **not** good enough to publish, because a writeup arguing that people publish unverified claims cannot contain one.

Work through this list, tick each box, and note the date you checked. Total time: about 45 minutes.

---

## STEP 0 — Archive first, before anything else

Paste each URL into `https://web.archive.org/save/` and record the resulting snapshot URL and timestamp:

- [ ] `https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct`
- [ ] `https://huggingface.co/ibm-research/GP-MoLFormer-Uniq`
- [ ] `https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/raw/main/README.md`
- [ ] `https://huggingface.co/ibm-research/GP-MoLFormer-Uniq/raw/main/README.md`

Snapshot URLs: ______________________

If IBM edits the sentence after you file an issue, these snapshots are the only thing standing between you and an unverifiable claim.

---

## ITEM 1 — MoLFormer-XL model card

**Source:** `https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/raw/main/README.md`
(the `/raw/` path serves the plain markdown; the normal page renders it)

**String to find, character for character:**

```
Molecules were canonicalized with RDKit prior to training and isomeric information was removed.
```

- [ ] Sentence present, exact wording matches
- [ ] Section heading it appears under: ______________________
- [ ] Adjacent sentence present: `Also, molecules longer than 202 tokens were dropped.`
- [ ] Note the commit hash / last-modified date of the README: ______________

**How to check:** open the raw URL, Ctrl-F for `isomeric`. Save the page.

---

## ITEM 2 — GP-MoLFormer-Uniq model card

**Source:** `https://huggingface.co/ibm-research/GP-MoLFormer-Uniq/raw/main/README.md`

- [ ] The **identical** sentence is present
- [ ] Confirm it is character-for-character identical to Item 1 (diff them, do not eyeball)
- [ ] Confirm it is the *only* mention of canonicalisation / RDKit / isomeric / stereochemistry in the file — Ctrl-F each of the four terms separately
- [ ] Section heading: ______________________

```bash
curl -s https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct/raw/main/README.md > molformer.md
curl -s https://huggingface.co/ibm-research/GP-MoLFormer-Uniq/raw/main/README.md > gpmolformer.md
grep -n 'isomeric' molformer.md gpmolformer.md
```

The propagation claim — that the same false sentence appears on a second model — depends on this being an exact match, so diff it properly.

---

## ITEM 3 — The MoLFormer paper

**Source:** `https://arxiv.org/pdf/2106.09553v3` (download the PDF; do not read a rendered HTML version)
Also cross-check the journal version: Ross et al., *Nature Machine Intelligence* 4, 1256–1264 (2022), DOI `10.1038/s42256-022-00580-7`. **The arXiv and journal versions may differ — check both and cite whichever you quote.**

### 3a — The vocabulary provenance sentence

Section: **Datasets and Tokenization**

- [ ] Find, verbatim:

```
All molecules from both PubChem and ZINC are converted to a canonical format
utilizing RDKit then tokenized. All unique tokens extracted from the resulting
output gives us a vocabulary of 2357 tokens plus 5 special tokens, resulting in
a total of 2362 vocabulary tokens
```

- [ ] Record the page number: ______
- [ ] Confirm the phrase **"extracted from the resulting output"** appears exactly. This is the load-bearing phrase — it establishes the vocabulary was derived *downstream* of canonicalisation, which is what forecloses the alternative reading that the vocabulary predates a stripping step.

### 3b — The vocabulary-size table

⚠ **The table's number is ambiguous in v3.** Its caption reads "Table 3" but the body text of that section refers to "Tables 4 and 5" for the same content. **Cite it by caption text and page number, not by number.**

Caption to look for:

```
Minimum, maximum and mean and standard deviation of sequence length for the
datasets considered in this work. The vocabulary size after tokenization is
also given in the last column.
```

- [ ] Table found. Page: ______ . Number as printed: ______
- [ ] Confirm each row (Vocab Size column):

| Pre-trained Data | Vocab Size claimed | Confirmed? |
|---|---|---|
| QM9 | 30 | ☐ |
| Zinc | 113 | ☐ |
| 10 PubChem + 10 Zinc | 1044 | ☐ |
| PubChem | 2349 | ☐ |
| 100 PubChem + 10 Zinc | 2355 | ☐ |
| **PubChem + Zinc** | **2362** | ☐ |

The 2362 for PubChem+Zinc is the second independent proof: the full vocabulary — all 56 `@`-bearing tokens plus `/` and `\` — was *observed* in the corpus MoLFormer-XL trained on.

### 3c — The chirality sentence (context, not proof)

Introduction:

```
Additionally, meaningful substructures such as branches, cyclic structures, and
chirality information are explicitly represented in SMILES strings, which is not
the case for the graph representation.
```

- [ ] Present. Page: ______

Useful because it shows the authors were aware chirality is carried in SMILES, and makes the card's claim more clearly a card-level error rather than a paper-level one.

### 3d — Negative check (important, do not skip)

- [ ] Ctrl-F the full PDF for each of: `isomeric`, `stereo`, `chiral`, `enantiom`. Record **every** hit and its context.
- [ ] Confirm the paper nowhere states that isomeric information or stereochemistry was removed.

A negative claim needs an exhaustive search, not a failed spot-check. Write down what you searched for.

---

## ITEM 4 — New discrepancy found during this pass, needs your eyes

The paper's **Table 5, "Top five most frequent tokens for each data source"**, lists PubChem + Zinc as:

```
C, c, (, ), =
```

The shipped frequency table `training/pubchem_canon_zinc_final_vocab_sorted.pth` gives ranks 1–9 as:

```
C, c, (, ), 1, O, N, 2, =
```

`=` is rank 9 there, not rank 5. These disagree.

- [ ] Read Table 5 directly from the PDF and record what it actually says
- [ ] Note whether the same table renders QM9's tokens as `C, 1, 0, 2, (` — if the third entry is a zero rather than the letter O, the extraction is garbling characters and the discrepancy may be an artifact rather than a real inconsistency

Either outcome is worth knowing. If real, it is a second, smaller paper-versus-artifact inconsistency. If an extraction artifact, you have avoided putting a false claim in your writeup. **Do not mention this in anything public until you have resolved it.**

---

## ITEM 5 — Re-run the frequency table yourself

Do not take my numbers. Regenerate them.

```bash
git clone https://github.com/IBM/molformer.git
cd molformer
md5sum training/pubchem_canon_zinc_final_vocab_sorted.pth
# expect: d0b89e35240b5b8c814c6bc4fe64b7cc
```

```python
import zipfile, pickle, io
class Stub:
    def __init__(self, *a, **k): pass
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        return Stub if mod.startswith(('torch','numpy')) else super().find_class(mod, name)
    def persistent_load(self, pid): return None

z = zipfile.ZipFile('training/pubchem_canon_zinc_final_vocab_sorted.pth')
counts = U(io.BytesIO(z.read('archive/data.pkl'))).load()

items = list(counts.items())
total  = sum(counts.values())
at     = [(k, c) for k, c in items if '@' in k]

print('entries          ', len(counts))
print('corpus total     ', f'{total:,}')
for t in ['[C@H]', '[C@@H]', '[C@]', '[C@@]', '/', '\\', '[N@+]', 'F', 'S', 'Cl']:
    r = [k for k, _ in items].index(t) + 1
    print(f'{t!r:10} rank {r:4d}  count {counts[t]:,}')
print('@-types          ', len(at))
print('@-occurrences    ', f'{sum(c for _, c in at):,}',
      f'({100*sum(c for _, c in at)/total:.4f}%)')

# vocab file must reconstruct exactly
vocab = open('training/bert_vocab.txt').read().split('\n')
vocab = [v for v in vocab if v != '']
expected = ['<bos>','<eos>','<pad>','<mask>'] + list(counts.keys()) + ['<unk>']
print('vocab reconstructs exactly:', vocab == expected)
```

Expected: 2357 entries; corpus total 47,163,650,949; `[C@H]` rank 12 / 669,642,207; `[C@@H]` rank 13 / 659,020,658; `/` rank 23 / 56,839,798; `[C@]` rank 25 / 44,475,597; `[C@@]` rank 26 / 42,444,125; `\` rank 30 / 15,959,201; `[N@+]` rank 152 / 10,233; 56 `@`-types totalling 1,422,281,849 (3.0156%); reconstruction `True`.

- [ ] All figures reproduce
- [ ] Record the commit hash you cloned: ______________
- [ ] Note the `\` handling — in the vocab file it is a single backslash character; make sure your escaping does not corrupt the lookup

---

## ITEM 6 — The code-path claims

```bash
grep -rn "normalize_smiles" training/          # expect: only the def at utils.py:50
grep -rn "isomeric" finetune/ | grep -v "def normalize_smiles"
sed -n '86,95p' training/dataset_pubchem.py    # expect: all lines commented out
grep -n "rdkit\|Chem\." training/pubchem_encoder.py   # expect: nothing
```

- [ ] `normalize_smiles` has zero call sites under `training/`
- [ ] `isomeric=False` appears at `finetune/finetune_pubchem_light.py:344`, `finetune/finetune_pubchem_light_classification.py:374`, `finetune/finetune_pubchem_light_classification_multitask.py:407`
- [ ] `dataset_pubchem.py:91` is inside a commented-out block
- [ ] `training/pubchem_encoder.py` contains no RDKit call

**Pre-empt the landmine:** `training/pubchem_canon_script.py` is named like a canonicalisation script and is not one. Open it, confirm it is a HuggingFace `datasets.ArrowBasedBuilder` with no RDKit import, and address it explicitly in anything you write — a referee will grep for "canon" and find it first.

---

## Line to include in whatever you publish

> All claims were verified against primary artifacts on [DATE]. Model cards are archived at [Wayback URLs]. Repository state: `IBM/molformer` at commit [HASH].

Then, when someone checks your work in a year and the card has changed, your claim still stands.
