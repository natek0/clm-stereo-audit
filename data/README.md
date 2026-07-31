# molformer_token_counts.csv

Token frequencies for MoLFormer's pretraining corpus, extracted from
`training/pubchem_canon_zinc_final_vocab_sorted.pth` in
[IBM/molformer](https://github.com/IBM/molformer) (md5 `d0b89e35240b5b8c814c6bc4fe64b7cc`).

| column | meaning |
|---|---|
| `rank` | 1-indexed frequency rank (the file is frequency-sorted) |
| `token` | vocabulary token, as produced by the Schwaller SMILES tokenizer |
| `count` | occurrences in the pretraining corpus |
| `share_of_corpus` | `count` / 47,163,650,949 |
| `contains_stereo` | 1 if the token contains `@`, or is `/` or `\` |

2,357 rows. Corpus: 1.1 billion molecules from PubChem and ZINC,
47,163,650,949 token occurrences.

Regenerate with `python src/vocab_counts.py <path-to-.pth>`.

The underlying artifact is distributed by IBM under the Apache 2.0 licence;
attribute IBM if you use these counts.
