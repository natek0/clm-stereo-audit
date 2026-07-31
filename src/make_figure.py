"""Figure 1 - MoLFormer pretraining corpus token frequencies (top 20).

Renders from data/molformer_token_counts.csv, which is extracted directly from
IBM's shipped training/pubchem_canon_zinc_final_vocab_sorted.pth.
"""
import csv, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
N = 20

SURFACE   = "#fcfcfb"
INK       = "#0b0b0b"
INK_2     = "#52514e"
MUTED     = "#898781"
GRID      = "#e1e0d9"
STEREO    = "#2a78d6"   # categorical slot 1
OTHER     = "#eb6834"   # categorical slot 2

rows = list(csv.DictReader(open(ROOT / "data" / "molformer_token_counts.csv")))
top  = rows[:N]
total = sum(int(r["count"]) for r in rows)

labels = [r["token"] for r in top]
vals   = [int(r["count"]) / 1e9 for r in top]
is_st  = [r["contains_stereo"] == "1" for r in top]

fig, ax = plt.subplots(figsize=(9, 7.2), dpi=200)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)

y = range(len(top))
ax.barh(list(y), vals,
        color=[STEREO if s else OTHER for s in is_st],
        height=0.68, zorder=3)
ax.invert_yaxis()
ax.set_yticks(list(y))
ax.set_yticklabels([f"{i+1}.  {t}" for i, t in enumerate(labels)],
                   fontsize=9.5, color=INK, fontfamily="monospace")

for i, (v, s) in enumerate(zip(vals, is_st)):
    ax.text(v + max(vals) * 0.012, i, f"{v:,.2f}B",
            va="center", fontsize=8.5,
            color=INK if s else INK_2,
            fontweight="bold" if s else "normal")

ax.set_xlabel("Occurrences in pretraining corpus (billions)", fontsize=10, color=INK_2)
ax.set_xlim(0, max(vals) * 1.13)
ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#c3c2b7")
ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0)
ax.tick_params(axis="y", length=0)

handles = [plt.Rectangle((0, 0), 1, 1, color=STEREO),
           plt.Rectangle((0, 0), 1, 1, color=OTHER)]
ax.legend(handles, ["Stereochemical token", "Other token"],
          loc="lower right", frameon=False, fontsize=9.5, labelcolor=INK_2)

ax.set_title(
    "MoLFormer's model card states isomeric information was removed\n"
    "before training. Its own token-frequency table says otherwise.",
    fontsize=12.5, color=INK, loc="left", pad=16, fontweight="bold")

st_total = sum(int(r["count"]) for r in rows if r["contains_stereo"] == "1")
fig.text(0.008, 0.012,
         f"Top {N} of 2,357 tokens. Stereochemical tokens (58 types: 56 containing '@', "
         f"plus '/' and '\\')\naccount for {st_total:,} of {total:,} occurrences "
         f"({100*st_total/total:.2f}% of the corpus).\n"
         "Source: training/pubchem_canon_zinc_final_vocab_sorted.pth, github.com/IBM/molformer",
         fontsize=7.8, color=MUTED, va="bottom")

plt.tight_layout(rect=[0, 0.075, 1, 1])
out = ROOT / "figures" / "molformer_token_frequency.png"
fig.savefig(out, facecolor=SURFACE)
print("wrote", out)
