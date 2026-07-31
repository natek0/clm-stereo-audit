"""Read a torch-saved token->count dict without installing torch.

MoLFormer ships `training/pubchem_canon_zinc_final_vocab_sorted.pth`, a plain
Python dict of {token: corpus_occurrence_count}, frequency-sorted. torch.save
writes a zip archive containing a pickle; when the pickled object holds no
tensors, it can be read with a stub-resolving Unpickler and no torch dependency.
"""
import io, pickle, zipfile


class _Stub:
    def __init__(self, *a, **k):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("torch", "numpy")):
            return _Stub
        return super().find_class(module, name)

    def persistent_load(self, pid):
        return None


def load_counts(path):
    """Return the {token: count} dict from a torch-saved .pth file."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith("data.pkl"))
        return _Unpickler(io.BytesIO(z.read(name))).load()


if __name__ == "__main__":
    import sys
    counts = load_counts(sys.argv[1])
    total = sum(counts.values())
    print(f"{len(counts)} token types, {total:,} total occurrences")
    for rank, (tok, n) in enumerate(list(counts.items())[:20], 1):
        print(f"{rank:4d}  {tok!r:12} {n:>15,}  {100*n/total:6.3f}%")
