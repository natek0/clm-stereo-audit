"""Tests for the vocabulary audit. Run: pytest -q"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

import pytest
from stereo_audit import is_stereo, read_tokens
from vocab_counts import load_counts

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "molformer_token_counts.csv"


@pytest.mark.parametrize("tok", ["[C@H]", "[C@@H]", "[C@]", "[N@+]", "[13C@@H]", "/", "\\"])
def test_stereo_tokens_detected(tok):
    assert is_stereo(tok)


@pytest.mark.parametrize("tok", ["C", "c", "[nH]", "Cl", "(", "=", "[13CH3]", "1"])
def test_non_stereo_tokens_not_flagged(tok):
    assert not is_stereo(tok)


def test_crlf_does_not_hide_tokens(tmp_path):
    """Regression: a CRLF-terminated vocab must not make '/' look absent.

    This test exists because an earlier version of this project reported '/'
    and '\\' as missing from a vocabulary that contained them. The reported
    cause (CRLF) turned out to be wrong, but the class of bug is real, so the
    reader strips CR explicitly and this pins that behaviour.
    """
    p = tmp_path / "vocab.txt"
    p.write_bytes(b"C\r\nc\r\n/\r\n\\\r\n[C@H]\r\n")
    tokens, _ = read_tokens(p)
    assert "/" in tokens and "\\" in tokens and "[C@H]" in tokens
    assert not any(t.endswith("\r") for t in tokens)


def test_headline_numbers_reproduce():
    """The claims this project publishes must regenerate from the shipped data."""
    tokens, counts = read_tokens(CSV)
    assert len(counts) == 2357
    assert sum(counts.values()) == 47_163_650_949
    assert counts["[C@H]"] == 669_642_207
    assert counts["[C@@H]"] == 659_020_658
    order = sorted(counts, key=counts.get, reverse=True)
    assert order.index("[C@H]") + 1 == 12
    assert order.index("[C@@H]") + 1 == 13


def test_stereo_census_matches_published_claim():
    _, counts = read_tokens(CSV)
    at = [t for t in counts if "@" in t]
    assert len(at) == 56
    assert sum(counts[t] for t in at) == 1_422_281_849
    stereo = [t for t in counts if is_stereo(t)]
    assert len(stereo) == 58
    total = sum(counts.values())
    share = sum(counts[t] for t in stereo) / total
    assert round(share * 100, 2) == 3.17


def test_counts_are_frequency_sorted():
    _, counts = read_tokens(CSV)
    vals = list(counts.values())
    assert vals == sorted(vals, reverse=True)


def test_stereo_outranks_fluorine():
    """The headline comparison, pinned."""
    _, counts = read_tokens(CSV)
    assert counts["[C@H]"] > counts["F"] > counts["S"] > counts["Cl"]
