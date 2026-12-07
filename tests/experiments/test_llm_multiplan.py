"""The LLM baseline's legality check: a decoded rule is a repair only if it inserts symbols."""
from experiments.llm_multiplan import _insertion_only


def test_insertions_are_accepted():
    ok, extra = _insertion_only(("a", "B", "c"), ("x", "a", "B", "y", "c"))
    assert ok and extra == ["x", "y"]


def test_deletion_and_reordering_are_rejected():
    assert not _insertion_only(("a", "B", "c"), ("a", "c"))[0]
    assert not _insertion_only(("a", "B", "c"), ("B", "a", "c"))[0]


def test_unchanged_rule_has_no_insertions():
    assert _insertion_only(("a", "B"), ("a", "B")) == (True, [])
