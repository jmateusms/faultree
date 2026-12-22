"""Trees nested deeper than Python's recursion limit.

The tree walks recursed once per gate level, so a chain of about 250
nested gates raised RecursionError. The chain here reuses three events, so
its BDD stays small and only the depth of the tree is tested."""
import itertools
import math

import pytest

from faultree import analyze, compile_tree, minimal_cut_sets, minimal_path_sets

DEPTH = 5000
PROBS = {"A": 0.1, "B": 0.2, "C": 0.3}


def chain(depth):
    node = {"id": "A", "prob": PROBS["A"]}
    for i in range(depth):
        event = "B" if i % 2 else "C"
        node = {"id": f"G{i}", "gate": "OR" if i % 3 else "AND",
                "children": [node, {"id": event, "prob": PROBS[event]}]}
    node["id"] = "TOP"
    return node


def fails(depth, state):
    value = state["A"]
    for i in range(depth):
        other = state["B" if i % 2 else "C"]
        value = (value or other) if i % 3 else (value and other)
    return value


def states():
    for values in itertools.product((False, True), repeat=3):
        yield dict(zip("ABC", values))


def test_analyze_deep_chain():
    q = 0.0
    for state in states():
        if fails(DEPTH, state):
            q += math.prod(PROBS[e] if failed else 1.0 - PROBS[e] for e, failed in state.items())
    result = analyze(chain(DEPTH))
    assert result["Q"] == pytest.approx(q, rel=1e-12)
    assert len(result["probabilities"]) == DEPTH + 3
    assert compile_tree(chain(DEPTH)).expression.count("(") == DEPTH


def test_cut_and_path_sets_of_deep_chain():
    def minimal(hits):
        found = []
        for size in range(4):
            for c in itertools.combinations("ABC", size):
                if hits(set(c)) and not any(set(f) <= set(c) for f in found):
                    found.append(list(c))
        return found

    cuts = minimal(lambda s: fails(DEPTH, {e: e in s for e in "ABC"}))
    paths = minimal(lambda s: not fails(DEPTH, {e: e not in s for e in "ABC"}))
    result = minimal_cut_sets(chain(DEPTH))
    assert result["complete"] and result["cut_sets"] == cuts
    assert minimal_cut_sets(chain(DEPTH), method="enumeration")["cut_sets"] == cuts
    result = minimal_path_sets(chain(DEPTH))
    assert result["complete"] and result["path_sets"] == paths


def test_cycle_in_deep_chain_is_reported():
    tree = chain(DEPTH)
    node = tree
    for _ in range(DEPTH // 2):
        node = node["children"][0]
    node["children"].append({"ref": "TOP"})
    with pytest.raises(ValueError, match="Cycle detected"):
        analyze(tree)
