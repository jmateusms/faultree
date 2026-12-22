"""Trees nested deeper than Python's recursion limit.

The tree walks recursed once per gate level, so a chain of about 250
nested gates raised RecursionError. The chain here reuses three events, so
its BDD stays small and only the depth of the tree is tested."""
import itertools
import math

import pytest

from faultree import (analyze, compile_tree, minimal_cut_sets, minimal_path_sets, rbd_to_tree,
                      tree_to_rbd)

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


def flat_chain(depth):
    ft = [{"label": "TOP" if i == depth - 1 else f"G{i}", "gate": "OR" if i % 3 else "AND",
           "branches": [f"G{i - 1}" if i else "A", "B" if i % 2 else "C"]} for i in range(depth)]
    return {"ft_nodes": ft, "be_nodes": [{"label": e, "prob": p} for e, p in PROBS.items()]}


def test_flat_format_deep_chain():
    assert analyze(flat_chain(DEPTH))["Q"] == pytest.approx(analyze(chain(DEPTH))["Q"], rel=1e-12)
    cyclic = flat_chain(DEPTH)
    cyclic["ft_nodes"][0]["branches"].append("G2")
    with pytest.raises(ValueError, match="Cycle detected in flat-format branches: G0 -> G2 -> G1 -> G0"):
        analyze(cyclic)


def test_deep_gate_repeated_literally():
    def two_copies():
        copies = [chain(DEPTH), chain(DEPTH)]
        for inner in copies:
            inner["id"] = "S"
        return {"id": "TOP", "gate": "OR", "children": copies}

    expected = analyze(chain(DEPTH))["Q"]
    assert analyze(two_copies())["Q"] == pytest.approx(expected, rel=1e-12)
    assert minimal_cut_sets(two_copies())["cut_sets"] == minimal_cut_sets(chain(DEPTH))["cut_sets"]
    different = two_copies()
    node = different["children"][1]
    for _ in range(DEPTH - 1):
        node = node["children"][0]
    node["children"][1]["prob"] = 0.5
    with pytest.raises(ValueError, match=r"Conflicting duplicate id 'S' .*root.children\[0\] and root.children\[1\]"):
        analyze(different)


def test_rbd_of_deep_chain():
    rbd = tree_to_rbd(chain(DEPTH))
    back = rbd_to_tree(rbd)
    assert analyze(back)["Q"] == pytest.approx(analyze(chain(DEPTH))["Q"], rel=1e-12)
    assert flatten(tree_to_rbd(back)) == flatten(rbd)


def flatten(value):
    """Pre-order tokens of a JSON value (== on nested dicts recurses in C)."""
    out, stack = [], [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            out.append(("dict", tuple(item)))
            stack.extend(reversed(list(item.values())))
        elif isinstance(item, list):
            out.append(("list", len(item)))
            stack.extend(reversed(item))
        else:
            out.append(item)
    return out


def test_pand_input_deep_chain():
    def expo(eid, lam):
        return {"id": eid, "failure_model": {"dist": "exponential", "lambda": lam}}

    def deep_input(depth):
        node = {"id": "P2", "gate": "PAND", "children": [expo("A", 1e-3), expo("B", 2e-3)]}
        for i in range(depth):
            node = {"id": f"G{i}", "gate": "OR", "children": [node, expo("C", 1e-4)]}
        return node

    shallow = analyze({"id": "TOP", "gate": "PAND", "mission_time": 1000.0,
                       "children": [expo("D", 5e-4), deep_input(1)]})["Q"]
    deep = analyze({"id": "TOP", "gate": "PAND", "mission_time": 1000.0,
                    "children": [expo("D", 5e-4), deep_input(DEPTH)]})["Q"]
    assert deep == pytest.approx(shallow, rel=1e-12)
