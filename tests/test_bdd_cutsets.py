"""Minimal cut sets from the BDD against brute force on random coherent trees,
the bounded enumeration on the examples, and closed-form counts.

The oracle evaluates the tree on every state at once (one boolean array per
event, indexed by the bitmask of failed events) and keeps the cut states
from which removing any one event leaves the top event working: for a
monotone function, those are exactly the minimal cut sets."""
import copy
import itertools
import json
import math
import os
import random

import numpy as np
import pytest

from faultree import builder, cutsets, minimal_cut_sets

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def random_coherent_tree(rng, n_events):
    """AND/OR/K_OF_N/INHIBIT gates over a pool of events that repeat, with
    house events and gates shared by ref."""
    pool = [f"e{i:02d}" for i in range(n_events)]
    counter = itertools.count()
    gates = []

    def node(level):
        if level == 0 or rng.random() < 0.15:
            if rng.random() < 0.04:
                return {"id": f"H{next(counter)}", "event_type": "house",
                        "state": rng.random() < 0.5}
            if gates and rng.random() < 0.1:
                return {"ref": rng.choice(gates)}
            return {"id": rng.choice(pool)}
        gate = rng.choice(["AND", "OR", "OR", "K_OF_N", "K_OF_N", "INHIBIT"])
        gid = f"G{next(counter)}"
        if gate == "INHIBIT":
            out = {"id": gid, "gate": gate, "children": [
                node(level - 1), {"id": f"C{next(counter)}", "event_type": "conditioning"}]}
        else:
            n = rng.randint(2, 5)
            out = {"id": gid, "gate": gate, "children": [node(level - 1) for _ in range(n)]}
            if gate == "K_OF_N":
                out["k"] = 0 if rng.random() < 0.05 else rng.randint(1, n)
        gates.append(gid)
        return out

    tree = node(rng.randint(2, 4))
    while "children" not in tree:
        tree = node(3)
    tree["id"] = "TOP"
    return tree


def event_ids(tree):
    return sorted(set(itertools.chain.from_iterable(
        event_ids(c) for c in tree.get("children", [])))) if tree.get("children") else (
        [] if "ref" in tree or tree.get("event_type") == "house" else [tree["id"]])


def brute_force(tree):
    """(events, cut states, every minimal cut set) by evaluation on all
    2^n states."""
    registry, events = {}, set()

    def gather(n):
        if "ref" in n:
            return
        registry[n["id"]] = n
        if n.get("children"):
            for c in n["children"]:
                gather(c)
        elif n.get("event_type") != "house":
            events.add(n["id"])
    gather(tree)
    events = sorted(events)
    states = np.arange(2 ** len(events))
    column = {e: (states >> i) & 1 == 1 for i, e in enumerate(events)}

    def fails(n):
        if "ref" in n:
            return fails(registry[n["ref"]])
        if not n.get("children"):
            if n.get("event_type") == "house":
                return np.full(states.shape, bool(n["state"]))
            return column[n["id"]]
        values = np.array([fails(c) for c in n["children"]])
        if n["gate"] in ("AND", "INHIBIT"):
            return values.all(axis=0)
        if n["gate"] == "OR":
            return values.any(axis=0)
        return values.sum(axis=0) >= n["k"]

    cut = fails(tree)
    minimal = cut.copy()
    for i in range(len(events)):
        has = (states >> i) & 1 == 1
        minimal[has] &= ~cut[states[has] ^ (1 << i)]
    sets = {frozenset(e for i, e in enumerate(events) if s >> i & 1)
            for s in np.flatnonzero(minimal)}
    return events, cut, sets


def ordered(sets):
    return sorted((sorted(s) for s in sets), key=lambda s: (len(s), s))


def random_cases(count, seed):
    """Trees of up to 14 events (conditioning events included) with at least
    two minimal cut sets (constant top events are tested on their own)."""
    rng = random.Random(seed)
    index = 0
    while index < count:
        tree = random_coherent_tree(rng, rng.randint(1, 12))
        if len(event_ids(tree)) <= 14 and len(brute_force(tree)[2]) >= 2:
            yield index, tree, rng
            index += 1


@pytest.mark.parametrize("seed", range(4))
def test_random_coherent_trees_against_brute_force(seed):
    longest = 0
    for index, tree, rng in random_cases(60, seed):
        events, cut, expected = brute_force(tree)
        got = minimal_cut_sets(copy.deepcopy(tree), max_order=len(events))
        where = (seed, index, tree)
        index_of = {e: i for i, e in enumerate(events)}
        for s in got["cut_sets"]:
            mask = sum(1 << index_of[e] for e in s)
            assert cut[mask], ("not a cut set", s, where)
            assert not any(cut[mask ^ (1 << index_of[e])] for e in s), ("not minimal", s, where)
        assert got["cut_sets"] == ordered(expected), where
        assert got["complete"] and got["reason"] is None, where
        longest = max(longest, len(events))
    assert longest >= 12


@pytest.mark.parametrize("seed", range(4))
def test_truncation_by_order_equals_filtering(seed):
    for index, tree, rng in random_cases(40, 100 + seed):
        events, _, expected = brute_force(tree)
        full = ordered(expected)
        top_order = max(map(len, full), default=0)
        for order in range(top_order + 2):
            got = minimal_cut_sets(copy.deepcopy(tree), max_order=order)
            where = (seed, index, order, tree)
            assert got["cut_sets"] == [s for s in full if len(s) <= order], where
            assert got["complete"] == (order >= top_order), where
            assert got["reason"] == (None if order >= top_order else "max_order"), where
            assert got["complete_to_order"] == (None if order >= top_order else order), where
            counts = {}
            for s in full:
                if len(s) <= order:
                    counts[len(s)] = counts.get(len(s), 0) + 1
            assert got["count_by_order"] == counts, where


@pytest.mark.parametrize("sorted_in_full", [100_000, 0])
@pytest.mark.parametrize("seed", range(2))
def test_max_sets_lists_the_first_sets_in_order(seed, sorted_in_full, monkeypatch):
    # With MAX_SORTED = 0, the first sets of the last order are drawn from
    # the family in order instead of sorted from all of them.
    monkeypatch.setattr(cutsets, "MAX_SORTED", sorted_in_full)
    for index, tree, rng in random_cases(40, 200 + seed):
        events, _, expected = brute_force(tree)
        full = ordered(expected)
        if len(full) < 2:
            continue
        limit = rng.randint(1, len(full) - 1)
        got = minimal_cut_sets(copy.deepcopy(tree), max_order=len(events), max_sets=limit)
        where = (seed, index, limit, tree)
        assert got["cut_sets"] == full[:limit], where
        assert not got["complete"] and got["reason"] == "max_sets", where
        assert got["complete_to_order"] == len(full[limit]) - 1, where


def example_files():
    return sorted(f for f in os.listdir(EXAMPLES) if f.endswith(".json"))


@pytest.mark.parametrize("name", example_files())
def test_examples_agree_with_the_enumeration_where_it_is_complete(name):
    with open(os.path.join(EXAMPLES, name)) as fh:
        tree = json.load(fh)
    try:
        old = minimal_cut_sets(copy.deepcopy(tree), method="enumeration")
    except ValueError as error:
        assert "monotone" in str(error)
        with pytest.raises(ValueError, match="monotone"):
            minimal_cut_sets(copy.deepcopy(tree))
        return
    new = minimal_cut_sets(copy.deepcopy(tree))
    if old["complete"]:
        for key in ("cut_sets", "complete", "truncated", "reason", "basic_events", "limits"):
            assert new[key] == old[key], key
    else:
        assert name == "kn_big.json"
        assert new["complete"]
        assert set(map(tuple, old["cut_sets"])) <= set(map(tuple, new["cut_sets"]))


def test_kn_big_has_all_169_cut_sets():
    with open(os.path.join(EXAMPLES, "kn_big.json")) as fh:
        tree = json.load(fh)
    new = minimal_cut_sets(tree)
    assert len(new["cut_sets"]) == 169 and new["complete"]
    assert new["count_by_order"] == {4: 9, 5: 60, 6: 100}
    old = minimal_cut_sets(tree, method="enumeration", max_order=16,
                           max_candidates=10 ** 6, max_sets=10 ** 6)
    assert old["complete"] and old["cut_sets"] == new["cut_sets"]
    # The enumeration's default caps stop it early, and say so.
    capped = minimal_cut_sets(tree, method="enumeration")
    assert len(capped["cut_sets"]) == 69 and capped["reason"] == "max_candidates"


@pytest.mark.parametrize("n,k", [(1, 1), (4, 0), (5, 5), (6, 3), (10, 4), (16, 8), (20, 3)])
def test_k_out_of_n_has_n_choose_k_cut_sets(n, k):
    events = [f"x{i:02d}" for i in range(n)]
    tree = {"id": "t", "gate": "K_OF_N", "k": k, "children": [{"id": e} for e in events]}
    result = minimal_cut_sets(tree, max_order=k, max_sets=10 ** 6)
    assert result["complete"]
    assert result["count_by_order"] == {k: math.comb(n, k)}
    assert result["cut_sets"] == [list(c) for c in itertools.combinations(events, k)]


def test_more_than_64_events():
    pairs = [{"id": f"P{i:02d}", "gate": "AND", "children": [{"id": f"A{i:02d}"}, {"id": f"B{i:02d}"}]}
             for i in range(50)]
    voters = [{"id": f"C{i:02d}"} for i in range(20)]
    tree = {"id": "t", "gate": "OR", "children": pairs + [
        {"id": "V", "gate": "K_OF_N", "k": 2, "children": voters}]}
    result = minimal_cut_sets(tree)
    expected = sorted([[f"A{i:02d}", f"B{i:02d}"] for i in range(50)]
                      + [list(c) for c in itertools.combinations([v["id"] for v in voters], 2)])
    assert len(result["basic_events"]) == 120
    assert result["complete"] and result["cut_sets"] == expected
    with pytest.raises(ValueError, match="max_basic_events"):
        minimal_cut_sets(tree, method="enumeration")


@pytest.mark.parametrize("sorted_in_full", [100_000, 0])
def test_max_sets_takes_the_alphabetical_first_of_a_large_order(sorted_in_full, monkeypatch):
    monkeypatch.setattr(cutsets, "MAX_SORTED", sorted_in_full)
    left = [{"id": f"L{i:03d}"} for i in range(100)]
    right = [{"id": f"R{i:03d}"} for i in range(100)]
    tree = {"id": "t", "gate": "AND", "children": [
        {"id": "l", "gate": "OR", "children": left},
        {"id": "r", "gate": "OR", "children": right}]}
    result = minimal_cut_sets(tree)
    assert result["count_by_order"] == {2: 10_000}
    assert result["reason"] == "max_sets" and result["complete_to_order"] == 1
    assert result["cut_sets"] == [[f"L{i // 100:03d}", f"R{i % 100:03d}"] for i in range(1000)]


def test_constant_top_events():
    occurred = {"id": "t", "gate": "OR", "children": [
        {"id": "h", "event_type": "house", "state": True}, {"id": "a"}]}
    result = minimal_cut_sets(occurred)
    assert result["cut_sets"] == [[]] and result["complete"]
    impossible = {"id": "t", "gate": "AND", "children": [
        {"id": "h", "event_type": "house", "state": False}, {"id": "a"}]}
    result = minimal_cut_sets(impossible)
    assert result["cut_sets"] == [] and result["complete"]


def test_without_drops_the_sets_that_hold_a_set_of_the_filter():
    family = cutsets._Family(3)

    def build(sets, level=0):
        if not sets:
            return 0
        if level > 3:
            return 1
        return family.mk(level, build([s - {level} for s in sets if level in s], level + 1),
                         build([s for s in sets if level not in s], level + 1))

    def as_sets(u):
        return sorted(sorted(s) for size in range(4) for s in family.sets(u, size))

    p = build([{0, 1}, {0, 2}, {1, 2}, {2}, {0, 1, 2}])
    assert as_sets(family.without(p, build([{1}]))) == [[0, 2], [2]]
    assert as_sets(family.without(p, build([{0, 2}, {3}]))) == [[0, 1], [1, 2], [2]]
    assert as_sets(family.without(p, build([set()]))) == []
    assert as_sets(family.without(p, 0)) == as_sets(p)


def test_wide_tree():
    # 3000 events: the BDD, the minimal solutions and the check recurse
    # once per level.
    tree = {"id": "t", "gate": "OR", "children": [
        {"id": f"G{i}", "gate": "AND", "children": [{"id": f"A{i:04d}"}, {"id": f"B{i:04d}"}]}
        for i in range(1500)]}
    result = minimal_cut_sets(tree, max_order=1)
    assert result["cut_sets"] == [] and result["complete_to_order"] == 1
    result = minimal_cut_sets(tree, max_sets=1500)
    assert result["complete"]
    assert result["cut_sets"] == [[f"A{i:04d}", f"B{i:04d}"] for i in range(1500)]


@pytest.mark.parametrize("method", ["bdd", "enumeration"])
def test_shared_gates_are_combined_once(method, monkeypatch):
    # Each gate uses the one below it twice, by ref: a walk that does not
    # keep shared results combines the bottom gate 2^20 times.
    tree = {"id": "G0", "gate": "AND", "children": [{"id": "a"}, {"id": "b"}]}
    gates = [tree]
    for i in range(1, 21):
        gates.append({"id": f"G{i}", "gate": "OR" if i % 2 else "AND",
                      "children": [{"ref": f"G{i - 1}"}, {"ref": f"G{i - 1}"}, {"id": f"e{i}"}]})
    top = {"id": "TOP", "gate": "OR", "children": gates[::-1]}
    calls = []
    semantics = builder._gate_semantics
    monkeypatch.setattr(builder, "_gate_semantics", lambda *a: calls.append(a[0]["id"]) or semantics(*a))
    result = minimal_cut_sets(top, method=method, max_order=21)
    assert result["complete"]
    # Two walks (the monotone check, then the BDD), each gate once in each.
    assert len(calls) == 2 * (len(gates) + 1)


def test_max_order_beyond_the_events_changes_nothing(monkeypatch):
    sizes = []
    family = cutsets._Family
    monkeypatch.setattr(cutsets, "_Family", lambda order: sizes.append(order) or family(order))
    for index, tree, rng in random_cases(20, 300):
        n = len(event_ids(tree))
        for kwargs in ({}, {"max_sets": 1}):
            exact = minimal_cut_sets(copy.deepcopy(tree), max_order=n, **kwargs)
            huge = minimal_cut_sets(copy.deepcopy(tree), max_order=10 ** 5, **kwargs)
            assert huge["limits"]["max_order"] == 10 ** 5
            exact.pop("limits"), huge.pop("limits")
            assert huge == exact, (index, tree)
    # The counts per order are sized by the events, not by max_order.
    assert max(sizes) <= 14


# ------------------------------------------------------- the default method --
def _kn_big():
    with open(os.path.join(EXAMPLES, "kn_big.json")) as fh:
        return json.load(fh)


def test_the_bdd_method_is_the_default_of_the_library():
    import inspect
    assert inspect.signature(minimal_cut_sets).parameters["method"].default == "bdd"
    default = minimal_cut_sets(_kn_big())
    assert default["method"] == "bdd" and default["candidates_checked"] is None
    assert default["cut_sets"] == minimal_cut_sets(_kn_big(), method="bdd")["cut_sets"]
    assert len(default["cut_sets"]) == 169 and default["complete"]


def test_the_enumeration_is_still_selectable_and_keeps_its_output():
    old = minimal_cut_sets(_kn_big(), method="enumeration")
    assert old["method"] == "enumeration" and old["candidates_checked"] == 10_000
    assert old["reason"] == "max_candidates" and not old["complete"]
    assert len(old["cut_sets"]) == 69


def test_the_cli_uses_the_bdd_method_by_default(capsys):
    from faultree import cli
    cli.main([os.path.join(EXAMPLES, "kn_big.json"), "--cut-sets"])
    out = json.loads(capsys.readouterr().out)
    assert out["method"] == "bdd" and len(out["cut_sets"]) == 169 and out["complete"]


def test_the_gui_engine_uses_the_bdd_method_by_default(monkeypatch):
    from faultree.gui import engine
    seen = []

    def spy(tree, **kwargs):
        result = minimal_cut_sets(tree, **kwargs)
        seen.append((kwargs, result["method"]))
        return result

    monkeypatch.setattr(engine, "minimal_cut_sets", spy)
    engine.analyze_point(_kn_big())
    assert seen == [({"max_order": 6}, "bdd")]
