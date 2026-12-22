"""Trees with more basic events than Python's recursion limit.

dd's BDD and the model count recurse once per variable level, so a tree
with about a thousand events or more raised RecursionError.
"""
import subprocess
import sys
import threading

import numpy as np
import pytest

from faultree.builder import (_recursion_cap, analyze, build, compile_tree,
                              compute_event_probabilities, wmc)
from faultree.cutsets import minimal_cut_sets, minimal_path_sets

N = 3000


def _or_of_ands(n_pairs, q=1e-3):
    return {"id": "TOP", "gate": "OR", "children": [
        {"id": f"G{i}", "gate": "AND", "children": [
            {"id": f"A{i}", "prob": q}, {"id": f"B{i}", "prob": q}]}
        for i in range(n_pairs)]}


def test_analyze_wide_or():
    q = 1e-4
    tree = {"id": "TOP", "gate": "OR",
            "children": [{"id": f"E{i}", "prob": q} for i in range(N)]}
    result = analyze(tree)
    expected = -np.expm1(N * np.log1p(-q))
    assert result["Q"] == pytest.approx(expected, rel=1e-12)
    assert result["birnbaum"]["E7"] == pytest.approx((1 - q) ** (N - 1), rel=1e-12)


def test_analyze_wide_and_rare():
    tree = {"id": "TOP", "gate": "AND",
            "children": [{"id": f"E{i}", "prob": 0.999} for i in range(N)]}
    result = analyze(tree)
    assert result["Q"] == pytest.approx(0.999 ** N, rel=1e-11)
    assert result["conditional_Q"]["E0"]["false"] == 0.0


def test_wide_tree_sample_vectors_and_build():
    tree = _or_of_ands(N // 2)
    for child in tree["children"]:
        child["children"][0]["prob"] = [1e-3, 2e-3]
    bdd, top, _, _ = build(tree)
    probs = compute_event_probabilities(bdd, tree)
    expected = -np.expm1((N // 2) * np.log1p(-np.array([1e-3, 2e-3]) * 1e-3))
    np.testing.assert_allclose(probs["TOP"], expected, rtol=1e-11)
    compiled = compile_tree(tree)
    np.testing.assert_allclose(
        wmc(compiled.bdd, compiled.top, {k: v for k, v in _leaf_probs(tree).items()}),
        expected, rtol=1e-11)


def _leaf_probs(tree):
    out = {}
    for gate in tree["children"]:
        for leaf in gate["children"]:
            out[leaf["id"]] = leaf["prob"]
    return out


def test_wide_tree_cut_and_path_sets():
    tree = _or_of_ands(N // 2)
    paths = minimal_path_sets(tree, max_order=N, max_sets=10, max_family=10)
    assert not paths["complete"]
    small = _or_of_ands(20)
    cuts = minimal_cut_sets(small, max_order=2, max_basic_events=40, max_candidates=10**6)
    assert cuts["complete"] and len(cuts["cut_sets"]) == 20


def test_recursion_limit_restored():
    before = sys.getrecursionlimit()
    analyze({"id": "TOP", "gate": "OR",
             "children": [{"id": f"E{i}", "prob": 0.1} for i in range(N)]})
    assert sys.getrecursionlimit() == before


def test_wide_trees_in_threads():
    # The GUI server analyzes in threads; the recursion limit is global.
    errors = []

    def run(n):
        try:
            tree = {"id": "TOP", "gate": "OR",
                    "children": [{"id": f"E{i}", "prob": 0.01} for i in range(n)]}
            assert analyze(tree)["Q"] == pytest.approx(1 - 0.99 ** n, rel=1e-12)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(n,)) for n in (1500, 2500, 400, 2000)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


def test_gui_point_analysis_and_ordering_benchmark():
    from faultree.builder import benchmark_orderings
    from faultree.gui.engine import analyze_point

    tree = _or_of_ands(1000)
    out = analyze_point(tree)
    assert out["bdd"]["top_nodes"] == 2001
    assert out["Q"] == pytest.approx(-np.expm1(1000 * np.log1p(-1e-6)), rel=1e-12)
    events = [f"{x}{i}" for i in range(1000) for x in "AB"]
    [row] = benchmark_orderings(tree, [events])
    assert row["top_bdd_nodes"] == 2001


def test_recursion_cap_follows_the_c_stack():
    mib = 2 ** 20
    assert _recursion_cap((3, 11), 8 * mib) is None
    assert _recursion_cap((3, 13), None) is None
    assert _recursion_cap((3, 10), 8 * mib) == 6000
    assert _recursion_cap((3, 10), 2 * mib) == 1500
    assert _recursion_cap((3, 10), None) == 0


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="Python frames use no C stack from 3.11")
def test_too_wide_for_the_c_stack_raises_instead_of_crashing():
    # Uncapped, 30000 levels overflowed the 8 MiB C stack of Python 3.10.
    code = (
        "from faultree.builder import analyze\n"
        "tree = {'id': 'TOP', 'gate': 'OR', 'children': "
        "[{'id': f'E{i}', 'prob': 1e-4} for i in range(30000)]}\n"
        "try:\n    analyze(tree)\nexcept RecursionError:\n    print('RecursionError')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() in ("RecursionError", "")
