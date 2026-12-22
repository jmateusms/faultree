"""Minimal cut sets of monotone fault trees (not XOR implicants), from the
BDD or by bounded enumeration, and their minimal path sets."""
from itertools import combinations
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from .builder import (_children_of, _gate_semantics, _is_leaf, _leaf_id, _walk, build_manager,
                      compile_tree, normalize_tree, gather_nodes, collect_basic_events,
                      node_to_bdd, recursion_room)
from .dynamic import is_pand


def minimal_cut_sets(tree: Dict[str, Any], *, max_order: int = 6,
                     max_candidates: int = 10_000, max_sets: int = 1_000,
                     max_basic_events: int = 32, method: str = "bdd") -> Dict[str, Any]:
    """Minimal cut sets of a monotone fault tree, shortest first, then
    ordered by their sorted event ids, with explicit completeness.

    Only AND, OR and at-least-k semantics are admitted (INHIBIT is an AND,
    house events are constants, a PAND gate is one event); XOR is rejected,
    since a non-monotone tree needs prime implicants with negated events.

    ``method="bdd"`` (the default) computes the minimal solutions of the BDD
    (Rauzy 1993) as a zero-suppressed BDD, dropping sets longer than
    ``max_order`` as it goes, which is exact: the list holds every minimal
    cut set of order up to ``max_order``. ``max_candidates`` and
    ``max_basic_events`` do not apply to it. ``method="enumeration"`` is the
    earlier bounded enumeration of candidate sets by increasing size, with
    those two caps.

    When more than ``max_sets`` sets are within the order, the first
    ``max_sets`` in the order above are listed (reason ``"max_sets"``).
    ``complete`` is true when no minimal cut set is left out, of any order;
    otherwise ``complete_to_order`` is the order up to which the list holds
    all of them. ``count_by_order`` (BDD method) gives the number of minimal
    cut sets of each order up to ``max_order``, listed or not. Every listed
    set is minimal, whether or not the list is complete. No probabilities or
    rare-event approximation are used.
    """
    for name, value, minimum in [("max_order", max_order, 0),
                                 ("max_candidates", max_candidates, 1),
                                 ("max_sets", max_sets, 1),
                                 ("max_basic_events", max_basic_events, 1)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if method not in ("bdd", "enumeration"):
        raise ValueError("method must be 'bdd' or 'enumeration'")
    normalized = normalize_tree(tree)
    def combine(kind, k, parts):
        if kind not in {"AND", "OR", "AT_LEAST_K"}:
            raise ValueError("minimal cut sets require monotone AND/OR/K-of-N semantics; "
                             "XOR/signed implicants are not supported")
    registry: Dict[str, Dict[str, Any]] = {}
    gather_nodes(normalized, registry)
    _walk(normalized, registry, False, lambda node: None, combine, {})
    ids: List[str] = []
    collect_basic_events(normalized, ids)
    events = sorted(set(ids))
    if method == "enumeration":
        result = _enumerate(normalized, events, max_order, max_candidates, max_sets,
                            max_basic_events)
    else:
        # No set is longer than the number of events; the ZBDD's counts are
        # sized by the order.
        result = _from_bdd(normalized, registry, min(max_order, len(events)), max_sets)
    result.update({
        "basic_events": events, "method": method,
        "limits": {"max_order": max_order, "max_candidates": max_candidates,
                   "max_sets": max_sets, "max_basic_events": max_basic_events},
        "semantics": "positive minimal cuts of a monotone fault tree"})
    return result


def _enumerate(normalized: Dict[str, Any], events: List[str], max_order: int,
               max_candidates: int, max_sets: int, max_basic_events: int) -> Dict[str, Any]:
    if len(events) > max_basic_events:
        raise ValueError("number of basic events exceeds max_basic_events")
    compiled = compile_tree(normalized, include_expressions=False)
    cuts = []
    checked = 0
    reason = None
    order = 0
    with recursion_room(len(compiled.bdd.vars)):
        covered = compiled.bdd.false
        for order in range(min(max_order, len(events)) + 1):
            for candidate_tuple in combinations(events, order):
                if checked >= max_candidates:
                    reason = "max_candidates"
                    break
                checked += 1
                candidate = frozenset(candidate_tuple)
                if any(cut.issubset(candidate) for cut in cuts):
                    continue
                assignment = {event: event in candidate for event in events}
                if compiled.bdd.let(assignment, compiled.top) == compiled.bdd.true:
                    cuts.append(candidate)
                    function = compiled.bdd.true
                    for event in candidate_tuple:
                        function &= compiled.bdd.var(event)
                    covered |= function
                    if covered == compiled.top:
                        break
                    if len(cuts) >= max_sets:
                        reason = "max_sets"
                        break
            if reason or covered == compiled.top:
                break
        complete = covered == compiled.top
    if not complete and reason is None:
        reason = "max_order"
    return {"cut_sets": [sorted(cut) for cut in cuts], "complete": complete,
            "truncated": not complete, "reason": None if complete else reason,
            "complete_to_order": None if complete else (
                max_order if reason == "max_order" else order - 1),
            "count_by_order": None, "candidates_checked": checked}


#: Sets of one order sorted in full to pick the first ``max_sets``; past
#: this many, they are drawn in order straight from the family.
MAX_SORTED = 100_000


class _Family:
    """Families of sets as a zero-suppressed BDD (Minato 1993): node u > 1 is
    (level, hi, lo), the sets that hold the BDD variable at ``level`` (hi,
    with that variable taken out) and those that do not (lo); 0 is the empty
    family and 1 the family of the empty set. Levels follow the BDD's."""

    def __init__(self, max_order: int) -> None:
        self.nodes: List[Any] = [None, None]
        self.empty = [False, True]  # whether the family holds the empty set
        self.unique: Dict[Tuple[int, int, int], int] = {}
        self.max_order = max_order
        self.memo: Dict[Any, Any] = {}
        # Minimal solutions from which no set was dropped, for every order.
        self.whole: Dict[int, int] = {}

    def mk(self, level: int, hi: int, lo: int) -> int:
        if hi == 0:
            return lo
        key = (level, hi, lo)
        u = self.unique.get(key)
        if u is None:
            u = self.unique[key] = len(self.nodes)
            self.nodes.append(key)
            self.empty.append(self.empty[lo])
        return u

    def minsol(self, manager: Any, true_ref: int, u: int, m: int) -> Tuple[int, bool]:
        """The minimal solutions of the BDD node u of at most m events, and
        whether longer sets may have been dropped.

        Rauzy (1993): for a monotone f = x f1 + f0 they are those of f0, and
        x with each minimal solution of f1 that is not a solution of f0, i.e.
        that holds no minimal solution of f0. A set of f1 within m - 1 events
        can only hold solutions of f0 within m - 1."""
        if u == -true_ref:
            return 0, False
        if m < 0:
            return 0, True
        if u == true_ref:
            return 1, False
        r = self.whole.get(u)
        if r is not None:
            return self.truncate(r, m), self.longest(r) > m
        key = ("s", u, m)
        known = self.memo.get(key)
        if known is not None:
            return known
        level, low, high = manager.succ(u)
        if u < 0:  # complemented edge
            low, high = -low, -high
        with_x, dropped_with = self.minsol(manager, true_ref, high, m - 1)
        without_x, dropped_without = self.minsol(manager, true_ref, low, m)
        filter_by = self.minsol(manager, true_ref, low, m - 1)[0]
        r = self.mk(level, self.without(with_x, filter_by), without_x)
        dropped = dropped_with or dropped_without
        if dropped:
            self.memo[key] = r, dropped
        else:
            self.whole[u] = r
        return r, dropped

    def without(self, p: int, q: int) -> int:
        """The sets of p that hold no set of q (Rauzy's ``without``)."""
        if p == 0 or q == 0:
            return p
        if self.empty[q]:
            return 0
        if p == 1:
            return 1
        key = ("w", p, q)
        r = self.memo.get(key)
        if r is None:
            lp, hp, op = self.nodes[p]
            lq, hq, oq = self.nodes[q]
            if lp < lq:
                r = self.mk(lp, self.without(hp, q), self.without(op, q))
            elif lq < lp:
                r = self.without(p, oq)
            else:
                r = self.mk(lp, self.without(self.without(hp, oq), hq), self.without(op, oq))
            self.memo[key] = r
        return r

    def longest(self, u: int) -> int:
        """The size of the longest set of u (-1 for the empty family)."""
        if u <= 1:
            return u - 1
        key = ("l", u)
        r = self.memo.get(key)
        if r is None:
            _, hi, lo = self.nodes[u]
            r = self.memo[key] = max(self.longest(hi) + 1, self.longest(lo))
        return r

    def truncate(self, u: int, m: int) -> int:
        """The sets of u of at most m elements."""
        if self.longest(u) <= m:
            return u
        if m < 0:
            return 0
        key = ("t", u, m)
        r = self.memo.get(key)
        if r is None:
            level, hi, lo = self.nodes[u]
            r = self.memo[key] = self.mk(level, self.truncate(hi, m - 1), self.truncate(lo, m))
        return r

    def count(self, u: int) -> List[int]:
        """Number of sets of each size, 0 to max_order."""
        if u <= 1:
            return [u] + [0] * self.max_order
        key = ("c", u)
        r = self.memo.get(key)
        if r is None:
            _, hi, lo = self.nodes[u]
            ch, cl = self.count(hi), self.count(lo)
            r = [cl[0]] + [cl[i] + ch[i - 1] for i in range(1, self.max_order + 1)]
            self.memo[key] = r
        return r

    def sets(self, u: int, size: int) -> List[List[int]]:
        """Every set of u of ``size``."""
        out: List[List[int]] = []
        stack = [(u, size, [])]
        while stack:
            u, size, prefix = stack.pop()
            if size == 0:
                if self.empty[u]:
                    out.append(prefix)
            elif self.count(u)[size]:
                level, hi, lo = self.nodes[u]
                stack.append((lo, size, prefix))
                stack.append((hi, size - 1, prefix + [level]))
        return out

    def first_rank(self, u: int, rank: List[int]) -> int:
        """The lowest rank of a level in the support of u (len(rank) if none)."""
        if u <= 1:
            return len(rank)
        key = ("m", u)
        r = self.memo.get(key)
        if r is None:
            level, hi, lo = self.nodes[u]
            r = self.memo[key] = min(rank[level], self.first_rank(hi, rank),
                                     self.first_rank(lo, rank))
        return r

    def onset(self, u: int, level: int) -> int:
        """The sets of u that hold ``level``, with it taken out."""
        if u <= 1:
            return 0
        lu, hi, lo = self.nodes[u]
        if lu >= level:
            return hi if lu == level else 0
        key = ("on", u, level)
        r = self.memo.get(key)
        if r is None:
            r = self.memo[key] = self.mk(lu, self.onset(hi, level), self.onset(lo, level))
        return r

    def offset(self, u: int, level: int) -> int:
        """The sets of u that do not hold ``level``."""
        if u <= 1:
            return u
        lu, hi, lo = self.nodes[u]
        if lu >= level:
            return lo if lu == level else u
        key = ("off", u, level)
        r = self.memo.get(key)
        if r is None:
            r = self.memo[key] = self.mk(lu, self.offset(hi, level), self.offset(lo, level))
        return r

    def first_sets(self, u: int, size: int, limit: int, rank: List[int]) -> List[List[int]]:
        """The first ``limit`` sets of u of ``size``, in the order of their
        levels sorted by rank: the sets that hold the lowest-ranked level of
        the support come first, then the rest without it."""
        by_rank = sorted(range(len(rank)), key=rank.__getitem__)
        out: List[List[int]] = []

        def visit(u: int, size: int, prefix: List[int]) -> None:
            while len(out) < limit and self.count(u)[size]:
                if size == 0:
                    out.append(prefix)
                    return
                level = by_rank[self.first_rank(u, rank)]
                on = self.onset(u, level)
                if self.count(on)[size - 1]:
                    visit(on, size - 1, prefix + [level])
                u = self.offset(u, level)

        visit(u, size, [])
        return out


def _from_bdd(normalized: Dict[str, Any], registry: Dict[str, Dict[str, Any]],
              max_order: int, max_sets: int) -> Dict[str, Any]:
    bdd = build_manager(normalized)
    family = _Family(max_order)
    with recursion_room(len(bdd.vars)):
        top = node_to_bdd(bdd, normalized, registry, memo={})
        names = [bdd.var_at_level(level) for level in range(len(bdd.vars))]
        root, dropped = family.minsol(top.manager, bdd.true.node, top.node, max_order)
        counts = family.count(root)
        rank = [0] * len(names)
        for position, level in enumerate(sorted(range(len(names)), key=names.__getitem__)):
            rank[level] = position
        trimmed = sum(counts) > max_sets
        cut_sets: List[List[str]] = []
        complete_to = max_order
        for size, n in enumerate(counts):
            take = min(n, max_sets - len(cut_sets))
            if take < n:
                complete_to = min(complete_to, size - 1)
            if take == 0:
                continue
            if take == n or n <= MAX_SORTED:
                chosen = family.sets(root, size)
            else:
                chosen = family.first_sets(root, size, take, rank)
            cut_sets += sorted(sorted(names[level] for level in s) for s in chosen)[:take]
        if trimmed:
            complete = False
        elif not dropped:
            complete = True
        else:
            complete = _union_of_products(bdd, family, root, names) == top
    return {"cut_sets": cut_sets, "complete": complete, "truncated": not complete,
            "reason": None if complete else "max_sets" if trimmed else "max_order",
            "complete_to_order": None if complete else complete_to,
            "count_by_order": {size: n for size, n in enumerate(counts) if n},
            "candidates_checked": None}


def _union_of_products(bdd: Any, family: _Family, root: int, names: List[str]) -> Any:
    """The BDD of the union of the products of the sets of ``root``."""
    reachable, stack = set(), [root]
    while stack:
        u = stack.pop()
        if u > 1 and u not in reachable:
            reachable.add(u)
            stack.extend(family.nodes[u][1:])
    built = [bdd.false, bdd.true]
    built += [None] * (root + 1 - len(built))
    # A node's children were made before it, so they have lower numbers.
    for u in sorted(reachable):
        level, hi, lo = family.nodes[u]
        built[u] = bdd.ite(bdd.var(names[level]), built[hi] | built[lo], built[lo])
    return built[root]


#: Bounds of the path-set expansion: sets kept per family, and pairs of sets
#: joined per product, before the order limit is lowered to stay within them.
MAX_PAIRS = 200_000
#: Nodes the BDD may grow by while checking that a list is complete.
MAX_CHECK_NODES = 200_000


def minimal_path_sets(tree: Dict[str, Any], *, max_order: int = 10,
                      max_sets: int = 1_000, max_family: int = 2_000) -> Dict[str, Any]:
    """Minimal sets of events whose non-occurrence keeps the top event from
    occurring: in a reliability block diagram, the minimal sets of blocks
    whose working keeps the system working (its minimal paths).

    They are built top-down: an OR gate is kept from occurring by one set of
    each input (the product of their families), an AND or INHIBIT gate by one
    set of any input (the union), and an at-least-k gate by sets of n - k + 1
    of its n inputs; supersets are dropped at every step. A house event that
    has occurred cannot be prevented, and one that has not needs nothing. A
    conditioning event in a path set means that the condition does not hold;
    a PAND gate is one event. XOR is not monotone and is rejected.

    Sets longer than ``max_order`` are dropped. When a family would hold more
    than ``max_family`` sets, or a product more than ``MAX_PAIRS`` pairs, the
    order limit is lowered until it does not (``reason`` "max_family" or
    "max_pairs"), so the list stays complete up to the order in
    ``complete_to_order``. ``complete`` is true when the expansion left no set
    out; otherwise it is checked on the BDD (the listed paths cover every
    state in which the top event does not occur), within MAX_CHECK_NODES new
    nodes, past which the list counts as incomplete. Every listed set is
    minimal, whether or not the list is complete.
    """
    for name, value, minimum in [("max_order", max_order, 0), ("max_sets", max_sets, 1),
                                 ("max_family", max_family, 1)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    normalized = normalize_tree(tree)
    registry: Dict[str, Dict[str, Any]] = {}
    gather_nodes(normalized, registry)
    # limit: sets longer are left out; dropped: some set was left out (the
    # list may then be incomplete); cause: what last lowered the limit.
    state: Dict[str, Any] = {"limit": max_order, "dropped": False, "cause": None}
    memo: Dict[str, List[FrozenSet[str]]] = {}

    def lower(limit: int, cause: str) -> None:
        if limit < state["limit"]:
            state["limit"], state["dropped"], state["cause"] = limit, True, cause

    def minimal(family) -> List[FrozenSet[str]]:
        # Shortest first: a set is minimal unless a strictly shorter kept set
        # is inside it (two different sets of one length never are).
        out: List[FrozenSet[str]] = []
        length, shorter = -1, 0
        for s in sorted(set(family), key=len):
            if len(s) > state["limit"]:
                state["dropped"] = True
                break
            if len(s) != length:
                length, shorter = len(s), len(out)
            if not any(out[i] <= s for i in range(shorter)):
                out.append(s)
                if len(out) > max_family:
                    # Every shorter set is already in: keep those.
                    lower(len(s) - 1, "max_family")
                    return [t for t in out if len(t) <= state["limit"]]
        return out

    def product(a, b) -> List[FrozenSet[str]]:
        if len(a) * len(b) > MAX_PAIRS:
            limit = state["limit"]
            while limit > 0 and (sum(len(x) <= limit for x in a)
                                 * sum(len(y) <= limit for y in b)) > MAX_PAIRS:
                limit -= 1
            lower(limit, "max_pairs")
            a = [x for x in a if len(x) <= limit]
            b = [y for y in b if len(y) <= limit]
        return minimal(x | y for x in a for y in b)

    def at_least(m: int, families) -> List[FrozenSet[str]]:
        # chosen[j]: sets that prevent j of the inputs seen so far.
        chosen: List[List[FrozenSet[str]]] = [[frozenset()]] + [[] for _ in range(m)]
        for i, family in enumerate(families):
            for j in range(min(i + 1, m), 0, -1):
                chosen[j] = minimal(chosen[j] + product(chosen[j - 1], family))
        return chosen[m]

    active: Set[int] = set()

    def combine(node: Dict[str, Any], kind: str, k: Optional[int],
                families: List[List[FrozenSet[str]]]) -> List[FrozenSet[str]]:
        if kind == "OR":
            out = [frozenset()]
            for family in families:
                out = product(out, family)
        elif kind == "AND":
            out = minimal(s for family in families for s in family)
        elif kind == "AT_LEAST_K":
            needed = len(families) - k + 1
            out = [] if needed > len(families) else at_least(needed, families)
        else:
            raise ValueError("minimal path sets require monotone AND/OR/K-of-N "
                             "semantics; XOR/signed implicants are not supported")
        if node.get("id") is not None:
            memo[str(node["id"])] = out
        return out

    def paths(root: Dict[str, Any]) -> List[FrozenSet[str]]:
        values: List[List[FrozenSet[str]]] = []
        # (node, None) enters a node; (gate, (kind, k)) combines the
        # families of its inputs once they are all on ``values``.
        stack: List[Tuple[Dict[str, Any], Any]] = [(root, None)]
        while stack:
            node, gate = stack.pop()
            if gate is not None:
                n = len(_children_of(node))
                families = values[len(values) - n:]
                del values[len(values) - n:]
                active.discard(id(node))
                values.append(combine(node, *gate, families))
                continue
            if "ref" in node:
                target = registry.get(str(node["ref"]))
                if target is None:
                    raise ValueError(f"Unknown ref '{node['ref']}'")
                node = target
            if _is_leaf(node) or is_pand(node):
                if node.get("event_type") == "house":
                    values.append([] if node["state"] else [frozenset()])
                else:
                    values.append([frozenset([_leaf_id(node)])])
                continue
            key = node.get("id")
            if key is not None and str(key) in memo:
                values.append(memo[str(key)])
                continue
            if id(node) in active:
                raise ValueError(f"Cycle detected in tree at '{key}'")
            active.add(id(node))
            children = _children_of(node)
            if not children:
                raise ValueError(f"Gate '{node.get('gate')}' node '{key}' has no children")
            stack.append((node, _gate_semantics(node, len(children), False)))
            stack.extend((child, None) for child in reversed(children))
        return values[0]

    family = paths(normalized)
    found = sorted((s for s in family if len(s) <= state["limit"]),
                   key=lambda x: (len(x), sorted(x)))
    if len(found) < len(family):
        state["dropped"] = True
    complete_to = state["limit"]
    trimmed = len(found) > max_sets
    if trimmed:
        complete_to = min(complete_to, len(found[max_sets]) - 1)
        found = [s for s in found if len(s) <= complete_to]
        state["dropped"], state["cause"] = True, state["cause"] or "max_sets"
    if not state["dropped"]:
        complete = True  # the expansion left nothing out
    elif trimmed:
        complete = False  # minimal path sets were cut from the list
    else:
        # Something was left out, perhaps only supersets: check on the BDD,
        # within a node budget (past it, the list is complete only to order).
        compiled = compile_tree(normalized, include_expressions=False)
        bdd, budget = compiled.bdd, len(compiled.bdd) + MAX_CHECK_NODES
        covered, complete = bdd.false, False
        with recursion_room(len(bdd.vars)):
            for s in found:
                works = bdd.true
                for event in s:
                    works &= ~bdd.var(event)
                covered |= works
                if len(bdd) > budget:
                    break
            else:
                complete = covered == ~compiled.top
    reason = None if complete else state["cause"] or "max_order"
    return {"path_sets": [sorted(s) for s in found], "complete": complete,
            "truncated": not complete, "reason": reason,
            "complete_to_order": None if complete else complete_to,
            "limits": {"max_order": max_order, "max_sets": max_sets, "max_family": max_family},
            "semantics": "minimal path sets of a monotone fault tree"}
