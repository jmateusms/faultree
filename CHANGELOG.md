# Changelog

## 0.5.0 — YYYY-MM-DD

### Added
- NUREG-0492 symbols: house events (`event_type: "house"`, `state`
  true/false), constants in the BDD that switch configurations without a
  probability; the INHIBIT gate with its conditioning event
  (`event_type: "conditioning"`, `prob` = P(condition | input)), exact as
  input × condition. Validation rejects a house event without a boolean
  `state` or with a `prob`, an INHIBIT gate without exactly one input and
  one conditioning event, and a conditioning event outside its INHIBIT gate
  or shared with another gate (the INHIBIT gate itself may be shared, by
  `ref` or by repeating it with the same id, as the flat format does).
  `examples/nureg_symbols.json` uses them.
- PRIORITY AND gates (`"gate": "PAND"`): all inputs occur by the mission
  time, in order from left to right. Each PAND is quantified as an
  independent module from the events' time-to-failure models
  (`failure_model`, `mission_time` on the top event): the inputs' failure-time
  CDFs on a grid of their own per outermost PAND, halved locally where an
  event's CDF rises steeply or bends (static subtrees through their own BDD,
  evaluated a slice of the grid at a time), the ordered
  recursion G_k = ∫ G_{k-1} dF_k with trapezoidal Stieltjes sums and
  Richardson extrapolation, then one BDD variable with that probability.
  Nested PANDs, house events and AND/OR/K_OF_N subtrees are allowed inside;
  shared events, XOR/INHIBIT inside, binomial models, cycles through a
  PAND, probabilities given for events inside one, and consecutive inputs
  that fail within an interval too short for the grid are rejected. A house
  event that has occurred occurs at time 0. `analyze(..., pand_steps=)` and
  `assumptions["pand"]` (value, error estimate, grid points);
  `quantify_compiled(..., pand=)` reuses a `pand_probabilities` result. New
  module `faultree.dynamic`. `examples/priority_and.json`.
- Reliability block diagrams: a model marked `"model": "rbd"` with
  `series`, `parallel` and `k_of_n` (k-out-of-n:G) groups, blocks, switches
  (house events), repeated blocks (`ref`), conditioning blocks (INHIBIT) and
  `{"fault_tree": node}` blocks for logic without an RBD form (XOR, PAND).
  `normalize_tree` converts it to its fault tree, so `analyze`, the cut sets,
  the CLI, the API server and the GUI accept it. New module `faultree.rbd`
  with `rbd_to_tree()` and `tree_to_rbd()`; `minimal_path_sets()`, built
  top-down with superset elimination (default max order 10; complete up to
  `complete_to_order`; a list from which nothing was left out is complete,
  otherwise completeness is checked on the BDD within a node budget); CLI options
  `--to-rbd`, `--to-ft` and `--path-sets`. `examples/rbd_cooling.json`,
  `examples/rbd_bridge.json`.
- GUI Blocks view: a Tree | Blocks switch draws the same model as a
  reliability block diagram in the editor, the results and what-if (series,
  parallel rails, k/n voters, group frames with their values, switches,
  conditioning blocks, repeated groups, XOR/PAND module blocks, shared-block
  markers). RBD files open in it; the JSON tab shows the RBD; Save offers
  the RBD format (`/api/rbd`). The diagram is edited in place: add a block
  in series or in parallel, add a block to a group, cycle a group through
  series, parallel and k-out-of-n, remove; a k-out-of-n group keeps its
  number of blocks that must work, which the side panel edits. New in the
  Blocks view starts in success mode (new events get R = 0.99, as new
  events in success mode now do everywhere); in failure mode a reminder
  switches the drawn values between P and R = 1 − P. The cut-set
  tab also lists minimal path sets with the probability that all their
  blocks work. The three save buttons are one Save menu.
- Flat format: `be_nodes` entries may carry `event_type` (basic,
  undeveloped, house, conditioning) `state` and `failure_model`; a flat model's top-level
  `mission_time` and `time_unit` are kept.
- `tests/test_property.py`: seeded random trees checked against full
  enumeration (Q, intermediate probabilities, conditional Q, cut and path
  sets, the RBD round trip, failure and success mode), PAND gates against a
  fine-grid reference, and every example file, with a check that no example
  is left out.

### Changed
- `minimal_cut_sets()` computes the minimal cut sets from the BDD (Rauzy's
  minimal solutions, as a zero-suppressed BDD), exactly up to `max_order`,
  for trees of any number of events; the CLI's `--cut-sets` and the GUI use
  it. Where the bounded enumeration was complete the list is the same. It
  was not complete for `examples/kn_big.json`, which has 169 minimal cut
  sets: the enumeration listed 69 before its 10 000-candidate cap, and it
  rejected trees of more than 32 basic events (the GUI showed no cut sets
  for them). New result fields: `method`, `complete_to_order` (the order up
  to which an incomplete list holds every set) and `count_by_order` (the
  number of minimal cut sets of each order up to `max_order`, listed or
  not). With more than `max_sets` sets, the first `max_sets` in the list's
  order are kept, as before. The enumeration remains as
  `method="enumeration"`; `max_candidates` and `max_basic_events` apply
  only to it, and `candidates_checked` is `None` for the BDD method. The BDD method
  is the default of the library, the CLI and the GUI; it costs more on the
  largest trees (about 3 s more per analysis on an 819k-node BDD).
- `analyze()` computes the conditional Q of every basic event, and from it
  Birnbaum, criticality, RAW and RRW, in one bottom-up and one top-down pass
  over the BDD instead of one restriction and one model count per event and
  value: on a 150-event tree, 0.31 s instead of 9.1 s. The sums keep only
  non-negative terms (compensated), so results agree with the previous method
  to about 1e-15 relative, rare events included; keys, types and shapes are
  unchanged.
- `wmc()` walks the BDD with an explicit stack on the raw node references:
  same sums in the same order, about 6x faster (2.6 s to 0.46 s on an
  819k-node BDD).

### Fixed
- Trees with about a thousand basic events or more raised `RecursionError`:
  dd's BDD recurses once per variable level. Building, restricting and
  counting now raise Python's recursion limit by three frames per level
  while they run (thread-safe, restored afterwards), and `wmc()` no longer
  recurses.
- Before Python 3.11, where each Python call also takes C stack, the raised
  limit stays within the thread's C stack (750 frames per MiB), so a tree
  too wide for it raises `RecursionError` instead of crashing the
  interpreter; on Python 3.10 with an 8 MiB stack that is above about
  6000 events in one gate.
- AND and OR gates with many inputs took quadratic time to build: the
  inputs were folded one at a time, each step walking the whole result.
  They are now joined pairwise. analyze() on a 3000-input OR gate takes
  0.14 s (10.4 s before, once the recursion limit allowed it); the
  60-event random benchmark tree compiles in 3.5 s instead of 6.1 s.
- A tree nested about 250 gates deep raised `RecursionError`: the tree
  walks (`gather_nodes`, the validation of special events and PAND gates,
  the copy in `compile_tree`, `_walk` behind the BDD and the expressions,
  and the path-set expansion) recursed once or more per level, as did the
  flat format's cycle check and expansion, the comparison of a gate
  repeated literally, `tree_to_rbd()`/`rbd_to_tree()` and the PAND error
  bounds. They now use explicit stacks; chains of 5000 nested gates are
  analyzed in all these forms, and their cut and path sets found. Comparing
  repeated definitions numbers each subtree once, instead of once per
  enclosing repeat, and the flat cycle check skips nodes already walked. `compile_tree()` and
  `compute_event_probabilities()` also build each gate's BDD once instead
  of once per enclosing gate, which was quadratic in the depth.
- When several events inside a PAND gate lacked a failure model, the error
  named the last one; it now names the first, in the order of the inputs.
- `pand_probabilities()` gave `abs_error_estimate` as a NumPy float64
  instead of a float when the rounding term was the largest (inputs whose
  sums the grid integrates exactly, or very rare ones).
- An unknown gate name gave only `Unsupported gate: or`. The error now
  says that gate names are upper case and suggests `OR` (likewise for
  `k_of_n`, `pand`...), or lists the gates.
- dd's BDD manager checks at teardown that no node is still referenced:
  it frees every node one at a time (1.3 s for a million-node BDD), and
  when the garbage collector took the manager before functions of the same
  reference cycle (after an exception, for example), it printed an
  `AssertionError` with a dump of all its tables. faultree's managers skip
  that check (`faultree.builder.BDD`); the memory is freed as before, and
  the million-node teardown takes 0.09 s.
- Gates shared by `ref` were walked again at every use when finding the
  minimal cut sets (in the monotone check and the BDD) and when listing
  PAND gates, which every analysis does: on a tree with 3022 refs,
  `minimal_cut_sets()` took 29 s and now takes 0.26 s.
- `minimal_cut_sets()` sized its counts by `max_order` even past the number
  of events: `max_order=10**7` on a 3-event tree took 2 s and 430 MiB. The
  order is now capped at the number of events (the result is the same,
  `limits` still shows the value given). The CLI's `--cut-sets` and
  `--path-sets` reject a negative MAX_ORDER as a usage error.
- A tree whose top event has no `id` (or a null or blank one) raised a bare
  `KeyError: 'id'` (the CLI printed `Error: 'id'`), and `"id": null` was
  analyzed under the id `"None"`. Both are now a `ValueError` that names the
  missing top-event id.

## 0.4.0 — 2026-10-08

### Added
- `faultree gui` (also `python -m faultree gui`, options `--port`,
  `--no-browser`, `--host`): a local graphical interface served by a
  standard-library HTTP server on 127.0.0.1, with no new dependency and
  nothing loaded from the network. Tree editor (AND, OR, XOR, k-of-n, shared
  events, `ref` clones, recursive and flat JSON), probability files, input
  distributions (lognormal by median and error factor, beta, uniform,
  log-uniform) sampled with a seed and propagated as joint sample vectors,
  and a results dashboard: exact Q/R, probabilities on the tree, minimal cut
  sets with completeness flag, importance bars and scatter, what-if
  (conditional Q), distribution of Q with percentiles, importance spread, the
  expressions and a BDD drawing. Results export as JSON and charts as SVG or
  PNG. Interface in Portuguese and English.
- GUI failure models: an event's probability can come from a time-to-failure
  distribution at a mission time t (exponential, Weibull, normal, lognormal,
  gamma, uniform: p = F(t)) or from a count of failures (binomial over n
  demands, Poisson over [0, t], reaching k), with the reliability 1 − F(t) in
  success mode. Saved as `failure_model` with `mission_time`/`time_unit`, and
  `prob` = F(t) so the engine and CLI read the file unchanged.
  `examples/cooling_system.json` uses every kind.
- GUI shared-event markers: every occurrence of a shared event, and a gate
  with its clones, carries the same letter and colour (or the colour alone,
  or ×n); hovering or selecting one highlights the others.
- GUI settings (⚙): marker style, occurrence highlighting and scientific
  notation, remembered in the browser.
- `examples/pressure_tank.json`: the pressure tank of the NRC Fault Tree
  Handbook (NUREG-0492), with illustrative probabilities and uncertainty.
- The examples are packaged as `faultree/examples` (for the GUI's examples
  menu in non-editable installs).
- `analyze()` returns a structured, reproducible result: top-event `Q`,
  per-event probabilities, `conditional_Q` (top event with each basic event
  forced true/false), signed Birnbaum importance and the assumptions used
  (variable order, seed, sample handling, version). Also `--structured` in
  the CLI and a `result` field in the API response.
- `importance` in `analyze()`: criticality `(Q − Q0)/Q` (the risk-decrease
  form often reported as Fussell-Vesely, not the cut-set FV), RAW and RRW
  next to Birnbaum, exact on the BDD and elementwise for sample vectors. Not
  defined (`None`) in success mode.
- `compile_tree()` / `quantify_compiled()` to compile once and quantify many
  probability sets; `benchmark_orderings()` to measure caller-given orders.
- `minimal_cut_sets()` for monotone AND/OR/K-of-N trees, bounded and with an
  explicit `complete`/`truncated` flag; `--cut-sets [MAX_ORDER]` in the CLI.

### Fixed
- The GUI's examples menu keeps the loaded example when the language changes.
- Probability CSV files separated by `;` (with decimal commas, as Excel
  writes them in pt-BR) or by tabs are read instead of failing with a
  misleading "more cells than header columns" error.
- The `.csv`/`.xls`/`.xlsx` extension check is no longer case-sensitive.

### Changed
- pandas and openpyxl are no longer required: CSV probability files are read
  with the standard library, and Excel files need the new `faultree[excel]`
  extra (a clear ImportError says so). A plain install is now dd + numpy.
- Stricter model contract: conflicting repeated definitions of an event id
  are rejected; flat models need an explicit or unique reachable root;
  probabilities must be finite scalars or non-empty 1-D vectors; unequal
  sample-vector lengths are rejected unless `resample_independent=True`.
- Structured JSON from the CLI and API is strict: non-finite numbers are
  written as `null`.

## 0.3.0 — 2026-08-04

Engine correctness and performance release (Phase 0 of the upgrade roadmap).
All example golden values are unchanged; the fixes below change *when errors
are raised* and *one wrong number* (success-mode XOR), not any previously
correct result.

### Fixed
- **Quantification is now O(|BDD|)** — `wmc()` uses the memoized Shannon
  cofactor recursion `pr(f) = q·pr(f_high) + (1−q)·pr(f_low)` (with correct
  complemented-edge handling) instead of enumerating satisfying assignments,
  which was exponential. A 20-variable parity BDD (211 nodes) went from
  ~3.9 s to ~0.1 ms. Complement edges are pushed into the children rather
  than computed as `1 − r`, preserving full *relative* accuracy for
  rare-event probabilities (verified ≤ 2e-16 relative error down to 1e-18;
  an adversarial review caught that the naive complement handling floored
  such values to 0.0).
- **Success/reliability mode XOR** returned a wrong number for gates with
  ≥ 3 inputs (e.g. 0.908 instead of the correct 0.602). The dual of
  "exactly one of n fails" is now correctly "NOT exactly n−1 succeed".
  The gate/dual dispatch now lives in a single function
  (`_gate_semantics`) shared by the BDD, expression, and symbolic
  traversals so the three renderings cannot drift apart again.
- **Server returned `top_event_probability: null` for flat-format trees**
  (`ft_nodes`/`be_nodes`); the tree is now normalized before the top-event
  id lookup.
- **Server 500 on array probabilities** — numpy arrays/scalars in results
  are converted to native JSON types.

### Changed (stricter input handling)
- A basic event with **no probability now raises** a `ValueError` listing the
  missing ids instead of silently contributing probability 0.0. Opt out with
  `allow_missing=True` / `--assume-missing-zero`.
- Probabilities are validated to be within **[0, 1]**.
- **Cyclic `ref` / flat-format `branches` structures raise** a clear
  "Cycle detected: A -> B -> A" error instead of overflowing the stack.
- An explicit `--ordering` that misses basic events (or contains duplicates)
  raises a clear error instead of a raw `dd` internal error.
- Gates with **no children** and `K_OF_N` with **k > n** raise instead of
  silently evaluating to constants.
- Sample-array resampling/shuffling is now **seeded (default seed 0,
  reproducible)**; pass `--seed N` / `seed=None` to change. Note: ragged
  per-event sample arrays are still resampled independently — use
  equal-length jointly drawn samples when correlations matter.
- Server errors are split into 400 (invalid input) vs 500 (internal, logged);
  added a `GET /health` endpoint; server/CLI default host changed from
  `0.0.0.0` to `127.0.0.1`.

### Packaging
- `setup.py` removed; `pyproject.toml` is the single source of packaging
  metadata. Requires Python ≥ 3.10 (the `dd` dependency has no installable
  wheel/sdist path on 3.9 with current setuptools).
- GitHub Actions CI (Python 3.10–3.13) added.
- `tests/auto_examples.py` renamed to `tests/test_auto_examples.py` so the
  brute-force-oracle suite is collected by default pytest discovery; its
  success-mode oracle now uses the definitional dual (complement of the
  failure tree) and covers XOR/K-of-N examples in success mode.
- `examples/bdd-resultado-52.json` (a generated result dump, not an input
  fixture) removed from the repository.

## 0.2.1 — 2026-04-01

- Package overhaul: OBDD-based solving via the `dd` package (`builder.py`),
  CLI (`faultree`), FastAPI server (`--serve`), recursive and flat JSON
  input formats, `ref` clone nodes, success/dual-tree mode, scalar and
  sampled (array) probabilities, CSV/Excel probability files, example suite.
  Published to PyPI. (0.2.0 was never published.)

## 0.1.0 — 2025-03-21

- Initial release.
