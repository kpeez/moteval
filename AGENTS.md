# moteval

MOT evaluation library that matches official TrackEval commit `12c8791b` bit for bit. It only evaluates and never runs trackers or models. The Rust crate (`src/`) implements the core and the `moteval` CLI, and `moteval/` is a thin Python wrapper for built-in metrics only. Issue tracker is Linear, or GitHub Issues (`Fixes #N`) when Linear's free issue limit blocks a new issue.

## Parity and numeric invariants

- Replicate TrackEval's intentional quirks exactly. Keep eps-guarded thresholds (`similarity >= alpha - eps` in HOTA, `< threshold - eps` in CLEAR), CLEAR's `1000` same-ID cost bonus, and Identity's `(G + T) x (G + T)` block cost matrix with `1e10` off-diagonals. Keep TrackMAP's right-to-left monotonic precision with lower-bound recall search, `Protocol.matching_fill` (`0` for boxes, `-10000` for MOTS), and J&F's wrapping `u8` decay bins.
- Keep TrackMAP `combine_classes_det_averaged` as the sole permitted numeric divergence (detection-weighted average instead of upstream's bug). Match upstream on every other metric and combiner.
- Compare floats with `f64::to_bits`, never with a tolerance. Route every reduction through `numeric` to preserve upstream order. Use no rayon, SIMD, or `mul_add`, except `numeric::log10_svml`.
- Densify IDs with a sorted mapping (`BTreeMap`), never with `max(id) + 1` arrays.
- Encode pycocotools RLE masks from Fortran-contiguous `(h, w, n)` arrays only.
- Converge every loader to `MOTDataset` and frozen frame-major `SequenceData`. Define per-benchmark preprocessing as a declarative `Protocol` run by the shared engine, never as subclass hooks.
- Declare frame indexing as a loader parameter and raise on out-of-range frames. Never silently drop frames. Number prediction frames independently of ground truth in regression tests.
- Keep `evaluate` preflight strict. Reject missing `<seq>.txt` prediction files (an empty file means no predictions) and `Metric.geometry` mismatches before scoring any sequence. Keep single-class JSON, CSV, and table output unchanged.
- Preserve `Scores` insertion order as export order. Keep fields starting with `_` as private combiner state.
- Change Python-facing and CLI error text only on purpose because tests pin surfaced messages.

## Verification

- Run `mise run install` first in every fresh clone or worktree. It runs `uv sync --locked` (which builds the release Rust extension) and installs `prek` hooks in the main checkout only.
- Run `mise run check` to format and autofix Python (`ruff format .`, `ruff check --fix .`, `pyrefly check`). Because `mise run check` mutates files, run `uv run prek run --all-files` for the same checks, where any rewrite is a failure (file hygiene, `ruff --exit-non-zero-on-fix`, `ruff-format`, `pyrefly check`).
- Run `mise run test` (`uv run pytest`, `real_data` deselected by default) and `mise run test-real` (`uv run pytest -m real_data`, requires benchmark data).
- When a change touches Rust, also run the Rust checks before a PR:

```sh
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo clippy --all-targets --all-features --locked -- -D warnings
cargo test --locked
```

- Run `repo-checks run merge` on the final head before a merge. No remote service checks a pull request. Without the shared `repo-checks` hook, run `.githooks/check merge` in a clean checkout.
- Run Rust real-data tests with `MOTEVAL_REAL_TESTDATA=artifacts/rust-port/testdata MOTEVAL_DATA_ROOT=<root> cargo test --locked`.
- Put host-only settings such as `MOTEVAL_DATA_ROOT` in gitignored `mise.local.toml`.

## Data, fixtures, and artifacts

- Never hand-edit generated files or fixtures, including `tests/fixtures/*.json`, `tests/integration/data/`, `src/pyfmt/printable.rs` (`scripts/gen_printable.py`), and `src/formats/pytables.rs` (`scripts/gen_pytext_tables.py`).
- Run fixture scripts that import `moteval` (`scripts/regen_parity_fixtures.py`, `scripts/testdata/record_loader_cases.py`, and most `scripts/testdata/dump_*.py` scripts) with the pure-Python `py-reference` tag venv (`artifacts/rust-port/ref-venv/bin/python`, enforced by `scripts/testdata/reference.py`), never the project `.venv`. `dump_lsap.py` and `dump_pyfmt.py` do not import `moteval`, but still need the pinned Python and scipy environment.
- Run `dump_loaders.py` and `dump_scenarios.py --real-data` together with `MOTEVAL_DATA_ROOT` set. Run `dump_numeric.py` only on an AVX-512 Linux host so `tests/integration/data/numeric.json` captures Intel SVML `log10`.
- Regenerate `tests/fixtures/reference_benchmarks.json` with `scripts/reference_results.py` only when a metric changes on purpose.
- Set `MOTEVAL_DATA_ROOT` to override the gitignored fallback `data/benchmarks` (absent in a fresh checkout until populated or linked). Read `docs/DATASETS.md` and `moteval/benchmarks/README.md` for dataset layouts, download tooling, and loader quirks (0-indexing, missing `seqinfo.ini`, UAVDT ignore regions).
- Treat missing `artifacts` (gitignored symlink to `~/artifacts/moteval`) or missing benchmark data as absent external prerequisites. Never fabricate fixture data, never substitute the project `.venv` for `py-reference`, and report skipped real-data tests as skipped.
- Write permanent benchmark outputs and reports to `~/artifacts/moteval/<YYYY-MM-DD>-<slug>/` (global default). Keep scratch tests outside `tests/` because pytest collects `test_*.py` under gitignored `tests/temp/`.

## Operational gotchas and scope

- Never spawn `uv run` from inside a test running under `uv run pytest`, because nested `uv run` deadlocks on uv's project lock. Call `moteval.cli.main(argv)` in-process, or invoke `.venv/bin/moteval` directly if a subprocess is required.
- Write toy datasets to disk (`write_toy_layout`) for CLI tests because the Rust CLI cannot see datasets registered only in Python.
- Read `.agents/docs/` for vault project notes when the gitignored llmOS symlink exists. Verify vault claims against live code (`moteval.md` can lag the Rust-first codebase).
- Do not add out-of-scope features, including tracker orchestration, SAM3 prompts, VEval, SA-FARI, plots, VACE, or ID-Euclidean.
