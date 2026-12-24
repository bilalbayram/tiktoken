# AGENTS.md

Status: normative

`tiktoken` on branch `blood` implements `CoreBPE` in pure Blood (`caps: []`, zero `unsafe`) with a thin CPython C-API shim (`c_ext/tiktoken_py.c`).

## Architecture

- `core/` (`tiktoken_core`, `caps: []`): flat byte-slab open-addressed vocab (`vocab.blood`), `const`-compiled Mealy-machine DFA `pkg/regex` scanners (`patterns.blood`), SIMD `FastLitPair` / `Teddy` / `AhoCorasick` special-token search (`special.blood`), BPE small/heap merge (`bpe.blood`), UTF-8 helpers (`utf8.blood`), and `CoreBPE` (`core_bpe.blood`).
- `cabi/` (`tiktoken_cabi`, `caps: []`): zero-unsafe `@export("btik_*")` C11 ABI storing shared immutable `CoreBPE` handles in `std.hot.box_new_shared`.
- `c_ext/tiktoken_py.c`: thin CPython C-API wrapper exposing `tiktoken._tiktoken.CoreBPE` and zero-copy `TiktokenBuffer` (`Py_MOD_GIL_NOT_USED`, `blood_thread_enter`/`leave`, trap-to-`RuntimeError` firewall).
- `tiktoken/` & `tiktoken_ext/`: public Python API and OpenAI encoding definitions.

## Inner Loop vs Finish Gate

**Inner loop (cheapest verify after edits):**
- Blood logic edits: `blood test core/core_tests.blood` (or `blood test cabi/ffi_tests.blood`)
- C shim / Python edits: `pip install --no-build-isolation --no-deps -e . && pytest tests/test_encoding.py`

**Finish gate (run once before handing back):**
1. `sh tools/kaizen-check && sh tools/kaizen-check-test.sh`
2. `blood check && blood lint core cabi`
3. `blood test` and `blood test --fuzz 10s`
4. `BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 blood test`
5. `pytest tests`
6. Differential conformance vs upstream Rust oracle (`tools/diff_oracle.py`) and benchmark receipts (`tools/bench_compare.py`).

## Non-Negotiable Invariants

- **Zero `unsafe` & pure `caps: []`:** neither `core/` nor `cabi/` may use `unsafe`, `std.Unsafe`, or ambient host capabilities.
- **Explicit visibility:** mark every top-level Blood item `pub` or `priv` (never bare).
- **Zero back-compat slop:** delete retired Rust/PyO3 paths cleanly; never raise a cap in `tools/*-ratchet.tsv` to pass checks.
- **Outside-judge parity:** upstream Rust `tiktoken` (`main`) is the conformance oracle. Disallowed special tokens and invalid inputs must raise the exact Python exception with zero traps/crashes.
- **Measure first:** run `blood profile` and `tools/bench_compare.py` before optimizing; log Blood compiler/stdlib friction in `PAIN.md` with minimal repros rather than hiding workarounds.
- **Live introspection over copied docs:** query `blood map --sig core cabi` and `blood show SYM` instead of copying symbol lists or `file:line` references into Markdown.
