# Blood Pain Notes

Minimal, reproducible friction notes encountered on `blood 0.0.22` during the `tiktoken` rewrite (logged instead of quietly hiding workarounds).

## 1. `BLOOD_RT_SCRUB=1` + `--engine native` refuses seeded tests

- **Repro:** Place a seeded test `test "fuzz ..." (seed: u64, mut random: std.Tape) { ... }` in a workspace alongside normal tests, then run:
  ```sh
  BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 blood test --engine native
  ```
- **Observed:** Exits `2` with `refused ...: allocator checks require native execution` on every seeded test, even when `--engine native` is explicitly requested.
- **Expected:** Either run seeded tests natively under `--engine native`, or skip VM-only seeded tests cleanly under allocator-check env vars.
- **Current workaround:** Run `BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1` on non-seeded Blood test files (`blood test cabi/ffi_tests.blood`) plus full `pytest tests` against the compiled native `staticlib`.

## 2. `std.hot` has no multi-reader borrow for `std.Shareable` handles

- **Repro:** Store an immutable `std.Portable + std.Shareable` struct via `std.hot.box_new_shared`, then invoke `std.hot.try_with_box` concurrently from a Python `ThreadPoolExecutor(8)` calling `@export` functions.
- **Observed:** `try_with_box` transitions `IDLE -> BUSY -> TAKEN` exclusively, so concurrent readers receive `Option.None` immediately.
- **Expected:** A shared reader borrow (or built-in `Shared<T>` handle helper in `std.hot`) for `T: std.Portable + std.Shareable` so FFI consumers don't hand-roll a spin-lease + `s.share()` wrapper.
- **Current workaround:** Store `Shared<CoreBPE>` in `std.hot` with a typed `BoxKey` and clone the atomic RC under a nanosecond `try_box_lease` + `box_restore` loop (`cabi/bridge.blood`), mirroring `pkg/watch/cabi`.

## 3. `std.Map` lacks borrowed `[u8]` lookup (`get_view_bytes`)

- **Observed:** `std.Map<Vec<u8>, u32>` has no zero-alloc borrowed `[u8]` lookup returning `Option<u32>` / `Option<view V>` (documented in Blood's `traps.md`).
- **Impact:** Hot-loop BPE lookups over `piece[i..j]` cannot use `std.Map` without allocating a `Vec<u8>` per lookup.
- **Resolution here:** Built a flat byte-slab open-addressed `Vocab` (`core/vocab.blood`), which also cut peak RSS by ~39% vs Rust's per-token `Vec<u8>` maps.
