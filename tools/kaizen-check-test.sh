#!/bin/sh
# Self-test for tools/kaizen-check: verifies every gate catches a synthetic violation
# and passes on a clean repo.
set -eu

ROOT=$(git rev-parse --show-toplevel)
SCRIPT="$ROOT/tools/kaizen-check"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

setup_repo() {
    dir="$1"
    rm -rf "$dir"
    mkdir -p "$dir/core" "$dir/cabi" "$dir/c_ext" "$dir/tools"
    cp "$ROOT/tools/docs-budget.tsv" "$dir/tools/docs-budget.tsv"
    cp "$ROOT/tools/symbol-ratchet.tsv" "$dir/tools/symbol-ratchet.tsv"
    cp "$ROOT/tools/folder-shape-ratchet.tsv" "$dir/tools/folder-shape-ratchet.tsv"
    printf '# AGENTS\n\nClean router.\n' > "$dir/AGENTS.md"
    printf '# PAIN\n' > "$dir/PAIN.md"
    printf '# README\n' > "$dir/README.md"
    printf 'namespace tiktoken_core\npub fn ok() -> u64 { 1 }\n' > "$dir/core/ok.blood"
    (cd "$dir" && git init -q && git add -A)
}

expect_pass() {
    name="$1"
    dir="$2"
    if ! KAIZEN_ROOT="$dir" sh "$SCRIPT" >/dev/null 2>&1; then
        printf 'FAIL: expected pass for %s\n' "$name" >&2
        KAIZEN_ROOT="$dir" sh "$SCRIPT" || true
        exit 1
    fi
}

expect_fail() {
    name="$1"
    dir="$2"
    if KAIZEN_ROOT="$dir" sh "$SCRIPT" >/dev/null 2>&1; then
        printf 'FAIL: expected failure for %s\n' "$name" >&2
        exit 1
    fi
}

# 1. Clean repo passes
setup_repo "$TMP/clean"
expect_pass "clean repo" "$TMP/clean"

# 2. Catches banned `unsafe` in .blood
setup_repo "$TMP/unsafe"
printf 'namespace tiktoken_core\npub fn bad() -> u64 { unsafe { 1 } }\n' > "$TMP/unsafe/core/bad.blood"
(cd "$TMP/unsafe" && git add core/bad.blood)
expect_fail "unsafe in .blood" "$TMP/unsafe"

# 3. Catches retired `.copy()` in .blood
setup_repo "$TMP/copy"
printf 'namespace tiktoken_core\npub fn bad(x: str) -> str { x.copy() }\n' > "$TMP/copy/core/bad.blood"
(cd "$TMP/copy" && git add core/bad.blood)
expect_fail "retired .copy()" "$TMP/copy"

# 4. Catches bare top-level fn in non-test .blood
setup_repo "$TMP/bare"
printf 'namespace tiktoken_core\nfn bare_helper() -> u64 { 1 }\n' > "$TMP/bare/core/bare.blood"
(cd "$TMP/bare" && git add core/bare.blood)
expect_fail "bare top-level fn" "$TMP/bare"

# 5. Catches local absolute path leak
setup_repo "$TMP/leak"
printf 'see /%s/dev/repo\n' "Users" > "$TMP/leak/README.md"
(cd "$TMP/leak" && git add README.md)
expect_fail "local path leak" "$TMP/leak"

# 6. Catches expired expiry tag
setup_repo "$TMP/expired"
printf '// expires: 2020-01-01\n' >> "$TMP/expired/core/ok.blood"
(cd "$TMP/expired" && git add core/ok.blood)
expect_fail "expired tag" "$TMP/expired"

# 7. Catches AGENTS.md file:line reference
setup_repo "$TMP/fileline"
printf 'see core/ok.blood:1\n' >> "$TMP/fileline/AGENTS.md"
(cd "$TMP/fileline" && git add AGENTS.md)
expect_fail "AGENTS.md file:line" "$TMP/fileline"

# 8. Catches retired Rust file
setup_repo "$TMP/rust"
printf '[package]\n' > "$TMP/rust/Cargo.toml"
(cd "$TMP/rust" && git add Cargo.toml)
expect_fail "retired Cargo.toml" "$TMP/rust"

# 9. Catches symbol-ratchet breach (PyO3 in c_ext)
setup_repo "$TMP/pyo3"
printf 'int PyO3 = 1;\n' > "$TMP/pyo3/c_ext/shim.c"
(cd "$TMP/pyo3" && git add c_ext/shim.c)
expect_fail "symbol-ratchet PyO3" "$TMP/pyo3"

printf 'kaizen-check-test: all 9 gates verified\n'
