#!/usr/bin/env python3
"""Hostile outside-judge differential conformance runner (Blood vs upstream Rust oracle).

Runs identical workloads in two isolated Python interpreters (Blood build vs Rust oracle)
and asserts exact token, byte, unstable-completion, numpy-buffer, and exception-type parity.
Zero silent SKIPs.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import subprocess
import sys
from typing import Any

WORKER_CODE = r'''
import base64
import json
import random
import sys
import numpy as np
import tiktoken

def run_suite():
    out = {}
    all_encodings = [
        "gpt2",
        "r50k_base",
        "p50k_base",
        "p50k_edit",
        "cl100k_base",
        "o200k_base",
        "o200k_harmony",
    ]

    hostile_texts = [
        "",
        " ",
        "   ",
        "\n",
        "\n\n\n",
        "\r\n\r\n",
        "\t\v\f\r\n",
        "hello world",
        "hello  world",
        "hello   world",
        "today\n ",
        "today\n \n",
        "today\n  \n",
        "today\r\n  \r\n",
        "rer",
        "'rer",
        "'s 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
        "don't I'M WE'RE YOU'VE THEY'LL HE'D O'CLOCK",
        " \x850",
        "\x85\x85abc",
        "0",
        "0" * 17,
        "1234567890 1234567890",
        "٠١٢٣٤٥٦٧٨٩",
        "!!!???///\n\r\n///",
        "foo/bar/baz///\n",
        "HELLOworld HelloWorld helloWORLD",
        "我非常渴望与人工智能一起工作",
        "请考试我的软件！12345",
        "நடிகர் சூர்யா",
        " Ġ除",
        "مرحبا بالعالم 123",
        "שלום עולם",
        "Привет мир! Γειά σου κόσμε!",
        "👍",
        "👍👩‍👩‍👧‍👦🇺🇸🏳️‍🌈",
        "Cafe\u0301 na\u00efve \u01c5abc \u01c5ABC \u02b0abc",
        # Unicode 16.0 codepoints
        "\U00010D40\U00010D50 \U0001CC00 \U0001E5D0",
        # Surrogate pairs and lone surrogates
        "\ud83d\udc4d",
        "\ud83d",
        "a\udc00b",
        # Special token collisions & adjacencies
        "<|endoftext|>",
        "a<|endoftext|>b",
        "<|endoftext|><|endofprompt|>",
        "<|endoftex <|endoftext|> <|fim_prefix|> mid <|fim_middle|> suf <|fim_suffix|>",
        "<|startoftext|><|channel|>analysis<|message|>hi<|call|><|reserved_200500|><|return|>",
        # Large / repetitive
        "x" * 100_000,
        "a b c\n" * 10_000,
        "0" * 20_000,
        "<|endoftext|>hello " * 200,
    ]

    unstable_texts = [
        "hello fanta",
        "hello world",
        "today\n ",
        "today\n  ",
        "a\n\n",
        "   ",
        "caf",
        "我非常",
        "hello <|endoftext|>",
        "123",
        "",
        " \x85",
    ]

    rng = random.Random(20261224)
    hostile_bytes = [
        b"",
        b"\x80",
        b"\x80" * 12,
        b"\xff" * 17,
        b" \xec\x8b\xa4\xed",
        b"hello\xc0\xafworld",
        b"a\xed\xa0\x80b",
        b"valid prefix \xf0\x9f\x91",
        b"valid prefix \xe2\x82",
        b"valid prefix \xc2",
        bytes([i for i in range(256)]),
    ] + [bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 200))) for _ in range(40)]

    for name in all_encodings:
        enc = tiktoken.get_encoding(name)
        e_res = {}
        e_res["encode_ordinary"] = [enc.encode_ordinary(s) for s in hostile_texts]
        e_res["encode_all_special"] = [enc.encode(s, allowed_special="all") for s in hostile_texts]
        e_res["encode_no_special"] = [enc.encode(s, disallowed_special=()) for s in hostile_texts]

        # Partial allowed_special
        first_spec = sorted(enc.special_tokens_set)[:2]
        e_res["encode_partial_special"] = [
            enc.encode(s, allowed_special=set(first_spec), disallowed_special=())
            for s in hostile_texts[:45]
        ]

        # Numpy zero-copy buffer parity
        np_arr = enc.encode_to_numpy("hello world <|endoftext|> 12345", allowed_special="all")
        e_res["numpy"] = {
            "dtype": str(np_arr.dtype),
            "readonly": not np_arr.flags.writeable,
            "values": np_arr.tolist(),
        }

        # Unstable token parity (exact stable tokens + sorted completion tuples)
        u_out = []
        for s in unstable_texts:
            toks, comps = enc.encode_with_unstable(s, allowed_special="all")
            u_out.append([toks, sorted(comps)])
        e_res["unstable"] = u_out

        # Raw bytes parity
        e_res["encode_bytes"] = [enc._encode_bytes(b) for b in hostile_bytes]
        e_res["decode_bytes_roundtrip"] = [
            base64.b64encode(enc.decode_bytes(toks)).decode("ascii")
            for toks in e_res["encode_bytes"]
        ]

        # decode_with_offsets parity
        offsets_out = []
        for s in ["hello world", "hello world<|endoftext|> green cow", "我非常渴望与人工智能一起工作", "நடிகர் சூர்யா", " Ġ除"]:
            toks = enc.encode(s, allowed_special="all")
            txt, offs = enc.decode_with_offsets(toks)
            offsets_out.append([txt, offs])
        e_res["offsets"] = offsets_out

        # Single token + token_byte_values sample / hash
        import hashlib
        tbv = enc.token_byte_values()
        h = hashlib.sha256()
        for b in tbv:
            h.update(len(b).to_bytes(4, "little"))
            h.update(b)
        e_res["token_byte_values_len"] = len(tbv)
        e_res["token_byte_values_sha256"] = h.hexdigest()

        # Multi-threaded batch stress
        batch = hostile_texts[:42] * 3
        b1 = enc.encode_batch(batch, num_threads=1, allowed_special="all")
        b8 = enc.encode_batch(batch, num_threads=8, allowed_special="all")
        b16 = enc.encode_ordinary_batch(batch, num_threads=16)
        assert b1 == b8, f"batch thread mismatch for {name}"
        e_res["batch_sha256"] = hashlib.sha256(json.dumps([b8, b16]).encode()).hexdigest()

        out[name] = e_res

    # Error parity (fail-closed)
    errs = {}
    cl = tiktoken.get_encoding("cl100k_base")
    for label, fn in [
        ("disallowed_special", lambda: cl.encode("<|endoftext|>")),
        ("bad_decode_bytes", lambda: cl.decode_bytes([999_999_999])),
        ("bad_decode_single", lambda: cl.decode_single_token_bytes(999_999_999)),
        ("bad_encode_single", lambda: cl.encode_single_token(b"__not_a_token__")),
        ("bad_regex", lambda: tiktoken.Encoding(
            name="bad",
            pat_str="[unclosed",
            mergeable_ranks={bytes([b]): b for b in range(256)},
            special_tokens={},
        )),
    ]:
        try:
            fn()
            errs[label] = "NO_ERROR"
        except Exception as exc:
            errs[label] = type(exc).__name__
    out["errors"] = errs

    # Custom encodings: custom PCRE, overlapping special tokens, sparse ranks
    custom = {}
    base_ranks = {bytes([b]): b for b in range(256)}
    base_ranks[b"ab"] = 256
    base_ranks[b"bc"] = 257

    enc_pcre = tiktoken.Encoding(
        name="custom_pcre",
        pat_str=r"(?<=a)b|[a-z]+|.",
        mergeable_ranks=base_ranks,
        special_tokens={"<|alpha|>": 300, "<|beta|>": 301},
    )
    custom["pcre_ordinary"] = enc_pcre.encode_ordinary("abac babc 123")
    custom["pcre_special_all"] = enc_pcre.encode("x<|alpha|>y<|beta|>z", allowed_special="all")
    custom["pcre_special_partial"] = enc_pcre.encode(
        "x<|alpha|>y<|beta|>z", allowed_special={"<|beta|>"}, disallowed_special=()
    )

    sparse_ranks = {bytes([b]): b + 5_000_000 for b in range(256)}
    sparse_ranks[b"hi"] = 5_000_256
    enc_sparse = tiktoken.Encoding(
        name="custom_sparse",
        pat_str=r"\w+|.",
        mergeable_ranks=sparse_ranks,
        special_tokens={"<|s|>": 6_000_000},
    )
    toks_sp = enc_sparse.encode("hi <|s|>!", allowed_special="all")
    custom["sparse_encode"] = toks_sp
    custom["sparse_decode"] = base64.b64encode(enc_sparse.decode_bytes(toks_sp)).decode("ascii")
    out["custom"] = custom

    sys.stdout.write(json.dumps(out, sort_keys=True))

run_suite()
'''


def run_worker(python_bin: str, cwd: str) -> dict[str, Any]:
    proc = subprocess.run(
        [python_bin, "-c", WORKER_CODE],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed ({python_bin}, rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def diff_values(path: str, rust_val: Any, blood_val: Any, diffs: list[str]) -> None:
    if type(rust_val) is not type(blood_val):
        diffs.append(f"{path}: type mismatch rust={type(rust_val).__name__} blood={type(blood_val).__name__}")
        return
    if isinstance(rust_val, dict):
        keys = sorted(set(rust_val.keys()) | set(blood_val.keys()))
        for k in keys:
            if k not in rust_val:
                diffs.append(f"{path}.{k}: extra key in blood")
            elif k not in blood_val:
                diffs.append(f"{path}.{k}: missing key in blood")
            else:
                diff_values(f"{path}.{k}", rust_val[k], blood_val[k], diffs)
    elif isinstance(rust_val, list):
        if len(rust_val) != len(blood_val):
            diffs.append(f"{path}: list len rust={len(rust_val)} blood={len(blood_val)}")
            return
        for i, (rv, bv) in enumerate(zip(rust_val, blood_val)):
            if rv != bv:
                diff_values(f"{path}[{i}]", rv, bv, diffs)
    else:
        if rust_val != blood_val:
            diffs.append(f"{path}: rust={rust_val!r} != blood={blood_val!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Differential conformance: Blood tiktoken vs Rust oracle")
    parser.add_argument("--rust-python", required=True, help="Python executable with upstream Rust tiktoken")
    parser.add_argument("--blood-python", required=True, help="Python executable with Blood tiktoken")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print("Running upstream Rust oracle...")
    rust_res = run_worker(args.rust_python, cwd="/tmp")
    print("Running Blood tiktoken...")
    blood_res = run_worker(args.blood_python, cwd=repo_root)

    diffs: list[str] = []
    diff_values("root", rust_res, blood_res, diffs)

    if diffs:
        print(f"FAIL: {len(diffs)} differential mismatch(es):")
        for d in diffs[:30]:
            print(f"  - {d}")
        return 1

    enc_count = len([k for k in rust_res if k not in ("errors", "custom")])
    print(
        f"PASS: 0 mismatches across {enc_count} encodings, hostile UTF-8/bytes/unstable/numpy/batch, "
        f"custom PCRE/overlap/sparse encodings, and {len(rust_res['errors'])} fail-closed error contracts."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
