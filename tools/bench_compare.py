#!/usr/bin/env python3
"""Reproducible side-by-side benchmark harness: Blood tiktoken vs upstream Rust tiktoken.

Measures:
- CoreBPE.__new__ / get_encoding cold init time
- Single-threaded encode_ordinary throughput (MB/s) on mixed prose, code, and Unicode
- Multi-threaded encode_ordinary_batch scaling (1, 4, 8 threads)
- encode(allowed_special="all") throughput on o200k_harmony (1,090 special tokens!)
- decode_bytes throughput
- Peak RSS (ru_maxrss)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from typing import Any

BENCH_WORKER = r'''
import json
import os
import resource
import sys
import time
import tiktoken

def build_corpus():
    prose = (
        "The quick brown fox jumps over the lazy dog. "
        "It's 2026, and we're benchmarking BPE tokenization across English prose, "
        "contractions, numbers like 1234567890, and punctuation!!!\n"
    ) * 400
    code = (
        "pub fn byte_pair_encode(piece: [u8], vocab: Vocab) -> Vec<u32> {\n"
        "    let mut i: u64 = 0;\n"
        "    while i < piece.len() { i += 1; }\n"
        "    return out;\n"
        "}\n"
    ) * 350
    unicode_mix = (
        "我非常渴望与人工智能一起工作。请考试我的软件！12345 "
        "நடிகர் சூர்யா مرحبا بالعالم Привет мир 👍👩‍👩‍👧‍👦\n"
    ) * 200
    return prose + code + unicode_mix

def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]

def bench():
    res = {}
    corpus = build_corpus()
    corpus_bytes = len(corpus.encode("utf-8"))
    docs = [corpus] * 16
    batch_bytes = corpus_bytes * len(docs)

    # 1. Cold init times (fresh CoreBPE construction from cached vocab)
    init_ms = {}
    for name in ("r50k_base", "cl100k_base", "o200k_base", "o200k_harmony"):
        enc = tiktoken.get_encoding(name)
        ranks = enc._mergeable_ranks
        specials = enc._special_tokens
        pat = enc._pat_str
        times = []
        for _ in range(3):
            t0 = time.perf_counter_ns()
            _ = tiktoken.Encoding(name=name, pat_str=pat, mergeable_ranks=ranks, special_tokens=specials)
            t1 = time.perf_counter_ns()
            times.append((t1 - t0) / 1e6)
        init_ms[name] = round(median(times), 2)
    res["init_ms"] = init_ms

    # 2. Single-threaded encode_ordinary throughput (MB/s)
    st_mbs = {}
    decode_mbs = {}
    for name in ("r50k_base", "cl100k_base", "o200k_base"):
        enc = tiktoken.get_encoding(name)
        toks = enc.encode_ordinary(corpus)  # warmup
        times = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            _ = enc.encode_ordinary(corpus)
            t1 = time.perf_counter_ns()
            times.append(t1 - t0)
        st_mbs[name] = round(corpus_bytes / median(times) * 1e9 / 1e6, 2)

        dtimes = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            _ = enc.decode_bytes(toks)
            t1 = time.perf_counter_ns()
            dtimes.append(t1 - t0)
        decode_mbs[name] = round(corpus_bytes / median(dtimes) * 1e9 / 1e6, 2)
    res["single_thread_encode_mb_s"] = st_mbs
    res["single_thread_decode_mb_s"] = decode_mbs

    # 3. Special-token scan throughput on o200k_harmony (1,090 special tokens!)
    harm = tiktoken.get_encoding("o200k_harmony")
    harm_text = corpus + "<|endoftext|><|channel|>analysis<|message|>hello<|call|>"
    harm_bytes = len(harm_text.encode("utf-8"))
    harm.encode(harm_text, allowed_special="all")
    htimes = []
    for _ in range(7):
        t0 = time.perf_counter_ns()
        _ = harm.encode(harm_text, allowed_special="all")
        t1 = time.perf_counter_ns()
        htimes.append(t1 - t0)
    res["o200k_harmony_special_encode_mb_s"] = round(harm_bytes / median(htimes) * 1e9 / 1e6, 2)

    # 4. Multi-threaded batch scaling (cl100k_base & o200k_base)
    mt = {}
    for name in ("cl100k_base", "o200k_base"):
        enc = tiktoken.get_encoding(name)
        enc.encode_ordinary_batch(docs[:2], num_threads=2)
        mt[name] = {}
        for nt in (1, 4, 8):
            times = []
            for _ in range(5):
                t0 = time.perf_counter_ns()
                _ = enc.encode_ordinary_batch(docs, num_threads=nt)
                t1 = time.perf_counter_ns()
                times.append(t1 - t0)
            mt[name][str(nt)] = round(batch_bytes / median(times) * 1e9 / 1e6, 2)
    res["batch_mb_s"] = mt

    # 5. Peak RSS (macOS ru_maxrss is bytes, Linux is KiB)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        rss_mb = rss / (1024 * 1024)
    else:
        rss_mb = rss / 1024
    res["peak_rss_mb"] = round(rss_mb, 1)
    res["corpus_bytes"] = corpus_bytes
    res["batch_bytes"] = batch_bytes

    sys.stdout.write(json.dumps(res, sort_keys=True))

bench()
'''


def run_bench(python_bin: str, cwd: str) -> dict[str, Any]:
    proc = subprocess.run(
        [python_bin, "-c", BENCH_WORKER],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Blood tiktoken vs upstream Rust tiktoken")
    parser.add_argument("--rust-python", required=True)
    parser.add_argument("--blood-python", required=True)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rust = run_bench(args.rust_python, cwd="/tmp")
    blood = run_bench(args.blood_python, cwd=repo_root)

    summary = {
        "machine": f"{platform.system()} {platform.machine()} ({platform.release()})",
        "python": platform.python_version(),
        "rust": rust,
        "blood": blood,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)

    print(f"Machine: {summary['machine']} | Python: {summary['python']} | Corpus: {rust['corpus_bytes']:,} B")
    print("\n=== CoreBPE Init Time (ms, lower is better) ===")
    for k in rust["init_ms"]:
        r, b = rust["init_ms"][k], blood["init_ms"][k]
        print(f"  {k:15s}  Rust: {r:7.2f} ms | Blood: {b:7.2f} ms | ratio: {r / b:.2f}x faster")

    print("\n=== Single-Thread encode_ordinary (MB/s, higher is better) ===")
    for k in rust["single_thread_encode_mb_s"]:
        r, b = rust["single_thread_encode_mb_s"][k], blood["single_thread_encode_mb_s"][k]
        print(f"  {k:15s}  Rust: {r:7.2f} MB/s | Blood: {b:7.2f} MB/s | ratio: {b / r:.2f}x")

    print("\n=== o200k_harmony encode(allowed_special='all') (MB/s, higher is better) ===")
    r, b = rust["o200k_harmony_special_encode_mb_s"], blood["o200k_harmony_special_encode_mb_s"]
    print(f"  {'o200k_harmony':15s}  Rust: {r:7.2f} MB/s | Blood: {b:7.2f} MB/s | ratio: {b / r:.2f}x")

    print("\n=== Single-Thread decode_bytes (MB/s, higher is better) ===")
    for k in rust["single_thread_decode_mb_s"]:
        r, b = rust["single_thread_decode_mb_s"][k], blood["single_thread_decode_mb_s"][k]
        print(f"  {k:15s}  Rust: {r:7.2f} MB/s | Blood: {b:7.2f} MB/s | ratio: {b / r:.2f}x")

    print("\n=== Multi-Thread encode_ordinary_batch (MB/s, higher is better) ===")
    for name in rust["batch_mb_s"]:
        for nt in ("1", "4", "8"):
            r, b = rust["batch_mb_s"][name][nt], blood["batch_mb_s"][name][nt]
            print(f"  {name:11s} {nt}T   Rust: {r:7.2f} MB/s | Blood: {b:7.2f} MB/s | ratio: {b / r:.2f}x")

    print("\n=== Peak RSS (MB, lower is better) ===")
    print(f"  Rust: {rust['peak_rss_mb']} MB | Blood: {blood['peak_rss_mb']} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
