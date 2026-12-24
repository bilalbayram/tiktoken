# ⏳ tiktoken (Blood rewrite)

> **Fork note (`blood` branch):** This fork rewrites `tiktoken`'s `CoreBPE` engine from Rust/PyO3 to pure [Blood](https://github.com/anomalyco/blood) (`caps: []`, zero `unsafe`) with a thin CPython C-API shim (`c_ext/tiktoken_py.c`). Upstream `main` is preserved untouched for side-by-side verification and benchmarking.

### Why Blood?

- **DFA pre-tokenization (`core/patterns.blood`):** `const`-compiled Mealy-machine DFA scanners via Blood's `pkg/regex` (`r50k_base`, `cl100k_base`, `o200k_base`) replace `fancy-regex`, 128-slot `regex_tls`, and `unsafe` `ThreadId` transmutation, with runtime `Scanner` → PCRE fallback for custom patterns.
- **SIMD special-token search (`core/special.blood`):** `FastLitPair` / `Teddy` / `AhoCorasick` replaces giant `|` special-token regexes (`o200k_harmony`'s 1,090 reserved tokens).
- **Flat memory & lock-free concurrency (`core/vocab.blood`, `core/bpe.blood`, `cabi/bridge.blood`):** One contiguous byte-slab vocab, stack-allocated `[SmallPart; 101]` BPE merge, direct zero-copy `PyBytes` decoding, `Shared<CoreBPE>` lock-free reads, and `Py_MOD_GIL_NOT_USED` free-threaded Python support.
- **Zero-mismatch parity:** 0 diffs across all 1,112,064 Unicode scalars vs. upstream Rust `fancy-regex`, full `pytest tests` pass, `blood test --fuzz` clean, and 0 mismatches on `tools/diff_oracle.py` across all 7 OpenAI encodings.

### Benchmarks vs. Upstream Rust (`main`)

![Throughput comparison: blood tiktoken, tiktoken, and huggingface](perf.svg)

*`gpt2` batch throughput across 1–64 threads on Apple Silicon (8-core `Darwin arm64`, Python 3.14.10): `blood tiktoken` (`blood 0.0.22`) vs. upstream Rust `tiktoken` (`rustc 1.99.1`) vs. HuggingFace `GPT2TokenizerFast` (`tokenizers==0.23.3`, `transformers==5.27.1`).*

Detailed breakdown on a 158,950 B mixed prose/code/Unicode corpus via `tools/bench_compare.py`:

| Benchmark | Rust (`main`) | Blood (`blood`) | Speedup |
|---|---:|---:|---:|
| `r50k_base` encode (1T) | 18.80 MB/s | **69.28 MB/s** | **3.69×** |
| `cl100k_base` encode (1T) | 17.66 MB/s | **73.22 MB/s** | **4.15×** |
| `o200k_base` encode (1T) | 29.28 MB/s | **80.31 MB/s** | **2.74×** |
| `o200k_harmony` special encode (1,090 tokens) | 27.05 MB/s | **76.66 MB/s** | **2.83×** |
| `cl100k_base` / `o200k_base` decode (1T) | 252.89 / 308.62 MB/s | **589.07 / 710.52 MB/s** | **2.33× / 2.30×** |
| `cl100k_base` batch encode (4T / 8T) | 31.43 / 33.57 MB/s | **234.45 / 262.41 MB/s** | **7.46× / 7.82×** |
| `o200k_base` batch encode (4T / 8T) | 40.85 / 55.24 MB/s | **256.80 / 299.54 MB/s** | **6.29× / 5.42×** |
| Peak RSS | 302.0 MB | **184.0 MB** | **-39.1%** |

### Building & Verifying Locally

Targets **macOS arm64 (15.0+)** and **Linux x64/arm64** (set `BLOOD_CPU=generic` for portable Linux wheels). Requires the [`blood`](https://github.com/anomalyco/blood) toolchain on `PATH`:

```sh
pip install --no-build-isolation --no-deps -e .
sh tools/kaizen-check && sh tools/kaizen-check-test.sh
blood check && blood lint core cabi && blood test && blood test --fuzz 10s
pytest tests
```

See [AGENTS.md](AGENTS.md) for architecture/invariants and [PAIN.md](PAIN.md) for minimal `blood 0.0.22` compiler/stdlib friction repros encountered during the rewrite.

---

## Upstream tiktoken

tiktoken is a fast [BPE](https://en.wikipedia.org/wiki/Byte_pair_encoding) tokeniser for use with
OpenAI's models.

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
assert enc.decode(enc.encode("hello world")) == "hello world"

# To get the tokeniser corresponding to a specific model in the OpenAI API:
enc = tiktoken.encoding_for_model("gpt-4o")
```

The open source version of `tiktoken` can be installed from [PyPI](https://pypi.org/project/tiktoken):
```
pip install tiktoken
```

The tokeniser API is documented in `tiktoken/core.py`.

Example code using `tiktoken` can be found in the
[OpenAI Cookbook](https://github.com/openai/openai-cookbook/blob/main/examples/How_to_count_tokens_with_tiktoken.ipynb).


## Performance

See the `gpt2` throughput chart (`perf.svg`) and full multi-encoding benchmark table above.


## Getting help

Please post questions in the [issue tracker](https://github.com/openai/tiktoken/issues).

If you work at OpenAI, make sure to check the internal documentation or feel free to contact
@shantanu.

## What is BPE anyway?

Language models don't see text like you and I, instead they see a sequence of numbers (known as tokens).
Byte pair encoding (BPE) is a way of converting text into tokens. It has a couple desirable
properties:
1) It's reversible and lossless, so you can convert tokens back into the original text
2) It works on arbitrary text, even text that is not in the tokeniser's training data
3) It compresses the text: the token sequence is shorter than the bytes corresponding to the
   original text. On average, in practice, each token corresponds to about 4 bytes.
4) It attempts to let the model see common subwords. For instance, "ing" is a common subword in
   English, so BPE encodings will often split "encoding" into tokens like "encod" and "ing"
   (instead of e.g. "enc" and "oding"). Because the model will then see the "ing" token again and
   again in different contexts, it helps models generalise and better understand grammar.

`tiktoken` contains an educational submodule that is friendlier if you want to learn more about
the details of BPE, including code that helps visualise the BPE procedure:
```python
from tiktoken._educational import *

# Train a BPE tokeniser on a small amount of text
enc = train_simple_encoding()

# Visualise how the GPT-4 encoder encodes text
enc = SimpleBytePairEncoding.from_tiktoken("cl100k_base")
enc.encode("hello world aaaaaaaaaaaa")
```


## Extending tiktoken

You may wish to extend `tiktoken` to support new encodings. There are two ways to do this.


**Create your `Encoding` object exactly the way you want and simply pass it around.**

```python
cl100k_base = tiktoken.get_encoding("cl100k_base")

# In production, load the arguments directly instead of accessing private attributes
# See openai_public.py for examples of arguments for specific encodings
enc = tiktoken.Encoding(
    # If you're changing the set of special tokens, make sure to use a different name
    # It should be clear from the name what behaviour to expect.
    name="cl100k_im",
    pat_str=cl100k_base._pat_str,
    mergeable_ranks=cl100k_base._mergeable_ranks,
    special_tokens={
        **cl100k_base._special_tokens,
        "<|im_start|>": 100264,
        "<|im_end|>": 100265,
    }
)
```

**Use the `tiktoken_ext` plugin mechanism to register your `Encoding` objects with `tiktoken`.**

This is only useful if you need `tiktoken.get_encoding` to find your encoding, otherwise prefer
option 1.

To do this, you'll need to create a namespace package under `tiktoken_ext`.

Layout your project like this, making sure to omit the `tiktoken_ext/__init__.py` file:
```
my_tiktoken_extension
├── tiktoken_ext
│   └── my_encodings.py
└── setup.py
```

`my_encodings.py` should be a module that contains a variable named `ENCODING_CONSTRUCTORS`.
This is a dictionary from an encoding name to a function that takes no arguments and returns
arguments that can be passed to `tiktoken.Encoding` to construct that encoding. For an example, see
`tiktoken_ext/openai_public.py`. For precise details, see `tiktoken/registry.py`.

Your `setup.py` should look something like this:
```python
from setuptools import setup, find_namespace_packages

setup(
    name="my_tiktoken_extension",
    packages=find_namespace_packages(include=['tiktoken_ext*']),
    install_requires=["tiktoken"],
    ...
)
```

Then simply `pip install ./my_tiktoken_extension` and you should be able to use your
custom encodings! Make sure **not** to use an editable install.

