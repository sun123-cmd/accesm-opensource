# AccESM

AccESM is a CPU inference prototype for ESM-2 mean pooled protein embeddings.
It adds AVX-512 native kernels, CPU fast paths in a fork of `fair-esm`, and a
packed runtime that reduces padding work for mixed-length online batches.

This repository is a code release, not a weight release. It does not include
pretrained ESM checkpoints, generated benchmark results, local virtual
environments, or paper build artifacts.

## What Is Included

- `accesm/`: small public Python wrapper for optimized pooled embeddings.
- `src/`: native AVX-512 extension registered as `accesm_ops`.
- `esm/`: modified `fair-esm` package with CPU fast paths and packed runtime.
- `esm/scripts/`: correctness and benchmark scripts that are portable across
  machines with the required dependencies installed.

## Requirements

- Python 3.9 or newer.
- PyTorch with CPU support.
- A C++17 compiler that can build PyTorch extensions.
- AVX-512 capable x86 CPU for the native AccESM kernels. The Python fallback
  paths remain useful for correctness checks, but the speedups target Ice
  Lake-class server CPUs.
- Optional: Intel oneAPI `icpx`, `numactl`, ONNX Runtime, or vLLM for selected
  benchmark scripts.

## Install

Install the modified ESM package first, then the AccESM native extension and
wrapper:

```bash
# Install PyTorch for your platform first.
python3 -m pip install -U pip
python3 -m pip install -e ./esm
python3 -m pip install -e .
```

By default the native extension targets Ice Lake server CPUs. Override that at
build time when needed:

```bash
ACCESM_NATIVE_ARCH=native python3 -m pip install -e .
```

## Quick Start

```python
from accesm import AccESMRuntime, RuntimeConfig

records = [
    ("protein_a", "MKTAYIAKQRQISFVKSHFSRQ"),
    ("protein_b", "GILGFVFTLTVPSER"),
]

runtime = AccESMRuntime.from_pretrained(
    config=RuntimeConfig(batch_size=8, scheduler="windowed", threads=20)
)
embeddings = runtime.embed(records)
print(embeddings.shape)
```

The public wrapper returns embeddings in input order. `scheduler="arrival"`
keeps arrival order batching, `scheduler="sorted"` gives an end-to-end sorted
baseline, and `scheduler="windowed"` keeps a bounded window while grouping
similar sequence lengths.

## Lower-Level Packed Path

The packed runtime is also available directly for experiments:

```python
import esm
from esm.packed_runtime import (
    enable_segment_reset_rope,
    pack_token_batch,
    packed_mean_representations,
)

model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model = esm.optimize_for_cpu_inference(
    model,
    esm.CPUInferenceConfig(
        fastpath=True,
        threads=20,
        interop_threads=1,
        prewarm_seq_lens=(),
        batch_size=8,
    ),
)
enable_segment_reset_rope(model)

batch_converter = alphabet.get_batch_converter()
_, _, tokens = batch_converter([("protein_a", "MKTAYIAKQRQISFVKSHFSRQ")])
packed = pack_token_batch(tokens, model.padding_idx)
embeddings = packed_mean_representations(model, packed)
```

## Checks

These commands are a good smoke test after installation:

```bash
PYTHONPATH=.:./esm pytest esm/tests/test_cpu_fastpath.py
PYTHONPATH=.:./esm python3 esm/scripts/check_packed_correctness.py \
  --model esm2_t6_8M_UR50D \
  --input esm/examples/data/few_proteins.fasta \
  --batch-size 4 \
  --max-batches 1
```

## Benchmarks

Single-socket packed runtime example:

```bash
PYTHONPATH=.:./esm python3 esm/scripts/benchmark_windowed_packed.py \
  --model esm2_t33_650M_UR50D \
  --input esm/examples/data/some_proteins.fasta \
  --mode packed \
  --scheduler windowed \
  --batch-size 8 \
  --threads 20
```

Dual-socket runs require `numactl`:

```bash
PYTHONPATH=.:./esm python3 esm/scripts/benchmark_windowed_packed_dual.py \
  --input esm/examples/data/some_proteins.fasta \
  --nodes 0 1
```

## Current Limitations

- The optimized native kernels target CPU FP32 ESM-2 pooled embeddings.
- The packed runtime is an explicit API path; ordinary padded ESM forward calls
  remain available through the modified `esm` package.
- Contact prediction, inverse folding, and ESMFold are inherited from
  `fair-esm` and are not the focus of AccESM acceleration.
- Thread counts and NUMA placement are hardware-sensitive. The defaults mirror
  the development server and should be re-tuned on new machines.

## License

AccESM code in this repository is released under the MIT license. The modified
`fair-esm` subtree retains its upstream MIT license in `esm/LICENSE`. See
`THIRD_PARTY_NOTICES.md` for dependency and model-weight notes.
