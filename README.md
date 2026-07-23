# AccESM

AccESM is a CPU inference tool for ESM-2 mean-pooled protein embeddings.
It adds AVX-512 native kernels, CPU fast paths in a fork of `fair-esm`, and a
packed runtime that reduces padding work for mixed-length online batches.

## What Is Included

| Path | Description |
| --- | --- |
| `accesm/` | Public Python wrapper for optimized pooled embeddings. |
| `src/` | Native AVX-512 extension registered as `accesm_ops`. |
| `esm/` | Modified `fair-esm` package with CPU fast paths and a packed runtime. |
| `esm/scripts/` | Portable correctness and benchmark scripts. |

## Requirements

- Python 3.9 or newer.
- PyTorch with CPU support.
- A C++17 compiler that can build PyTorch extensions.
- AVX-512 capable x86 CPU for the native AccESM kernels. The Python fallback
  paths remain useful for correctness checks, but the speedups target Ice
  Lake-class server CPUs.
- Optional: Intel oneAPI `icpx`, `numactl`, ONNX Runtime, or vLLM for selected
  benchmark scripts.

## Installation

```bash
git clone https://github.com/sun123-cmd/AccESM.git
cd AccESM
conda create -n accesm-repro python=3.11
conda activate accesm-repro

python -m pip install -U pip setuptools wheel
python -m pip install numpy pytest
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ./esm
ACCESM_NATIVE_ARCH=icelake-server python -m pip install --no-build-isolation -e .

export PYTHONPATH="$PWD/esm:$PWD"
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

Dual-socket runs require `numactl` and two NUMA nodes. Check with:

```bash
numactl -H
```

Then run, for example

```bash
PYTHONPATH=.:./esm python3 esm/scripts/benchmark_windowed_packed_dual.py \
  --input esm/examples/data/some_proteins.fasta \
  --nodes 0 1
```

## Citation

If you use AccESM in your research, please cite the
[ICPP '26 paper](https://doi.org/10.1145/3832810.3832854):

```bibtex
@inproceedings{sun2026accesm,
  author    = {Sun, Wenhao and Cui, Panpan and Liu, Yiqi and Wang, Wanyu},
  title     = {{AccESM}: Packed-Total Exact Inference for {CPU ESM2} Embedding},
  booktitle = {Proceedings of the 55th International Conference on Parallel Processing},
  series    = {ICPP '26},
  year      = {2026},
  month     = sep,
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {Singapore, Singapore},
  isbn      = {979-8-4007-2657-6},
  doi       = {10.1145/3832810.3832854},
  url       = {https://doi.org/10.1145/3832810.3832854},
  numpages  = {11}
}
```

## License

AccESM code in this repository is released under the MIT license. The modified
`fair-esm` subtree retains its upstream MIT license in `esm/LICENSE`. See
`THIRD_PARTY_NOTICES.md` for dependency and model-weight notes.
