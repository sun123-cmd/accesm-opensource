# Third-Party Notices

AccESM includes a modified copy of Meta's `fair-esm` package under `esm/`.
That code is licensed under the MIT license retained in `esm/LICENSE`.

The native extensions are built against PyTorch's C++ extension API. PyTorch is
not vendored in this repository and must be installed separately under its own
license terms.

Optional benchmark scripts can use ONNX Runtime, vLLM, numactl, Intel oneAPI,
and OpenMP runtimes. Those projects are not bundled here.

Pretrained ESM model weights are not redistributed in this repository. Loading
weights through `esm.pretrained` downloads or reads them according to the
upstream ESM mechanisms and model license terms.
