import os
import shutil
from pathlib import Path

from setuptools import find_packages, setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

ROOT = Path(__file__).resolve().parent
ARCH = os.environ.get("ACCESM_NATIVE_ARCH", "icelake-server")

requested_cxx = os.environ.get("CXX", "")
requested_cxx_name = Path(requested_cxx).name if requested_cxx else ""
icx_requested = requested_cxx_name in {"icx", "icpx"}
icx_available = shutil.which("icpx") is not None
use_icx = icx_requested or (not requested_cxx and icx_available)

if use_icx and not requested_cxx:
    os.environ["CXX"] = "icpx"

safe_fp_flags = [
    # Keep FMA contraction without enabling reciprocal approximations that can
    # move softmax results outside the FP32 tolerance used by correctness tests.
    "-fno-math-errno",
    "-fno-signed-zeros",
    "-fno-trapping-math",
    "-ffp-contract=fast",
]

extra_compile_args = [
    "-std=c++17",
    "-O3",
    f"-march={ARCH}",
    "-mprefer-vector-width=512",
    *safe_fp_flags,
    "-funroll-loops",
    "-falign-functions=64",
    "-falign-loops=32",
    "-fopenmp",
    "-DNDEBUG",
]
if use_icx:
    extra_compile_args.extend(["-qopt-zmm-usage=high", "-qopt-prefetch=0"])

extra_link_args = ["-fopenmp"]

long_description = (ROOT / "README.md").read_text(encoding="utf-8")

setup(
    name="accesm",
    version="0.1.0",
    description="AccESM CPU fast paths for ESM-2 pooled embeddings",
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="MIT",
    packages=find_packages(include=["accesm", "accesm.*"]),
    ext_modules=[
        CppExtension(
            name="accesm_ops",
            sources=["src/torch_bind.cpp"],
            include_dirs=["src"],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
    zip_safe=False,
)
