import os
from setuptools import setup
from torch.utils.cpp_extension import CppExtension, BuildExtension

# Detect Intel compiler
ICX_AVAILABLE = os.system("which icpx > /dev/null 2>&1") == 0

if ICX_AVAILABLE:
    os.environ["CXX"] = "icpx"
    extra_compile_args = [
        "-std=c++17",
        "-O3",
        "-march=icelake-server",
        "-qopt-zmm-usage=high",
        "-mprefer-vector-width=512",
        "-ffast-math",
        "-ffp-contract=fast",
        "-funroll-loops",
        "-qopt-prefetch=0",
        "-falign-functions=64",
        "-falign-loops=32",
        "-fopenmp",
        "-DNDEBUG",
    ]
    extra_link_args = ["-fopenmp"]
else:
    extra_compile_args = [
        "-std=c++17",
        "-O3",
        "-march=icelake-server",
        "-mprefer-vector-width=512",
        # Use -fno-math-errno + -ffp-contract=fast instead of full -ffast-math.
        # -ffast-math implies -freciprocal-math, which the compiler uses to
        # replace `1/x` with the ~11-bit accurate rcp14 approximation —
        # that produces softmax errors of ~1e-2, far outside our FP32-exact
        # target of ~2e-6. The FMA contraction we still want; the reciprocal
        # swap we do not.
        "-fno-math-errno",
        "-fno-signed-zeros",
        "-fno-trapping-math",
        "-ffp-contract=fast",
        "-funroll-loops",
        "-falign-functions=64",
        "-falign-loops=32",
        "-fopenmp",
        "-DNDEBUG",
    ]
    extra_link_args = ["-fopenmp"]

setup(
    name="accesm_ops",
    version="0.1.0",
    description="AccESM: AVX-512 Fused Attention for ESM-2 on Ice Lake-SP",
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
)
