# AMD GPUs (ROCm)

The ROCm build is published on [GitHub Releases](https://github.com/meta-models/muse-inference/releases) only, as the `+rocm10.0` wheel (`muse_inference-<version>+rocm10.0-py3-none-manylinux_2_34_x86_64.whl`). It needs x86-64 Linux with glibc 2.34+, the AMD GPU driver, and the ROCm 10.0 runtime. It has been run on the AMD Instinct MI300X (gfx942); it also carries untested GPU code for gfx908, gfx90a, gfx950, gfx1010–gfx1012, gfx1030–gfx1036, gfx1100–gfx1103, gfx1150–gfx1152, gfx1200 and gfx1201.

## Install

If you created the environment with `uv venv`, use `uv pip install --python .venv/bin/python` instead of `python -m pip install` in the commands below.

Install the ROCm 10.0 runtime into the same Python environment, from AMD's package index only (these packages have no other dependencies). The device package, `rocm-sdk-device-<arch>`, carries the rocBLAS and hipBLASLt GPU kernels for one GPU architecture (about 1.6 GB for gfx942), so install the one for your GPU. For an MI300X or MI325X that is gfx942:

```sh
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  rocm-sdk-core==10.0.0 rocm-sdk-libraries==10.0.0 rocm-sdk-device-gfx942==10.0.0
```

For an MI350X or MI355X, use `rocm-sdk-device-gfx950==10.0.0` instead; for a Radeon RX 7900 XTX, `rocm-sdk-device-gfx1100==10.0.0`. To find your GPU's architecture, run the following and install a device package for each architecture it prints:

```sh
for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do awk '$1 == "gfx_target_version" && $2 { printf "gfx%d%x%x\n", int($2 / 10000), int($2 / 100) % 100, $2 % 100 }' "$f" 2>/dev/null; done | sort -u
```

Or use a system-wide ROCm 10.0 installation instead. Then download the `+rocm10.0` wheel from [GitHub Releases](https://github.com/meta-models/muse-inference/releases) and install it into the same environment; pip fetches its Python dependencies from PyPI:

```sh
python -m pip install ./muse_inference-*+rocm10.0-*.whl
```

Upgrade the same way, from GitHub Releases: `python -m pip install -U muse-inference` would replace the ROCm build with the next PyPI wheel.

The ROCm build serves `.ptn` models, and the bundled catalog lists none yet, so serve a local `.ptn` export by its path; a DFlash draft (`dflash.ptn` or `dflash2.ptn`) next to it turns on speculative decoding:

```sh
muse-inference serve --model /path/to/model.ptn
```

## How serve finds the runtime and chooses the device

`muse-inference serve` looks for the ROCm runtime in this order and puts the first complete match first on the worker's library path, printing `ROCm runtime: …`, unless it already leads the path (elsewhere on the path, it moves to the front):

1. AMD's ROCm runtime packages installed for the same Python (the user site included).
2. `$ROCM_PATH/lib`.
3. `/opt/rocm/lib`.

Only a runtime of the worker's ROCm release (10) that provides every library it links (`libamdhip64.so.7`, `libhipblas.so.3`, `librocblas.so.5`) is used. The release comes from the version of AMD's runtime packages, or for a system ROCm from its `include/rocm-core/rocm_version.h`, else its `.info/version`. A ROCm 6 or 7 installation, one that does not state its version, or one missing a library is ignored. `--native-device auto` (the default) uses the GPU when one is available and the CPU otherwise; `--native-device cpu` always uses the CPU.

rocBLAS reads its GPU kernels from `ROCBLAS_TENSILE_LIBPATH` when that is set, and otherwise from the device packages beside AMD's runtime packages. If the ROCm runtime cannot be loaded, or that kernel directory has no kernels for one of your GPUs, `--native-device auto` serves on the CPU and prints one line saying why, naming any package to install; `--native-device gpu` stops with that reason instead.

## Building from source

Set `MUSE_INFERENCE_NATIVE_BACKEND=rocm`, `ROCM_PATH` to ROCm 10.0 (a system installation or AMD's `rocm-sdk-devel` package), `MUSE_INFERENCE_LIBZIP_DIR` to the CMake package of a static libzip, and `MUSE_INFERENCE_LIBZIP_LICENSE` and `MUSE_INFERENCE_ZLIB_LICENSE` to their license files. If the system assembler predates AVX-VNNI, also set `MUSE_INFERENCE_HOST_COMPILER=rocm-clang`. Then follow the source install in the [README](../README.md).
