# AMD GPUs (ROCm)

The ROCm build is published on [GitHub Releases](https://github.com/meta-models/muse-inference/releases) only, as the `+rocm10.0` wheel (`muse_inference-<version>+rocm10.0-py3-none-manylinux_2_34_x86_64.whl`). It needs x86-64 Linux with glibc 2.34+, the AMD GPU driver, and the ROCm 10.0 runtime. It has been run on the AMD Instinct MI300X (gfx942); it also carries untested GPU code for gfx908, gfx90a, gfx950, gfx1010–gfx1012, gfx1030–gfx1036, gfx1100–gfx1103, gfx1150–gfx1152, gfx1200 and gfx1201.

## Install

You need the AMD driver and a local `.ptn` model; there is no ROCm model to `pull` from the bundled catalog yet. Download **one** `muse_inference` wheel with `+rocm10.0` in its name from [GitHub Releases](https://github.com/meta-models/muse-inference/releases) into an empty folder and open a terminal there.

If you already have a Python 3.11+ environment for Muse, activate it. Otherwise use **one** of these:

**uv:**

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
```

**Conda:**

```sh
conda create -y -n muse-inference python=3.12 pip
conda activate muse-inference
```

Run the rest of the commands from the download folder with that environment active.

### 1. Install the ROCm 10.0 runtime

**Already have system-wide ROCm 10.0?** Skip to [Install the Muse wheel](#2-install-the-muse-wheel).

Otherwise, use [AMD's wheel index](https://stable.repo.amd.com/rocm/whl-next/) to download the **10.0.0** wheels for `rocm-sdk-core`, `rocm-sdk-libraries`, and `rocm-sdk-device-<arch>` into the same folder. Choose wheels compatible with x86-64 Linux. The device wheel contains the rocBLAS and hipBLASLt kernels (about 1.6 GB for gfx942). Get one per GPU architecture: `gfx942` for MI300X/MI325X, `gfx950` for MI350X/MI355X, or `gfx1100` for Radeon RX 7900 XTX. If unsure, list your architectures on the Linux host:

```sh
awk '$1 == "gfx_target_version" && $2 != 0 {
  printf "gfx%d%x%x\n", int($2 / 10000), int($2 / 100) % 100, $2 % 100
}' /sys/class/kfd/kfd/topology/nodes/*/properties | sort -u
```

Use your approved download method, including any required proxy, TLS certificates and credentials. Verify the files came from the AMD index and check any digests it provides. Keep the original filenames. The commands below install those local runtime wheels without resolving dependencies or searching indexes. Setting `--index-url` alone would leave configured extra indexes in play.

**Activated uv environment:**

```sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-index --no-deps \
  ./rocm_sdk_core-*.whl ./rocm_sdk_libraries-*.whl ./rocm_sdk_device_*.whl
```

**Activated Conda environment:**

```sh
python -m pip install --no-index --no-deps \
  ./rocm_sdk_core-*.whl ./rocm_sdk_libraries-*.whl ./rocm_sdk_device_*.whl
```

### 2. Install the Muse wheel

Install the local GitHub wheel with the **same environment**. This step uses your normal package sources for its Python dependencies.

**Activated uv environment:**

```sh
uv pip install --python "$VIRTUAL_ENV/bin/python" ./muse_inference-*+rocm10.0-*.whl
```

**Activated Conda environment:**

```sh
python -m pip install ./muse_inference-*+rocm10.0-*.whl
```

To upgrade, download the newer `+rocm10.0` wheel from GitHub Releases into a fresh folder and repeat this step there. Do not upgrade `muse-inference` by name: PyPI does not publish the ROCm build.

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
