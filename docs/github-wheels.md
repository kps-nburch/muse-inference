# Installing a GitHub release wheel

Use this guide to test a release candidate or install a specific wheel. For AMD GPUs, use the [ROCm guide](rocm.md#install) instead; its runtime and model setup are different.

## Install

Activate the Python 3.11+ environment where you want to run Muse (see [Quickstart](../README.md#quickstart) if you need to create one). On [GitHub Releases](https://github.com/meta-models/muse-inference/releases), choose the tag you want and download **one wheel** into an empty folder:

- **Apple silicon:** choose `macosx_26_0_arm64.whl` for macOS 26.2 or newer.
- **NVIDIA:** choose `manylinux_2_34_x86_64.whl` without `+rocm` for x86-64 Linux with glibc 2.34+ and a CUDA 13.2-compatible driver. RC3 has no CUDA wheel; for NVIDIA use [RC2](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc2).

In the **same terminal**, change to the folder containing the downloaded wheel. Run **one** of the following:

**uv:**

```sh
uv pip install --python "$VIRTUAL_ENV/bin/python" ./muse_inference-*.whl
```

**Conda:**

```sh
python -m pip install ./muse_inference-*.whl
```

Run `muse-inference --version` to check the install. If no wheel is found, check `pwd` and `ls *.whl`: there should be exactly one wheel in the current directory. You can now [start serving](../README.md#quickstart) or try a local export below.

## Test a local release-candidate model

For a Glimmer 1.5 `.pte`, select its tokenizer explicitly:

```sh
muse-inference serve --model /path/to/rc.pte --tokenizer tokenizers/glimmer_1_5
```

For an external tokenizer, pass an absolute folder path. Relative tokenizer paths resolve against the package resources. The server uses that tokenizer’s chat template; the bundled `glimmer_1_0` keeps its original template. The 1.5 template accepts `reasoning_effort` values `low`, `medium`, `high`, and `xhigh` (default).
