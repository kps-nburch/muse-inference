# muse-inference

Run Meta's Muse models on your own machine. No API key needed. Starts with [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/).

You need macOS on Apple silicon, or Linux with an NVIDIA GPU or an AMD GPU supported by ROCm 10.0. Python 3.11+.

## Quickstart

**1. Download the wheel for your machine** from [GitHub Releases](https://github.com/meta-models/muse-inference/releases). Put **only that wheel** in a new folder and open a terminal in it.

- **Apple silicon:** Choose the wheel ending in `macosx_26_0_arm64.whl` (macOS 26.2 or newer).
- **NVIDIA:** Choose `manylinux_2_34_x86_64.whl` **without** `+rocm` (x86-64 Linux, glibc 2.34+, CUDA 13.2-compatible driver). For the `0.1.0rc3` release, use the [RC2 CUDA wheel](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc2); RC3 did not ship one.
- **AMD:** Follow the [ROCm install guide](docs/rocm.md#install) instead. It covers the `+rocm10.0` wheel, GPU runtime and local `.ptn` model.

**2. Install with one of the following.** If you already have a Python 3.11+ environment for Muse, activate it and run just the install line for your tool.

**[uv](https://docs.astral.sh/uv/getting-started/installation/):**

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" ./muse_inference-*.whl
```

**Conda:**

```sh
conda create -y -n muse-inference python=3.12 pip
conda activate muse-inference
python -m pip install ./muse_inference-*.whl
```

**3. Start serving.** Stay in the same activated environment. You can check the install with `muse-inference --version` before downloading a model:

```sh
muse-inference pull glimmer
muse-inference serve
```

The server listens at `http://127.0.0.1:8000`. Press **Ctrl+C** to stop it. If the installer can’t find the wheel, run `pwd` and `ls *.whl`: you should be in the download folder with exactly one `.whl` file.

> **Temporary — remove before the Glimmer 1.5 release:** The example below is for testing local release candidates.

For a local release-candidate `.pte`, you can choose the tokenizer folder directly:

```sh
muse-inference serve --model /path/to/rc.pte --tokenizer tokenizers/glimmer_1_5
```

Use an absolute folder path for a tokenizer outside the package. Relative tokenizer paths refer to bundled resources. The server renders with that folder’s chat template; the bundled `glimmer_1_0` keeps its original serving template for compatibility. With the 1.5 template, `reasoning_effort` accepts `low`, `medium`, `high`, and `xhigh` (default).

<a id="amd-gpus-rocm"></a>

<details>
<summary>AMD GPUs (ROCm)</summary>

See the [ROCm guide](docs/rocm.md#install) to install or upgrade the GitHub-only wheel, select the runtime for your GPU, and serve a local `.ptn` model.

</details>

<details>
<summary>Install from source</summary>

CUDA builds on Linux require Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime. For a ROCm build, see [Building from source](docs/rocm.md#building-from-source).
On macOS, set up Xcode with the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

From the repository root, install the package and build the native worker. Source builds need Git read access to the pinned private ExecuTorch fork, the `third-party/executorch` submodule, through the SSH remote in `.gitmodules`. If you already initialized the old submodule, first save any local ExecuTorch edits, then run `git submodule sync -- third-party/executorch` and `git submodule update --init -- third-party/executorch`. Installing a prebuilt wheel does not require access to the fork.

With your uv or Conda environment active, run:

```sh
python install.py --editable
```

This builds into the environment of that `python`, using its pip if installed or `uv pip` for an unseeded uv environment.

</details>

## Use it

Pick one:

### 1. Coding agent

Install [Pi](https://github.com/earendil-works/pi),
[Oh My Pi](https://omp.sh), [Hermes Agent](https://hermes-agent.nousresearch.com/),
or [OpenCode](https://opencode.ai), then launch from your project directory:

```sh
muse-inference serve pi
```

Replace `pi` with `omp`, `hermes`, or `opencode` as needed.
Quitting the agent stops the server.

### 2. Chat in your browser

Install [Open WebUI](https://openwebui.com/) with [uv](https://docs.astral.sh/uv/getting-started/installation/), then launch it:

```sh
uv tool install --python 3.12 open-webui==0.13.3
muse-inference serve --launch open-webui
```

Opens `http://127.0.0.1:8080`. Chats stay on your machine.

<img src="img/open-webui-demo.png" alt="Chatting with Muse Glimmer in Open WebUI" width="600">

### 3. Python

```python
from muse_inference import Client

g = Client()
print(g.generate("Name a coffee shop on the moon."))
```

Chat:

```python
messages = [{"role": "user", "content": "Give a coffee shop on the moon a tagline."}]
print(g.chat(messages)["choices"][0]["message"]["content"])
```

With an image:

```python
print(g.generate("What's in this photo?", image="photo.jpg"))
```

### 4. HTTP API

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-30B",
    "messages": [{"role": "user", "content": "Say hello."}]
  }'
```

## Help

```sh
muse-inference pull --help
muse-inference serve --help
```

[default_config.toml](default_config.toml) documents the configuration settings.
