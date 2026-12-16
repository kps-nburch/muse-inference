# muse-inference

Run Meta's Muse models on your own machine. No API key needed. Starts with [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/).

`muse-inference` runs locally on Apple silicon (Metal), NVIDIA GPUs on Linux (CUDA), and AMD GPUs on Linux (ROCm 10.0). It requires Python 3.11 or newer.

## Quickstart

[Mac (Apple silicon)](#mac-apple-silicon) · [NVIDIA CUDA](#nvidia-cuda) · [AMD ROCm](#amd-gpus-rocm)

### Mac (Apple silicon)

The prebuilt wheel runs on macOS 26.2 or newer. You don’t need Xcode to install it.

**1. Activate a virtual environment.** [Install uv](https://docs.astral.sh/uv/getting-started/installation/) if you don’t have it. If you already have a virtual environment for `muse-inference`, activate it; otherwise run:

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
```

**2. Install `muse-inference`.** During testing, download the wheel ending in `macosx_26_0_arm64.whl` from [GitHub Releases](https://github.com/meta-models/muse-inference/releases) into an empty folder. In the same terminal, change to that folder and run:

```sh
uv pip install ./muse_inference-*.whl
```

**3. Start serving.** In the same environment:

```sh
muse-inference pull glimmer
muse-inference serve
```

The server listens at `http://127.0.0.1:8000`. Press **Ctrl+C** to stop it.

### NVIDIA CUDA

On x86-64 Linux with glibc 2.34+ and a CUDA 13.2-compatible NVIDIA driver, follow the same three steps as on Mac. For Step 2, use the [Linux CUDA wheel](docs/github-wheels.md#install), not the macOS wheel or the `+rocm` build. RC3 did not ship a CUDA wheel; [RC2 includes one](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc2).

<a id="amd-gpus-rocm"></a>

### AMD ROCm

Follow the [ROCm install guide](docs/rocm.md#install) instead of the Mac or CUDA quickstart. It covers the GitHub-only `+rocm10.0` wheel, the AMD runtime for your GPU, and how to serve a local `.ptn` model instead of using `pull glimmer`.

<details>
<summary>Install from source</summary>

On macOS, set up Xcode with the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

For CUDA on Linux, install Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime. For ROCm, follow the [ROCm source-build instructions](docs/rocm.md#building-from-source).

From the repository root, install the package and build the native worker. Source builds need Git read access to the pinned private ExecuTorch fork, the `third-party/executorch` submodule, through the SSH remote in `.gitmodules`. If you already initialized the old submodule, first save any local ExecuTorch edits, then run `git submodule sync -- third-party/executorch` and `git submodule update --init -- third-party/executorch`. Installing a prebuilt wheel does not require access to the fork.

With your virtual environment active, run:

```sh
uv pip install -e .
```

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
