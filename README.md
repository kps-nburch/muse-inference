# muse-inference

Run Meta's Muse models on your own machine. No API key needed. Starts with [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/).

You need macOS on Apple silicon, or Linux with an NVIDIA GPU or an AMD GPU supported by ROCm 10.0. Python 3.11+.

## Quickstart

**Set up an environment** with [uv](https://docs.astral.sh/uv/getting-started/installation/) (skip if yours is already active):

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
```

<details>
<summary>CUDA prerequisites</summary>

Use x86-64 Linux with glibc 2.34 or newer and an NVIDIA driver that supports CUDA 13.2. Choose the `manylinux_2_34_x86_64` wheel without `+rocm` in its name.

</details>

<a id="amd-gpus-rocm"></a>

<details>
<summary>ROCm prerequisites</summary>

Use x86-64 Linux with glibc 2.34 or newer, an AMD GPU driver, and the ROCm 10.0 runtime. Choose the `+rocm10.0` wheel. See the [ROCm guide](docs/rocm.md#install) for the runtime packages for your GPU.

</details>

**Install and run.** From [GitHub Releases](https://github.com/meta-models/muse-inference/releases), download the wheel for your platform into an empty folder. In the same terminal, change to that folder.

```sh
uv pip install ./muse_inference-*.whl
muse-inference pull glimmer
muse-inference serve
```

The server listens at `http://127.0.0.1:8000`.

## Other setup options

<details>
<summary>Serve a local release-candidate model</summary>

For a local `.ptn` export, pass the model path directly:

```sh
muse-inference serve --model /path/to/model.ptn
```

For a `.pte` that needs a specific tokenizer, pass its folder as well:

```sh
muse-inference serve --model /path/to/rc.pte --tokenizer tokenizers/glimmer_1_5
```

Use an absolute folder path for a tokenizer outside the package. Relative tokenizer paths refer to bundled resources. The server renders with that folder’s chat template; the bundled `glimmer_1_0` keeps its original serving template for compatibility. With the 1.5 template, `reasoning_effort` accepts `low`, `medium`, `high`, and `xhigh` (default).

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
