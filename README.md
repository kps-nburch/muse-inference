# muse-inference

Run Meta's Muse models on your own machine. No API key needed. Starts with [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/).

You need macOS 26.2 or newer on Apple silicon, or Linux with an NVIDIA GPU or an AMD GPU supported by ROCm 10.0. Python 3.11+.

## Quickstart

**Set up an environment** with [uv](https://docs.astral.sh/uv/getting-started/installation/) (skip if yours is already active):

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
```

<details>
<summary>CUDA prerequisites</summary>

Use x86-64 Linux with glibc 2.34 or newer and an NVIDIA driver that supports CUDA 13.2.

</details>

<a id="amd-gpus-rocm"></a>

<details>
<summary>ROCm prerequisites</summary>

Use x86-64 Linux with glibc 2.34 or newer, an AMD GPU driver, and the ROCm 10.0 runtime. Download the **10.0.0** wheels for `rocm-sdk-core`, `rocm-sdk-libraries`, and `rocm-sdk-device-<arch>` from [AMD’s wheel index](https://stable.repo.amd.com/rocm/whl-next/).

```sh
uv pip install --no-index --no-deps ./rocm_sdk_core-*.whl ./rocm_sdk_libraries-*.whl ./rocm_sdk_device_*.whl
```

See the [ROCm guide](docs/rocm.md#prerequisites) to find the right device package for your GPU.

</details>

**Mac or NVIDIA CUDA:** Install from PyPI in the active environment:

```sh
uv pip install muse-inference
```

**ROCm or a specific release:** Download the wheel from [GitHub Releases](https://github.com/meta-models/muse-inference/releases) instead. From the download folder, run:

```sh
uv pip install ./muse_inference-*.whl
```

**Run the inference engine:**

```sh
muse-inference pull glimmer
muse-inference serve
```

The server listens at `http://127.0.0.1:8000`.

## Other setup options

<details>
<summary>Serve a local release-candidate model</summary>

Set `MODEL_PATH` to your local `.pte` or `.ptn` file and pass its matching tokenizer folder. For example, with the bundled Glimmer 1.5 tokenizer:

```sh
muse-inference serve --model "$MODEL_PATH" --tokenizer tokenizers/glimmer_1_5
```

</details>

<details>
<summary>Install from source</summary>

CUDA builds on Linux require Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime. For a ROCm build, see [Building from source](docs/rocm.md#building-from-source).
On macOS, set up Xcode with the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

From the repository root, run:

```sh
git submodule sync -- third-party/executorch
git submodule update --init -- third-party/executorch
uv pip install -e .
```

</details>

<details>
<summary>Export a CUDA model with Helion kernels (RTX 5090, RTX 4090)</summary>

Helion is needed only to export. In a source checkout set up for CUDA exports, on an RTX 5090 or RTX 4090, run:

```sh
uv pip install 'helion[cute]==1.6.4'
python packaging/export_cuda.py --checkpoint models/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf --helion-attention
# Use -sm89 instead of -sm120 on an RTX 4090.
muse-inference serve --model dist/models/muse-glimmer-k-quant-17G-128K-text-solo-cuda-helion-sm120
```

`--helion-attention` exports attention only. For 8da4w, pass **both** `--helion-attention --helion-q4-gemm` to include int4 × int8 GEMMs. Run the same command on both GPUs and keep each half’s `export_metadata.json` beside its `.pte` and `.ptd`. `--merge` combines the two directories into one `.pte` with shared weights: it runs the Helion kernels on the RTX 4090 and the default kernels on the RTX 5090. NVFP4 is a separate RTX 5090 export; GGUF exports are per architecture. Neither supports the GEMM option.

On CUDA, `serve --no-helion-kernels` disables all exported Helion kernels. They are on by default for matching GPUs. See [Helion kernels](.github/RELEASING.md#helion-kernels-rtx-5090-and-rtx-4090) for the commands and requirements.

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

With a video-capable Glimmer 1.5 MLX artifact, save this as `describe.py`:

```python
import sys
from muse_inference import Client

print(Client().generate("What happens in this clip?", video=sys.argv[1]))
```

```sh
muse-inference serve --model /path/to/model.pte --tokenizer tokenizers/glimmer_1_5 \
  --no-dflash describe.py -- clip.mp4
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
