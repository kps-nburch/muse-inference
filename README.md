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

On the CPU (`--native-device cpu`, or no GPU), a `.ptn` model is served with half as many threads as there are
CPUs the server may run on, at least one. On a multi-socket host, pin its CPUs and memory to one
socket (`numactl --cpunodebind=N --membind=N`) or set `--native-cpu-threads`. A model file already cached in
another socket's memory stays there until its cache is dropped, and decoding reads every weight from it.

## Other setup options

<details>
<summary>Serve a local release-candidate model</summary>

Set `MODEL_PATH` to your local `.pte` or `.ptn` file and pass its matching tokenizer folder. For example, with the bundled Glimmer 1.5 tokenizer:

```sh
muse-inference serve --model "$MODEL_PATH" --tokenizer tokenizers/glimmer_1_5
```

For CUDA, export directly with ExecuTorch and keep `aoti_cuda_blob.ptd` beside the `.pte`. The worker uses the model’s Helion prefill kernels (attention and any int4 × int8 GEMMs) by default on a matching GPU. Otherwise it uses the standard kernels. Serving does not require the Helion Python package.

Set `helion_kernels = false` under `[backends.cuda]` or pass `serve --no-helion-kernels` to disable them. `--helion-kernels` overrides a disabled config. On Mac, `helion_attention` and `device_optimized_linears` remain independent.

</details>

<details>
<summary>Serve images with a .ptn model</summary>

A `.ptn` model reads images through a separate vision package, a `.ptn` exported from the same model. Pass it beside the model:

```sh
muse-inference serve --model /path/to/model.ptn --native-vision-ptn /path/to/vision.ptn
```

A catalog variant can name it as `vision`; `pull` then downloads it with the model, as `pull glimmer` does on the ROCm build. The launcher refuses a vision package whose recorded source differs from the model's. DFlash stays on with images when the installed launcher supports it; otherwise `serve` turns it off and prints one line. A conversation holds one image: to ask about another, send it without the earlier `image_url` part.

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

<img src="img/pi-offline-demo.webp" alt="With Wi-Fi off, Pi uses muse-inference to build an interactive neural network playground.">

[Link to the video](docs/pi-offline-demo.mp4?raw=1)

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
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 500,
    "reasoning_effort": "low"
  }'
```

## Help

```sh
muse-inference pull --help
muse-inference serve --help
```

[default_config.toml](default_config.toml) documents the configuration settings.
