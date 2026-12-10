# muse-inference

Run Meta's Muse models on your own machine. No API key needed. Starts with [Muse Glimmer 30B](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model/).

You need macOS on Apple silicon, or Linux with an NVIDIA GPU. Python 3.11+.

## Quickstart

<details>
<summary>Create a Python environment (Conda or uv)</summary>

With Conda:

```sh
conda create -yn muse-inference python=3.12
conda activate muse-inference
```

Or [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
```

</details>

> **Temporary until release:** Update these wheel installation instructions before publishing the first release.

Download **one wheel** from [GitHub Releases](https://github.com/meta-models/muse-inference/releases) into an empty folder. Choose `macosx_26_0_arm64` for Apple silicon on macOS 26.2+, or `manylinux_2_34_x86_64` for x86-64 Linux with glibc 2.34+ and an NVIDIA driver supporting CUDA 13.2. From that folder, run:

```sh
python -m pip install ./muse_inference-*.whl
muse-inference pull glimmer
muse-inference serve
```

This opens a server at `http://127.0.0.1:8000`. Press **Ctrl+C** to stop it.

> **Temporary — remove before the Glimmer 1.5 release:** The example below is for testing local release candidates.

For a local release-candidate `.pte`, you can choose the tokenizer folder directly:

```sh
muse-inference serve --model /path/to/rc.pte --tokenizer tokenizers/glimmer_1_5
```

Use an absolute folder path for a tokenizer outside the package. Relative tokenizer paths refer to bundled resources. The server renders with that folder’s chat template; the bundled `glimmer_1_0` keeps its original serving template for compatibility. With the 1.5 template, `reasoning_effort` accepts `low`, `medium`, `high`, and `xhigh` (default).

<details>
<summary>Install from source</summary>

Linux builds require Git, Make, the CUDA 13.2 toolkit, and a C++ toolchain with a GCC 12+ runtime.
On macOS, set up Xcode with the Metal toolchain:

```sh
sudo xcodebuild -license accept
xcodebuild -downloadComponent MetalToolchain
```

From the repository root, install the package and build the native worker. Source builds need Git read access to the pinned private `fairinternal/executorch_guac` submodule via the organization’s SSH remote. If you already initialized the old submodule, first save any local ExecuTorch edits, then run `git submodule sync -- third-party/executorch` and `git submodule update --init -- third-party/executorch`. Installing a prebuilt wheel does not require access to the fork.

```sh
pip install -e .
```

</details>

## Use it

Pick one:

**1. Coding agent**

Install [Pi](https://github.com/earendil-works/pi),
[Oh My Pi](https://omp.sh), [Hermes Agent](https://hermes-agent.nousresearch.com/),
or [OpenCode](https://opencode.ai), then launch from your project directory:

```sh
muse-inference serve pi
```

Replace `pi` with `omp`, `hermes`, or `opencode` as needed.
Quitting the agent stops the server.

In Pi sessions with a context window of 32K tokens or less, a long tool result
can leave Pi requesting only one output token. The Muse provider re-estimates
the available space before sending the request. If there isn't room for a
useful reply, it suggests `/compact` or a shorter session. It never raises an
explicit output limit or drops images from the history.

**2. Chat in your browser**

Install [Open WebUI](https://openwebui.com/) with [uv](https://docs.astral.sh/uv/getting-started/installation/), then launch it:

```sh
uv tool install --python 3.12 open-webui==0.13.3
muse-inference serve --launch open-webui
```

Opens `http://127.0.0.1:8080`. Chats stay on your machine.

<img src="img/open-webui-demo.png" alt="Chatting with Muse Glimmer in Open WebUI" width="600">

**3. Python**

```python
from muse_inference import Client

g = Client()
print(g.generate("Name a coffee shop on the moon."))
```

Chat with history:

```python
messages = [{"role": "user", "content": "Give that shop a tagline."}]
print(g.chat(messages)["choices"][0]["message"]["content"])
```

With an image:

```python
print(g.generate("What's in this photo?", image="photo.jpg"))
```

**4. HTTP API**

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
