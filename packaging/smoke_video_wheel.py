"""Test H.264 MP4 requests using the installed wheel and a local Glimmer 1.5 export."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTION = "What single solid color fills the video? Answer with exactly one word."


def check_video_model(path: Path) -> Path:
    check_model = runpy.run_path(str(HERE / "smoke_wheel.py"))["check_model"]
    model = check_model(path, ".pte")
    positions = model.with_name("pos_embed.bin")
    if not positions.is_file() or not positions.stat().st_size:
        raise ValueError(f"Video export requires a non-empty {positions} beside the PTE")
    return model


def probe(output: Path) -> None:
    from httpx import HTTPStatusError
    from muse_inference import Client

    check_color = runpy.run_path(str(HERE / "smoke_image_wheel.py"))["check_color"]
    client = Client(timeout=90)
    with (output / "answers.jsonl").open("w") as log:
        for color in ("red", "blue"):
            clip = HERE / "fixtures" / f"{color}-h264.mp4"
            content = [client.video_part(clip), {"type": "text", "text": QUESTION}]
            try:
                reply = client.chat([{"role": "user", "content": content}], temperature=0,
                                    reasoning_effort="low", max_tokens=512)
            except HTTPStatusError as error:
                raise RuntimeError(f"{color} MP4 request failed: {error.response.text}") from error
            choice = reply["choices"][0]
            answer = choice["message"].get("content") or ""
            print(json.dumps({"expected": color, "answer": answer, "finish": choice["finish_reason"],
                              "usage": reply["usage"]}), file=log, flush=True)
            if choice["finish_reason"] != "stop":
                raise ValueError(f"{color} video did not finish: {choice['finish_reason']}")
            check_color(answer, color)


def run(wheel: Path, model: Path, output: Path) -> None:
    from muse_inference.resources import installed_backend

    verify_install = runpy.run_path(str(HERE / "smoke_image_wheel.py"))["verify_install"]
    installed = verify_install(wheel)
    if sys.platform == "linux" and installed_backend() != "cuda":
        raise ValueError("expected an installed CUDA wheel")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "wheel.json").write_text(json.dumps(installed, indent=2) + "\n")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    # Run the normal CLI and reuse its script-launch readiness and cleanup.
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "MUSE_INFERENCE_CATALOG", "LD_PRELOAD", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    env["PATH"] = str(Path(sys.executable).parent)
    env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1"
    subprocess.run(
        [sys.executable, "-I", "-m", "muse_inference", "serve", "--model", str(model),
         "--tokenizer", "tokenizers/glimmer_1_5", "--host", "127.0.0.1", "--port", str(port),
         "--context", "4096", "--concurrency", "1", "--prefix-cache-entries", "0", "--no-dflash",
         str(Path(__file__).resolve()), "--", "--probe", "--output", str(output)],
        cwd=output, env=env, check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/cuda-video"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-model-only", action="store_true")
    mode.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        probe(args.output)
        return
    if args.model is None:
        parser.error("--model is required")
    try:
        model = check_video_model(args.model)
    except ValueError as error:
        parser.error(str(error))
    if args.check_model_only:
        print(model)
        return
    if args.wheel is None:
        parser.error("--wheel is required")
    run(args.wheel, model, args.output)


if __name__ == "__main__":
    main()
