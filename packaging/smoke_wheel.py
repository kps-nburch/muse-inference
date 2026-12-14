"""Run the live smoke test against the installed wheel, using an isolated server."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
# Extra serve and smoke_test.py arguments per Muse Glimmer version (--model-version). 1.5 needs
# its own tokenizer folder (chat template) and an explicit low reasoning effort: the 1.5 template
# defaults to xhigh, which does not finish within the smoke test's token budgets.
MODEL_VERSIONS = {
    "1.0": ([], []),
    "1.5": (["--tokenizer", "tokenizers/glimmer_1_5"], ["--reasoning-effort", "low"]),
}


def check_model(model: Path) -> Path:
    """Validate on the runner before building; keep HF snapshot symlinks intact."""
    if not model.is_absolute():
        raise ValueError("--model must be an absolute path to a local .pte or export directory")
    if model.is_dir():
        programs = [file for file in model.glob("*.pte") if file.is_file()]
        if len(programs) != 1:
            raise ValueError(f"Expected one .pte directly in {model}, found {len(programs)}; specify the file instead")
        model = programs[0]
    if model.suffix != ".pte" or not model.is_file() or not model.stat().st_size:
        raise ValueError(f"Expected a non-empty local .pte file: {model}")
    if sys.platform == "linux":
        data = model.with_name("aoti_cuda_blob.ptd")
        if not data.is_file() or not data.stat().st_size:
            raise ValueError(f"CUDA export requires a non-empty {data} beside the PTE")
    return model


def run(output: Path, model: Path, model_version: str = "1.0") -> None:
    import muse_inference

    serve_options, smoke_options = MODEL_VERSIONS[model_version]
    model = check_model(model)
    if not Path(muse_inference.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Install the built wheel first; do not use an editable installation.")
    output.mkdir(parents=True, exist_ok=True)
    output = output.resolve()
    with tempfile.TemporaryDirectory(prefix="muse-inference-smoke-") as temporary:
        home = Path(temporary)
        env = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(name, None)
        env.update(HOME=str(home), NO_COLOR="1")
        # The live client talks to our loopback server, never to an outbound HTTP proxy.
        env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (
            env.get("no_proxy"), env.get("NO_PROXY"), "localhost,127.0.0.1,::1",
        )))
        command = [sys.executable, "-I", "-m", "muse_inference.cli"]
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        log_path = output / "server.log"
        with log_path.open("w") as log:
            server = subprocess.Popen(
                [*command, "serve", "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
                 "--context", "4096", "--concurrency", "4", "--prefix-cache-entries", "8",
                 "--prefix-checkpoint-prompt-end", "every", *serve_options],
                cwd=home, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                opener = build_opener(ProxyHandler({}))
                deadline = time.monotonic() + 180
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"Server exited during startup ({server.returncode})")
                    try:
                        with opener.open(url + "/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError):
                        pass
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Server did not become ready within 180 seconds")
                    time.sleep(0.5)
                subprocess.run(
                    [sys.executable, "-I", str(ROOT / "scripts/smoke_test.py"),
                     "--base-url", url, "--requests", "8", "--concurrency", "4",
                     "--output", str(output / "smoke.json"), *smoke_options],
                    cwd=home, env=env, check=True, timeout=600,
                )
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited during the smoke test ({server.returncode})")
            except BaseException:
                print(log_path.read_text(errors="replace")[-16000:], file=sys.stderr)
                raise
            finally:
                # Include the native worker, including after a Python server crash.
                try:
                    os.killpg(server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    try:
                        os.killpg(server.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    server.wait()
        print(f"Live wheel smoke passed. Report and server log: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/live"))
    parser.add_argument("--model", required=True, type=Path, help="absolute path to a local .pte or export directory")
    parser.add_argument("--check-model-only", action="store_true", help="validate the local export before building the wheel")
    parser.add_argument("--model-version", choices=sorted(MODEL_VERSIONS), default="1.0",
                        help="Muse Glimmer version of the export; 1.5 serves the glimmer_1_5 tokenizer (default: 1.0)")
    args = parser.parse_args()
    if args.check_model_only:
        try:
            print(check_model(args.model))
        except ValueError as error:
            parser.error(str(error))
        raise SystemExit(0)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    run(args.output, args.model, args.model_version)
