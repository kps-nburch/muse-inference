"""Export the 128K text-only solo model with the package's ExecuTorch revision.

Use --helion-attention for attention alone. For 8da4w, add --helion-q4-gemm
for int4 x int8 GEMMs. Export one half on each GPU and combine them with
--merge. GGUF variants are per architecture; NVFP4 requires an SM120 GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import runpy
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPO = "meta-models/Muse-Glimmer-30B-GGUF"
SOURCE_REVISION = "b44f1072cf75e918a1b82a3a17b45c4389b076e7"
SOURCE_BYTES = 16756683904
SOURCE_SHA256 = "4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e"
VARIANTS = {
    "gguf": "muse-glimmer-k-quant-17G-128K-text-solo-cuda",
    "8da4w": "muse-glimmer-8da4w-128K-text-solo-cuda",
    "nvfp4": "muse-glimmer-nvfp4-128K-text-solo-cuda",
}
MODULE = "executorch.examples.models.muse_glimmer.export.cuda_artifacts"
MAX_STEP_TOKENS = 4096


def prepare_sdk(source: Path, env: dict[str, str]) -> None:
    """Stage the SDK's generated Python resources outside the clean submodule."""
    python = ROOT / "build/export-python"
    egg = ROOT / "build/export-egg"
    python.mkdir(parents=True, exist_ok=True)
    egg.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "setup.py", "egg_info", "--egg-base", str(egg),
         "build_py", "--build-lib", str(python)],
        cwd=source, env={**env, "EXECUTORCH_BUILD_MINIMAL": "ON"}, check=True,
    )
    env["PYTHONPATH"] = str(python) + os.pathsep + str(source / "src")
    if not env.get("FLATC_EXECUTABLE") and not shutil.which("flatc", path=env["PATH"]):
        flatc = ROOT / "build/export-flatc"
        subprocess.run(
            ["cmake", "-S", str(source / "third-party/flatbuffers"), "-B", str(flatc),
             "-DCMAKE_BUILD_TYPE=Release", "-DFLATBUFFERS_BUILD_TESTS=OFF",
             "-DFLATBUFFERS_BUILD_FLATC=ON"], env=env, check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(flatc), "--target", "flatc", "--parallel", "8"],
            env=env, check=True,
        )
        env["FLATC_EXECUTABLE"] = str(flatc / "flatc")
    subprocess.run(
        [sys.executable, "-c",
         "import torch; from executorch.exir import to_edge; "
         "p = to_edge(torch.export.export(torch.nn.ReLU(), (torch.randn(2, 3),))).to_executorch(); "
         "assert len(p.buffer) > 8; print('ExecuTorch serialization preflight passed')"],
        env=env, check=True,
    )


def check_export_environment(source: Path) -> None:
    import torch

    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise RuntimeError("Export requires Linux with a CUDA GPU.")
    expected = runpy.run_path(str(source / "torch_pin.py"))["TORCH_VERSION"]
    if torch.__version__.split("+")[0] != expected or torch.version.cuda != "13.2":
        raise RuntimeError(f"Export requires torch {expected}+cu132; found {torch.__version__}")


def variant(plan: dict, helion_attention: bool) -> str:
    name = VARIANTS[plan["scheme"]]
    if plan["fat_half"]:
        return f"{name}-half-{plan['fat_half']}"
    if helion_attention:
        return f"{name}-helion-{plan['architecture']}"
    return name


def create_artifact(
    output_dir: Path | None = None,
    *,
    checkpoint: Path | None = None,
    merge: Sequence[Path] | None = None,
    forward_sizes: str = "1,4",
    kv_layout: str = "sequence",
    max_kv_seqs: int = 16,
    max_cells: int = 131072,
    max_step_tokens: int = MAX_STEP_TOKENS,
    helion_attention: bool = False,
    helion_q4_gemm: bool = False,
    nvfp4_attn_act: str | None = None,
) -> Path:
    acquisition = runpy.run_path(str(ROOT / "packaging/source.py"))
    source = acquisition["source_checkout"]()
    pin = acquisition["source_metadata"]()
    env = {**os.environ, "PYTHONPATH": str(source / "src"), "PYTHONUNBUFFERED": "1"}
    command = [sys.executable, "-m", MODULE]
    release = {"executorch_repository": pin["repository"]}
    if merge is not None:
        command.extend(["--merge", *(str(path.expanduser().resolve()) for path in merge)])
        name = VARIANTS["8da4w"]
    else:
        assert checkpoint is not None
        checkpoint = checkpoint.expanduser().resolve()
        env.setdefault("CUDA_HOME", "/usr/local/cuda-13.2")
        env["PATH"] = str(Path(env["CUDA_HOME"]) / "bin") + os.pathsep + env["PATH"]
        command.extend([
            "--checkpoint", str(checkpoint), "--forward-sizes", forward_sizes,
            "--max-seq-len", "131072", "--max-step-tokens", str(max_step_tokens),
            "--max-cells", str(max_cells), "--kv-layout", kv_layout, "--max-kv-seqs", str(max_kv_seqs),
            # Both halves target Helion on the RTX 4090 only. Other exports ignore this policy.
            "--8da4w-helion-capability", "8.9",
        ])
        if helion_attention:
            command.append("--helion-attention")
        if helion_q4_gemm:
            command.append("--helion-q4-gemm")
        if nvfp4_attn_act is not None:
            command.extend(["--nvfp4-attn-act", nvfp4_attn_act])

        # The pinned source validates the request before we build the SDK or create any output.
        result = subprocess.run(
            [*command, "--plan-only"], cwd=source, env=env, stdout=subprocess.PIPE, text=True, check=True,
        )
        try:
            plan = json.loads(result.stdout.rstrip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as error:
            raise RuntimeError("ExecuTorch did not return a CUDA export plan") from error
        name = variant(plan, helion_attention)
        if plan["scheme"] == "gguf":
            with checkpoint.open("rb") as file:
                if (
                    checkpoint.stat().st_size != SOURCE_BYTES
                    or hashlib.file_digest(file, "sha256").hexdigest() != SOURCE_SHA256
                ):
                    raise ValueError(f"Checkpoint does not match the pinned 17G GGUF: {checkpoint}")
            release.update(source_repository=SOURCE_REPO, source_revision=SOURCE_REVISION)
        check_export_environment(source)

    output = (output_dir or ROOT / "dist/models" / name).expanduser().resolve()
    command.extend(["--output-dir", str(output), "--output-name", f"{name}.pte", "--executorch-revision", pin["revision"]])
    prepare_sdk(source, env)
    print("+ " + shlex.join(command), flush=True)
    subprocess.run(command, cwd=source, env=env, check=True)
    metadata = json.loads((output / "export_metadata.json").read_text())
    if merge is None:
        release["cuda_toolkit"] = subprocess.check_output(
            [str(Path(env["CUDA_HOME"]) / "bin/nvcc"), "--version"], text=True
        ).strip()
    provenance = {**metadata, **release}
    provenance["merge_command" if merge is not None else "export_command"] = command[1:]
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"{'Merged' if merge is not None else 'Exported'} {output}", flush=True)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    # Keep defaults in create_artifact so even an explicit default is rejected with --merge.
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False, argument_default=argparse.SUPPRESS,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path, help="Pinned 17G GGUF file or TorchAO 8da4w or NVFP4 directory")
    mode.add_argument("--merge", type=Path, nargs=2, metavar="HALF",
                      help="Merge the two 8da4w half directories. Only --output-dir can accompany --merge.")
    parser.add_argument("--output-dir", type=Path, help="Default: dist/models/<variant>")
    parser.add_argument("--forward-sizes", help="Static batch sizes (default: 1,4)")
    parser.add_argument("--kv-layout", choices=("sequence", "cell"), help="KV layout (default: sequence)")
    parser.add_argument("--max-kv-seqs", type=int, help="Sequence slots (default: 16)")
    parser.add_argument("--max-cells", type=int, help="Total shared token cells with --kv-layout cell (default: 131072)")
    parser.add_argument("--max-step-tokens", type=int,
                        help=f"Exported step width (default: {MAX_STEP_TOKENS}); 512 restores the former width")
    parser.add_argument("--nvfp4-attn-act", choices=("bf16", "mxfp8"),
                        help="NVFP4 attention projection activations (default: mxfp8)")
    parser.add_argument("--helion-attention", action="store_true", help="Export Helion prefill attention only")
    parser.add_argument("--helion-q4-gemm", action="store_true",
                        help="8da4w only: also export Helion int4 x int8 prefill GEMMs. Requires --helion-attention.")
    options = vars(parser.parse_args(argv))
    if "merge" in options:
        extra = options.keys() - {"merge", "output_dir"}
        if extra:
            flags = ", ".join("--" + key.replace("_", "-") for key in sorted(extra))
            parser.error(f"--merge cannot be used with export options: {flags}")
    try:
        create_artifact(**options)
    except subprocess.CalledProcessError as error:
        # ExecuTorch has already printed its diagnostic on stderr.
        raise SystemExit(error.returncode) from None
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
