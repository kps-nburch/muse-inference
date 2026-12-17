"""Export the 128K text-only solo model with the package's ExecuTorch revision.

The checkpoint is the pinned 17G GGUF, or a TorchAO PTQ checkpoint directory:
8da4w, or NVFP4 (exported with NVFP4 KV, on an SM120 GPU). On an SM120 or SM89
GPU the export can carry Helion kernels (--helion and the --helion-* options): a
GGUF export as its own variant per GPU architecture, an NVFP4 export on the RTX
5090; an 8da4w export as one half of a fat .pte, which --merge assembles from an
RTX 5090 half and an RTX 4090 half.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPO = "meta-models/Muse-Glimmer-30B-GGUF"
SOURCE_REVISION = "b44f1072cf75e918a1b82a3a17b45c4389b076e7"
SOURCE_FILE = "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
SOURCE_BYTES = 16756683904
SOURCE_SHA256 = "4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e"
VARIANT = "muse-glimmer-k-quant-17G-128K-text-solo-cuda"
# TorchAO PTQ checkpoint directories, as ExecuTorch's _quantize_ptq.py writes them:
# 8da4w (INT4 weights in groups of 256, INT8 per-token activations) or NVFP4.
TORCHAO_FILES = ("model.pt", "params.json")
VARIANTS = {
    "gguf": VARIANT,
    "8da4w": "muse-glimmer-8da4w-128K-text-solo-cuda",
    "nvfp4": "muse-glimmer-nvfp4-128K-text-solo-cuda",
}
# Which of the two a directory holds, as export_solo tells them apart.
TORCHAO_SCHEME_PROBE = (
    "import sys; "
    "from executorch.examples.models.muse_glimmer.export.common import is_nvfp4_torchao_checkpoint; "
    "print('nvfp4' if is_nvfp4_torchao_checkpoint(sys.argv[1]) else '8da4w')"
)
# An NVFP4 export keeps its global layers' KV in NVFP4, and its attention
# projections take MXFP8 activations unless --nvfp4-attn-act says bf16. Both, and
# its NVFP4 linears, need native FP4 and MXFP8 tensor cores (compute capability
# 12.x); the pinned ExecuTorch has no NVFP4 kernels for other GPUs.
NVFP4_KV_CACHE_DTYPE = "nvfp4"
NVFP4_ATTN_ACTS = ("bf16", "mxfp8")
NVFP4_ATTN_ACT = "mxfp8"
MODULE = "executorch.examples.models.muse_glimmer.export.export_solo"

# Helion is needed at export only: its ahead-of-time C export compiles the
# kernels into the program's AOTInductor library, so serving needs no Helion.
# They are compiled for the export GPU's compute capability, and the worker runs
# forward_others_helion only on a GPU of the capability the program records
# (get_helion_attention_capability), forward_others elsewhere. So:
# - the 8da4w export is one fat .pte for the RTX 4090 and the RTX 5090, each GPU's
#   CUDA libraries merged (ExecuTorch's backends/cuda/merge_ptes.py) from two
#   halves exported with --helion-capability 8.9 (HELION_8DA4W_CAPABILITY): on an
#   RTX 4090 forward_others_helion takes Helion's kernels, on the 5090 the same
#   method compiles the default ones, so the programs match outside their CUDA
#   libraries. The worker runs forward_others_helion on the 4090 and
#   forward_others on the 5090, each from its native library;
# - an NVFP4 export runs on the RTX 5090 only, its Helion variant ...-helion-sm120;
# - a GGUF export's Helion variant is per architecture (...-helion-sm120, -sm89).
HELION_REQUIREMENT = "helion[cute]==1.6.4"
# ExecuTorch's lowering refuses an older Helion, and 1.6.4 development builds.
HELION_MIN_VERSION = (1, 6, 4)
HELION_ARCHITECTURES = {(12, 0): "sm120", (8, 9): "sm89"}
HELION_GPUS = {(12, 0): "RTX 5090 / 5080", (8, 9): "RTX 4090"}
HELION_8DA4W_CAPABILITY = (8, 9)
HELION_8DA4W_ARCHITECTURE = HELION_ARCHITECTURES[HELION_8DA4W_CAPABILITY]
# The two halves of the fat 8da4w .pte, by the GPU each is exported on.
FAT_8DA4W_HALVES = ("sm120", "sm89")
MERGE_MODULE = "executorch.backends.cuda.merge_ptes"
# What the halves must share: the program and its weights.
FAT_8DA4W_SHARED = (
    "source_format", "source_files", "executorch_repository", "executorch_revision", "export_module",
    "activation_dtype", "max_context_len", "max_step_tokens", "kv_layout", "max_cells", "max_kv_seqs",
    "forward_sizes", "kv_cache_dtype", "torch_version", "cuda_version",
)
# Each swap, by the logger whose line "<logger>: <kind>=<n>, ..." counts the
# calls it swapped in a method:
# - attention: export_solo --helion-attention also exports forward_others_helion,
#   forward_others with its prefill attention on Helion's kernels (the CUDA
#   backend's helion/helion_attention_swap.py, strict). The server's
#   helion_attention setting picks one of the two at run time.
#   Its kinds: "sliding" and "global", and "global_nvfp4_fused" for an NVFP4
#   export's global layers, on Helion's NVFP4 mode in a program of several
#   sequences.
# - q4_gemm: an 8da4w checkpoint's int4 x int8 (q4_zpf16_a8) prefill GEMMs on
#   Helion's kernels (helion/q4_zpf16_a8_swap.py) in forward_others_helion only:
#   export_solo --helion-q4-gemm, which implies --helion-attention. forward_others
#   keeps the Triton kernels, so the helion_attention setting and the run-time
#   capability check cover both swaps.
HELION_SWAPS = {"attention": "helion_attention_swap", "q4_gemm": "helion_q4_zpf16_a8_swap"}
SWAP_COUNTS = re.compile(rf"\b({'|'.join(HELION_SWAPS.values())}): (\w+=\d+(?:, \w+=\d+)*)\s*$")


def requested_swaps(
    checkpoint: str, *, helion: bool = False, attention: bool = False, q4_gemm: bool = False
) -> tuple[str, ...]:
    """The Helion swaps of an export of a checkpoint (a VARIANTS key); --helion is every swap
    the checkpoint has, and the GEMMs' swap, in forward_others_helion, needs the attention's."""
    if q4_gemm and checkpoint != "8da4w":
        raise ValueError(
            "--helion-q4-gemm swaps the int4 x int8 linears of a TorchAO 8da4w checkpoint; "
            f"the {'GGUF' if checkpoint == 'gguf' else checkpoint.upper()} checkpoint has none"
        )
    q4_gemm = q4_gemm or (helion and checkpoint == "8da4w")
    wanted = {"attention": helion or attention or q4_gemm, "q4_gemm": q4_gemm}
    return tuple(swap for swap in HELION_SWAPS if wanted[swap])


def check_nvfp4(capability: Sequence[int], kv_layout: str) -> None:
    """Refuse an NVFP4 export the export GPU or layout cannot take."""
    if capability[0] < 12:
        raise RuntimeError(
            "An NVFP4 export needs native FP4 and MXFP8 tensor cores (compute capability 12.x, "
            f"such as the RTX 5090); found {capability[0]}.{capability[1]}"
        )
    if kv_layout != "sequence":
        raise ValueError("An NVFP4 export's NVFP4 KV cache needs --kv-layout sequence")


def helion_architecture(capability: Sequence[int]) -> str:
    """The architecture an export's Helion kernels are compiled for: the export GPU's."""
    architecture = HELION_ARCHITECTURES.get(tuple(capability))
    if architecture is None:
        supported = ", ".join(
            f"{major}.{minor} ({HELION_GPUS[major, minor]})" for major, minor in HELION_ARCHITECTURES
        )
        raise RuntimeError(
            "Helion kernels are compiled for the export GPU, which must have compute capability "
            f"{supported}; found {capability[0]}.{capability[1]}"
        )
    return architecture


def fat_half(checkpoint: str, swaps: Sequence[str]) -> bool:
    """Whether the export is a half of the fat 8da4w .pte (an 8da4w export with Helion)."""
    return checkpoint == "8da4w" and bool(swaps)


def expected_swaps(checkpoint: str, swaps: Sequence[str], architecture: str | None) -> tuple[str, ...]:
    """The swaps an export's log must count: the requested ones, but none in the fat 8da4w .pte's
    RTX 5090 half, whose forward_others_helion compiles the default kernels."""
    if fat_half(checkpoint, swaps) and architecture != HELION_8DA4W_ARCHITECTURE:
        return ()
    return tuple(swaps)


def variant(checkpoint: str = "gguf", swaps: Sequence[str] = (), architecture: str | None = None) -> str:
    """The export's name: its checkpoint, and with Helion kernels their GPU architecture and, when
    the export has some of the checkpoint's swaps only, which. An 8da4w export with Helion is a half
    of the fat .pte (-half-sm120, -half-sm89), and --merge names the fat .pte after the checkpoint."""
    name = VARIANTS[checkpoint]
    if not swaps:
        return name
    if fat_half(checkpoint, swaps):
        return f"{name}-half-{architecture}"
    if tuple(swaps) == requested_swaps(checkpoint, helion=True):
        return f"{name}-helion-{architecture}"
    return f"{name}-helion-{'-'.join(swap.replace('_', '-') for swap in swaps)}-{architecture}"


def helion_version_supported(version: str) -> bool:
    """Whether ExecuTorch's lowering takes this Helion: 1.6.4 or newer, not a 1.6.4 pre-release."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)(.*)", version)
    if match is None:
        return False
    release = tuple(int(part) for part in match.groups()[:3])
    prerelease = re.match(r"[.-]?(dev|a|b|c|rc|alpha|beta|pre)", match.group(4), re.IGNORECASE)
    return release > HELION_MIN_VERSION or (release == HELION_MIN_VERSION and prerelease is None)


def helion_provenance() -> dict:
    """The export environment's Helion, refused unless the lowering takes it."""
    try:
        distribution = importlib.metadata.distribution("helion")
    except importlib.metadata.PackageNotFoundError:
        raise RuntimeError(
            f"Helion kernels need {HELION_REQUIREMENT} in the export's Python environment"
        ) from None
    if not helion_version_supported(distribution.version):
        raise RuntimeError(
            f"Helion kernels need {HELION_REQUIREMENT} (1.6.4 or newer, not a development build of "
            f"1.6.4); found Helion {distribution.version}"
        )
    if importlib.util.find_spec("cutlass") is None:
        raise RuntimeError(f"Helion's CuTe kernels need the CuTe DSL: pip install '{HELION_REQUIREMENT}'")
    record = {"version": distribution.version}
    direct_url = distribution.read_text("direct_url.json")
    if direct_url:
        source = json.loads(direct_url)
        record["source"] = {
            "url": source.get("url"),
            "commit": source.get("vcs_info", {}).get("commit_id"),
        }
    return record


def swap_counts(lines: Iterable[str]) -> dict[str, dict[str, int]]:
    """The calls each Helion swap reports it swapped, by kind, over every method."""
    swaps = {logger: swap for swap, logger in HELION_SWAPS.items()}
    counts: dict[str, dict[str, int]] = {swap: {} for swap in HELION_SWAPS}
    for line in lines:
        if match := SWAP_COUNTS.search(line):
            swap = counts[swaps[match.group(1)]]
            for item in match.group(2).split(", "):
                kind, count = item.split("=")
                swap[kind] = swap.get(kind, 0) + int(count)
    return counts


def check_swaps(
    swaps: Sequence[str], counts: dict[str, dict[str, int]], *, nvfp4_kv: bool = False, expected: Sequence[str] | None = None
) -> None:
    """Fail an export in which a requested swap swapped no call, or, with NVFP4 KV, the attention
    swap no global layer; or one that swapped calls it should not (expected_swaps)."""
    expected = tuple(swaps) if expected is None else tuple(expected)
    unexpected = {HELION_SWAPS[swap]: counts[swap] for swap in HELION_SWAPS if swap not in expected and counts[swap]}
    if unexpected:
        raise RuntimeError(f"The export swapped calls it should keep on the default kernels: {unexpected}")
    swaps = expected
    empty = [swap for swap in swaps if not sum(counts[swap].values())]
    if empty:
        raise RuntimeError(
            "The export swapped no call for "
            + " or ".join(f"--helion-{swap.replace('_', '-')}" for swap in empty)
            + ": its log has no "
            + " or ".join(f"'{HELION_SWAPS[swap]}: <kind>=<n>' line" for swap in empty)
        )
    if nvfp4_kv and "attention" in swaps and not any(kind.startswith("global_nvfp4") for kind in counts["attention"]):
        raise RuntimeError(
            "The attention swap left the NVFP4 global layers on sdpa_varlen: its counts have no "
            f"global_nvfp4 kind ({counts['attention']})"
        )


def run_export(command: Sequence[str], *, cwd: Path, env: dict[str, str]) -> list[str]:
    """Run the export, passing its log (stderr) through; returns the log's swap count lines."""
    counts = []
    with subprocess.Popen(command, cwd=cwd, env=env, stderr=subprocess.PIPE, text=True, errors="replace") as process:
        for line in process.stderr:
            sys.stderr.write(line)
            if SWAP_COUNTS.search(line):
                counts.append(line)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return counts


def check_torchao_directory(checkpoint: Path) -> None:
    missing = [name for name in TORCHAO_FILES if not (checkpoint / name).is_file()]
    if missing:
        raise ValueError(
            f"A TorchAO checkpoint directory holds {' and '.join(TORCHAO_FILES)}; "
            f"{checkpoint} lacks {', '.join(missing)}"
        )


def torchao_scheme(checkpoint: Path, *, cwd: Path, env: dict[str, str]) -> str:
    """Whether a TorchAO checkpoint directory is "8da4w" or "nvfp4", as ExecuTorch's exporter
    reads it (in the export environment)."""
    check_torchao_directory(checkpoint)
    output = subprocess.run(
        [sys.executable, "-c", TORCHAO_SCHEME_PROBE, str(checkpoint)],
        cwd=cwd, env=env, stdout=subprocess.PIPE, text=True, check=True,
    ).stdout.split()
    if not output or output[-1] not in ("8da4w", "nvfp4"):
        raise RuntimeError(f"Could not tell the TorchAO checkpoint's scheme: {checkpoint}")
    return output[-1]


def checkpoint_source(checkpoint: Path, scheme: str = "gguf") -> tuple[list[str], dict]:
    """export_solo's checkpoint arguments, and the checkpoint's provenance: the pinned GGUF,
    verified, or a TorchAO checkpoint directory of the scheme (a VARIANTS key)."""
    if scheme != "gguf":
        check_torchao_directory(checkpoint)
        files = {}
        for name in TORCHAO_FILES:
            info = file_info(checkpoint / name)
            files[name] = {"bytes": info["bytes"], "sha256": info["sha256"]}
        return ["--torchao", str(checkpoint)], {"source_format": f"torchao-{scheme}", "source_files": files}
    if checkpoint.stat().st_size != SOURCE_BYTES or file_info(checkpoint)["sha256"] != SOURCE_SHA256:
        raise ValueError(f"Checkpoint does not match the pinned 17G GGUF: {checkpoint}")
    return ["--gguf", str(checkpoint)], {
        "source_format": "gguf",
        "source_repository": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_files": {SOURCE_FILE: {"bytes": SOURCE_BYTES, "sha256": SOURCE_SHA256}},
    }


def file_info(path: Path) -> dict:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest}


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


def export(
    checkpoint: Path,
    output: Path | None = None,
    forward_sizes: str = "1,4",
    *,
    kv_layout: str = "sequence",
    max_kv_seqs: int = 16,
    max_cells: int = 131072,
    helion: bool = False,
    helion_attention: bool = False,
    helion_q4_gemm: bool = False,
    nvfp4_attn_act: str | None = None,
) -> Path:
    """Export to output (default: dist/models/<variant>); returns the output directory."""
    import torch

    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise RuntimeError("Export requires Linux with a CUDA GPU.")
    checkpoint = checkpoint.expanduser().resolve()
    torchao = checkpoint.is_dir()
    options = {"helion": helion, "attention": helion_attention, "q4_gemm": helion_q4_gemm}
    if torchao:
        check_torchao_directory(checkpoint)
    else:
        requested_swaps("gguf", **options)
        if nvfp4_attn_act is not None:
            raise ValueError("--nvfp4-attn-act is an option of NVFP4 checkpoints")
    capability = tuple(torch.cuda.get_device_capability())
    architecture = None
    if helion or helion_attention or helion_q4_gemm:
        if kv_layout != "sequence":
            raise ValueError("--helion-attention needs --kv-layout sequence")
        architecture = helion_architecture(capability)
    acquisition = runpy.run_path(str(ROOT / "packaging/source.py"))
    source = acquisition["source_checkout"]()
    metadata = acquisition["source_metadata"]()
    expected = runpy.run_path(str(source / "torch_pin.py"))["TORCH_VERSION"]
    if torch.__version__.split("+")[0] != expected or torch.version.cuda != "13.2":
        raise RuntimeError(f"Export requires torch {expected}+cu132; found {torch.__version__}")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source / "src")
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_HOME"] = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.2")
    env["PATH"] = str(Path(env["CUDA_HOME"]) / "bin") + os.pathsep + env["PATH"]
    prepare_sdk(source, env)
    scheme = torchao_scheme(checkpoint, cwd=source, env=env) if torchao else "gguf"
    swaps = requested_swaps(scheme, **options)
    half = fat_half(scheme, swaps)
    expected = expected_swaps(scheme, swaps, architecture)
    # Helion compiles kernels only where the export's log will count swaps.
    helion_record = helion_provenance() if expected else None
    nvfp4 = scheme == "nvfp4"
    if nvfp4:
        check_nvfp4(capability, kv_layout)
        nvfp4_attn_act = nvfp4_attn_act or NVFP4_ATTN_ACT
    elif nvfp4_attn_act is not None:
        raise ValueError(f"--nvfp4-attn-act is an option of NVFP4 checkpoints, not of a {scheme} one")
    checkpoint_arguments, source_provenance = checkpoint_source(checkpoint, scheme)
    name = variant(scheme, swaps, architecture)
    output = (output or ROOT / "dist/models" / name).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.pte")) or any(output.glob("*.ptd")):
        raise ValueError(f"Export output already contains artifacts: {output}")
    command = [
        sys.executable,
        "-u",
        "-c",
        "import logging, runpy, sys; "
        "logging.basicConfig(level=logging.WARNING, format='%(asctime)s %(levelname)s %(message)s'); "
        "logging.getLogger('executorch.backends.cuda.cuda_backend').setLevel(logging.INFO); "
        "logging.getLogger('executorch.backends.cuda.helion.helion_attention_swap').setLevel(logging.INFO); "
        "sys.argv = sys.argv[1:]; runpy.run_module(sys.argv[0], run_name='__main__', alter_sys=True)",
        MODULE,
        *checkpoint_arguments,
        "--backend",
        "cuda",
        "--activation-dtype",
        "bfloat16",
        "--use-offgraph-kv-cache",
        "--max-seq-len",
        "131072",
        "--max-step-tokens",
        "512",
        "--max-cells",
        str(max_cells),
        "--kv-layout",
        kv_layout,
        "--max-kv-seqs",
        str(max_kv_seqs),
        "--forward-sizes",
        forward_sizes,
        *(["--kv-cache-dtype", NVFP4_KV_CACHE_DTYPE, "--nvfp4-attn-act", nvfp4_attn_act] if nvfp4 else []),
        *(["--helion-q4-gemm"] if "q4_gemm" in swaps else ["--helion-attention"] if "attention" in swaps else []),
        *(["--helion-capability", ".".join(map(str, HELION_8DA4W_CAPABILITY))] if half else []),
        "--output-dir",
        str(output),
    ]
    started = time.monotonic()
    print("+ " + shlex.join(command), flush=True)
    counts = swap_counts(run_export(command, cwd=source, env=env))
    check_swaps(swaps, counts, nvfp4_kv=nvfp4, expected=expected)
    pte = output / "model.pte"
    data = output / "aoti_cuda_blob.ptd"
    if not pte.is_file() or not data.is_file():
        raise RuntimeError("Export did not produce both model.pte and aoti_cuda_blob.ptd")
    pte = pte.rename(output / f"{name}.pte")
    toolkit = subprocess.check_output(
        [str(Path(env["CUDA_HOME"]) / "bin/nvcc"), "--version"], text=True
    )
    provenance = {
        **source_provenance,
        "executorch_repository": metadata["repository"],
        "executorch_revision": metadata["revision"],
        "export_module": MODULE,
        "backend": "cuda",
        "activation_dtype": "bfloat16",
        "offgraph_kv_cache": True,
        "batching": True,
        "dflash": False,
        "vision": False,
        "max_context_len": 131072,
        "max_step_tokens": 512,
        "kv_layout": kv_layout,
        "max_cells": max_cells if kv_layout == "cell" else None,
        "max_kv_seqs": max_kv_seqs if kv_layout == "sequence" else None,
        "forward_sizes": sorted({int(n) for n in forward_sizes.split(",")}),
        "kv_cache_dtype": NVFP4_KV_CACHE_DTYPE if nvfp4 else "bf16",
        "nvfp4_attn_act": nvfp4_attn_act,
        # The architecture its kernels run on, and the calls each swap took. A half of the fat
        # 8da4w .pte records the RTX 4090's capability either way; its RTX 5090 half carries none
        # of Helion's kernels.
        "helion": None if not swaps else {
            **(helion_record or {}),
            "architecture": HELION_8DA4W_ARCHITECTURE if half else architecture,
            "compute_capability": list(HELION_8DA4W_CAPABILITY if half else capability),
            "swaps": {swap: counts[swap] for swap in expected},
        },
        "fat_half": architecture if half else None,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_toolkit": toolkit.strip(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(capability),
        "export_seconds": time.monotonic() - started,
        "artifacts": [file_info(pte), file_info(data)],
        "export_command": command[1:],
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Exported {output}", flush=True)
    return output


def check_fat_halves(halves: Sequence[dict]) -> None:
    """Refuse halves that do not make the fat 8da4w .pte: one per GPU of FAT_8DA4W_HALVES, the same
    checkpoint, ExecuTorch, settings and stack (the merge needs one program outside the CUDA
    libraries), and the RTX 4090 half's Helion swaps."""
    found = sorted(half.get("fat_half") or "none" for half in halves)
    if found != sorted(FAT_8DA4W_HALVES):
        raise ValueError(f"The fat 8da4w .pte merges an {' and an '.join(FAT_8DA4W_HALVES)} half; found {found}")
    for key in FAT_8DA4W_SHARED:
        values = {json.dumps(half.get(key), sort_keys=True) for half in halves}
        if len(values) > 1:
            raise ValueError(f"The halves differ in {key}: {sorted(values)}")
    helion = next(half["helion"] for half in halves if half["fat_half"] == HELION_8DA4W_ARCHITECTURE)
    if not all(sum(counts.values()) for counts in helion["swaps"].values()) or not helion["swaps"]:
        raise ValueError(f"The {HELION_8DA4W_ARCHITECTURE} half swapped no call: {helion['swaps']}")


def merge_command(halves: Sequence[Path], provenances: Sequence[dict], output: Path, name: str) -> list[str]:
    """merge_ptes' command line: the RTX 4090 half first (the fat .pte takes its weight keys and
    .ptd), each half's .ptd, or the first's when they are the same file content."""
    order = sorted(range(len(halves)), key=lambda i: provenances[i]["fat_half"] != HELION_8DA4W_ARCHITECTURE)
    datas = []
    for i in order:
        pte, data = (info for info in provenances[i]["artifacts"])
        datas.append((halves[i] / pte["file"], halves[i] / data["file"], data["sha256"]))
    shared = len({sha for _, _, sha in datas}) == 1
    command = [sys.executable, "-m", MERGE_MODULE]
    for pte, data, _ in datas:
        command += ["--input-pte", str(pte), "--input-ptd", str(datas[0][1] if shared else data)]
    return command + ["--output-pte", str(output / f"{name}.pte"), "--output-ptd", str(output / "aoti_cuda_blob.ptd")]


def merge(halves: Sequence[Path], output: Path | None = None) -> Path:
    """Merge the fat 8da4w .pte from its halves (dist/models/<variant>-half-sm120 and -half-sm89);
    returns the output directory (default: dist/models/<variant>)."""
    halves = [half.expanduser().resolve() for half in halves]
    provenances = [json.loads((half / "provenance.json").read_text()) for half in halves]
    check_fat_halves(provenances)
    name = VARIANTS["8da4w"]
    output = (output or ROOT / "dist/models" / name).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.pte")) or any(output.glob("*.ptd")):
        raise ValueError(f"Merge output already contains artifacts: {output}")
    acquisition = runpy.run_path(str(ROOT / "packaging/source.py"))
    source = acquisition["source_checkout"]()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source / "src")
    prepare_sdk(source, env)
    command = merge_command(halves, provenances, output, name)
    print("+ " + shlex.join(command), flush=True)
    subprocess.run(command, cwd=source, env=env, check=True)
    sm89 = next(p for p in provenances if p["fat_half"] == HELION_8DA4W_ARCHITECTURE)
    provenance = {
        **{key: sm89.get(key) for key in FAT_8DA4W_SHARED},
        "backend": "cuda",
        "helion": sm89["helion"],
        "cuda_architectures": sorted(p["fat_half"] for p in provenances),
        "halves": [
            {"directory": half.name, "fat_half": p["fat_half"], "gpu": p.get("gpu"), "artifacts": p["artifacts"]}
            for half, p in zip(halves, provenances)
        ],
        "merge_command": command[1:],
        "artifacts": [file_info(output / f"{name}.pte"), file_info(output / "aoti_cuda_blob.ptd")],
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Merged {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path,
                        help="The pinned 17G GGUF file, or a TorchAO 8da4w or NVFP4 checkpoint directory "
                             "(model.pt and params.json)")
    parser.add_argument("--merge", type=Path, nargs="+", metavar="HALF",
                        help="Merge the fat 8da4w .pte from its two halves (the --helion exports of an "
                             "8da4w checkpoint on an RTX 5090 and an RTX 4090) instead of exporting")
    parser.add_argument("--output-dir", type=Path, help="Default: dist/models/<variant>")
    parser.add_argument("--forward-sizes", default="1,4", help="Static batch sizes; default matches CI's smaller configuration")
    parser.add_argument("--kv-layout", choices=("sequence", "cell"), default="sequence",
                        help="Sequence layout uses private histories and sliding-window ring buffers")
    parser.add_argument("--max-kv-seqs", type=int, default=16,
                        help="Sequence slots: default fits four sessions, eight prefixes and four captures")
    parser.add_argument("--max-cells", type=int, default=131072,
                        help="Total shared token cells when --kv-layout=cell")
    parser.add_argument("--nvfp4-attn-act", choices=NVFP4_ATTN_ACTS,
                        help="NVFP4 checkpoint: activation dtype of its attention projections "
                             f"(default: {NVFP4_ATTN_ACT})")
    kernels = parser.add_argument_group(
        "Helion kernels",
        f"Export only, with {HELION_REQUIREMENT}, on an SM120 (RTX 5090 / 5080) or SM89 (RTX 4090) "
        "GPU: the kernels run on GPUs of the export GPU's architecture. An 8da4w export with Helion is "
        "a half of the fat .pte (...-half-sm120 from an RTX 5090, with the default kernels; "
        "...-half-sm89 from an RTX 4090, with Helion's), which --merge assembles; NVFP4 runs on the "
        "RTX 5090 (...-helion-sm120); a GGUF export's variant names the architecture "
        "(...-helion-sm120, -sm89).",
    )
    kernels.add_argument("--helion", action="store_true",
                         help="Every Helion swap the checkpoint has: --helion-attention, and for an 8da4w "
                              "checkpoint also --helion-q4-gemm")
    kernels.add_argument("--helion-attention", action="store_true",
                         help="Also export forward_others_helion, the prefill method with its attention on "
                              "Helion's kernels, which the server runs unless helion_attention is off")
    kernels.add_argument("--helion-q4-gemm", action="store_true",
                         help="Run an 8da4w checkpoint's int4 x int8 prefill GEMMs on Helion's kernels in "
                              "forward_others_helion (implies --helion-attention); forward_others keeps "
                              "the default kernels")
    args = parser.parse_args()
    if args.merge:
        merge(args.merge, args.output_dir)
        sys.exit(0)
    if args.checkpoint is None:
        parser.error("--checkpoint is required unless --merge")
    if args.max_kv_seqs < 1 or args.max_cells < 2:
        parser.error("--max-kv-seqs must be positive and --max-cells must leave a padding cell")
    # An 8da4w or NVFP4 directory is told apart in the export environment; a file is the GGUF.
    if not args.checkpoint.expanduser().is_dir():
        try:
            requested_swaps("gguf", helion=args.helion, attention=args.helion_attention,
                            q4_gemm=args.helion_q4_gemm)
        except ValueError as error:
            parser.error(str(error))
        if args.nvfp4_attn_act is not None:
            parser.error("--nvfp4-attn-act is an option of NVFP4 checkpoints")
    if (args.helion or args.helion_attention) and args.kv_layout != "sequence":
        parser.error("--helion-attention needs --kv-layout sequence")
    export(args.checkpoint, args.output_dir, args.forward_sizes,
           kv_layout=args.kv_layout, max_kv_seqs=args.max_kv_seqs, max_cells=args.max_cells,
           helion=args.helion, helion_attention=args.helion_attention,
           helion_q4_gemm=args.helion_q4_gemm, nvfp4_attn_act=args.nvfp4_attn_act)
