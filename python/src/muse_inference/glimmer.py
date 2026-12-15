"""Serve exports compatible with the Muse Glimmer batching worker."""

from __future__ import annotations

import contextlib
import functools
import io
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

from ._pte import has_vision_encoder
from ._vision import check_pair
from .catalog import DFLASH_DRAFTS
from .config import Settings
from .resources import installed_backend, native_dir, resource_path


def supports_images(model: Path) -> bool:
    """Match the selected program, preserving its snapshot path for sibling lookup."""
    try:
        if not (model.parent / "pos_embed.bin").is_file() or not model.is_file():
            return False
        with model.open("rb") as file:
            return has_vision_encoder(file)
    except (OSError, ValueError):
        # An unavailable or unrecognized export must not enable vision or block text startup.
        return False


def accepts_images(model: Path, settings: Settings) -> bool:
    """Whether serve takes images for this model: a .pte with its vision program, or a .ptn with a vision pair."""
    return supports_images(model) or (model.suffix == ".ptn" and settings.native_vision_ptn is not None)


NVIDIA_DRIVER = Path("/proc/driver/nvidia/version")
AMD_DRIVER = Path("/dev/kfd")


def _hidden(*names: str) -> str | None:
    """The first variable that hides every GPU: an empty list or -1."""
    return next((name for name in names if os.environ.get(name, "unset").strip() in ("", "-1")), None)


def gpu_available() -> bool:
    if platform.system() == "Darwin":
        return True
    # NVIDIA or ROCm drivers; the worker exits if it then finds no ggml GPU device.
    nvidia = NVIDIA_DRIVER.is_file() and not _hidden("CUDA_VISIBLE_DEVICES")
    # HIP also honors CUDA_VISIBLE_DEVICES.
    amd = AMD_DRIVER.exists() and not _hidden("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    return nvidia or amd


def native_device(settings: Settings) -> str:
    if settings.native_device != "auto":
        return settings.native_device
    if gpu_available():
        return "gpu"
    if NVIDIA_DRIVER.is_file() or AMD_DRIVER.exists():
        print("The visible-device settings hide every GPU; serving on the CPU.", file=sys.stderr)
    return "cpu"


def native_options(settings: Settings, device: str) -> list[str]:
    # Unquantized KV is the launcher's own choice per device: F16 on a GPU, F32 on the CPU.
    options = ["--native-device", device]
    if settings.native_cpu_threads:
        options.extend(["--native-cpu-threads", str(settings.native_cpu_threads)])
    if settings.native_kv_storage == "q4_1":
        if not native_kv_q4_1_supported():
            raise ValueError(
                "--native-kv-storage q4_1 needs an ExecuTorch launcher that stores a .ptn model's KV cache in Q4_1; "
                "this installation's launcher refuses --kv-storage for the native backend."
            )
        options.extend(["--kv-storage", "q4_1"])
    return options


ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def dflash_draft(model: Path, settings: Settings) -> Path | None:
    if settings.dflash_draft:
        draft = Path(settings.dflash_draft).expanduser()
        if draft.suffix != ".ptn":
            raise ValueError(f"A DFlash draft is a .ptn package: {draft}")
        if not draft.is_file():
            raise ValueError(f"DFlash draft not found: {draft}")
        return draft
    for name in DFLASH_DRAFTS:
        draft = model.with_name(name)
        if draft.is_file():
            return draft
    return None


@functools.cache
def launcher_help() -> str:
    """The packaged launcher's help text."""
    # Python 3.14's argparse colors help when the environment forces color, even into a buffer.
    saved = {name: os.environ.get(name) for name in ("NO_COLOR", "PYTHON_COLORS")}
    os.environ.update(NO_COLOR="1", PYTHON_COLORS="0")
    try:
        from ._vendor.glimmer import serve_batching

        text = io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.suppress(SystemExit):
            serve_batching._parse_args(["--help"])
    except Exception:  # noqa: BLE001 - an unusable launcher serves no .ptn
        return ""
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return ANSI_ESCAPE.sub("", text.getvalue())


# Backends whose wheel builds the worker with ExecuTorch's native backend. Every launcher
# lists native, so only the wheel's provenance says what its worker can load.
NATIVE_BACKENDS = ("rocm",)


def native_serving_supported() -> bool:
    if installed_backend() not in NATIVE_BACKENDS:
        return False
    choices = re.search(r"--backend \{([^}]*)\}", launcher_help())
    return choices is not None and "native" in choices[1].split(",")


def native_dflash_supported() -> bool:
    """Whether the packaged worker serves .ptn models and its launcher takes a .ptn draft."""
    return native_serving_supported() and "--dflash-draft" in launcher_help()


def native_dflash_options(model: Path, settings: Settings, device: str) -> list[str]:
    if not settings.dflash:
        return []
    draft = dflash_draft(model, settings)
    reason = None
    if draft is None:
        reason = f"DFlash needs {' or '.join(DFLASH_DRAFTS)} next to {model.name}, or --dflash-draft"
    elif device == "cpu" and not settings.native_dflash_on_cpu:
        reason = "DFlash is off on the CPU, where it can be slower; --native-dflash-on-cpu enables it"
    elif not native_dflash_supported():
        reason = "This installation cannot run DFlash with .ptn models"
    if reason is not None:
        print(f"{reason}; serving without it.", file=sys.stderr)
        return []
    options = ["--dflash", "--dflash-n-draft", str(settings.dflash_n_draft), "--dflash-draft", str(draft)]
    if device == "cpu":
        options.append("--dflash-on-cpu")
    if settings.native_dflash_max_verify_rows is not None:
        options.extend(["--dflash-max-verify-rows", str(settings.native_dflash_max_verify_rows)])
    if settings.native_dflash_stats:
        options.append("--dflash-stats")
    return options


def native_vision_options(settings: Settings) -> list[str]:
    """Image prompts for a .ptn model: a vision package and the manifest that pairs it with the model.

    The launcher hashes the files against the manifest and the worker checks the rest, so serve only
    checks that the files exist and the manifest is well formed.
    """
    paths = (settings.native_vision_ptn, settings.native_vision_manifest)
    if not any(paths):
        return []
    if not all(paths):
        raise ValueError("--native-vision-ptn and --native-vision-manifest go together.")
    if "--native-vision-ptn" not in launcher_help():
        raise ValueError("This installation cannot serve images with .ptn models: its launcher has no native vision support.")
    vision, manifest = (Path(path).expanduser().resolve() for path in paths)
    check_pair(vision, manifest)
    return ["--native-vision-ptn", str(vision), "--native-vision-manifest", str(manifest)]


VISION_DFLASH_REFUSAL = "Native vision does not support --dflash"


def _launcher_refusal(*options: str) -> str | None:
    """The packaged launcher's argument error for a native .ptn command line with these options.

    The paths are placeholders: the launcher checks option combinations before any path, so a later
    path error still shows the options were accepted. None means the probe could not run, which callers
    count as a refusal.
    """
    try:
        from ._vendor.glimmer import serve_batching

        parse = serve_batching._parse_args
    except (ImportError, AttributeError):
        return None
    absent = "/nonexistent/muse-inference-probe"
    probe = ["--worker-bin", absent, "--model-path", f"{absent}.ptn", "--tokenizer-path", f"{absent}.json",
             "--hf-tokenizer", absent, "--max-context", "4096", "--backend", "native", *options]
    errors = io.StringIO()
    saved = {name: os.environ.get(name) for name in ("NO_COLOR", "PYTHON_COLORS")}
    os.environ.update(NO_COLOR="1", PYTHON_COLORS="0")
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
            parse(probe)
    except SystemExit:
        pass
    except Exception:  # noqa: BLE001 - a probe that cannot run is not an accept
        return None
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    # Only the error line: the usage printed before it names every option.
    return "\n".join(line for line in errors.getvalue().splitlines() if "error:" in line)


@functools.cache
def native_vision_dflash_supported() -> bool:
    """Whether the packaged launcher serves images with DFlash: earlier image launchers refuse the pair."""
    absent = "/nonexistent/muse-inference-probe"
    errors = _launcher_refusal("--native-vision-ptn", f"{absent}-vision.ptn", "--native-vision-manifest", f"{absent}.json",
                               "--dflash", "--dflash-draft", f"{absent}-draft.ptn")
    return errors is not None and VISION_DFLASH_REFUSAL not in errors


@functools.cache
def native_kv_q4_1_supported() -> bool:
    """Whether the packaged launcher stores a .ptn model's KV cache in Q4_1: earlier launchers refuse --kv-storage."""
    errors = _launcher_refusal("--kv-storage", "q4_1")
    return errors is not None and "--kv-storage" not in errors


def server_options(model: Path, settings: Settings) -> list[str]:
    tokenizer = resource_path(settings.tokenizer)
    native = model.suffix == ".ptn"
    if not native and installed_backend() == "rocm":
        raise ValueError(f"This ROCm build serves .ptn models only; {model.name} is an export for the CUDA or Metal build.")
    backend = "native" if native else "cuda" if platform.system() == "Linux" else "mlx"
    options = [
        "--worker-bin",
        str(native_dir() / settings.worker),
        "--model-path",
        str(model),
        "--tokenizer-path",
        str(tokenizer / "tokenizer.json"),
        "--hf-tokenizer",
        str(tokenizer),
        "--backend",
        backend,
        "--model-id",
        settings.model_id,
        "--max-context",
        str(settings.context),
        "--max-sessions",
        str(settings.concurrency),
        "--max-decode-sequences",
        str(settings.concurrency),
        "--max-inflight-requests",
        str(settings.concurrency),
        "--prefix-cache-entries",
        str(settings.prefix_cache_entries),
        "--tool-parser",
        settings.tool_parser,
        "--host",
        settings.host,
        "--port",
        str(settings.port),
    ]
    if settings.prefix_cache_entries > 0 and settings.prefix_checkpoint_prompt_end == "every":
        options.extend(["--prefix-checkpoint-prompt-end", "every"])
    if native:
        # The .ptn holds every weight; a DFlash draft and a vision package are packages of their own.
        device = native_device(settings)
        vision = native_vision_options(settings)
        if vision and settings.dflash and not native_vision_dflash_supported():
            print("DFlash is off: this installation's launcher does not serve images with DFlash.", file=sys.stderr)
            settings = settings.model_copy(update={"dflash": False})
        return options + native_options(settings, device) + vision + native_dflash_options(model, settings, device)
    if settings.dflash and settings.dflash_draft:
        raise ValueError("--dflash-draft is for .ptn models; a .pte carries its own DFlash program.")
    if settings.native_vision_ptn or settings.native_vision_manifest:
        raise ValueError("--native-vision-ptn is for .ptn models; a .pte carries its own vision encoder.")
    if platform.system() == "Linux":
        data = model.with_name("aoti_cuda_blob.ptd")
        if not data.is_file():
            raise ValueError(f"CUDA export data missing: {data}. Keep the .pte and .ptd together.")
        options.extend(["--data-path", str(data)])
    if supports_images(model):
        options.extend(["--pos-embed-path", str(model.with_name("pos_embed.bin"))])
    if settings.dflash:
        options.extend(["--dflash", "--dflash-n-draft", str(settings.dflash_n_draft)])
    if settings.kv_storage is not None:
        options.extend(["--kv-storage", settings.kv_storage])
    return options


#: The Mac worker runs its built-in Helion attention kernels only with this set
#: to 1. Each app starts its worker with it set from its helion_attention setting.
HELION_CACHE_KERNELS_ENV = "ET_MLX_ENABLE_HELION_CACHE_KERNELS"
#: A model exported with Helion linear kernels runs them unless this is 0, and
#: the operator's linears it carries beside them otherwise. Each app starts its
#: worker with it set from its device_optimized_linears setting.
HELION_LINEAR_KERNELS_ENV = "ET_MLX_ENABLE_HELION_LINEAR_KERNELS"


def worker_environment(settings: Settings) -> dict[str, str] | None:
    """The environment an app starts its worker with: this process's, with the
    Helion attention and device-optimized linear settings on a Mac. None
    (elsewhere) inherits it unchanged."""
    if platform.system() != "Darwin":
        return None
    return {
        **os.environ,
        HELION_CACHE_KERNELS_ENV: "1" if settings.helion_attention else "0",
        HELION_LINEAR_KERNELS_ENV: "1" if settings.device_optimized_linears else "0",
    }


ROCM_RUNTIME = "libamdhip64.so.7"
DEFAULT_ROCM = Path("/opt/rocm")


def _site_packages() -> list[Path]:
    return [Path(path) for path in dict.fromkeys(sysconfig.get_path(name) for name in ("platlib", "purelib"))]


def rocm_library_dirs() -> list[Path]:
    """The ROCm runtime for the native worker: AMD's runtime wheels here, else a system ROCm."""
    for site in _site_packages():
        core = site / "_rocm_sdk_core" / "lib"
        if (core / ROCM_RUNTIME).is_file():
            libraries = site / "_rocm_sdk_libraries" / "lib"
            return [core, libraries] if libraries.is_dir() else [core]
    roots = [Path(root) for root in (os.environ.get("ROCM_PATH"),) if root] + [DEFAULT_ROCM]
    return next(([root / "lib"] for root in roots if (root / "lib" / ROCM_RUNTIME).is_file()), [])


def use_rocm_runtime() -> None:
    """Let the native worker load a ROCm runtime that is not on the loader path."""
    paths = [entry for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if entry]
    present = {Path(entry).resolve() for entry in paths}
    missing = [str(library) for library in rocm_library_dirs() if library.resolve() not in present]
    if not missing:
        return
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([*missing, *paths])
    print(f"ROCm runtime: {', '.join(missing)}", file=sys.stderr)


KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")


def _visible(gpus: list[tuple[str, str]], value: str | None) -> list[tuple[str, str]]:
    """The GPUs a *_VISIBLE_DEVICES list keeps, in its order: indices or GPU-<unique id> names.

    The list ends at its first entry that names no GPU, as the ROCm runtime reads it."""
    if value is None:
        return gpus
    kept = []
    for entry in value.split(","):
        entry = entry.strip()
        if entry.isdigit() and int(entry) < len(gpus):
            kept.append(gpus[int(entry)])
        elif match := next((gpu for gpu in gpus if gpu[0] == entry.lower()), None):
            kept.append(match)
        else:
            break
    return kept


def gpu_architectures() -> set[str]:
    """The distinct AMD GPU architectures of the GPUs this process can see, from KFD topology; empty if none.

    ROCR_VISIBLE_DEVICES selects among the GPUs, then HIP_VISIBLE_DEVICES (else CUDA_VISIBLE_DEVICES)
    among those, as the HIP runtime does."""
    gpus = []
    try:
        nodes = sorted(KFD_TOPOLOGY.glob("*/properties"), key=lambda node: int(node.parent.name) if node.parent.name.isdigit() else -1)
    except OSError:
        return set()
    for node in nodes:
        try:
            text = node.read_text()
        except OSError:
            continue  # A container refuses the nodes of GPUs not assigned to it (EPERM).
        fields = dict(line.split(None, 1) for line in text.splitlines() if " " in line)
        try:
            version = int(fields.get("gfx_target_version", "0"))
            unique_id = int(fields.get("unique_id", "0"))
        except ValueError:
            continue
        if version:
            # 90402 -> gfx942, 90010 -> gfx90a: major, then minor and stepping in hex.
            gpus.append((f"gpu-{unique_id:016x}", f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"))
    gpus = _visible(gpus, os.environ.get("ROCR_VISIBLE_DEVICES"))
    hip = os.environ.get("HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
    return {architecture for _, architecture in _visible(gpus, hip)}


def has_rocblas_kernels(directory: Path, architecture: str) -> bool:
    """Whether rocBLAS has GPU kernels for an architecture, in a per-arch folder or by file name."""
    if directory.is_dir() and any((directory / architecture).glob("*")):
        return True
    named = re.compile(rf"[-_]{re.escape(architecture)}\.")
    return directory.is_dir() and any(named.search(path.name) for path in directory.iterdir() if path.is_file())


def missing_rocm_kernels() -> str:
    """Why AMD's ROCm runtime wheels lack rocBLAS kernels for this host's GPUs, or ""."""
    rocblas = next(
        (library / "rocblas" / "library" for library in rocm_library_dirs()
         if library.parent.name == "_rocm_sdk_libraries"),
        None,
    )
    if rocblas is None:
        return ""  # A system ROCm, or no ROCm: nothing to check.
    missing = sorted(arch for arch in gpu_architectures() if not has_rocblas_kernels(rocblas, arch))
    if not missing:
        return ""
    try:
        pin = "==" + metadata.version("rocm-sdk-core")
    except metadata.PackageNotFoundError:
        pin = ""
    packages = " and ".join(f"rocm-sdk-device-{arch}{pin}" for arch in missing)
    return f"the ROCm runtime has no rocBLAS kernels for {', '.join(missing)}; install {packages} from AMD's package index"


# Device types the worker serves on as a GPU; it reports integrated GPUs as igpu.
GPU_DEVICE_TYPES = {"gpu", "igpu"}


def native_report(worker: Path) -> dict | None:
    """The worker's device report, or None for a worker that cannot list its devices."""
    try:
        result = subprocess.run(
            [str(worker), "--backend=native", "--native_list_devices"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0 and "this build has no native backend" in result.stderr:
        raise ValueError("This installation cannot serve .ptn models: its worker lacks ExecuTorch's native backend.")
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    with contextlib.suppress(ValueError):
        report = json.loads(lines[-1]) if lines else None
        if isinstance(report, dict) and report.get("schema") == 1:
            return report
    return None


def resolve_native_device(settings: Settings) -> Settings:
    """Choose the GPU or the CPU from the devices the worker can load."""
    if settings.native_device == "cpu":
        return settings
    report = native_report(native_dir() / settings.worker)
    if report is None:
        return settings
    types = {device.get("type") for device in report.get("devices", [])}
    issues = "; ".join(f"{issue.get('module')}: {issue.get('reason')}" for issue in report.get("issues", []))
    if types & GPU_DEVICE_TYPES:
        # The GPU loads without rocBLAS's kernels for its architecture, but its first GEMM aborts.
        missing_kernels = missing_rocm_kernels()
        if not missing_kernels:
            return settings.model_copy(update={"native_device": "gpu"})
        if settings.native_device == "gpu" or "cpu" not in types:
            raise ValueError(f"The native worker cannot use the GPU: {missing_kernels}")
        print(f"muse-inference: no GPU for the native worker ({missing_kernels}); serving on the CPU.", file=sys.stderr)
        return settings.model_copy(update={"native_device": "cpu"})
    if settings.native_device == "gpu" or "cpu" not in types:
        missing = "GPU" if "cpu" in types else "usable device"
        raise ValueError(f"The native worker found no {missing}: {issues or 'no reason reported'}")
    print(f"muse-inference: no GPU for the native worker ({issues or 'none found'}); serving on the CPU.", file=sys.stderr)
    return settings.model_copy(update={"native_device": "cpu"})


def build_app(model: Path, settings: Settings, *, api_dialect: str, evict_idle_sessions: bool):
    from ._vendor.glimmer import serve_batching as serving

    if model.suffix == ".ptn" and not native_serving_supported():
        raise ValueError("This installation cannot serve .ptn models: its worker lacks ExecuTorch's native backend.")
    if model.suffix == ".ptn" and platform.system() == "Linux":
        use_rocm_runtime()
        settings = resolve_native_device(settings)
    worker_env = worker_environment(settings)
    options = [*server_options(model, settings), "--api-dialect", api_dialect]
    if evict_idle_sessions:
        options.append("--evict-idle-sessions")
    args = serving._parse_args(options)
    # The released 1.0 server used ExecuTorch's patched template (not the HF file).
    # Keep that exact renderer and normalization only for the bundled 1.0 directory.
    if Path(args.hf_tokenizer).resolve() == resource_path("tokenizers/glimmer_1_0").resolve():
        return serving.build_app_from_args(args, worker_env=worker_env)
    from ._glimmer_chat import SelectedTemplate, SelectedTemplateChat

    return serving.build_app_from_args(
        args, template_factory=SelectedTemplate, chat_factory=SelectedTemplateChat, worker_env=worker_env
    )
