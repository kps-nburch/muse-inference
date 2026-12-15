"""Serve exports compatible with the Muse Glimmer batching worker."""

from __future__ import annotations

import contextlib
import functools
import io
import os
import platform
import re
import sys
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

from ._pte import has_vision_encoder
from .catalog import DFLASH_DRAFTS
from .config import Settings
from .resources import installed_backend, installed_rocm_version, native_dir, resource_path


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


NVIDIA_DRIVER = Path("/proc/driver/nvidia/version")
AMD_DRIVER = Path("/dev/kfd")


def _hidden(*names: str) -> str | None:
    """The first variable that hides every GPU: an empty list or -1."""
    return next((name for name in names if os.environ.get(name, "unset").strip() in ("", "-1")), None)


def _amd_hidden() -> str | None:
    """ROCr filters AMD GPUs first; HIP then follows HIP_VISIBLE_DEVICES, or CUDA_VISIBLE_DEVICES when that is unset."""
    hip = "HIP_VISIBLE_DEVICES" if "HIP_VISIBLE_DEVICES" in os.environ else "CUDA_VISIBLE_DEVICES"
    return _hidden("ROCR_VISIBLE_DEVICES", hip)


def gpu_available() -> bool:
    # NVIDIA or ROCm drivers; the worker exits if it then finds no ggml GPU device.
    nvidia = NVIDIA_DRIVER.is_file() and not _hidden("CUDA_VISIBLE_DEVICES")
    amd = AMD_DRIVER.exists() and not _amd_hidden()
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
    # The launcher picks the KV cache type per device: F16 on a GPU, F32 on the CPU.
    return ["--native-device", device]


@contextlib.contextmanager
def _uncolored():
    """Python 3.14's argparse colors help and errors when the environment forces color, even into a buffer."""
    saved = {name: os.environ.get(name) for name in ("NO_COLOR", "PYTHON_COLORS")}
    os.environ.update(NO_COLOR="1", PYTHON_COLORS="0")
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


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
    text = io.StringIO()
    try:
        from ._vendor.glimmer import serve_batching

        with _uncolored(), contextlib.redirect_stdout(text), contextlib.suppress(SystemExit):
            serve_batching._parse_args(["--help"])
    except Exception:  # An unusable launcher serves no .ptn.
        return ""
    return text.getvalue()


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
    return options


def server_options(model: Path, settings: Settings) -> list[str]:
    tokenizer = resource_path(settings.tokenizer)
    native = model.suffix == ".ptn"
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
        # The .ptn holds every weight; a DFlash draft is its own package; images are not supported yet.
        device = native_device(settings)
        return options + native_options(settings, device) + native_dflash_options(model, settings, device)
    if settings.dflash_draft:
        # Refused whether DFlash is on or off, so the same flags behave alike on every platform.
        raise ValueError("--dflash-draft is for .ptn models; a .pte carries its own DFlash program.")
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


# The HIP runtime and BLAS libraries a ROCm worker links, by its release line, as packaging/linux.py
# builds the wheel against them; ROCm 10.0 keeps the 7.x sonames.
ROCM_RUNTIME_LIBRARIES = {
    "6": ("libamdhip64.so.6", "libhipblas.so.2", "librocblas.so.4"),
    "7": ("libamdhip64.so.7", "libhipblas.so.3", "librocblas.so.5"),
}
ROCM_SONAMES = {"6": "6", "7": "7", "10": "7"}
DEFAULT_ROCM = Path("/opt/rocm")


class RocmRuntime(NamedTuple):
    libraries: dict[str, Path]  # the directory of each library the worker links
    wheels: bool  # AMD's runtime wheels, not a system ROCm


def _release(version: str | None) -> str | None:
    """A ROCm version's release line, its major version ("10.0.0" -> "10"); None if it has none."""
    match = re.match(r"\s*(\d+)", version or "")
    return str(int(match.group(1))) if match else None


def _wheel_libraries(names: tuple[str, ...], release: str) -> dict[str, Path]:
    """Where AMD's runtime wheels (rocm-sdk-*) of a ROCm release hold these libraries, from their
    installed file lists.

    Every distribution on sys.path counts, user-site installs included; the first to list a
    library wins, as for imports. Wheels of another release, whose libraries can have the same
    names (ROCm 7 and 10), or of no release a version shows, do not count."""
    found: dict[str, Path] = {}
    for distribution in metadata.distributions():
        if not re.sub(r"[-_.]+", "-", distribution.metadata.get("Name") or "").lower().startswith("rocm-sdk-"):
            continue
        if _release(distribution.version) != release:
            continue
        for file in distribution.files or ():
            if file.name in names and file.name not in found and (path := Path(distribution.locate_file(file))).is_file():
                found[file.name] = path.parent
    return found


def rocm_runtime_libraries() -> tuple[str, ...]:
    """The ROCm libraries the packaged worker links, by its wheel's rocm_version; empty if unknown."""
    version = installed_rocm_version()
    line = ROCM_SONAMES.get(version.split(".")[0]) if version else None
    return ROCM_RUNTIME_LIBRARIES[line] if line else ()


def system_rocm_release(root: Path) -> str | None:
    """The release line of the ROCm installed at root, from rocm-core's version header, else its
    .info/version; None if neither shows one."""
    try:
        header = (root / "include/rocm-core/rocm_version.h").read_text(errors="replace")
    except OSError:
        header = ""
    if match := re.search(r"^\s*#\s*define\s+ROCM_VERSION_MAJOR\s+(\d+)\b", header, re.MULTILINE):
        return str(int(match.group(1)))
    try:
        return _release((root / ".info/version").read_text(errors="replace"))
    except OSError:
        return None


def rocm_runtime() -> RocmRuntime | None:
    """The ROCm runtime for the native worker: AMD's runtime wheels if they supply every library it
    links, else the lib directory of $ROCM_PATH or /opt/rocm that does; None if neither does, or
    for a worker of no ROCm release this knows. Either must be of the worker's ROCm release, as
    ROCm 7 and 10 share library names."""
    names = rocm_runtime_libraries()
    if not names:
        return None
    release = _release(installed_rocm_version())
    wheels = _wheel_libraries(names, release)
    if len(wheels) == len(names):
        return RocmRuntime({name: wheels[name] for name in names}, wheels=True)
    roots = [Path(root) for root in (os.environ.get("ROCM_PATH"),) if root] + [DEFAULT_ROCM]
    for root in roots:
        if all((root / "lib" / name).is_file() for name in names) and system_rocm_release(root) == release:
            return RocmRuntime(dict.fromkeys(names, root / "lib"), wheels=False)
    return None


def rocm_library_dirs() -> list[Path]:
    """The ROCm runtime's library directories, the HIP runtime's first; empty without one."""
    runtime = rocm_runtime()
    return list(dict.fromkeys(runtime.libraries.values())) if runtime else []


def use_rocm_runtime(env: dict[str, str] | None) -> dict[str, str] | None:
    """The native worker's environment env (None: this process's) with the ROCm runtime first on
    LD_LIBRARY_PATH unless it already leads there, else env itself; this process's is unchanged."""
    base = os.environ if env is None else env
    paths = [entry for entry in base.get("LD_LIBRARY_PATH", "").split(os.pathsep) if entry]
    libraries = rocm_library_dirs()
    selected = {library.resolve() for library in libraries}
    leading = set()
    for entry in paths:
        if Path(entry).resolve() not in selected:
            break
        leading.add(Path(entry).resolve())
    if leading == selected:
        return env
    # The whole runtime goes first, so the worker never loads one install's HIP beside another's BLAS,
    # nor an earlier directory's copy of its libraries.
    rest = [entry for entry in paths if Path(entry).resolve() not in selected]
    print(f"ROCm runtime: {', '.join(map(str, libraries))}", file=sys.stderr)
    return {**base, "LD_LIBRARY_PATH": os.pathsep.join([*map(str, libraries), *rest])}


def build_app(model: Path, settings: Settings, *, api_dialect: str, evict_idle_sessions: bool):
    from ._vendor.glimmer import serve_batching as serving

    if model.suffix == ".ptn" and not native_serving_supported():
        raise ValueError("This installation cannot serve .ptn models: its worker lacks ExecuTorch's native backend.")
    worker_env = worker_environment(settings)
    if model.suffix == ".ptn" and platform.system() == "Linux":
        worker_env = use_rocm_runtime(worker_env)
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
