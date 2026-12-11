"""Serve exports compatible with the Muse Glimmer batching worker."""

from __future__ import annotations

import os
import platform
from pathlib import Path

from ._pte import has_vision_encoder
from .config import Settings
from .resources import native_dir, resource_path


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


def server_options(model: Path, settings: Settings) -> list[str]:
    tokenizer = resource_path(settings.tokenizer)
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
        "cuda" if platform.system() == "Linux" else "mlx",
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


def build_app(model: Path, settings: Settings, *, api_dialect: str, evict_idle_sessions: bool):
    from ._vendor.glimmer import serve_batching as serving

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
