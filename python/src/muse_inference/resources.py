import json
from pathlib import Path


def resource_path(name: str) -> Path:
    source = Path(__file__).resolve()
    root = source.parents[3]
    if source == root / "python/src/muse_inference/resources.py":
        return root / name
    return source.parent / name


def native_dir() -> Path:
    return Path(__file__).with_name("_native")


def installed_backend() -> str | None:
    """The backend the packaged worker was built for, as the wheel's provenance records it."""
    try:
        provenance = json.loads((Path(__file__).with_name("_vendor") / "provenance.json").read_text())
    except (OSError, ValueError):
        return None
    return provenance.get("backend") if isinstance(provenance, dict) else None


def served_model_suffix() -> str:
    """The model format this build serves: .ptn for the ROCm build, .pte for the CUDA and Metal builds."""
    return ".ptn" if installed_backend() == "rocm" else ".pte"
