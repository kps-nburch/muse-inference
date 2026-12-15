"""Install this checkout into the Python environment running this script."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def install(*, editable: bool = False) -> None:
    if importlib.util.find_spec("pip") is not None:
        command = [sys.executable, "-m", "pip", "install"]
    elif uv := shutil.which("uv"):
        command = [uv, "pip", "install", "--python", sys.executable]
    else:
        raise SystemExit(f"No pip in {sys.executable} and no uv on PATH. Activate a uv or pip-equipped environment.")
    if editable:
        command.append("--editable")
    subprocess.run([*command, "."], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editable", action="store_true", help="Install the checkout in editable mode")
    install(editable=parser.parse_args().editable)
