"""Install this checkout with uv into the Python environment running this script."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def install(*, editable: bool = False) -> None:
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv not found on PATH. Install uv: https://docs.astral.sh/uv/getting-started/installation/")
    command = [uv, "pip", "install", "--python", sys.executable]
    if editable:
        command.append("--editable")
    subprocess.run([*command, "."], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--editable", action="store_true", help="Install the checkout in editable mode")
    install(editable=parser.parse_args().editable)
