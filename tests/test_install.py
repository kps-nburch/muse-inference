import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("editable", [False, True])
def test_checkout_install_targets_running_interpreter(monkeypatch, editable):
    install = runpy.run_path(str(ROOT / "install.py"))["install"]
    monkeypatch.setattr("shutil.which", lambda name: "/path to/uv")
    run = Mock()
    monkeypatch.setattr("subprocess.run", run)
    install(editable=editable)
    cmd = ["/path to/uv", "pip", "install", "--python", sys.executable]
    run.assert_called_once_with([*cmd, *(["--editable"] if editable else []), "."], cwd=ROOT, check=True)


def test_checkout_install_reports_missing_uv(monkeypatch):
    install = runpy.run_path(str(ROOT / "install.py"))["install"]
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(SystemExit, match="uv not found on PATH"):
        install()
