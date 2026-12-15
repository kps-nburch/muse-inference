import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("editable", [False, True])
@pytest.mark.parametrize("pip_present", [False, True])
def test_checkout_install_targets_running_interpreter(monkeypatch, editable, pip_present):
    install = runpy.run_path(str(ROOT / "install.py"))["install"]
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object() if pip_present else None)
    monkeypatch.setattr("shutil.which", lambda name: "/path to/uv")
    run = Mock()
    monkeypatch.setattr("subprocess.run", run)
    install(editable=editable)
    cmd = [sys.executable, "-m", "pip", "install"] if pip_present else ["/path to/uv", "pip", "install", "--python", sys.executable]
    run.assert_called_once_with([*cmd, *(["--editable"] if editable else []), "."], cwd=ROOT, check=True)


def test_checkout_install_reports_missing_installer(monkeypatch):
    install = runpy.run_path(str(ROOT / "install.py"))["install"]
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(SystemExit, match="no uv on PATH"):
        install()
