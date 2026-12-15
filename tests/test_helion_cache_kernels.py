"""The Metal worker uses eligible optimized kernels by default; developers can force a fallback."""

import os
import platform
import runpy
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest
from muse_inference import glimmer
from muse_inference.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
ATTENTION = "ET_MLX_ENABLE_HELION_CACHE_KERNELS"
LINEARS = "ET_MLX_ENABLE_HELION_LINEAR_KERNELS"


def test_worker_builds_in_the_pinned_helion_attention_kernels(tmp_path):
    build = runpy.run_path(str(ROOT / "packaging/build_native.py"))
    for name in build["HELION_CACHE_KERNELS"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    sources = build["helion_cache_kernel_sources"](tmp_path).split(";")
    assert sources == [str(tmp_path / name) for name in build["HELION_CACHE_KERNELS"]]


def test_worker_build_refuses_a_checkout_without_the_kernels(tmp_path):
    build = runpy.run_path(str(ROOT / "packaging/build_native.py"))
    with pytest.raises(RuntimeError, match="lacks the Helion attention kernels"):
        build["helion_cache_kernel_sources"](tmp_path)


@pytest.mark.parametrize(("overrides", "expected"), [
    ({}, ("1", "1")),
    ({ATTENTION: "0"}, ("0", "1")),
    ({LINEARS: "0"}, ("1", "0")),
    ({ATTENTION: "0", LINEARS: "0"}, ("0", "0")),
])
def test_metal_kernel_environment(monkeypatch, overrides, expected):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    for name in (ATTENTION, LINEARS):
        monkeypatch.delenv(name, raising=False)
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    env = glimmer.worker_environment()
    assert (env[ATTENTION], env[LINEARS]) == expected
    assert {k: os.environ[k] for k in (ATTENTION, LINEARS) if k in os.environ} == overrides


def test_non_metal_worker_inherits_environment_unchanged(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setenv(LINEARS, "0")
    assert glimmer.worker_environment() is None


def test_spawned_workers_use_the_environment_at_app_creation(tmp_path, monkeypatch):
    if find_spec("muse_inference._vendor") is None:
        pytest.skip("Unstaged source checkout: needs the staged serving runtime")
    from fastapi.testclient import TestClient

    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(glimmer, "native_dir", lambda: tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv(ATTENTION, raising=False)
    monkeypatch.delenv(LINEARS, raising=False)
    worker = tmp_path / "env_worker"
    worker.write_text(
        f"#!{sys.executable}\n"
        + f"""
import json, os, sys
with open({str(tmp_path / "spawned")!r}, "a") as log:
    log.write(" ".join(os.environ.get(name, "unset") for name in ({ATTENTION!r}, {LINEARS!r})) + "\\n")
print(json.dumps({{"ready": True, "multiplexed": True}}), flush=True)
for line in sys.stdin:
    pass
"""
    )
    worker.chmod(0o700)
    model = tmp_path / "unused.pte"
    model.touch()
    settings = load_settings({"worker": worker.name})
    default = glimmer.build_app(model, settings, api_dialect="openai", evict_idle_sessions=False)
    monkeypatch.setenv(LINEARS, "0")
    fallback = glimmer.build_app(model, settings, api_dialect="openai", evict_idle_sessions=False)
    with TestClient(default):
        pass
    with TestClient(fallback):
        pass
    assert (tmp_path / "spawned").read_text().splitlines() == ["1 1", "1 0"]
