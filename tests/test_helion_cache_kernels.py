"""The Mac worker builds in the Helion attention kernels and the server runs them by default."""

import os
import platform
import runpy
from pathlib import Path

import pytest
from muse_inference import glimmer
from muse_inference.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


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


@pytest.mark.parametrize(
    ("system", "overrides", "inherited", "expected"),
    [
        ("Darwin", {}, None, "1"),  # on by default
        ("Darwin", {"helion_attention": False}, None, "0"),
        ("Darwin", {}, "0", "1"),  # the setting decides, not the inherited environment
        ("Linux", {}, None, None),  # CUDA workers have no such kernels
    ],
)
def test_helion_attention_setting_reaches_the_worker(
    monkeypatch, system, overrides, inherited, expected
):
    monkeypatch.setattr(platform, "system", lambda: system)
    if inherited is None:
        monkeypatch.delenv(glimmer.HELION_CACHE_KERNELS_ENV, raising=False)
    else:
        monkeypatch.setenv(glimmer.HELION_CACHE_KERNELS_ENV, inherited)
    glimmer.apply_helion_attention(load_settings(overrides))
    assert os.environ.get(glimmer.HELION_CACHE_KERNELS_ENV) == expected


@pytest.mark.parametrize(("system", "expected"), [("Darwin", True), ("Linux", False)])
def test_helion_attention_is_a_metal_backend_setting(monkeypatch, system, expected):
    monkeypatch.setattr(platform, "system", lambda: system)
    assert load_settings({}).helion_attention is expected


def test_helion_attention_is_a_serve_flag():
    from muse_inference import cli

    assert cli.parser().parse_args(["serve", "--no-helion-attention"]).helion_attention is False
    assert cli.parser().parse_args(["serve"]).helion_attention is None
