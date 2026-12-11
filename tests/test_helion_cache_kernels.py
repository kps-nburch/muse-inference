"""The Mac worker builds in the Helion attention kernels and the server runs them by default."""

import os
import platform
import runpy
from pathlib import Path

import pytest
from muse_inference import glimmer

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
    ("system", "preset", "expected"),
    [
        ("Darwin", None, "1"),
        ("Darwin", "0", "0"),
        ("Linux", None, None),
    ],
)
def test_server_runs_the_kernels_unless_the_environment_says_otherwise(
    monkeypatch, system, preset, expected
):
    monkeypatch.setattr(platform, "system", lambda: system)
    if preset is None:
        monkeypatch.delenv(glimmer.HELION_CACHE_KERNELS_ENV, raising=False)
    else:
        monkeypatch.setenv(glimmer.HELION_CACHE_KERNELS_ENV, preset)
    glimmer.enable_helion_cache_kernels()
    assert os.environ.get(glimmer.HELION_CACHE_KERNELS_ENV) == expected
