"""The helion_attention setting reaches the CUDA worker, which runs an export's Helion attention prefill method."""

import os
import platform

import pytest
from muse_inference import glimmer
from muse_inference.config import load_settings


@pytest.mark.parametrize(
    ("system", "overrides", "inherited", "expected"),
    [
        ("Linux", {}, None, "1"),  # on by default
        ("Linux", {"helion_attention": False}, None, "0"),
        ("Linux", {}, "0", "1"),  # the setting decides, not the inherited environment
        ("Darwin", {}, None, None),  # the Mac worker has no CUDA method to pick
    ],
)
def test_helion_attention_setting_reaches_the_cuda_worker(
    monkeypatch, system, overrides, inherited, expected
):
    monkeypatch.setattr(platform, "system", lambda: system)
    if inherited is None:
        monkeypatch.delenv(glimmer.CUDA_HELION_ATTENTION_ENV, raising=False)
    else:
        monkeypatch.setenv(glimmer.CUDA_HELION_ATTENTION_ENV, inherited)
    glimmer.apply_helion_attention(load_settings(overrides))
    assert os.environ.get(glimmer.CUDA_HELION_ATTENTION_ENV) == expected


@pytest.mark.parametrize(("system", "expected"), [("Linux", True), ("Darwin", False)])
def test_helion_attention_is_a_cuda_backend_setting(monkeypatch, system, expected):
    monkeypatch.setattr(platform, "system", lambda: system)
    assert load_settings({}).helion_attention is expected


def test_helion_attention_is_a_serve_flag():
    from muse_inference import cli

    assert cli.parser().parse_args(["serve", "--no-helion-attention"]).helion_attention is False
    assert cli.parser().parse_args(["serve"]).helion_attention is None
