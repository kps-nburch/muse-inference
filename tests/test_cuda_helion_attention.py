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
    env = glimmer.worker_environment(load_settings(overrides))
    assert env.get(glimmer.CUDA_HELION_ATTENTION_ENV) == expected
    # The server's own environment is left as it was.
    assert os.environ.get(glimmer.CUDA_HELION_ATTENTION_ENV) == inherited
