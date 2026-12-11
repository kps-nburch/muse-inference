"""The CUDA exporter's --helion-attention switch."""

import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPORT = runpy.run_path(str(ROOT / "packaging/export_cuda.py"))


def test_helion_attention_export_is_its_own_variant():
    assert EXPORT["variant"](False) == EXPORT["VARIANT"]
    assert EXPORT["variant"](True) == f"{EXPORT['VARIANT']}-helion-attention"


def test_helion_attention_is_an_export_solo_flag():
    # export_solo sets the swap per method (forward_others_helion on, the rest off)
    assert EXPORT["helion_attention_arguments"](True) == ["--helion-attention"]
    assert EXPORT["helion_attention_arguments"](False) == []


def test_the_callers_environment_cannot_turn_the_swap_on():
    env = {EXPORT["HELION_ATTENTION_MODE_ENV"]: "STATIC", EXPORT["HELION_ATTENTION_STRICT_ENV"]: "ON"}
    EXPORT["helion_attention_environment"](env)
    assert env[EXPORT["HELION_ATTENTION_MODE_ENV"]] == "OFF"
    assert env[EXPORT["HELION_ATTENTION_STRICT_ENV"]] == "OFF"


def test_helion_attention_needs_an_sm120_gpu_and_helion():
    check = EXPORT["check_helion_attention"]
    check((12, 0), True)
    with pytest.raises(RuntimeError, match="SM120 GPU .* found 8.0"):
        check((8, 0), True)
    with pytest.raises(RuntimeError, match="needs Helion"):
        check((12, 0), False)
