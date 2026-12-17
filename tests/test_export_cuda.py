"""The CUDA exporter's checkpoints and Helion options."""

import importlib.metadata
import importlib.util
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPORT = runpy.run_path(str(ROOT / "packaging/export_cuda.py"))
VARIANT = EXPORT["VARIANT"]
TORCHAO_VARIANT = EXPORT["VARIANTS"]["8da4w"]
NVFP4_VARIANT = EXPORT["VARIANTS"]["nvfp4"]


@pytest.mark.parametrize(
    ("checkpoint", "options", "expected"),
    [
        ("gguf", {}, ()),
        ("gguf", {"helion": True}, ("attention",)),  # the GGUF checkpoint has no int4 x int8 linears
        ("gguf", {"attention": True}, ("attention",)),
        ("8da4w", {"helion": True}, ("attention", "q4_gemm")),
        ("8da4w", {"attention": True}, ("attention",)),
        ("8da4w", {"q4_gemm": True}, ("q4_gemm",)),
        ("8da4w", {"q4_gemm": True, "attention": True}, ("attention", "q4_gemm")),
        ("nvfp4", {"helion": True}, ("attention",)),
        ("nvfp4", {"attention": True}, ("attention",)),
    ],
)
def test_helion_options_select_the_checkpoints_swaps(checkpoint, options, expected):
    assert EXPORT["requested_swaps"](checkpoint, **options) == expected


@pytest.mark.parametrize(("checkpoint", "name"), [("gguf", "GGUF"), ("nvfp4", "NVFP4")])
def test_the_q4_gemm_swap_needs_an_8da4w_checkpoint(checkpoint, name):
    with pytest.raises(ValueError, match=f"TorchAO 8da4w checkpoint; the {name} checkpoint has none"):
        EXPORT["requested_swaps"](checkpoint, q4_gemm=True)


@pytest.mark.parametrize(
    ("checkpoint", "swaps", "architecture", "expected"),
    [
        ("gguf", (), None, VARIANT),
        ("8da4w", (), None, TORCHAO_VARIANT),
        ("nvfp4", (), None, "muse-glimmer-nvfp4-128K-text-solo-cuda"),
        ("gguf", ("attention",), "sm120", f"{VARIANT}-helion-sm120"),
        ("gguf", ("attention",), "sm89", f"{VARIANT}-helion-sm89"),
        ("8da4w", ("attention", "q4_gemm"), "sm120", f"{TORCHAO_VARIANT}-helion-sm120"),
        ("8da4w", ("attention", "q4_gemm"), "sm89", f"{TORCHAO_VARIANT}-helion-sm89"),
        ("nvfp4", ("attention",), "sm120", f"{NVFP4_VARIANT}-helion-sm120"),
        # some of an 8da4w checkpoint's swaps: the variant says which
        ("8da4w", ("attention",), "sm120", f"{TORCHAO_VARIANT}-helion-attention-sm120"),
        ("8da4w", ("q4_gemm",), "sm89", f"{TORCHAO_VARIANT}-helion-q4-gemm-sm89"),
    ],
)
def test_variant_names_the_checkpoint_and_the_helion_architecture(checkpoint, swaps, architecture, expected):
    assert EXPORT["variant"](checkpoint, swaps, architecture) == expected


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_nvfp4_exports_on_native_fp4_gpus(capability):
    EXPORT["check_nvfp4"](capability, "sequence")


@pytest.mark.parametrize("capability", [(8, 9), (8, 0), (9, 0)])
def test_nvfp4_export_refuses_gpus_without_native_fp4(capability):
    # the pinned ExecuTorch has no NVFP4 kernels for them
    with pytest.raises(RuntimeError, match=rf"native FP4 .* found {capability[0]}\.{capability[1]}"):
        EXPORT["check_nvfp4"](capability, "sequence")


def test_nvfp4_kv_needs_the_sequence_layout():
    with pytest.raises(ValueError, match="--kv-layout sequence"):
        EXPORT["check_nvfp4"]((12, 0), "cell")


def test_nvfp4_exports_nvfp4_kv_and_mxfp8_attention_activations_by_default():
    assert EXPORT["NVFP4_KV_CACHE_DTYPE"] == "nvfp4"
    assert EXPORT["NVFP4_ATTN_ACT"] == "mxfp8" and EXPORT["NVFP4_ATTN_ACTS"] == ("bf16", "mxfp8")


def fake_executorch(root, nvfp4):
    """An export environment whose ExecuTorch tells every checkpoint's scheme the given way."""
    package = root / "executorch/examples/models/muse_glimmer/export"
    package.mkdir(parents=True)
    for directory in [package, *package.parents]:
        if directory == root:
            break
        (directory / "__init__.py").touch()
    (package / "common.py").write_text(f"def is_nvfp4_torchao_checkpoint(path):\n    return {nvfp4}\n")
    return {"PYTHONPATH": str(root)}


@pytest.mark.parametrize(("nvfp4", "expected"), [(True, "nvfp4"), (False, "8da4w")])
def test_a_torchao_directory_is_told_apart_as_export_solo_does(tmp_path, nvfp4, expected):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.pt").touch()
    (checkpoint / "params.json").touch()
    env = fake_executorch(tmp_path / "env", nvfp4)
    assert EXPORT["torchao_scheme"](checkpoint, cwd=tmp_path, env=env) == expected


@pytest.mark.parametrize(("capability", "expected"), [((12, 0), "sm120"), ((8, 9), "sm89")])
def test_helion_exports_on_sm120_and_sm89(capability, expected):
    assert EXPORT["helion_architecture"](capability) == expected


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0), (12, 1), (8, 6)])
def test_helion_export_refuses_other_gpus(capability):
    with pytest.raises(RuntimeError, match=rf"found {capability[0]}\.{capability[1]}"):
        EXPORT["helion_architecture"](capability)


@pytest.mark.parametrize(
    ("version", "supported"),
    [
        ("1.6.4", True),
        ("1.6.4.post1", True),
        ("1.6.4+cu132", True),
        ("1.6.5", True),
        ("1.7.0", True),
        ("2.0.0", True),
        ("1.6.4.dev20261210", False),  # Helion main before the release
        ("1.6.4rc1", False),
        ("1.6.3", False),
        ("1.5.9", False),
        ("main", False),
    ],
)
def test_helion_version_is_1_6_4_or_newer(version, supported):
    assert EXPORT["helion_version_supported"](version) is supported


class FakeDistribution:
    def __init__(self, version, direct_url=None):
        self.version = version
        self.direct_url = direct_url

    def read_text(self, name):
        assert name == "direct_url.json"
        return self.direct_url


def test_helion_provenance_records_the_installed_helion(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: FakeDistribution("1.6.4"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert EXPORT["helion_provenance"]() == {"version": "1.6.4"}
    url = '{"url": "https://example.com/helion", "vcs_info": {"commit_id": "abc"}}'
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: FakeDistribution("1.6.4", url))
    assert EXPORT["helion_provenance"]() == {
        "version": "1.6.4", "source": {"url": "https://example.com/helion", "commit": "abc"},
    }


def test_helion_provenance_refuses_a_missing_or_old_helion(monkeypatch):
    def missing(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(importlib.metadata, "distribution", missing)
    with pytest.raises(RuntimeError, match=r"helion\[cute\]==1\.6\.4"):
        EXPORT["helion_provenance"]()
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: FakeDistribution("1.6.4.dev3"))
    with pytest.raises(RuntimeError, match="found Helion 1.6.4.dev3"):
        EXPORT["helion_provenance"]()
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: FakeDistribution("1.6.4"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="CuTe DSL"):
        EXPORT["helion_provenance"]()


LOG = [
    "2026-12-16 10:00:00 INFO helion_attention_swap: layer 0: sliding on the plan from 192 rows\n",
    "2026-12-16 10:00:01 WARNING helion_attention_swap: global=8, sliding=40\n",
    "2026-12-16 10:00:02 WARNING helion_q4_zpf16_a8_swap: q4_zpf16_a8_gate_up_prefill=48, q4_zpf16_a8_gemm_prefill=144\n",
    "2026-12-16 10:00:03 WARNING helion_q4_zpf16_a8_swap: q4_zpf16_a8_gate_up_prefill=48, q4_zpf16_a8_gemm_prefill=144\n",
    "2026-12-16 10:00:04 WARNING helion_attention_swap: 1 attention calls keep sdpa_varlen for a reason other than the plan's design (47 are on the plan):\n",
]


def test_swap_counts_add_up_each_methods_count_line():
    assert EXPORT["swap_counts"](LOG) == {
        "attention": {"global": 8, "sliding": 40},
        "q4_gemm": {"q4_zpf16_a8_gate_up_prefill": 96, "q4_zpf16_a8_gemm_prefill": 288},
    }


def test_an_nvfp4_export_fails_unless_its_global_layers_swap():
    nvfp4 = EXPORT["swap_counts"](["WARNING helion_attention_swap: global_nvfp4_fused=13, sliding=39\n"])
    assert nvfp4["attention"] == {"global_nvfp4_fused": 13, "sliding": 39}
    EXPORT["check_swaps"](("attention",), nvfp4, nvfp4_kv=True)
    sliding = EXPORT["swap_counts"](["WARNING helion_attention_swap: sliding=39\n"])
    with pytest.raises(RuntimeError, match="NVFP4 global layers on sdpa_varlen"):
        EXPORT["check_swaps"](("attention",), sliding, nvfp4_kv=True)
    EXPORT["check_swaps"](("attention",), sliding)


def test_an_export_fails_when_a_requested_swap_swapped_nothing():
    counts = EXPORT["swap_counts"](LOG[:2])
    EXPORT["check_swaps"](("attention",), counts)
    with pytest.raises(RuntimeError, match=r"--helion-q4-gemm: its log has no 'helion_q4_zpf16_a8_swap"):
        EXPORT["check_swaps"](("attention", "q4_gemm"), counts)
    with pytest.raises(RuntimeError, match="--helion-attention"):
        EXPORT["check_swaps"](("attention",), EXPORT["swap_counts"]([]))


def test_run_export_passes_the_log_through_and_keeps_the_count_lines(tmp_path, capfd):
    script = "import sys\n" + "".join(f"sys.stderr.write({line!r})\n" for line in LOG) + "print('done')\n"
    counts = EXPORT["run_export"]([sys.executable, "-c", script], cwd=tmp_path, env={})
    assert counts == LOG[1:4]
    output = capfd.readouterr()
    assert output.err == "".join(LOG) and output.out == "done\n"
    with pytest.raises(subprocess.CalledProcessError):
        EXPORT["run_export"]([sys.executable, "-c", "raise SystemExit(3)"], cwd=tmp_path, env={})


@pytest.mark.parametrize("scheme", ["8da4w", "nvfp4"])
def test_a_torchao_checkpoint_is_exported_from_its_directory(tmp_path, scheme):
    with pytest.raises(ValueError, match="lacks params.json"):
        (tmp_path / "model.pt").write_bytes(b"weights")
        EXPORT["checkpoint_source"](tmp_path, scheme)
    (tmp_path / "params.json").write_text("{}")
    arguments, provenance = EXPORT["checkpoint_source"](tmp_path, scheme)
    assert arguments == ["--torchao", str(tmp_path)]
    assert provenance["source_format"] == f"torchao-{scheme}"
    assert provenance["source_files"]["model.pt"]["bytes"] == 7
    assert set(provenance["source_files"]) == {"model.pt", "params.json"}


def test_a_gguf_checkpoint_must_be_the_pinned_one(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="pinned 17G GGUF"):
        EXPORT["checkpoint_source"](gguf)


def test_helion_options_are_validated_before_the_export(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.touch()
    run = [sys.executable, str(ROOT / "packaging/export_cuda.py"), "--checkpoint", str(gguf)]
    result = subprocess.run([*run, "--helion-q4-gemm"], capture_output=True, text=True)
    assert result.returncode == 2 and "TorchAO 8da4w checkpoint" in result.stderr
    result = subprocess.run([*run, "--helion", "--kv-layout", "cell"], capture_output=True, text=True)
    assert result.returncode == 2 and "--kv-layout sequence" in result.stderr
    result = subprocess.run([*run, "--nvfp4-attn-act", "bf16"], capture_output=True, text=True)
    assert result.returncode == 2 and "NVFP4 checkpoints" in result.stderr


def test_the_helion_export_extra_pins_the_exporters_helion():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["optional-dependencies"]["helion-export"] == [EXPORT["HELION_REQUIREMENT"]]
