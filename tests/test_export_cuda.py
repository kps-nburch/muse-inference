"""Release policy at the boundary to ExecuTorch's cuda_artifacts CLI.

Checkpoint detection, GPU and swap eligibility, NVFP4 defaults, swap counts and
half compatibility belong to the pinned exporter, not a second implementation here.
"""

import hashlib
import json
import os
import platform
import runpy
import shutil
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
PIN = {"repository": "test-repo", "revision": "a" * 40}
MODULE = "executorch.examples.models.muse_glimmer.export.cuda_artifacts"
GGUF = "muse-glimmer-k-quant-17G-128K-text-solo-cuda"
INT4 = "muse-glimmer-8da4w-128K-text-solo-cuda"
NVFP4 = "muse-glimmer-nvfp4-128K-text-solo-cuda"
ATTENTION = "--helion-attention"
GEMM = "--helion-q4-gemm"

# A real subprocess, with responses supplied by each test rather than inferred from the flags.
FAKE_MODULE = '''
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
with Path("calls.jsonl").open("a") as f:
    print(json.dumps([args, os.environ["PYTHONPATH"]]), file=f)
if "ERROR" in os.environ:
    print(os.environ["ERROR"], file=sys.stderr)
    sys.exit(2)
if "--plan-only" in args:
    print("checkpoint inspected")
    print(os.environ["PLAN"])
    sys.exit(0)
out = Path(args[args.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
name = args[args.index("--output-name") + 1]
(out / name).touch()
(out / "aoti_cuda_blob.ptd").touch()
(out / "export_metadata.json").write_text(os.environ["METADATA"])
'''


@pytest.fixture
def wrapper(tmp_path, monkeypatch):
    # Use the source-distribution path through the real package pin reader, never the local submodule.
    source = tmp_path / "third-party/executorch"
    module = source / "src" / Path(*MODULE.split(".")).with_suffix(".py")
    module.parent.mkdir(parents=True)
    (source / "src/executorch/__init__.py").touch()  # Ignore any installed ExecuTorch package.
    module.write_text(FAKE_MODULE)
    (source / "CMakePresets.json").touch()
    (source / "torch_pin.py").write_text('TORCH_VERSION = "2.15.0"\n')
    (source.parent / "executorch-source.json").write_text(json.dumps(PIN))
    (tmp_path / "packaging").mkdir()
    for name in ("export_cuda.py", "source.py"):
        shutil.copy2(ROOT / "packaging" / name, tmp_path / "packaging" / name)
    main = runpy.run_path(str(tmp_path / "packaging/export_cuda.py"))["main"]
    sdk = tmp_path / "sdk"

    def stage(checkout, env):
        assert checkout == source
        sdk.mkdir()
        env["PYTHONPATH"] = os.pathsep.join([str(sdk), str(source / "src")])

    monkeypatch.setitem(main.__globals__, "prepare_sdk", stage)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    torch = SimpleNamespace(__version__="2.15.0+cu132", version=SimpleNamespace(cuda="13.2"),
                            cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    nvcc = tmp_path / "bin/nvcc"
    nvcc.parent.mkdir()
    nvcc.write_text('#!/bin/sh\necho "CUDA 13.2"\n')
    nvcc.chmod(0o755)
    monkeypatch.delenv("ERROR", raising=False)
    monkeypatch.setenv("PLAN", json.dumps({"scheme": "gguf", "architecture": "sm89", "fat_half": None}))
    metadata = {"executorch_revision": PIN["revision"], "artifacts": [{"sha256": "upstream"}],
                "source_files": {"weights": {"sha256": "original"}}, "helion": {"swaps": {}}, "extra": 42}
    monkeypatch.setenv("METADATA", json.dumps(metadata))
    calls = source / "calls.jsonl"
    return SimpleNamespace(main=main, source=source, sdk=sdk, metadata=metadata,
                           calls=lambda: [json.loads(line) for line in calls.read_text().splitlines()])


@pytest.mark.parametrize(("scheme", "arch", "half", "flags", "name"), [
    ("gguf", "sm89", None, [], GGUF),
    ("gguf", "sm89", None, [ATTENTION], GGUF + "-helion-sm89"),
    ("gguf", "sm120", None, [ATTENTION], GGUF + "-helion-sm120"),
    ("8da4w", "sm89", None, [], INT4),
    ("8da4w", "sm89", "sm89", [ATTENTION], INT4 + "-half-sm89"),
    ("8da4w", "sm89", "sm89", [ATTENTION, GEMM], INT4 + "-half-sm89"),
    ("8da4w", "sm120", "sm120", [ATTENTION, GEMM], INT4 + "-half-sm120"),
    ("nvfp4", "sm120", None, [], NVFP4),
    ("nvfp4", "sm120", None, [ATTENTION], NVFP4 + "-helion-sm120"),
    ("nvfp4", "sm120", None, [ATTENTION, "--nvfp4-attn-act", "bf16"], NVFP4 + "-helion-sm120"),
    ("nvfp4", "sm120", None, ["--nvfp4-attn-act", "mxfp8"], NVFP4),
])
def test_plan_then_export(wrapper, tmp_path, monkeypatch, scheme, arch, half, flags, name):
    checkpoint = tmp_path / "input path"
    if scheme == "gguf":
        checkpoint.write_bytes(b"GGUF")
        monkeypatch.setitem(wrapper.main.__globals__, "SOURCE_BYTES", 4)
        monkeypatch.setitem(wrapper.main.__globals__, "SOURCE_SHA256", hashlib.sha256(b"GGUF").hexdigest())
    else:
        checkpoint.mkdir()
    monkeypatch.setenv("PLAN", json.dumps({"scheme": scheme, "architecture": arch, "fat_half": half}))
    wrapper.main(["--checkpoint", str(checkpoint), *flags])
    out = tmp_path / "dist/models" / name
    args = ["--checkpoint", str(checkpoint), "--forward-sizes", "1,4", "--max-seq-len", "131072",
            "--max-step-tokens", "4096", "--max-cells", "131072", "--kv-layout", "sequence",
            "--max-kv-seqs", "16", "--8da4w-helion-capability", "8.9", *flags]
    final = [*args, "--output-dir", str(out), "--output-name", name + ".pte", "--executorch-revision", PIN["revision"]]
    src = str(wrapper.source / "src")
    assert wrapper.calls() == [[[*args, "--plan-only"], src], [final, str(wrapper.sdk) + os.pathsep + src]]
    expected = {**wrapper.metadata, "executorch_repository": PIN["repository"], "cuda_toolkit": "CUDA 13.2",
                "export_command": ["-m", MODULE, *final]}
    if scheme == "gguf":
        expected.update(source_repository="meta-models/Muse-Glimmer-30B-GGUF",
                        source_revision="b44f1072cf75e918a1b82a3a17b45c4389b076e7")
    assert json.loads((out / "provenance.json").read_text()) == expected
    assert json.loads((out / "export_metadata.json").read_text()) == wrapper.metadata


def test_export_overrides_are_identical_for_plan_and_execution(wrapper, tmp_path, monkeypatch):
    monkeypatch.setenv("PLAN", json.dumps({"scheme": "8da4w", "architecture": "sm89", "fat_half": None}))
    output = tmp_path / "custom"
    wrapper.main(["--checkpoint", str(tmp_path), "--forward-sizes", "1,2,4", "--max-step-tokens", "512",
                  "--max-cells", "8192", "--kv-layout", "cell", "--max-kv-seqs", "24", "--output-dir", str(output)])
    (plan, _), (run, _) = wrapper.calls()
    assert plan[:-1] == run[:-6]
    assert run[2:14] == ["--forward-sizes", "1,2,4", "--max-seq-len", "131072", "--max-step-tokens", "512",
                         "--max-cells", "8192", "--kv-layout", "cell", "--max-kv-seqs", "24"]
    assert run[-6:-2] == ["--output-dir", str(output), "--output-name", INT4 + ".pte"]


@pytest.mark.parametrize("flags", [[GEMM], [ATTENTION, GEMM], ["--max-step-tokens", "0"], ["--max-kv-seqs", "0"]])
def test_plan_errors_pass_through_without_staging(wrapper, tmp_path, monkeypatch, capfd, flags):
    monkeypatch.setenv("ERROR", "upstream checkpoint or option error")
    with pytest.raises(SystemExit) as error:
        wrapper.main(["--checkpoint", str(tmp_path), *flags])
    assert error.value.code == 2
    assert capfd.readouterr().err.strip() == "upstream checkpoint or option error"
    [(plan, _)] = wrapper.calls()
    assert plan[-1] == "--plan-only" and all(arg in plan for arg in flags)
    assert not wrapper.sdk.exists() and not (tmp_path / "dist").exists()


def test_invalid_plan_stops_before_staging(wrapper, tmp_path, monkeypatch):
    monkeypatch.setenv("PLAN", "not a plan")
    with pytest.raises(RuntimeError, match="did not return a CUDA export plan"):
        wrapper.main(["--checkpoint", str(tmp_path)])
    assert not wrapper.sdk.exists()


def test_pinned_gguf_checksum_checked_after_plan_before_sdk(wrapper, tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "model.gguf"
    checkpoint.write_bytes(b"bad!")
    monkeypatch.setitem(wrapper.main.__globals__, "SOURCE_BYTES", 4)
    with pytest.raises(SystemExit) as error:
        wrapper.main(["--checkpoint", str(checkpoint)])
    assert error.value.code == 2 and "pinned 17G GGUF" in capsys.readouterr().err
    assert len(wrapper.calls()) == 1 and not wrapper.sdk.exists()


@pytest.mark.parametrize(("torch_version", "cuda"), [("2.14.0", "13.2"), ("2.15.0", "13.4")])
def test_export_checks_the_pinned_wheel(wrapper, tmp_path, monkeypatch, torch_version, cuda):
    monkeypatch.setenv("PLAN", json.dumps({"scheme": "8da4w", "architecture": "sm89", "fat_half": None}))
    sys.modules["torch"].__version__ = torch_version
    sys.modules["torch"].version.cuda = cuda
    with pytest.raises(RuntimeError, match=r"torch 2.15.0\+cu132"):
        wrapper.main(["--checkpoint", str(tmp_path)])
    assert not wrapper.sdk.exists()


def test_merge_delegates_both_directories_in_user_order_without_plan_or_gpu(wrapper, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    (tmp_path / "bin/nvcc").unlink()
    halves = [str(tmp_path / s) for s in ("sm120", "sm89")]
    wrapper.main(["--merge", *halves])
    out = tmp_path / "dist/models" / INT4
    args = ["--merge", *halves, "--output-dir", str(out), "--output-name", INT4 + ".pte",
            "--executorch-revision", PIN["revision"]]
    assert wrapper.calls() == [[args, os.pathsep.join([str(wrapper.sdk), str(wrapper.source / "src")])]]
    assert json.loads((out / "provenance.json").read_text()) == {
        **wrapper.metadata, "executorch_repository": PIN["repository"], "merge_command": ["-m", MODULE, *args],
    }


def test_merge_error_does_not_publish_provenance(wrapper, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("ERROR", "upstream: incompatible halves")
    out = tmp_path / "custom"
    with pytest.raises(SystemExit) as error:
        wrapper.main(["--merge", "x", "y", "--output-dir", str(out)])
    assert error.value.code == 2 and capfd.readouterr().err.strip() == "upstream: incompatible halves"
    assert not (out / "provenance.json").exists()


@pytest.mark.parametrize("args", [
    ["--checkpoint", "x", "--helion"], ["--checkpoint", "x", "--helion-a"],
    ["--merge", "a", "b", ATTENTION], ["--merge", "a", "b", GEMM],
    ["--merge", "a", "b", "--max-step-tokens", "4096"], ["--merge", "a", "b", "--checkpoint", "x"],
])
def test_wrapper_rejects_abbreviations_and_mixed_modes(monkeypatch, args):
    main = runpy.run_path(str(ROOT / "packaging/export_cuda.py"))["main"]
    monkeypatch.setitem(main.__globals__, "create_artifact", lambda **kwargs: pytest.fail("must not export"))
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_helion_is_pinned_only_for_export():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["optional-dependencies"]["helion-export"] == ["helion[cute]==1.6.4"]
    assert not any(item.startswith("helion") for item in project["dependencies"])
