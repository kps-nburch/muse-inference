"""One helion_kernels switch controls the CUDA worker's entire Helion prefill method."""

import io
import os
import platform
import subprocess

import pytest
from muse_inference import download, glimmer
from muse_inference._pte import helion_attention_capability
from muse_inference.catalog import ModelSource
from muse_inference.config import load_settings


@pytest.mark.parametrize(
    ("system", "overrides", "inherited", "expected"),
    [
        ("Linux", {}, None, "1"),  # on by default
        ("Linux", {"helion_kernels": False}, None, "0"),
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


# The values the CUDA worker takes; any other value fails its load (cuda_executor.cpp).
WORKER_VALUES = {"0", "false", "off", "no", "1", "true", "on", "yes"}


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("inherited", [None, "maybe", "ON"])
def test_the_worker_gets_a_value_it_takes(monkeypatch, enabled, inherited):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    if inherited is None:
        monkeypatch.delenv(glimmer.CUDA_HELION_ATTENTION_ENV, raising=False)
    else:
        monkeypatch.setenv(glimmer.CUDA_HELION_ATTENTION_ENV, inherited)
    env = glimmer.worker_environment(load_settings({"helion_kernels": enabled}))
    assert env[glimmer.CUDA_HELION_ATTENTION_ENV] in WORKER_VALUES
    assert env[glimmer.CUDA_HELION_ATTENTION_ENV] == ("1" if enabled else "0")


@pytest.mark.parametrize(("config", "flag", "expected"), [
    (None, None, True),
    (False, None, False),
    (True, "--no-helion-kernels", False),
    (False, "--helion-kernels", True),
])
def test_serve_cuda_kernel_precedence(tmp_path, monkeypatch, config, flag, expected):
    from muse_inference import cli, runtime

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    model = tmp_path / "model.pte"
    model.touch()
    model.with_name("aoti_cuda_blob.ptd").touch()
    args = ["serve", "--model", str(model)]
    if config is not None:
        path = tmp_path / "serve.toml"
        path.write_text(f"[backends.metal]\nhelion_attention = false\n[backends.cuda]\nhelion_kernels = {str(config).lower()}\n")
        args += ["--config", str(path)]
    if flag:
        args.append(flag)
    workers = []
    monkeypatch.setattr(runtime, "serve", lambda model, settings: workers.append(glimmer.worker_environment(settings)))
    assert cli.main(args) == 0
    assert workers[0]["ET_CUDA_ENABLE_HELION_ATTENTION"] == ("1" if expected else "0")


def test_cuda_config_overrides_model_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    defaults = {"helion_kernels": False}
    assert not load_settings({}, model_defaults=defaults).helion_kernels
    config = tmp_path / "serve.toml"
    config.write_text("helion_kernels = false\n[backends.cuda]\nhelion_kernels = true\n")
    assert load_settings({}, config, model_defaults=defaults).helion_kernels


@pytest.mark.parametrize("legacy", ["--no-helion-attention", "--helion-attention", "helion_attention = false",
                                    "[backends.cuda]\nhelion_attention = false"])
def test_legacy_cuda_setting_requires_migration(tmp_path, monkeypatch, capsys, legacy):
    from muse_inference import cli

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    if legacy.startswith("--"):
        args = [legacy]
    else:
        path = tmp_path / "serve.toml"
        path.write_text(legacy)
        args = ["--config", str(path)]
    assert cli.main(["serve", *args]) == 1
    message = capsys.readouterr().err
    assert "helion_attention is now Mac-only" in message
    assert "[backends.cuda] helion_kernels" in message and "--no-helion-kernels" in message


def test_disabled_kernels_do_not_probe_or_warn(tmp_path, monkeypatch, helion_pte):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "cuda_capability", lambda: pytest.fail("unnecessary GPU probe"))
    model = tmp_path / "model.pte"
    model.write_bytes(helion_pte)
    assert glimmer.helion_kernel_mismatch(model, load_settings({"helion_kernels": False})) is None


def sm89(pte: bytes) -> bytes:
    """The fixture with its capability 120 (12.0) replaced by 89 (8.9)."""
    assert pte.count((120).to_bytes(8, "little")) == 1
    return pte.replace((120).to_bytes(8, "little"), (89).to_bytes(8, "little"))


def test_the_export_records_its_helion_capability(helion_pte, text_pte):
    assert helion_attention_capability(io.BytesIO(helion_pte)) == 120
    assert helion_attention_capability(io.BytesIO(sm89(helion_pte))) == 89
    assert helion_attention_capability(io.BytesIO(text_pte)) is None


@pytest.mark.parametrize("pos", [76, 103, 104])  # the output index, the union type, the Int offset
def test_a_malformed_capability_method_is_refused(helion_pte, pos):
    data = bytearray(helion_pte)
    data[pos] ^= 0x41
    with pytest.raises(ValueError):
        helion_attention_capability(io.BytesIO(bytes(data)))


@pytest.mark.parametrize(
    ("pte", "local", "warned"),
    [
        ("sm120", (12, 0), False),
        ("sm89", (8, 9), False),
        ("sm120", (8, 9), True),
        ("sm89", (12, 0), True),
        ("sm120", None, False),  # nvidia-smi cannot tell
        ("none", (8, 9), False),  # an export without Helion kernels
    ],
)
def test_serving_on_another_gpu_architecture_is_explained(
    tmp_path, monkeypatch, helion_pte, text_pte, pte, local, warned
):
    model = tmp_path / "model.pte"
    model.write_bytes({"sm120": helion_pte, "sm89": sm89(helion_pte), "none": text_pte}[pte])
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "cuda_capability", lambda: local)
    message = glimmer.helion_kernel_mismatch(model, load_settings({}))
    assert (message is not None) is warned
    if warned:
        assert "carries Helion kernels" in message
        exported = "12.0 (RTX 5090 / 5080)" if pte == "sm120" else "8.9 (RTX 4090)"
        assert f"compute capability {exported}, and this GPU's is {local[0]}.{local[1]}" in message
        assert "default kernels on this GPU" in message


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ("12.0\n", 0, (12, 0)),
        ("8.9\n8.9\n", 0, (8, 9)),
        ("12.0\n8.9\n", 0, None),  # the worker's GPU depends on the visible-device order
        ("", 9, None),
        ("[N/A]\n", 0, None),
    ],
)
def test_cuda_capability_reads_nvidia_smi(monkeypatch, stdout, returncode, expected):
    def run(command, **kwargs):
        assert command[0] == "nvidia-smi"
        return subprocess.CompletedProcess(command, returncode, stdout, "")

    monkeypatch.setattr(subprocess, "run", run)
    assert glimmer.cuda_capability() == expected


def test_cuda_capability_without_nvidia_smi(monkeypatch):
    def missing(command, **kwargs):
        raise FileNotFoundError(command[0])

    monkeypatch.setattr(subprocess, "run", missing)
    assert glimmer.cuda_capability() is None


def catalog_source(**fields):
    return ModelSource(repo_id="org/repo", revision="0" * 40, directory="export", **fields)


@pytest.mark.parametrize(
    ("capability", "local", "warned"),
    [("12.0", (12, 0), False), ("12.0", (8, 9), True), ("8.9", (12, 0), True), ("12.0", None, False), (None, (8, 9), False)],
)
def test_pull_warns_of_an_export_for_another_gpu_architecture(monkeypatch, capsys, capability, local, warned):
    monkeypatch.setattr(glimmer, "cuda_capability", lambda: local)
    download._check_cuda_capability(catalog_source(cuda_capability=capability), "'glimmer' export 'export'")
    assert ("this GPU's is" in capsys.readouterr().err) is warned


def test_a_catalog_capability_is_major_dot_minor():
    assert catalog_source(cuda_capability="8.9").cuda_capability == "8.9"
    with pytest.raises(ValueError):
        catalog_source(cuda_capability="sm89")
