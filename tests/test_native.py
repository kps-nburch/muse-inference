"""Serve .ptn models through the native worker backend."""
import platform
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from muse_inference import glimmer, runtime
from muse_inference.cli import main
from muse_inference.config import load_settings


def flag(options, name):
    return options[options.index(name) + 1]


def test_resolves_a_ptn_file_or_a_directory_holding_one(tmp_path, monkeypatch):
    from muse_inference import resources

    monkeypatch.setattr(resources, "installed_backend", lambda: None)
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    assert runtime.resolve_model(model) == model
    assert runtime.resolve_model(tmp_path) == model
    (tmp_path / "glimmer.pte").write_bytes(b"pte")
    # One export per build: the CUDA and Metal builds serve the .pte; two of one format stay ambiguous.
    assert runtime.resolve_model(tmp_path) == tmp_path / "glimmer.pte"
    (tmp_path / "other.pte").write_bytes(b"pte")
    with pytest.raises(ValueError, match="Multiple models"):
        runtime.resolve_model(tmp_path)


def test_the_rocm_build_serves_the_ptn_beside_a_pte(tmp_path, monkeypatch):
    from muse_inference import resources

    monkeypatch.setattr(resources, "installed_backend", lambda: "rocm")
    for name in ("glimmer.ptn", "glimmer.pte"):
        (tmp_path / name).write_bytes(b"model")
    assert runtime.resolve_model(tmp_path) == tmp_path / "glimmer.ptn"


def test_ptn_runs_native_without_pte_companions(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    model = tmp_path / "glimmer.ptn"
    (tmp_path / "pos_embed.bin").write_bytes(b"pos")
    options = glimmer.server_options(model, load_settings({"dflash": True}))
    assert flag(options, "--backend") == "native"
    assert flag(options, "--model-path") == str(model)
    assert flag(options, "--native-device") == "gpu"
    for absent in ("--data-path", "--pos-embed-path", "--dflash", "--native-kv-dtype"):
        assert absent not in options
    assert "DFlash needs dflash.ptn or dflash2.ptn next to glimmer.ptn" in capsys.readouterr().err


def test_cpu_keeps_the_worker_kv_default(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: False)
    options = glimmer.server_options(tmp_path / "glimmer.ptn", load_settings({}))
    assert flag(options, "--native-device") == "cpu"
    assert "--native-kv-dtype" not in options


def test_explicit_device_overrides_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    options = glimmer.server_options(
        tmp_path / "glimmer.ptn", load_settings({"native_device": "cpu"})
    )
    assert flag(options, "--native-device") == "cpu"


@pytest.mark.parametrize(("env", "visible"), [
    ({}, True),
    ({"ROCR_VISIBLE_DEVICES": ""}, False),
    ({"HIP_VISIBLE_DEVICES": "-1"}, False),
    ({"CUDA_VISIBLE_DEVICES": "-1"}, False),
    # HIP follows HIP_VISIBLE_DEVICES when it is set and then ignores CUDA_VISIBLE_DEVICES.
    ({"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "-1"}, True),
], ids=["none", "rocr-empty", "hip-none", "cuda-none", "hip-over-cuda"])
def test_amd_gpu_visibility_follows_the_runtime_order(tmp_path, monkeypatch, env, visible):
    for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    kfd = tmp_path / "kfd"
    kfd.touch()
    monkeypatch.setattr(glimmer, "AMD_DRIVER", kfd)
    monkeypatch.setattr(glimmer, "NVIDIA_DRIVER", tmp_path / "no-nvidia")
    assert glimmer.gpu_available() is visible


def test_no_gpu_without_a_driver_on_any_os(tmp_path, monkeypatch):
    # No macOS install serves a .ptn, so the Mac has no shortcut either.
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(glimmer, "AMD_DRIVER", tmp_path / "no-kfd")
    monkeypatch.setattr(glimmer, "NVIDIA_DRIVER", tmp_path / "no-nvidia")
    assert glimmer.gpu_available() is False


def test_pte_keeps_its_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    options = glimmer.server_options(tmp_path / "model.pte", load_settings({}))
    assert flag(options, "--backend") == "mlx"
    assert "--native-device" not in options


@pytest.fixture
def ptn_with_draft(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: True)
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    return model


@pytest.mark.parametrize(
    ("drafts", "chosen"),
    [(["dflash.ptn"], "dflash.ptn"), (["dflash2.ptn"], "dflash2.ptn"), (["dflash2.ptn", "dflash.ptn"], "dflash.ptn")],
)
def test_gpu_dflash_passes_the_draft_next_to_the_model(ptn_with_draft, monkeypatch, capsys, drafts, chosen):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    for name in drafts:
        (ptn_with_draft.parent / name).write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_n_draft": 0}))
    assert "--dflash" in options
    assert flag(options, "--dflash-n-draft") == "0"
    assert flag(options, "--dflash-draft") == str(ptn_with_draft.parent / chosen)
    assert "--dflash-on-cpu" not in options
    assert flag(options, "--native-device") == "gpu"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dflash": True}, "DFlash needs dflash.ptn or dflash2.ptn next to glimmer.ptn, or --dflash-draft; serving without it."),
        ({"dflash": True, "native_device": "cpu"}, "DFlash is off on the CPU"),
    ],
)
def test_dflash_falls_back_to_plain_decoding_with_one_line(ptn_with_draft, monkeypatch, capsys, overrides, message):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    if overrides.get("native_device") == "cpu":
        (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings(overrides))
    for absent in ("--dflash", "--dflash-draft", "--dflash-on-cpu"):
        assert absent not in options
    error = capsys.readouterr().err
    assert message in error and error.count("\n") == 1


def test_cpu_dflash_is_an_explicit_opt_in(ptn_with_draft, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: False)
    (ptn_with_draft.parent / "dflash2.ptn").write_bytes(b"draft")
    options = glimmer.server_options(
        ptn_with_draft, load_settings({"dflash": True, "native_dflash_on_cpu": True})
    )
    assert flag(options, "--native-device") == "cpu"
    assert flag(options, "--dflash-draft") == str(ptn_with_draft.parent / "dflash2.ptn")
    assert "--dflash-on-cpu" in options


def test_launcher_without_ptn_dflash_serves_without_it(ptn_with_draft, monkeypatch, capsys):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: False)
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": True}))
    assert "--dflash" not in options and "--dflash-draft" not in options
    assert "cannot run DFlash with .ptn models; serving without it." in capsys.readouterr().err


def test_dflash_off_ignores_a_present_draft(ptn_with_draft, monkeypatch, capsys):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": False}))
    assert "--dflash" not in options and "--dflash-draft" not in options
    assert capsys.readouterr().err == ""


def test_capability_reads_the_packaged_launcher_help(monkeypatch):
    import sys
    import types

    def install(flags):
        def parse(argv):
            assert argv == ["--help"]
            print("usage: serve_batching " + " ".join(flags))
            raise SystemExit(0)

        vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
        launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
        launcher._parse_args = parse
        vendor.glimmer, muse.serve_batching = muse, launcher
        for module in (vendor, muse, launcher):
            monkeypatch.setitem(sys.modules, module.__name__, module)

    native = "[--backend {mlx,cuda,native}]"
    try:
        for flags, backend, expected in (
            ([native, "--dflash", "--dflash-draft PATH"], "rocm", True),
            ([native, "--dflash"], "rocm", False),
            # Every launcher takes a draft; a worker built without the native backend cannot use it.
            ([native, "--dflash", "--dflash-draft PATH"], "cuda", False),
        ):
            glimmer.launcher_help.cache_clear()
            install(flags)
            monkeypatch.setattr(glimmer, "installed_backend", lambda backend=backend: backend)
            assert glimmer.native_dflash_supported() is expected
        glimmer.launcher_help.cache_clear()
        monkeypatch.setitem(sys.modules, "muse_inference._vendor.glimmer.serve_batching", None)
        assert glimmer.native_dflash_supported() is False
    finally:
        glimmer.launcher_help.cache_clear()


def test_drafts_are_not_models(tmp_path):
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    for name in ("dflash.ptn", "dflash2.ptn"):
        (tmp_path / name).write_bytes(b"draft")
    assert runtime.resolve_model(tmp_path) == model
    with pytest.raises(ValueError, match="is a DFlash draft"):
        runtime.resolve_model(tmp_path / "dflash.ptn")


def test_pte_dflash_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    (tmp_path / "dflash.ptn").write_bytes(b"draft")
    options = glimmer.server_options(tmp_path / "model.pte", load_settings({"dflash": True, "dflash_n_draft": 7}))
    assert flag(options, "--backend") == "mlx"
    assert flag(options, "--dflash-n-draft") == "7"
    for absent in ("--dflash-draft", "--dflash-on-cpu", "--native-device"):
        assert absent not in options


@pytest.mark.parametrize("companion", [True, False])
def test_explicit_draft_overrides_the_companion_lookup(ptn_with_draft, tmp_path, monkeypatch, capsys, companion):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    if companion:
        (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    chosen = tmp_path / "drafts" / "other-dflash2.ptn"
    chosen.parent.mkdir()
    chosen.write_bytes(b"draft")
    options = glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_draft": str(chosen)}))
    assert flag(options, "--dflash-draft") == str(chosen)
    assert capsys.readouterr().err == ""


def test_missing_explicit_draft_is_refused(ptn_with_draft, tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    (ptn_with_draft.parent / "dflash.ptn").write_bytes(b"draft")
    missing = tmp_path / "missing.ptn"
    with pytest.raises(ValueError, match=f"DFlash draft not found: {missing}"):
        glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_draft": str(missing)}))


def test_explicit_draft_is_unused_with_dflash_off(ptn_with_draft, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    settings = load_settings({"dflash": False, "dflash_draft": str(tmp_path / "missing.ptn")})
    options = glimmer.server_options(ptn_with_draft, settings)
    assert "--dflash" not in options and "--dflash-draft" not in options
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
@pytest.mark.parametrize("dflash", [True, False])
def test_explicit_draft_is_refused_for_a_pte(tmp_path, monkeypatch, system, dflash):
    # The same flags behave alike on every platform, with DFlash on or off.
    monkeypatch.setattr(platform, "system", lambda: system)
    draft = tmp_path / "dflash.ptn"
    draft.write_bytes(b"draft")
    with pytest.raises(ValueError, match="--dflash-draft is for .ptn models"):
        glimmer.server_options(tmp_path / "model.pte", load_settings({"dflash": dflash, "dflash_draft": str(draft)}))


@pytest.mark.parametrize(("extra", "dflash"), [([], True), (["--no-dflash"], False), (["--dflash"], True)])
def test_cli_draft_turns_dflash_on_unless_disabled(tmp_path, monkeypatch, extra, dflash):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    draft = tmp_path / "draft.ptn"
    draft.write_bytes(b"draft")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), "--dflash-draft", str(draft), *extra]) == 0
    settings = serve.call_args.args[1]
    assert settings.dflash is dflash and settings.dflash_draft == str(draft)


@pytest.fixture
def drivers(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)

    def install(vendor):
        driver = tmp_path / vendor
        driver.write_text("driver")
        monkeypatch.setattr(glimmer, "NVIDIA_DRIVER" if vendor == "nvidia" else "AMD_DRIVER", driver)

    monkeypatch.setattr(glimmer, "NVIDIA_DRIVER", tmp_path / "no-nvidia")
    monkeypatch.setattr(glimmer, "AMD_DRIVER", tmp_path / "no-kfd")
    return install


@pytest.mark.parametrize(("vendor", "variable", "value", "device"), [
    ("amd", None, None, "gpu"),
    ("amd", "ROCR_VISIBLE_DEVICES", "", "cpu"),
    ("amd", "HIP_VISIBLE_DEVICES", "-1", "cpu"),
    ("amd", "CUDA_VISIBLE_DEVICES", "", "cpu"),
    ("amd", "ROCR_VISIBLE_DEVICES", "0", "gpu"),
    ("nvidia", None, None, "gpu"),
    ("nvidia", "CUDA_VISIBLE_DEVICES", "", "cpu"),
    ("nvidia", "ROCR_VISIBLE_DEVICES", "", "gpu"),
    (None, None, None, "cpu"),
])
def test_auto_honors_hidden_gpus(tmp_path, monkeypatch, capsys, drivers, vendor, variable, value, device):
    if vendor:
        drivers(vendor)
    if variable:
        monkeypatch.setenv(variable, value)
    options = glimmer.server_options(tmp_path / "glimmer.ptn", load_settings({"native_device": "auto"}))
    assert flag(options, "--native-device") == device
    hidden = vendor is not None and device == "cpu"
    assert ("hide every GPU; serving on the CPU" in capsys.readouterr().err) is hidden


def fake_launcher(monkeypatch, usage):
    import sys
    import types

    def parse(argv):
        print(usage)
        raise SystemExit(0)

    vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
    launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
    launcher._parse_args = parse
    vendor.glimmer, muse.serve_batching = muse, launcher
    for module in (vendor, muse, launcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(glimmer, "installed_backend", lambda: "rocm")
    glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize(("usage", "supported"), [
    ("usage: serve_batching.py [--backend {mlx,cuda,native}] [--native-device {cpu,gpu}]", True),
    ("usage: serve_batching.py [--backend {mlx,cuda}]", False),
    ("", False),
])
def test_ptn_serving_needs_a_native_launcher(tmp_path, monkeypatch, usage, supported):
    fake_launcher(monkeypatch, usage)
    try:
        assert glimmer.native_serving_supported() is supported
        if not supported:
            with pytest.raises(ValueError, match="cannot serve .ptn models"):
                glimmer.build_app(tmp_path / "glimmer.ptn", load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    finally:
        glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize("backend", ["cuda", None])
def test_ptn_serving_needs_a_worker_built_with_the_native_backend(tmp_path, monkeypatch, backend):
    # Every launcher lists native; the CUDA and Metal wheels build the worker without it.
    fake_launcher(monkeypatch, "usage: serve_batching.py [--backend {mlx,cuda,native}]")
    monkeypatch.setattr(glimmer, "installed_backend", lambda: backend)
    try:
        assert glimmer.native_serving_supported() is False
        with pytest.raises(ValueError, match="cannot serve .ptn models"):
            glimmer.build_app(tmp_path / "glimmer.ptn", load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    finally:
        glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize(("provenance", "backend"), [
    ('{"backend": "rocm", "revision": "abc"}', "rocm"),
    ('{"backend": "cuda"}', "cuda"),
    ('{"revision": "abc"}', None),
    ("not json", None),
    ("[]", None),
    (None, None),
])
def test_installed_backend_reads_the_wheel_provenance(tmp_path, monkeypatch, provenance, backend):
    from muse_inference import resources

    package = tmp_path / "muse_inference"
    (package / "_vendor").mkdir(parents=True)
    if provenance is not None:
        (package / "_vendor/provenance.json").write_text(provenance)
    monkeypatch.setattr(resources, "__file__", str(package / "resources.py"))
    assert resources.installed_backend() == backend


@pytest.mark.parametrize(("provenance", "version"), [
    ('{"backend": "rocm", "rocm_version": "6.4"}', "6.4"),
    ('{"backend": "cuda"}', None),
    ('{"backend": "rocm", "rocm_version": 10}', None),
    ("not json", None),
    (None, None),
])
def test_installed_rocm_version_reads_the_wheel_provenance(tmp_path, monkeypatch, provenance, version):
    from muse_inference import resources

    package = tmp_path / "muse_inference"
    (package / "_vendor").mkdir(parents=True)
    if provenance is not None:
        (package / "_vendor/provenance.json").write_text(provenance)
    monkeypatch.setattr(resources, "__file__", str(package / "resources.py"))
    assert resources.installed_rocm_version() == version


def test_launcher_help_is_read_without_color(monkeypatch):
    import os
    import sys

    usage = "usage: serve_batching.py [--backend {mlx,cuda,native}]"
    seen = {}

    def parse(argv):
        seen.update((name, os.environ.get(name)) for name in ("NO_COLOR", "PYTHON_COLORS"))
        print(usage)
        raise SystemExit(0)

    fake_launcher(monkeypatch, usage)
    monkeypatch.setattr(sys.modules["muse_inference._vendor.glimmer.serve_batching"], "_parse_args", parse)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("PYTHON_COLORS", "1")
    try:
        assert glimmer.native_serving_supported() is True
        assert seen == {"NO_COLOR": "1", "PYTHON_COLORS": "0"}
        assert "NO_COLOR" not in os.environ and os.environ["PYTHON_COLORS"] == "1"
    finally:
        glimmer.launcher_help.cache_clear()


@pytest.mark.parametrize(("args", "draft", "dflash"), [
    ([], False, False), ([], True, True), (["--dflash"], False, True), (["--no-dflash"], True, False),
])
def test_ptn_uses_the_platform_dflash_default_only_with_a_draft(tmp_path, monkeypatch, args, draft, dflash):
    # The Metal default turns DFlash on; it describes a .pte, which carries its own draft.
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runtime.platform, "mac_ver", lambda: ("26.2", (), "arm64"))
    model = tmp_path / "glimmer.ptn"
    model.write_bytes(b"ptn")
    if draft:
        (tmp_path / "dflash.ptn").write_bytes(b"draft")
    serve = Mock()
    monkeypatch.setattr(runtime, "serve", serve)
    assert main(["serve", "--model", str(model), *args]) == 0
    assert serve.call_args.args[1].dflash is dflash


def test_an_explicit_draft_must_be_a_ptn(ptn_with_draft, tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    draft = tmp_path / "dflash.pte"
    draft.write_bytes(b"draft")
    with pytest.raises(ValueError, match="A DFlash draft is a .ptn package"):
        glimmer.server_options(ptn_with_draft, load_settings({"dflash": True, "dflash_draft": str(draft)}))


ROCM_6, ROCM_7 = glimmer.ROCM_RUNTIME_LIBRARIES["6"], glimmer.ROCM_RUNTIME_LIBRARIES["7"]
CORE = ("_rocm_sdk_core/lib/libamdhip64.so.7",)
BLAS = ("_rocm_sdk_libraries/lib/libhipblas.so.3", "_rocm_sdk_libraries/lib/librocblas.so.5")


@pytest.fixture
def rocm(tmp_path, monkeypatch):
    """Runtime wheels in this environment's site-packages or the user site, and system ROCm trees."""
    import sys
    import sysconfig

    def wheel(name, *files, site="site", version="10.0.0"):
        site = tmp_path / site
        info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        for file in files:
            (site / file).parent.mkdir(parents=True, exist_ok=True)
            (site / file).write_bytes(b"elf")
        (info / "RECORD").write_text("".join(f"{file},,\n" for file in files))
        return site

    def system(root, names=ROCM_7, version="10.0.0-26", record="info"):
        path = tmp_path / root / "lib"
        path.mkdir(parents=True, exist_ok=True)
        for name in names:
            (path / name).write_bytes(b"elf")
        if record == "info":
            (path.parent / ".info").mkdir(exist_ok=True)
            (path.parent / ".info/version").write_text(f"{version}\n")
        elif record == "header":
            (path.parent / "include/rocm-core").mkdir(parents=True, exist_ok=True)
            major, minor, patch = (version.split("-")[0].split(".") + ["0", "0"])[:3]
            (path.parent / "include/rocm-core/rocm_version.h").write_text(
                f"#ifndef ROCM_VERSION_H\n#define ROCM_VERSION_MAJOR   {major}\n#define ROCM_VERSION_MINOR   {minor}\n"
                f"#define ROCM_VERSION_PATCH   {patch}\n#endif\n")
        return path

    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/existing/lib")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "site"), str(tmp_path / "user-site"), sysconfig.get_path("stdlib")])
    monkeypatch.setattr(glimmer, "DEFAULT_ROCM", tmp_path / "opt-rocm")
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: "10.0")
    return SimpleNamespace(wheel=wheel, system=system)


def worker_path(env=None):
    """LD_LIBRARY_PATH in the environment serve gives the worker; its own stays unchanged."""
    before = dict(glimmer.os.environ)
    env = glimmer.use_rocm_runtime(env)
    assert dict(glimmer.os.environ) == before
    return (glimmer.os.environ if env is None else env)["LD_LIBRARY_PATH"]


def test_runtime_wheels_in_this_environment_go_first(rocm, monkeypatch, capsys):
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    monkeypatch.setenv("ROCM_PATH", str(rocm.system("system").parent))
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    assert worker_path() == f"{core}:{libraries}:/existing/lib"
    assert capsys.readouterr().err == f"ROCm runtime: {core}, {libraries}\n"


@pytest.mark.parametrize("layout", ["architecture wheel", "user site"])
def test_runtime_wheels_are_found_from_their_installed_files(rocm, monkeypatch, layout):
    if layout == "architecture wheel":
        # AMD's gfx1151 wheels hold the BLAS libraries in a directory named for the architecture.
        site = rocm.wheel("rocm-sdk-core", *CORE)
        rocm.wheel("rocm-sdk-libraries-gfx1151", *(file.replace("libraries/", "libraries_gfx1151/") for file in BLAS))
        libraries = site / "_rocm_sdk_libraries_gfx1151/lib"
    else:
        site = rocm.wheel("rocm-sdk-core", *CORE, site="user-site")
        rocm.wheel("rocm-sdk-libraries", *BLAS, site="user-site")
        libraries = site / "_rocm_sdk_libraries/lib"
    monkeypatch.setenv("ROCM_PATH", str(rocm.system("system").parent))
    assert worker_path() == f"{site / '_rocm_sdk_core/lib'}:{libraries}:/existing/lib"


@pytest.mark.parametrize("wheels", ["core only", "no BLAS libraries", "another package's copy"])
def test_incomplete_runtime_wheels_fall_back_to_a_system_rocm(rocm, monkeypatch, wheels):
    if wheels == "another package's copy":
        rocm.wheel("torch", *(f"torch/lib/{name}" for name in ROCM_7))
    else:
        rocm.wheel("rocm-sdk-core", *CORE)
    if wheels == "no BLAS libraries":
        rocm.wheel("rocm-sdk-libraries", "_rocm_sdk_libraries/lib/LICENSE")
    system = rocm.system("system")
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    assert worker_path() == f"{system}:/existing/lib"


@pytest.mark.parametrize("variable", [True, False])
def test_system_rocm_is_used_without_the_runtime_wheels(rocm, monkeypatch, variable):
    if variable:
        system = rocm.system("system")
        monkeypatch.setenv("ROCM_PATH", str(system.parent))
        monkeypatch.setattr(glimmer, "DEFAULT_ROCM", system.parent.parent / "absent")
    else:
        system = rocm.system("opt-rocm")
        monkeypatch.setenv("ROCM_PATH", str(rocm.system("without-blas", names=ROCM_7[:1]).parent))
    assert worker_path() == f"{system}:/existing/lib"


def test_an_older_rocm_is_left_alone(rocm, capsys):
    rocm.system("opt-rocm", names=ROCM_6)
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(("worker", "chosen"), [("6.4", "system"), ("7.1", "wheels"), ("10.0", "wheels")])
def test_the_runtime_has_the_sonames_of_the_workers_rocm_release(rocm, monkeypatch, worker, chosen):
    # The runtime wheels of the worker's release (7.x sonames for 7 and 10), and a ROCm 6.4 under $ROCM_PATH.
    version = "7.1.0" if worker == "7.1" else "10.0.0"
    site = rocm.wheel("rocm-sdk-core", *CORE, version=version)
    rocm.wheel("rocm-sdk-libraries", *BLAS, version=version)
    system = rocm.system("rocm-6.4", names=ROCM_6, version="6.4.1-120")
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: worker)
    wheels = f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}"
    assert worker_path() == f"{wheels if chosen == 'wheels' else system}:/existing/lib"


@pytest.mark.parametrize("worker", ["6.4", "9.0", None], ids=["6.4 worker", "unknown release", "not a ROCm wheel"])
def test_a_worker_without_its_rocm_runtime_here_is_left_alone(rocm, capsys, monkeypatch, worker):
    # Only the 7.x runtime, in the wheels and in /opt/rocm.
    rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    rocm.system("opt-rocm")
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: worker)
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("fallback", ["system", "none"])
def test_runtime_wheels_of_another_rocm_release_are_not_used(rocm, monkeypatch, capsys, fallback):
    # ROCm 7.x wheels have the sonames of a ROCm 10.0 worker's libraries, but are not its runtime.
    rocm.wheel("rocm-sdk-core", *CORE, version="7.2.0")
    rocm.wheel("rocm-sdk-libraries", *BLAS, version="7.2.0rc1")
    if fallback == "system":
        system = rocm.system("system")
        monkeypatch.setenv("ROCM_PATH", str(system.parent))
        assert worker_path() == f"{system}:/existing/lib"
    else:
        assert worker_path() == "/existing/lib"
        assert capsys.readouterr().err == ""


def test_runtime_wheels_of_the_workers_release_are_used_beside_another_releases(rocm):
    rocm.wheel("rocm-sdk-core", *CORE, site="user-site", version="7.2.0")
    rocm.wheel("rocm-sdk-libraries", *BLAS, site="user-site", version="7.2.0")
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    assert worker_path() == f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}:/existing/lib"


@pytest.mark.parametrize("wheel", ["rocm-sdk-core", "rocm-sdk-libraries"])
def test_runtime_wheels_mixing_rocm_releases_are_not_used(rocm, monkeypatch, wheel):
    for name, files in (("rocm-sdk-core", CORE), ("rocm-sdk-libraries", BLAS)):
        rocm.wheel(name, *files, version="7.2.0" if name == wheel else "10.0.0")
    system = rocm.system("opt-rocm")
    assert worker_path() == f"{system}:/existing/lib"


@pytest.mark.parametrize(("record", "version"), [
    ("info", "7.2.0-42"), ("header", "7.2.0"), (None, None), ("info", "unknown"),
], ids=["7.x version file", "7.x version header", "no version", "unparsable version"])
def test_a_system_rocm_of_another_or_unknown_release_is_not_used(rocm, monkeypatch, capsys, record, version):
    # A ROCm 7.x tree (or one that does not say) under $ROCM_PATH, for a ROCm 10.0 worker.
    monkeypatch.setenv("ROCM_PATH", str(rocm.system("system", version=version, record=record).parent))
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""
    # The next root of the worker's release is used instead.
    system = rocm.system("opt-rocm")
    assert worker_path() == f"{system}:/existing/lib"


@pytest.mark.parametrize(("worker", "version", "names"), [
    ("10.0", "10.0.0", ROCM_7), ("10.1", "10.0.1", ROCM_7), ("7.1", "7.1.1", ROCM_7), ("6.4", "6.4.3", ROCM_6),
])
@pytest.mark.parametrize("record", ["info", "header"])
def test_a_system_rocm_of_the_workers_release_is_used(rocm, monkeypatch, worker, version, names, record):
    monkeypatch.setattr(glimmer, "installed_rocm_version", lambda: worker)
    system = rocm.system("system", names=names, version=version, record=record)
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    assert worker_path() == f"{system}:/existing/lib"


def test_the_version_header_names_a_system_rocms_release(rocm, monkeypatch):
    # The header wins over a stale .info/version.
    system = rocm.system("system", version="7.2.0-1")
    rocm.system("system", version="10.0.0", record="header")
    monkeypatch.setenv("ROCM_PATH", str(system.parent))
    assert worker_path() == f"{system}:/existing/lib"


def test_runtime_sonames_match_the_packaging():
    import runpy
    from pathlib import Path

    linux = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/linux.py"))
    assert glimmer.ROCM_SONAMES == linux["ROCM_SONAMES"]
    assert {line: set(names) for line, names in glimmer.ROCM_RUNTIME_LIBRARIES.items()} == linux["ROCM_RUNTIME_LIBRARIES"]


@pytest.mark.parametrize("host", ["nothing", "empty ROCM_PATH", "core wheel only"])
def test_a_host_without_the_rocm_runtime_is_left_alone(rocm, monkeypatch, capsys, host):
    # A CPU-only host: no complete runtime in the wheels, $ROCM_PATH or /opt/rocm.
    if host == "empty ROCM_PATH":
        monkeypatch.setenv("ROCM_PATH", str(rocm.system("system", names=()).parent))
    if host == "core wheel only":
        rocm.wheel("rocm-sdk-core", *CORE)
    assert worker_path() == "/existing/lib"
    assert capsys.readouterr().err == ""


def test_the_runtime_goes_first_as_one_group(rocm, monkeypatch, capsys):
    # Adding only the missing BLAS directory would put the system's HIP before the wheels' own.
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    system = rocm.system("system")
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{system}:{core}")
    assert worker_path() == f"{core}:{libraries}:{system}"
    assert capsys.readouterr().err == f"ROCm runtime: {core}, {libraries}\n"


def test_the_runtime_goes_on_a_copy_of_the_given_environment(rocm):
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    given = {"LD_LIBRARY_PATH": "/given/lib", "OTHER": "1"}
    env = glimmer.use_rocm_runtime(given)
    assert env == {"LD_LIBRARY_PATH": f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}:/given/lib", "OTHER": "1"}
    assert given == {"LD_LIBRARY_PATH": "/given/lib", "OTHER": "1"}
    assert glimmer.use_rocm_runtime(env) is env


@pytest.mark.parametrize("launch", ["starts", "fails"])
def test_only_the_worker_gets_the_rocm_runtime(rocm, tmp_path, monkeypatch, launch):
    import sys
    import types

    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    launched = []

    def parse(argv):
        if launch == "fails":
            raise SystemExit(2)
        return SimpleNamespace(hf_tokenizer=str(glimmer.resource_path("tokenizers/glimmer_1_0")))

    vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
    launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
    launcher._parse_args = parse
    launcher.build_app_from_args = lambda args, **kwargs: launched.append(kwargs["worker_env"])
    vendor.glimmer, muse.serve_batching = muse, launcher
    for module in (vendor, muse, launcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Linux")
    monkeypatch.setattr(glimmer, "server_options", lambda model, settings: [])
    monkeypatch.setattr(glimmer, "native_serving_supported", lambda: True)
    before = dict(glimmer.os.environ)
    settings = load_settings({"native_device": "cpu"})
    if launch == "fails":
        with pytest.raises(SystemExit):
            glimmer.build_app(tmp_path / "glimmer.ptn", settings, api_dialect="openai", evict_idle_sessions=False)
    else:
        glimmer.build_app(tmp_path / "glimmer.ptn", settings, api_dialect="openai", evict_idle_sessions=False)
        (env,) = launched
        assert env["LD_LIBRARY_PATH"] == f"{site / '_rocm_sdk_core/lib'}:{site / '_rocm_sdk_libraries/lib'}:/existing/lib"
    assert dict(glimmer.os.environ) == before


@pytest.mark.parametrize("order", ["core first", "libraries first", "repeated"])
def test_runtime_already_leading_the_loader_path_is_not_added_twice(rocm, monkeypatch, capsys, order):
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    leading = {"core first": f"{core}:{libraries}", "libraries first": f"{libraries}:{core}",
               "repeated": f"{libraries}:{libraries}:{core}"}[order]
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{leading}:/existing/lib:{core}")
    assert worker_path() == f"{leading}:/existing/lib:{core}"
    assert capsys.readouterr().err == ""
    given = {"LD_LIBRARY_PATH": f"{leading}:/given/lib"}
    assert glimmer.use_rocm_runtime(given) is given


@pytest.mark.parametrize("given", [False, True], ids=["this environment", "given environment"])
def test_runtime_later_on_the_loader_path_moves_first(rocm, monkeypatch, capsys, given):
    # An earlier directory's libraries of the same names would load instead of the runtime's.
    site = rocm.wheel("rocm-sdk-core", *CORE)
    rocm.wheel("rocm-sdk-libraries", *BLAS)
    core, libraries = site / "_rocm_sdk_core/lib", site / "_rocm_sdk_libraries/lib"
    other = rocm.system("other")
    path = f"{other}:{libraries}:/existing/lib:{core}"
    if given:
        env = {"LD_LIBRARY_PATH": path, "OTHER": "1"}
        assert glimmer.use_rocm_runtime(env) == {"LD_LIBRARY_PATH": f"{core}:{libraries}:{other}:/existing/lib", "OTHER": "1"}
        assert env == {"LD_LIBRARY_PATH": path, "OTHER": "1"}
    else:
        monkeypatch.setenv("LD_LIBRARY_PATH", path)
        assert worker_path() == f"{core}:{libraries}:{other}:/existing/lib"
    assert capsys.readouterr().err == f"ROCm runtime: {core}, {libraries}\n"


def test_a_system_runtime_after_another_directory_moves_first(rocm, monkeypatch):
    # B/lib before the selected A/lib: A/lib:B/lib.
    selected, other = rocm.system("A"), rocm.system("B")
    monkeypatch.setenv("ROCM_PATH", str(selected.parent))
    assert worker_path({"LD_LIBRARY_PATH": f"{other}:{selected}"}) == f"{selected}:{other}"


@pytest.mark.parametrize(("name", "system", "called"), [("glimmer.ptn", "Linux", True), ("model.pte", "Linux", False), ("glimmer.ptn", "Darwin", False)])
def test_only_linux_ptn_serving_looks_for_rocm(tmp_path, monkeypatch, name, system, called):
    import sys
    import types

    class Stop(Exception):
        pass

    def parse(argv):
        raise Stop

    vendor, muse = types.ModuleType("muse_inference._vendor"), types.ModuleType("muse_inference._vendor.glimmer")
    launcher = types.ModuleType("muse_inference._vendor.glimmer.serve_batching")
    launcher._parse_args = parse
    vendor.glimmer, muse.serve_batching = muse, launcher
    for module in (vendor, muse, launcher):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(glimmer.platform, "system", lambda: system)
    monkeypatch.setattr(glimmer, "server_options", lambda model, settings: [])
    monkeypatch.setattr(glimmer, "native_serving_supported", lambda: True)
    runtime_lookup = Mock()
    monkeypatch.setattr(glimmer, "use_rocm_runtime", runtime_lookup)
    with pytest.raises(Stop):
        glimmer.build_app(tmp_path / name, load_settings({}), api_dialect="openai", evict_idle_sessions=False)
    assert runtime_lookup.called is called
