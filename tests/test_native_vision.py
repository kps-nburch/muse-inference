"""Image prompts for .ptn models: a vision package whose pair manifest pins the exact files."""
import hashlib
import importlib.util
import json

import pytest
from muse_inference import glimmer
from muse_inference.config import load_settings

VISION_HELP = "usage: serve_batching [--native-vision-ptn NATIVE_VISION_PTN] [--native-vision-manifest M]"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "launcher_help", lambda: VISION_HELP)
    model, vision, tokenizer = tmp_path / "glimmer.ptn", tmp_path / "vision.ptn", tmp_path / "tokenizer"
    model.write_bytes(b"base")
    vision.write_bytes(b"vision")
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("{}")
    manifest = {"schema": 1, "base_sha256": sha(model), "vision_sha256": sha(vision),
                "tokenizer_sha256": sha(tokenizer / "tokenizer.json"), "mmproj_sha256": "0" * 64,
                "processor_repo_url": "https://huggingface.co/owner/model", "processor_revision": "a" * 40}
    path = tmp_path / "vision_manifest.json"

    def settings(write=manifest, **overrides):
        if isinstance(write, dict):
            path.write_text(json.dumps(write))
        else:
            path.write_bytes(write)
        return load_settings({"tokenizer": str(tokenizer), "native_vision_ptn": str(vision),
                              "native_vision_manifest": str(path), **overrides})

    return model, vision, path, manifest, settings


@pytest.fixture
def with_draft(pair, monkeypatch):
    model = pair[0]
    (model.parent / "dflash.ptn").write_bytes(b"draft")
    monkeypatch.setattr(glimmer, "native_dflash_supported", lambda: True)
    return pair


@pytest.mark.parametrize("accepts", [True, False])
def test_dflash_stays_on_with_images_only_where_the_launcher_accepts_it(with_draft, monkeypatch, capsys, accepts):
    model, vision, path, _, settings = with_draft
    monkeypatch.setattr(glimmer, "native_vision_dflash_supported", lambda: accepts)
    options = glimmer.server_options(model, settings(dflash=True))
    assert options[options.index("--native-vision-ptn") + 1] == str(vision)
    assert options[options.index("--native-vision-manifest") + 1] == str(path)
    assert ("--dflash-draft" in options) is accepts
    refused = "DFlash is off: this installation's launcher does not serve images with DFlash."
    assert (refused in capsys.readouterr().err) is not accepts


# These probe the staged launcher package itself.
vendored = pytest.mark.skipif(
    importlib.util.find_spec("muse_inference._vendor") is None, reason="Unstaged source checkout: needs the staged launcher"
)


@vendored
@pytest.mark.parametrize(("message", "accepts"), [
    ("serve_batching: error: Native vision does not support --dflash", False),
    ("serve_batching: error: --model-path does not exist: /nonexistent", True),
])
def test_the_dflash_capability_comes_from_the_launchers_own_refusal(monkeypatch, message, accepts):
    import importlib
    import sys
    import types

    def parse(argv):
        # Every argument the launcher requires is there, so only the pair check can refuse.
        for required in ("--worker-bin", "--model-path", "--tokenizer-path", "--hf-tokenizer", "--max-context"):
            assert required in argv
        assert "--dflash" in argv and "--native-vision-ptn" in argv
        print(message, file=sys.stderr)
        raise SystemExit(2)

    package = importlib.import_module("muse_inference._vendor.glimmer")
    monkeypatch.setattr(package, "serve_batching", types.SimpleNamespace(_parse_args=parse), raising=False)
    glimmer.native_vision_dflash_supported.cache_clear()
    try:
        assert glimmer.native_vision_dflash_supported() is accepts
    finally:
        glimmer.native_vision_dflash_supported.cache_clear()


def _unreadable(argv):
    raise RuntimeError("the launcher changed")


@vendored
@pytest.mark.parametrize("launcher", [{}, {"_parse_args": _unreadable}], ids=["no parser", "parser raises"])
def test_a_probe_that_cannot_run_keeps_dflash_off(monkeypatch, launcher):
    import importlib
    import types

    package = importlib.import_module("muse_inference._vendor.glimmer")
    monkeypatch.setattr(package, "serve_batching", types.SimpleNamespace(**launcher), raising=False)
    glimmer.native_vision_dflash_supported.cache_clear()
    try:
        assert glimmer.native_vision_dflash_supported() is False
    finally:
        glimmer.native_vision_dflash_supported.cache_clear()


def test_serve_leaves_the_digests_to_the_launcher(pair):
    # The launcher hashes the files against the manifest; serve does not read the 17 GB base a second time.
    model, _, _, manifest, settings = pair
    wrong = {**manifest, "base_sha256": "f" * 64, "vision_sha256": "e" * 64, "tokenizer_sha256": "d" * 64}
    options = glimmer.server_options(model, settings(wrong))
    assert "--native-vision-manifest" in options


@pytest.mark.parametrize(("change", "error"), [
    ({"schema": 2}, "uses schema 2; this version reads schema 1"),
    ({"schema": True}, "uses schema True"),
    ({"processor_revision": ""}, "no valid processor_revision"),
    ({"mmproj_sha256": "ABC"}, "no valid mmproj_sha256"),
    ({"vision_sha256": None}, "no valid vision_sha256"),
    (b"not json", "is not JSON"),
    (b" " * 4097, "exceeds 4096 bytes"),
])
def test_a_malformed_manifest_is_refused(pair, change, error):
    model, _, _, manifest, settings = pair
    with pytest.raises(ValueError, match=error):
        glimmer.server_options(model, settings({**manifest, **change} if isinstance(change, dict) else change))


@pytest.mark.parametrize("missing", ["native_vision_ptn", "native_vision_manifest"])
def test_the_vision_package_and_manifest_go_together(pair, missing):
    model, _, _, _, settings = pair
    with pytest.raises(ValueError, match="go together"):
        glimmer.server_options(model, settings(**{missing: None}))


@pytest.mark.parametrize(("setting", "label"), [("native_vision_ptn", "package"), ("native_vision_manifest", "manifest")])
def test_a_missing_vision_file_is_named(pair, tmp_path, setting, label):
    model, _, _, _, settings = pair
    with pytest.raises(ValueError, match=f"Native vision {label} not found: .*absent"):
        glimmer.server_options(model, settings(**{setting: str(tmp_path / "absent")}))


def test_the_packaged_launcher_without_native_vision_refuses_images(pair, monkeypatch):
    model, _, _, _, settings = pair
    monkeypatch.undo()
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    glimmer.launcher_help.cache_clear()
    try:
        if "--native-vision-ptn" in glimmer.launcher_help():
            pytest.skip("the packaged launcher already serves native images")
        with pytest.raises(ValueError, match="its launcher has no native vision support"):
            glimmer.server_options(model, settings())
    finally:
        glimmer.launcher_help.cache_clear()


def test_text_only_serving_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(glimmer, "gpu_available", lambda: True)
    monkeypatch.setattr(glimmer, "launcher_help", lambda: pytest.fail("text-only serving must not probe for vision"))
    options = glimmer.server_options(tmp_path / "glimmer.ptn", load_settings({}))
    assert not any(option.startswith("--native-vision") for option in options)


def test_a_pte_refuses_a_vision_package(pair, monkeypatch):
    model, _, _, _, settings = pair
    monkeypatch.setattr(glimmer.platform, "system", lambda: "Darwin")
    with pytest.raises(ValueError, match="a .pte carries its own vision encoder"):
        glimmer.server_options(model.with_suffix(".pte"), settings())
