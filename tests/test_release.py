"""Release assembly and retry safety using independent platform wheel archives."""

import importlib.util
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def release(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("release", ROOT / "packaging/release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project = tmp_path / "project"
    (project / ".github").mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nversion = "1.2.0.dev1"\n')
    entries = {
        "darwin-arm64": {"runner": ["self-hosted", "darwin-arm64"], "workflow": "mac_wheel.yml", "wheel_tag": "py3-none-macosx_26_0_arm64", "description": "Metal", "requirements": "macOS 26.2+"},
        "linux-x86_64-cuda-13_2": {"runner": ["self-hosted", "linux-x86_64-cuda-13_2"], "workflow": "linux_wheel.yml", "wheel_tag": "py3-none-manylinux_2_28_x86_64", "description": "CUDA fixture", "requirements": "Linux fixture"},
    }
    (project / ".github/release-platforms.json").write_text(json.dumps(entries))
    monkeypatch.setattr(module, "ROOT", project)
    for key, value in {
        "GITHUB_SHA": "a" * 40, "GITHUB_REF": "refs/tags/v1.2.0.dev1",
        "GITHUB_RUN_ID": "123", "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_WORKFLOW_REF": "owner/repo/.github/workflows/wheel.yml@refs/tags/v1.2.0.dev1",
        "GITHUB_OUTPUT": str(tmp_path / "outputs"), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }.items():
        monkeypatch.setenv(key, value)

    def git(*args):
        if "rev-parse" in args:
            return "a" * 40
        if "ls-tree" in args:
            return "160000 commit " + "b" * 40 + "\tthird-party/executorch"
        raise AssertionError(args)

    monkeypatch.setattr(module, "command", git)
    artifacts = tmp_path / "artifacts"
    for platform, entry in entries.items():
        directory = artifacts / f"muse-inference-{platform}"
        directory.mkdir(parents=True)
        filename = f"muse_inference-1.2.0.dev1-{entry['wheel_tag']}.whl"
        with zipfile.ZipFile(directory / filename, "w") as archive:
            archive.writestr("muse_inference-1.2.0.dev1.dist-info/METADATA", "Name: muse-inference\nVersion: 1.2.0.dev1\n")
            archive.writestr("muse_inference-1.2.0.dev1.dist-info/WHEEL", f"Wheel-Version: 1.0\nTag: {entry['wheel_tag']}\n")
            archive.writestr("muse_inference/_vendor/provenance.json", json.dumps({"revision": "b" * 40}))
            archive.writestr("muse_inference/_native/worker", platform)
        module.record(directory, platform)
    return module, artifacts, tmp_path / "candidate"


def test_plan_and_collect_all_platforms(release):
    module, artifacts, candidate = release
    module.plan()
    outputs = dict(line.split("=", 1) for line in Path(os.environ["GITHUB_OUTPUT"]).read_text().splitlines())
    assert set(json.loads(outputs["platforms"])) == set(module.platforms())
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    assert len(manifest["wheels"]) == 2
    for entry in manifest["wheels"]:
        original = artifacts / f"muse-inference-{entry['platform']}" / entry["filename"]
        assert original.read_bytes() == (candidate / entry["filename"]).read_bytes()
        assert f"{module.digest(original)}  {original.name}\n" in (candidate / "SHA256SUMS").read_text()


@pytest.mark.parametrize("damage", ["missing", "extra", "duplicate", "commit", "ref", "version", "executorch", "bytes", "filename"])
def test_collect_rejects_incomplete_or_mixed_release(release, damage):
    module, artifacts, candidate = release
    directory = artifacts / "muse-inference-darwin-arm64"
    manifest = json.loads((directory / "release.json").read_text())
    if damage == "missing":
        shutil.rmtree(directory)
    elif damage == "extra":
        (artifacts / "muse-inference-unexpected").mkdir()
    elif damage == "bytes":
        with next(directory.glob("*.whl")).open("ab") as stream:
            stream.write(b"tampered")
    else:
        if damage == "duplicate":
            manifest["wheels"] *= 2
        elif damage == "filename":
            manifest["wheels"][0]["filename"] = "../outside.whl"
        else:
            manifest[damage] = "different"
        (directory / "release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        module.collect(artifacts, candidate, False)
    assert not candidate.exists()


def test_record_checks_embedded_pin_and_tag(release):
    module, artifacts, _ = release
    directory = artifacts / "muse-inference-darwin-arm64"
    wheel = next(directory.glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    contents["muse_inference/_vendor/provenance.json"] = json.dumps({"revision": "c" * 40})
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, value in contents.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="clean, pinned"):
        module.record(directory, "darwin-arm64")


def test_duplicate_platform_tags_are_rejected(release):
    module, _, _ = release
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries["linux-x86_64-cuda-13_2"]["wheel_tag"] = entries["darwin-arm64"]["wheel_tag"]
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="duplicate wheel tag"):
        module.plan()


@pytest.mark.parametrize("metadata", ["expanded", "compressed", "missing", "extra"])
def test_linux_compressed_platform_tags(release, metadata):
    from packaging.tags import parse_tag

    module, artifacts, candidate = release
    platform = "linux-x86_64-cuda-13_2"
    tag = "py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64"
    expanded = sorted(map(str, parse_tag(tag)))
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries[platform]["wheel_tag"] = tag
    path.write_text(json.dumps(entries))
    directory = artifacts / f"muse-inference-{platform}"
    old_wheel = next(directory.glob("*.whl"))
    with zipfile.ZipFile(old_wheel) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    headers = {
        "expanded": expanded,
        "compressed": [tag],
        "missing": expanded[:1],
        "extra": expanded + ["py3-none-linux_x86_64"],
    }[metadata]
    contents["muse_inference-1.2.0.dev1.dist-info/WHEEL"] = (
        "Wheel-Version: 1.0\n" + "".join(f"Tag: {value}\n" for value in headers)
    )
    old_wheel.unlink()
    with zipfile.ZipFile(directory / f"muse_inference-1.2.0.dev1-{tag}.whl", "w") as archive:
        for name, value in contents.items():
            archive.writestr(name, value)
    if metadata in {"missing", "extra"}:
        with pytest.raises(ValueError, match="Wheel tags differ"):
            module.record(directory, platform)
    else:
        module.record(directory, platform)
        module.collect(artifacts, candidate, False)
        assert len(module.load_bundle(candidate)["wheels"]) == 2


def test_partially_overlapping_platform_tags_are_rejected(release):
    module, _, _ = release
    path = module.ROOT / ".github/release-platforms.json"
    entries = json.loads(path.read_text())
    entries["linux-other"] = {
        **entries["linux-x86_64-cuda-13_2"],
        "wheel_tag": "py3-none-manylinux_2_28_x86_64.manylinux_2_17_x86_64",
    }
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Overlapping"):
        module.plan()


@pytest.mark.parametrize("tag", [
    "py3-none-", "py3-none-linux_x86_64.", "py3-none-linux_x86_64..manylinux2014_x86_64",
    "py3-none-../outside", "cp313-cp313-linux_x86_64", "py3-none-linux_x86_64\n",
])
def test_invalid_wheel_tags_are_rejected(release, tag):
    module, _, _ = release
    with pytest.raises(ValueError, match="Invalid wheel tag"):
        module.wheel_tags(tag)


def test_attestation_checks_each_reusable_builder_and_commit(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    calls = []
    monkeypatch.setattr(module, "command", lambda *args: calls.append(args))
    module.attest(candidate, manifest)
    assert len(calls) == 2
    for entry, args in zip(manifest["wheels"], calls):
        workflow = module.platforms()[entry["platform"]]["workflow"]
        assert args[args.index("--signer-workflow") + 1] == f"owner/repo/.github/workflows/{workflow}"
        assert args[args.index("--signer-digest") + 1] == "a" * 40
        assert args[args.index("--source-digest") + 1] == "a" * 40
        assert args[args.index("--source-ref") + 1] == "refs/tags/v1.2.0.dev1"


def test_attestation_failure_blocks_collection(release, monkeypatch):
    module, artifacts, candidate = release
    monkeypatch.setattr(module, "attest", Mock(side_effect=RuntimeError("untrusted source")))
    with pytest.raises(RuntimeError, match="untrusted source"):
        module.collect(artifacts, candidate, True)
    assert not candidate.exists()


def test_corrupt_checksum_file_blocks_release(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    (candidate / "SHA256SUMS").write_text("stale checksum file\n")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        module.github_release(candidate)


def test_no_publication_from_branch(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    manifest = json.loads((candidate / "release.json").read_text())
    manifest["ref"] = "refs/heads/main"
    (candidate / "release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="matching version tag"):
        module.github_release(candidate)


def test_release_jobs_use_stable_hardware_labels():
    import yaml

    platforms = json.loads((ROOT / ".github/release-platforms.json").read_text())
    coordinator = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    standalone = yaml.load((ROOT / ".github/workflows/wheel-linux-cuda.yml").read_text(), Loader=yaml.BaseLoader)
    for platform, job, key in (("darwin-arm64", "mac", "mac"),
                               ("linux-x86_64-cuda-13_2", "linux", "cuda")):
        entry = platforms[platform]
        required = ["self-hosted", platform]
        assert entry["runner"] == required
        source = f"inputs.{key}-hardware-label || vars.MUSE_INFERENCE_{key.upper()}_HARDWARE_LABEL"
        assert coordinator["jobs"][job]["with"]["hardware-label"] == "${{ " + source + " }}"
        assert coordinator["on"]["workflow_dispatch"]["inputs"][f"{key}-hardware-label"]["required"] == "false"
        workflow = yaml.load((ROOT / ".github/workflows" / entry["workflow"]).read_text(), Loader=yaml.BaseLoader)
        assert workflow["on"]["workflow_call"]["inputs"]["hardware-label"]["required"] == "false"
        selector = workflow["jobs"]["build"]["runs-on"]
        assert workflow["jobs"]["test"]["runs-on"] == selector
        default = json.dumps(required, separators=(",", ":"))
        assert f"|| '{default}'" in selector
        assert f"format('{default[:-1]},{{0}}]', toJSON(inputs.hardware-label))" in selector
        if job == "linux":
            assert standalone["jobs"]["linux"]["with"]["hardware-label"] == "${{ " + source + " }}"
        else:
            for coordinated in coordinator["jobs"].values():
                if "uses" not in coordinated:
                    route = coordinated["runs-on"]
                    assert f"|| '{default}'" in route and f"toJSON({source})" in route
                    assert route == coordinator["jobs"]["plan"]["runs-on"]


def test_persistent_runner_checkout_fetches_submodules_only_for_native_builds():
    import yaml

    for filename in ("wheel.yml", "mac_wheel.yml", "linux_wheel.yml"):
        workflow = yaml.load((ROOT / ".github/workflows" / filename).read_text(), Loader=yaml.BaseLoader)
        for name, job in workflow["jobs"].items():
            if "uses" in job:
                continue
            checkout, = (step for step in job["steps"] if step.get("uses", "").startswith("actions/checkout@"))
            assert checkout["env"]["GIT_CONFIG_KEY_0"] == "submodule.recurse"
            assert checkout["env"]["GIT_CONFIG_VALUE_0"] == "false"
            assert checkout["env"]["GIT_CONFIG_COUNT"] == "1"
            assert (checkout.get("with", {}).get("submodules") == "true") == (name == "build")


def test_workflow_requires_all_tests_before_publish():
    import yaml

    # BaseLoader retains YAML's 'on' key instead of coercing it to boolean True.
    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    assert set(jobs["collect"]["needs"]) == {"plan", "mac", "linux"}
    assert "needs.mac.result == 'success'" in jobs["collect"]["if"]
    assert "needs.linux.result == 'success'" in jobs["collect"]["if"]
    assert set(jobs) == {"plan", "mac", "linux", "collect", "github-release", "promote-pypi"}
    checkbox = workflow["on"]["workflow_dispatch"]["inputs"]["publish-to-pypi"]
    assert checkbox["type"] == "boolean" and checkbox["default"] == "false"
    promotion = jobs["promote-pypi"]
    assert promotion["needs"] == "plan" and promotion["environment"] == "pypi"
    assert promotion["permissions"]["id-token"] == "write" and promotion["permissions"]["contents"] == "read"
    for condition in ("github.event_name == 'workflow_dispatch'", "inputs.publish-to-pypi", "startsWith(github.ref, 'refs/tags/v')"):
        assert condition in promotion["if"]
    for job in ("mac", "linux", "collect"):
        assert "!inputs.publish-to-pypi" in jobs[job]["if"]
    assert not any("promote_pypi.py" in str(job) for name, job in jobs.items() if name != "promote-pypi")
    publisher = jobs["github-release"]
    assert publisher["needs"] == "collect" and publisher["environment"] == "github-release"
    for condition in ("!cancelled()", "needs.collect.result == 'success'", "github.event_name == 'push'", "startsWith(github.ref, 'refs/tags/v')"):
        assert condition in publisher["if"]
    assert publisher["permissions"] == {"contents": "write", "attestations": "read"}
    inputs = [s["with"] for s in publisher["steps"] if s.get("uses", "").startswith("actions/download-artifact@")]
    assert inputs == [{"name": "release-candidate", "path": "release"}]
    assert any("python packaging/release.py github release" in s.get("run", "") for s in publisher["steps"])
    preflight = next(s for s in jobs["plan"]["steps"] if "environments/$RELEASE_ENVIRONMENT" in s.get("run", ""))
    assert "required_reviewers" in preflight["run"] and "refs/tags/v" in preflight["if"]
    assert jobs["mac"]["uses"] == "./.github/workflows/mac_wheel.yml"
    assert jobs["linux"]["uses"] == "./.github/workflows/linux_wheel.yml"
    for job, backend in (("mac", "metal"), ("linux", "cuda")):
        key = f"{backend}-model-path"
        assert key in workflow["on"]["workflow_dispatch"]["inputs"]
        expected_input = "${{ inputs." + key + " || vars.MUSE_INFERENCE_" + backend.upper() + "_MODEL_PATH }}"
        assert jobs[job]["with"]["model-path"] == expected_input
        reusable = yaml.load((ROOT / jobs[job]["uses"]).read_text(), Loader=yaml.BaseLoader)
        assert reusable["on"]["workflow_call"]["inputs"]["model-path"]["required"] == "true"
        build_steps = reusable["jobs"]["build"]["steps"]
        check = next(s for s in build_steps if "--check-model-only" in s.get("run", ""))
        build = next(s for s in build_steps if "python -m build --wheel" in s.get("run", ""))
        assert build_steps.index(check) < build_steps.index(build)
        assert build["run"].splitlines()[0] == "source .github/scripts/native-build-cache.sh"
        smoke = next(s for s in reusable["jobs"]["test"]["steps"] if "packaging/smoke_wheel.py" in s.get("run", ""))
        for step in (check, smoke):
            assert step["env"]["MUSE_INFERENCE_MODEL_PATH"] == "${{ inputs.model-path }}"
            assert '--model "$MUSE_INFERENCE_MODEL_PATH"' in step["run"]
    mac = yaml.load((ROOT / ".github/workflows/mac_wheel.yml").read_text(), Loader=yaml.BaseLoader)
    assert mac["jobs"]["test"]["needs"] == "build"
    assert mac["jobs"]["test"]["strategy"]["matrix"]["python"] == ["3.11", "3.13"]


@pytest.mark.parametrize(("metal", "cuda", "allowed"), [
    ("/models/Metal copy", "/models/CUDA copy", True), ("", "/models/cuda", False),
    ("/models/metal", "", False), ("relative/metal", "/cuda", False), ("/metal", "relative/cuda", False),
])
def test_release_plan_needs_two_absolute_smoke_paths(metal, cuda, allowed):
    import yaml

    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(s for s in workflow["jobs"]["plan"]["steps"] if "METAL_MODEL" in s.get("env", {}))
    assert "!inputs.publish-to-pypi" in step["if"]
    result = subprocess.run(["/bin/bash", "-eu", "-c", step["run"]],
                            env={"METAL_MODEL": metal, "CUDA_MODEL": cuda}, capture_output=True)
    assert (result.returncode == 0) is allowed


def test_rtx5090_tests_mirror_a100_tests_without_gating_releases():
    import yaml

    def load(name):
        return yaml.load((ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader)

    # The release and Linux validation workflows know nothing about the 5090: nothing in their
    # runs waits for it, so it cannot hold up collection or publication.
    for name in ("wheel.yml", "linux_wheel.yml", "wheel-linux-cuda.yml"):
        text = (ROOT / ".github/workflows" / name).read_text().lower()
        assert "sm120" not in text and "5090" not in text
    linux, rtx = load("linux_wheel.yml"), load("wheel-linux-rtx5090.yml")
    assert rtx["on"]["workflow_run"] == {
        "workflows": [load("wheel.yml")["name"], load("wheel-linux-cuda.yml")["name"]], "types": ["completed"],
    }
    assert set(rtx["on"]) == {"workflow_run", "workflow_dispatch"}
    assert rtx["on"]["workflow_dispatch"]["inputs"]["run-id"]["required"] == "true"
    assert rtx["permissions"] == {"contents": "read", "actions": "read"}
    assert rtx["env"] == linux["env"]
    select, a100, sm120 = rtx["jobs"]["select"], linux["jobs"]["test"], rtx["jobs"]["test"]
    assert set(rtx["jobs"]) == {"select", "test"}
    # Selection runs on the coordinator Mac, so an offline 5090 cannot hide a skip.
    assert '"self-hosted","darwin-arm64"' in select["runs-on"] and "5090" not in select["runs-on"]
    for condition in ("github.event.workflow_run.conclusion != 'cancelled'",
                      "github.event.workflow_run.head_repository.full_name == github.repository"):
        assert condition in select["if"]
    assert sm120["needs"] == "select" and sm120["if"] == "needs.select.outputs.test == 'true'"
    assert sm120["strategy"] == a100["strategy"]
    # Never the build label: with no hardware filter, that runner would take the A100's jobs.
    assert sm120["runs-on"] == ["self-hosted", "cuda-sm120-5090"]
    steps = sm120["steps"]
    assert steps[0]["uses"].startswith("actions/checkout@")
    assert steps[0]["with"] == {"ref": "${{ needs.select.outputs.sha }}", "persist-credentials": "false"}
    assert steps[1]["run"] == "bash .github/scripts/shared-gpu.sh acquire"
    assert steps[-1] == {"name": "Release the shared GPU", "if": "always()",
                         "run": "bash .github/scripts/shared-gpu.sh release"}
    download = next(s for s in steps if s.get("uses", "").startswith("actions/download-artifact@"))
    assert download["with"]["run-id"] == "${{ needs.select.outputs.run-id }}"

    def comparable(step):
        step = dict(step)
        uses = step.get("uses", "")
        if uses.startswith("actions/checkout@"):
            step.pop("with", None)
        if uses.startswith("actions/download-artifact@"):
            step["with"] = {k: v for k, v in step["with"].items() if k not in ("run-id", "github-token")}
        if uses.startswith("actions/upload-artifact@"):
            step["with"] = {**step["with"], "name": step["with"]["name"].replace("-sm120", "")}
        if step.get("env", {}).get("MUSE_INFERENCE_MODEL_PATH"):
            step["env"] = {**step["env"], "MUSE_INFERENCE_MODEL_PATH": "${{ inputs.model-path }}"}
        return step

    mirrored = [comparable(s) for s in steps[:1] + steps[2:-1] if "--check-model-only" not in s.get("run", "")]
    assert mirrored == [comparable(s) for s in a100["steps"]]
    smoke = next(s for s in steps if "packaging/smoke_wheel.py --model" in s.get("run", ""))
    check = next(s for s in steps if "--check-model-only" in s.get("run", ""))
    for step in (smoke, check):
        assert step["env"]["MUSE_INFERENCE_MODEL_PATH"] == "${{ needs.select.outputs.model-path }}"


@pytest.mark.parametrize(("model", "run", "artifacts", "code", "selected"), [
    ("/models/SM120 copy", "abc\tmeta-models/muse\tpush\t.github/workflows/wheel.yml", "1", 0, True),
    ("/sm120", "abc\tmeta-models/muse\tworkflow_dispatch\t.github/workflows/wheel-linux-cuda.yml", "1", 0, True),
    ("", "abc\tmeta-models/muse\tpush\t.github/workflows/wheel.yml", "1", 0, False),
    ("relative/sm120", "abc\tmeta-models/muse\tpush\t.github/workflows/wheel.yml", "1", 0, False),
    ("/sm120", "abc\tmeta-models/muse\tworkflow_dispatch\t.github/workflows/wheel.yml", "0", 0, False),
    ("/sm120", "abc\tsomeone/fork\tpush\t.github/workflows/wheel.yml", "1", 1, False),
    ("/sm120", "abc\tmeta-models/muse\tpull_request\t.github/workflows/wheel.yml", "1", 1, False),
    ("/sm120", "abc\tmeta-models/muse\tpush\t.github/workflows/other.yml", "1", 1, False),
])
def test_rtx5090_selection_skips_without_failing(tmp_path, model, run, artifacts, code, selected):
    import yaml

    workflow = yaml.load((ROOT / ".github/workflows/wheel-linux-rtx5090.yml").read_text(), Loader=yaml.BaseLoader)
    step = workflow["jobs"]["select"]["steps"][0]
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "gh").write_text(
        "#!/bin/bash\n"
        f'if [[ "$2" == */artifacts* ]]; then echo {artifacts}; else printf \'{run}\\n\'; fi\n'
    )
    (fake / "gh").chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(["/bin/bash", "-e", "-c", step["run"]], capture_output=True, text=True, env={
        "PATH": f"{fake}:/usr/bin:/bin", "GITHUB_OUTPUT": str(output), "GITHUB_REPOSITORY": "meta-models/muse",
        "RUN_ID": "123", "SM120_MODEL": model, "ARTIFACT": step["env"]["ARTIFACT"],
    })
    assert result.returncode == code, result.stdout + result.stderr
    lines = output.read_text().splitlines()
    if code == 0:
        assert ("test=true" in lines) is selected and ("test=false" in lines) is not selected
    if selected:
        assert {"run-id=123", "sha=abc", f"model-path={model}"} <= set(lines)
    elif code == 0:
        assert "::warning::RTX 5090 tests skipped" in result.stdout


@pytest.mark.parametrize(("destination", "visibility", "reviewers", "ref", "allowed"), [
    ("github-release", "private", "absent", "refs/tags/v1.2", True),
    ("github-release", "public", "false", "refs/tags/v1.2", False),
    ("github-release", "internal", "false", "refs/tags/v1.2", False),
    ("github-release", "unknown", "false", "refs/tags/v1.2", False),
    ("github-release", "public", "true", "refs/tags/v1.2", True),
    ("pypi", "private", "false", "refs/tags/v1.2", False),
    ("pypi", "private", "true", "refs/tags/v1.2", True),
    ("pypi", "private", "true", "refs/heads/main", False),
    ("github-release", "private", "true", "refs/heads/main", False),
])
def test_publication_review_policy(tmp_path, destination, visibility, reviewers, ref, allowed):
    import yaml

    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(s for s in workflow["jobs"]["plan"]["steps"] if "environments/$RELEASE_ENVIRONMENT" in s.get("run", ""))
    gh = tmp_path / "gh"
    gh.write_text('''#!/bin/sh
case "$2" in
    repos/owner/repo) [ "$VISIBILITY" != unknown ] || exit 1; echo "$VISIBILITY" ;;
    repos/owner/repo/environments/*) [ "$REVIEWERS" != absent ] || exit 1; echo "$REVIEWERS" ;;
    *) exit 1 ;;
esac
''')
    gh.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path), "GITHUB_REPOSITORY": "owner/repo", "GITHUB_REF": ref,
           "RELEASE_ENVIRONMENT": destination, "VISIBILITY": visibility, "REVIEWERS": reviewers}
    result = subprocess.run(["/bin/bash", "-eu", "-c", step["run"]], env=env, capture_output=True)
    assert (result.returncode == 0) is allowed


@pytest.mark.parametrize(("api_result", "api_exit", "allowed"), [
    ("true", 0, True), ("false", 0, False), ("", 1, False), ("true", 1, False),
])
def test_tag_preflight_requires_configured_reviewers(tmp_path, api_result, api_exit, allowed):
    import yaml

    workflow = yaml.load((ROOT / ".github/workflows/wheel.yml").read_text(), Loader=yaml.BaseLoader)
    step = next(s for s in workflow["jobs"]["plan"]["steps"] if "environments/$RELEASE_ENVIRONMENT" in s.get("run", ""))
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\nprintf "%s\\n" "{api_result}"\nexit {api_exit}\n')
    gh.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path), "GITHUB_REPOSITORY": "owner/repo",
           "GITHUB_REF": "refs/tags/v1.2.0.dev1", "RELEASE_ENVIRONMENT": "github-release"}
    result = subprocess.run(["/bin/bash", "-eu", "-c", step["run"]], env=env, capture_output=True)
    assert (result.returncode == 0) is allowed


def test_published_github_release_is_never_overwritten(release, monkeypatch):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    monkeypatch.setattr(module, "attest", lambda *args: None)
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(
        [], 0, json.dumps({"isDraft": False, "assets": [{"name": w["filename"]} for w in manifest["wheels"]] + [{"name": "SHA256SUMS"}]}), "",
    ))
    original = module.command
    calls = []

    def command(*args):
        if args[0] == "git":
            return original(*args)
        calls.append(args)
        assert args[:3] == ("gh", "release", "download")
        destination = Path(args[-1])
        for path in [*candidate.glob("*.whl"), candidate / "SHA256SUMS"]:
            shutil.copy2(path, destination / path.name)
        return ""

    monkeypatch.setattr(module, "command", command)
    module.github_release(candidate)
    assert len(calls) == 1


@pytest.mark.parametrize("existing_draft", [False, True])
@pytest.mark.parametrize("damage", [None, "missing", "bytes", "checksums"])
def test_verify_draft_assets_before_publication(release, monkeypatch, existing_draft, damage):
    module, artifacts, candidate = release
    module.collect(artifacts, candidate, False)
    manifest = module.load_bundle(candidate)
    wheel = manifest["wheels"][0]["filename"]
    monkeypatch.setattr(module, "attest", lambda *args: None)
    existing = subprocess.CompletedProcess([], 0, '{"isDraft": true, "assets": []}', "")
    absent = subprocess.CompletedProcess([], 1, "", "release not found")
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: existing if existing_draft else absent)
    original = module.command
    calls = []

    def command(*args):
        if args[0] == "git":
            return original(*args)
        calls.append(args)
        if "--notes-file" in args:
            notes = Path(args[args.index("--notes-file") + 1]).read_text()
            assert "darwin-arm64" in notes and "linux-x86_64-cuda-13_2" in notes
            assert "pip install ./muse_inference-*.whl" in notes and "pypi" not in notes.lower()
        if args[:3] == ("gh", "release", "download"):
            dest = Path(args[-1])
            for path in [*candidate.glob("*.whl"), candidate / "SHA256SUMS"]:
                shutil.copy2(path, dest / path.name)
            if damage == "missing":
                (dest / wheel).unlink()
            elif damage in ("bytes", "checksums"):
                (dest / (wheel if damage == "bytes" else "SHA256SUMS")).write_bytes(b"bad")
        return ""

    monkeypatch.setattr(module, "command", command)
    if damage:
        with pytest.raises(ValueError, match="asset.*differs"):
            module.github_release(candidate)
    else:
        module.github_release(candidate)
    actions = [args for args in calls if args[:2] == ("gh", "release")]
    expected = ([] if existing_draft else ["create"]) + ["upload", "download"] + ([] if damage else ["edit"])
    assert [args[2] for args in actions] == expected
    if not existing_draft:
        assert "--draft" in actions[0] and "--prerelease" in actions[0]
    upload = next(args for args in actions if args[2] == "upload")
    assert sum("prebuilt wheel" in arg for arg in upload) == 2
    assert str(candidate / "SHA256SUMS") in upload
    if not damage:
        assert "--draft=false" in actions[-1]
