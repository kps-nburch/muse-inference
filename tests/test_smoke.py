"""Ensure the live smoke script fails on broken responses instead of reporting success."""

import importlib.util
import io
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "smoke_test", Path(__file__).resolve().parents[1] / "scripts/smoke_test.py"
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_wheel_smoke_passes_snapshot_filename_to_server(tmp_path, monkeypatch):
    import muse_inference

    blob = tmp_path / "blobs" / "digest"
    blob.parent.mkdir()
    blob.write_bytes(b"test program")
    checkpoint = tmp_path / "snapshot" / "model.pte"
    checkpoint.parent.mkdir()
    checkpoint.symlink_to(blob)
    checkpoint.with_name("aoti_cuda_blob.ptd").write_bytes(b"test weights")
    monkeypatch.setattr(muse_inference, "__file__", str(Path(sys.prefix) / "muse_inference/__init__.py"))

    monkeypatch.setenv("http_proxy", "http://proxy.invalid:8080")
    monkeypatch.setenv("no_proxy", "lower.example")
    monkeypatch.setenv("NO_PROXY", "upper.example")

    def inspect_launch(command, **kwargs):
        assert Path(command[command.index("--model") + 1]) == checkpoint
        env = kwargs["env"]
        assert env["http_proxy"] == "http://proxy.invalid:8080"
        assert env["NO_PROXY"] == env["no_proxy"]
        assert set(env["no_proxy"].split(",")) == {"lower.example", "upper.example", "127.0.0.1", "localhost", "::1"}
        raise RuntimeError("checked server command")

    monkeypatch.setattr(subprocess, "Popen", inspect_launch)
    run = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["run"]
    with pytest.raises(RuntimeError, match="checked server command"):
        run(tmp_path / "reports", checkpoint)


def test_wheel_smoke_requires_explicit_model():
    script = Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert proc.returncode == 2 and "required: --model" in proc.stderr


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_local_smoke_model_preflight(platform, tmp_path, monkeypatch):
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"))["check_model"]
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(ValueError, match="absolute"):
        check(Path("model.pte"))
    with pytest.raises(ValueError, match="non-empty"):
        check(tmp_path / "missing.pte")
    with pytest.raises(ValueError, match="found 0"):
        check(tmp_path)
    model = tmp_path / "example model.pte"
    model.write_bytes(b"test program")
    if platform == "linux":
        with pytest.raises(ValueError, match="aoti_cuda_blob.ptd"):
            check(tmp_path)
        model.with_name("aoti_cuda_blob.ptd").write_bytes(b"test weights")
    assert check(tmp_path) == check(model) == model
    (tmp_path / "second.pte").touch()
    with pytest.raises(ValueError, match="found 2"):
        check(tmp_path)


def sse(*events, done=True):
    lines = ["data: " + json.dumps(event) + "\n\n" for event in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return io.BytesIO("".join(lines).encode())


def test_reassembles_streamed_parallel_tool_calls():
    response = sse(
        {"choices": [{"index": 0, "delta": {"reasoning_content": "checking"}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "call_a", "function": {"name": "delegate", "arguments": '{"job":'}},
            {"index": 1, "id": "call_b", "function": {"name": "delegate", "arguments": '{"job":'}},
        ]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 1, "function": {"arguments": '"beta"}'}},
            {"index": 0, "function": {"arguments": '"alpha"}'}},
        ]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}},
    )
    result, first_delta = smoke.stream_response(response)
    assert first_delta is not None
    message = result["choices"][0]["message"]
    assert message["reasoning_content"] == "checking"
    assert smoke.calls_for(message, "delegate", "job", ["alpha", "beta"]) == {
        "alpha": "call_a", "beta": "call_b",
    }
    assert result["usage"]["completion_tokens"] == 20


@pytest.mark.parametrize(("failure", "diagnostic"), [
    ("no_done", "without \\[DONE\\]"), ("error", "Stream error"),
    ("length", "expected finish_reason=stop"), ("no_finish", "expected finish_reason=stop"),
    ("no_usage", "invalid token usage"), ("no_cache_stats", "invalid cached_tokens"),
    ("bad_total", "inconsistent total_tokens"), ("over_limit", "invalid token usage"),
    ("tool_finish_mismatch", "expected finish_reason=tool_calls"),
])
def test_broken_stream_cannot_pass(monkeypatch, failure, diagnostic):
    usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
             "prompt_tokens_details": {"cached_tokens": 90}}
    if failure == "no_cache_stats":
        usage.pop("prompt_tokens_details")
    if failure == "bad_total":
        usage["total_tokens"] = 1
    if failure == "over_limit":
        usage.update(completion_tokens=1000, total_tokens=1100)
    events = [{"choices": [{"index": 0, "delta": {"content": "READY"},
                           "finish_reason": "length" if failure == "length" else "stop"}]}]
    if failure == "no_finish":
        events[0]["choices"][0]["finish_reason"] = None
    if failure == "tool_finish_mismatch":
        events[0]["choices"][0]["delta"]["tool_calls"] = [
            {"index": 0, "id": "call_a", "function": {"name": "lookup", "arguments": "{}"}},
        ]
    if failure != "no_usage":
        events.append({"choices": [], "usage": usage})
    if failure == "error":
        events.append({"error": {"message": "worker died"}})
    server = smoke.Server("http://localhost:8000", "fixture", 10)
    monkeypatch.setattr(server, "request", lambda *args: sse(*events, done=failure != "no_done"))
    with pytest.raises(RuntimeError, match=diagnostic):
        server.chat("broken", "test-session", [{"role": "user", "content": "hi"}], stream=True)
    assert server.active == 0
    assert server.records == []


def test_unicode_and_escaped_arguments_survive_fragmentation():
    value = 'café/"notes"\\draft.txt\nnext'
    arguments = json.dumps({"path": value}, ensure_ascii=False)
    events = [{"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "call", "function": {"name": "read", "arguments": ""}},
    ]}}]}]
    events.extend({"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": character}},
    ]}}]} for character in arguments)
    events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
    result, _ = smoke.stream_response(sse(*events))
    message = result["choices"][0]["message"]
    assert smoke.calls_for(message, "read", "path", [value]) == {value: "call"}
    message["tool_calls"][0]["function"]["arguments"] = arguments[:-1]
    with pytest.raises(ValueError):
        smoke.calls_for(message, "read", "path", [value])


def test_wrong_tool_results_and_small_cache_hits_fail():
    with pytest.raises(RuntimeError, match="Wrong final answer"):
        smoke.text_has({"content": "ALPHA-wrong"}, "ALPHA-expected")
    with pytest.raises(RuntimeError, match="prefix reuse"):
        smoke.cached({"label": "warm", "prompt_tokens": 1000, "cached_tokens": 3})
    message = {"tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "delegate", "arguments": '{"job":"alpha"}'}},
        {"id": "b", "type": "function", "function": {"name": "delegate", "arguments": '{"job":"alpha"}'}},
    ]}
    with pytest.raises(RuntimeError, match="Duplicate"):
        smoke.calls_for(message, "delegate", "job", ["alpha", "beta"])


def test_parallel_failure_stops_other_workers_promptly():
    server = smoke.Server("http://localhost:8000", "fixture", 10)
    stopped = []

    def worker(index):
        if index == 1:
            raise RuntimeError("worker failed")
        stopped.append(server.stopping.wait(timeout=5))

    with pytest.raises(RuntimeError, match="worker failed"):
        smoke.parallel(server, 2, worker, [0, 1])
    assert stopped == [True]


@pytest.mark.parametrize(("version", "serve_extra", "smoke_extra"), [
    ("1.0", [], []),
    ("1.5", ["--tokenizer", "tokenizers/glimmer_1_5"], ["--reasoning-effort", "low"]),
])
def test_wheel_smoke_model_version_selects_profile(tmp_path, monkeypatch, version, serve_extra, smoke_extra):
    import muse_inference

    wheel_spec = importlib.util.spec_from_file_location(
        "smoke_wheel", Path(__file__).resolve().parents[1] / "packaging/smoke_wheel.py"
    )
    wheel = importlib.util.module_from_spec(wheel_spec)
    wheel_spec.loader.exec_module(wheel)
    checkpoint = tmp_path / "model.pte"
    checkpoint.write_bytes(b"test program")
    checkpoint.with_name("aoti_cuda_blob.ptd").write_bytes(b"test weights")
    monkeypatch.setattr(muse_inference, "__file__", str(Path(sys.prefix) / "muse_inference/__init__.py"))
    commands = []

    class Server:
        pid = returncode = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    class Healthy:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def launch(command, **kwargs):
        commands.append(command)
        return Server()

    def smoke_run(command, **kwargs):
        commands.append(command)
        raise RuntimeError("checked smoke command")

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(subprocess, "run", smoke_run)
    monkeypatch.setattr(wheel, "build_opener", lambda *a: SimpleNamespace(open=lambda *a, **k: Healthy()))
    monkeypatch.setattr(wheel.os, "killpg", lambda *a: None)
    with pytest.raises(RuntimeError, match="checked smoke command"):
        wheel.run(tmp_path / "reports", checkpoint, version)
    serve, smoke_command = commands
    # The 1.0 command is the one the CI workflows have always run.
    assert serve[4:] == [
        "serve", "--model", str(checkpoint), "--host", "127.0.0.1", "--port", serve[10],
        "--context", "4096", "--concurrency", "4", "--prefix-cache-entries", "8",
        "--prefix-checkpoint-prompt-end", "every", *serve_extra,
    ]
    assert smoke_command[smoke_command.index("--output") + 2:] == smoke_extra


@pytest.mark.parametrize("effort", [None, "low"])
def test_reasoning_effort_is_sent_only_when_requested(monkeypatch, effort):
    server = smoke.Server("http://localhost:8000", "fixture", 10, effort)
    bodies = []
    reply = {"choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                       "prompt_tokens_details": {"cached_tokens": 0}}}

    def request(method, path, body=None, expected_status=200):
        bodies.append(body)
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(server, "request", request)
    server.chat("plain", "test-session", [{"role": "user", "content": "hi"}])
    if effort is None:
        assert "reasoning_effort" not in bodies[0]
    else:
        assert bodies[0]["reasoning_effort"] == effort
