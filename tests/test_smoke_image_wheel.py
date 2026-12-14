"""Failure controls for the opt-in live image test; no model or worker needed."""

import importlib.util
import json
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Barrier, Thread
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest

spec = importlib.util.spec_from_file_location(
    "smoke_image_wheel", Path(__file__).resolve().parents[1] / "packaging/smoke_image_wheel.py"
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


@pytest.fixture
def rows():
    return {
        name: {"prompt": 529, "cached": cached}
        for name, cached in (
            ("seed", 0),
            ("exact", 528),
            ("reencoded", 528),
            ("shared", 514),
            ("changed", 257),
        )
    }


def test_cache_controls(rows):
    smoke.check_cache(rows, 8)
    for row in rows.values():
        row["cached"] = 0
    smoke.check_cache(rows, 0)
    rows["reencoded"]["cached"] = 1
    with pytest.raises(ValueError, match="cache off"):
        smoke.check_cache(rows, 0)


@pytest.mark.parametrize(
    ("case", "cached"),
    [
        ("seed", 1),
        ("exact", 0),
        ("reencoded", 257),
        ("shared", 257),
        ("shared", 512),
        ("changed", 258),
        ("changed", 270),
        ("changed", 528),
        ("changed", 0),
    ],
)
def test_broken_cache_cannot_pass(rows, case, cached):
    rows[case]["cached"] = cached
    with pytest.raises(ValueError):
        smoke.check_cache(rows, 8)


def test_swapped_worker_is_not_the_installed_wheel(tmp_path, monkeypatch):
    package = tmp_path / "muse_inference"
    monkeypatch.setattr(smoke, "sys", SimpleNamespace(flags=SimpleNamespace(isolated=True)))
    monkeypatch.setattr(smoke.sysconfig, "get_path", lambda key: str(tmp_path))
    monkeypatch.setattr(smoke.runtime, "__file__", str(package / "runtime.py"))
    monkeypatch.setattr(smoke.runtime, "native_dir", lambda: package / "_native")
    monkeypatch.setattr(smoke, "version", lambda _: "fixture")
    worker = package / "_native/muse_glimmer_batching_worker"
    wheel = tmp_path / "fixture.whl"
    with ZipFile(wheel, "w") as archive:
        for path in (
            worker,
            tmp_path / "fixture.dist-info/METADATA",
            tmp_path / "fixture.dist-info/WHEEL",
        ):
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"fixture")
            archive.write(path, path.relative_to(tmp_path))
    assert smoke.verify_install(wheel)["worker_sha256"] == sha256(b"fixture").hexdigest()
    worker.write_bytes(b"changed")
    with pytest.raises(ValueError, match="installed file differs"):
        smoke.verify_install(wheel)


@pytest.mark.parametrize("platform_name,expected_mode,drafts", [
    ("linux", "--no-dflash", "0"), ("darwin", "--dflash", "7"),
])
def test_image_server_mode_and_required_companions(tmp_path, monkeypatch, vision_pte, platform_name, expected_mode, drafts):
    name = "model.pte" if platform_name == "linux" else "muse-glimmer-k-quant-17G-128K-text-image-dflash2-metal.pte"
    model = tmp_path / name
    model.write_bytes(vision_pte)
    model.with_name("pos_embed.bin").touch()
    monkeypatch.setattr(smoke.sys, "platform", platform_name)
    if platform_name == "linux":
        with pytest.raises(ValueError, match="aoti_cuda_blob.ptd"):
            smoke.server_command(model, 8, 1234)
        model.with_name("aoti_cuda_blob.ptd").touch()
    cmd = smoke.server_command(model, 8, 1234)
    assert expected_mode in cmd and cmd[cmd.index("--dflash-n-draft") + 1] == drafts
    model.with_name("pos_embed.bin").unlink()
    with pytest.raises(ValueError, match="vision-enabled PTE"):
        smoke.server_command(model, 8, 1234)


def test_cuda_default_uses_pulled_model_and_server_defaults(tmp_path, monkeypatch):
    assert smoke.server_command(None, None, 1234) == [
        smoke.sys.executable, "-I", "-m", "muse_inference", "serve", "--port", "1234",
    ]
    model = tmp_path / "muse-glimmer-k-quant-17G-131056-text-image-dflash2-cuda.pte"
    monkeypatch.setattr(smoke.download, "default_model", lambda: SimpleNamespace(path=model))
    flags = [
        "--backend=cuda", "--dflash=true", "--dflash_n_draft=7", "--max_session_tokens=131056",
        f"--pte={model}", f"--data_path={tmp_path / 'aoti_cuda_blob.ptd'}",
        f"--pos_embed_path={tmp_path / 'pos_embed.bin'}",
    ]
    smoke.check_default_worker(flags)
    for flag in ("--dflash=true", "--dflash_n_draft=7", f"--pte={model}"):
        with pytest.raises(ValueError, match="missing"):
            smoke.check_default_worker([f for f in flags if f != flag])


def test_stale_color_cannot_pass():
    smoke.check_color(" Blue.\n", "blue")
    with pytest.raises(ValueError):
        smoke.check_color("Red", "blue")


@pytest.mark.parametrize("failure", [None, "wrong-color", "http-error"])
def test_trial_logs_every_session_with_a_serial_server(tmp_path, monkeypatch, failure):
    cache = {"seed": 0, "exact": 528, "reencoded": 528, "shared": 514, "changed": 257}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_DELETE(self):
            self.reply(200, {"closed": True})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sid = body.get("session_id")  # None for the final image= convenience call.
            if sid == "changed" and failure == "http-error":
                self.reply(503, {"error": "fixture unavailable"})
                return
            color = "blue" if sid is None or (sid == "changed" and not failure) else "red"
            self.reply(200, {
                "choices": [{"message": {"content": color}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 529, "prompt_tokens_details": {"cached_tokens": cache.get(sid, 0)}},
            })

    # All four client calls start together, but HTTPServer handles only one at a time.
    barrier = Barrier(4, timeout=10)
    chat = smoke.Client.chat

    def start_together(self, messages, **options):
        if options.get("session_id") in ("exact", "reencoded", "shared", "changed"):
            barrier.wait()
        return chat(self, messages, **options)

    monkeypatch.setattr(smoke.Client, "chat", start_together)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            if failure == "http-error":
                with pytest.raises(httpx.HTTPStatusError, match="503"):
                    smoke.trial(server.server_port, 8, tmp_path)
            elif failure == "wrong-color":
                with pytest.raises(ValueError, match="expected 'blue', got 'red'"):
                    smoke.trial(server.server_port, 8, tmp_path)
            else:
                assert smoke.trial(server.server_port, 8, tmp_path) == "blue"
        finally:
            server.shutdown()
            thread.join()

    rows = [json.loads(line) for line in (tmp_path / "sessions.jsonl").read_text().splitlines()]
    assert rows[0]["session"] == "seed" and len(rows) == len(cache)
    by_id = {row["session"]: row for row in rows}
    assert set(by_id) == set(cache)
    for sid, row in by_id.items():
        assert row["finished"] >= row["started"]
        if failure == "http-error" and sid == "changed":
            assert "503" in row["error"]
        else:
            assert row["cached"] == cache[sid] and row["finish"] == "stop"
            assert row["answer"] == ("blue" if sid == "changed" and not failure else "red")


def test_cache_bounds_allow_the_shared_image_start(rows):
    # The worker (CUDA and MLX) may reuse the 256 text tokens and <|image_start|> for changed
    # pixels, and must reuse at least through the image's last token for a changed question.
    rows["changed"]["cached"] = 256
    smoke.check_cache(rows, 8)
    rows["shared"]["cached"] = 513
    smoke.check_cache(rows, 8)


def test_image_span_matches_the_1_0_constants():
    pytest.importorskip("transformers")
    assert smoke.image_span("tokenizers/glimmer_1_0", smoke.SYSTEM, smoke.QUESTION, "low") == (
        smoke.IMAGE_START, smoke.IMAGE_END,
    )
    # A 1.5 export served this prompt as 654 tokens: changed pixels reused 382, a changed question 639.
    assert smoke.image_span(
        smoke.GLIMMER_1_5["tokenizer"], smoke.GLIMMER_1_5["system"], smoke.QUESTION, "low"
    ) == (382, 638)


@pytest.mark.parametrize(("case", "cached", "passes"), [
    (None, None, True), ("changed", 383, False), ("shared", 637, False), ("changed", 0, False),
])
def test_1_5_cache_bounds(case, cached, passes):
    rows = {
        name: {"prompt": 650 if name == "shared" else 654, "cached": hit}
        for name, hit in (("seed", 0), ("exact", 653), ("reencoded", 653), ("shared", 639), ("changed", 382))
    }
    if case:
        rows[case]["cached"] = cached
    if passes:
        smoke.check_cache(rows, 8, (382, 638))
    else:
        with pytest.raises(ValueError):
            smoke.check_cache(rows, 8, (382, 638))


def test_1_5_image_server_uses_its_tokenizer(tmp_path, monkeypatch, vision_pte):
    model = tmp_path / "model.pte"
    model.write_bytes(vision_pte)
    model.with_name("pos_embed.bin").touch()
    model.with_name("aoti_cuda_blob.ptd").touch()
    monkeypatch.setattr(smoke.sys, "platform", "linux")
    assert "--tokenizer" not in smoke.server_command(model, 8, 1234)
    cmd = smoke.server_command(model, 8, 1234, "1.5")
    assert cmd[:-2] == smoke.server_command(model, 8, 1234)
    assert cmd[-2:] == ["--tokenizer", "tokenizers/glimmer_1_5"]


def test_cuda_default_rejects_1_5(monkeypatch, capsys):
    monkeypatch.setattr(smoke.sys, "argv", [
        "smoke_image_wheel.py", "--wheel", "x.whl", "--cuda-default", "--output", "out", "--model-version", "1.5",
    ])
    monkeypatch.setattr(smoke.sys, "platform", "linux")
    with pytest.raises(SystemExit):
        smoke.main()
    assert "pulls glimmer_1_0" in capsys.readouterr().err


@pytest.mark.parametrize("failure", [None, "reasoning-only"])
def test_1_5_trial_sends_reasoning_effort_and_needs_final_content(tmp_path, monkeypatch, failure):
    cache = {"seed": 0, "exact": 653, "reencoded": 653, "shared": 639, "changed": 382}
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_DELETE(self):
            self.reply(200, {"closed": True})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            sid = body.get("session_id")
            message = {"role": "assistant", "reasoning_content": "thinking"}
            if not failure:
                message["content"] = "blue" if sid in (None, "changed") else "red"
            self.reply(200, {
                "choices": [{"message": message, "finish_reason": "length" if failure else "stop"}],
                "usage": {"prompt_tokens": 654, "prompt_tokens_details": {"cached_tokens": cache.get(sid, 0)}},
            })

    monkeypatch.setattr(smoke, "image_span", lambda *args: (382, 638))
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            if failure:
                with pytest.raises(ValueError, match="no final content"):
                    smoke.trial(server.server_port, 8, tmp_path, "1.5")
            else:
                assert smoke.trial(server.server_port, 8, tmp_path, "1.5") == "blue"
        finally:
            server.shutdown()
            thread.join()
    assert len(bodies) == (1 if failure else 6)
    for body in bodies:
        assert body["reasoning_effort"] == "low" and body["max_tokens"] == 512 and body["temperature"] == 0
        assert body["messages"][0] == {"role": "system", "content": "Follow the instructions in the question."}
