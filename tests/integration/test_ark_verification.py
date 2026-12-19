"""Exercise the one-shot CLI with a disposable checkout and no network."""

import http.client
import json
import socket
import ssl
from io import BytesIO

import pytest

from scripts import ark_guard, ark_inputs, test_api, verify_ark

KEY = "temporary-test-only-key"
PRIVATE = "untrusted-response-canary"
MODEL = "doubao-seed-2-1-lite-260915"


def _reply(index):
    reply = json.loads((test_api.FIXTURES / "gui.json").read_bytes())
    reply["model"] = MODEL
    if index < 2:
        reply["choices"][0]["message"]["content"] = ("OK", "BLUE")[index]
    return reply


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Intercept every connection before DNS and every lookup of the main tree."""
    monkeypatch.setattr(ark_guard, "_main_root", lambda: tmp_path)
    (tmp_path / ".git").mkdir(mode=0o700)
    (tmp_path / ".git/HEAD").write_text("ref: refs/heads/main\n")
    seal = tmp_path / ".git/deskagent-ark-p2-live/batch.jsonl"
    config = tmp_path / ".env"
    config.write_text(
        f"ARK_API_KEY={KEY}\nARK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3\n"
        f"ARK_MODEL={MODEL}\n"
    )
    config.chmod(0o600)
    calls = []
    connections = []
    monkeypatch.setenv("HTTPS_PROXY", "http://invalid.invalid")
    monkeypatch.setenv("SSLKEYLOGFILE", str(tmp_path / "forbidden"))

    def forbidden(*args, **kwargs):
        pytest.fail("network not allowed")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    class Connection:
        def __init__(self, host, *, timeout, context):
            assert host == "ark.cn-beijing.volces.com"
            assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
            assert context.keylog_filename is None
            assert 0 < timeout <= 60
            self.closed = False
            connections.append(self)

        def set_debuglevel(self, level):
            assert level == 0

        def connect(self):
            invoke.on_connect(config)

        def request(self, method, path, body, headers):
            assert json.loads(seal.read_text().splitlines()[-1]) == {
                "attempt": len(calls),
                "reserved_microfen": (len(calls) + 1) * 465920,
            }
            assert method == "POST" and path == "/api/v3/chat/completions"
            assert headers["Authorization"] == "Bearer " + KEY
            assert headers["Content-Type"] == "application/json"
            calls.append(body)

        def getresponse(self):
            value = invoke.answer(len(calls) - 1)
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            response = BytesIO(data)
            response.status = invoke.status
            response.getheader = (
                lambda key: str(len(data)) if key == "Content-Length" else None
            )
            return response

        def close(self):
            self.closed = True

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)

    def invoke(*args, code=1):
        assert verify_ark.main(list(args)) == code
        out, err = capsys.readouterr()
        assert err == ""
        assert all(connection.closed for connection in connections)
        for private in (KEY, PRIVATE, str(tmp_path), "<seed:", "base64,"):
            assert private not in out
            if seal.exists():
                assert private not in seal.read_text()
        return json.loads(out)

    invoke.answer = _reply
    invoke.on_connect = lambda config: None
    invoke.status = 200
    invoke.calls = calls
    invoke.connections = connections
    invoke.seal = seal
    return invoke


def test_default_and_unrecognized_arguments_cannot_open_a_batch(run, monkeypatch):
    monkeypatch.setattr(ark_guard, "_main_root", lambda: pytest.fail("opened batch"))
    report = run(code=0)
    assert report["status"] == "offline" and report["sent"] == 0
    assert run("--live", PRIVATE)["status"] == "invalid_arguments"
    assert not run.connections and not run.seal.exists()


def test_fixed_batch_runs_once_and_scores_native_clicks_on_all_dev_frames(run):
    report = run("--live", code=0)
    assert report["status"] == "complete"
    assert report["model"] == MODEL and report["sent"] == 14
    assert report["reserved_microfen"] == 6522880
    assert report["estimated_microfen"] == (1300 * 80 + 50 * 270) * 14
    assert report["unknown_usage"] == 0
    assert report["dev"] == {
        "hits": 2,
        "total": 11,
        "unrun": 0,
        "misses": 9,
        "failed": 0,
    }
    assert run.calls == [
        ark_inputs.encode_request(i, case.body())
        for i, case in enumerate(ark_inputs.cases())
    ]
    entries = [json.loads(line) for line in run.seal.read_text().splitlines()]
    rows = [entry["receipt"] for entry in entries if "receipt" in entry]
    assert report["receipts"] == rows and len(rows) == 14
    assert [row["status"] for row in rows[:3]] == ["ok"] * 3
    assert all(row["latency_ms"] >= 0 and row["model_verified"] for row in rows)
    assert run("--live")["sent"] == 0 and len(run.calls) == 14


@pytest.mark.parametrize("index", [0, 1, 2, 3, 10])
@pytest.mark.parametrize("fault", ["model", "stop", "duplicate", "usage", "content"])
def test_invalid_receipt_stops_at_first_failure(run, index, fault):
    def answer(i):
        reply = _reply(i)
        if i == index:
            choice = reply["choices"][0]
            if fault == "model":
                reply["model"] = PRIVATE
            elif fault == "stop":
                choice["finish_reason"] = "length"
            elif fault == "duplicate":
                reply["choices"].append(choice)
            elif fault == "usage":
                del reply["usage"]["total_tokens"]
            else:
                choice["message"]["content"] += PRIVATE
        return reply

    run.answer = answer
    report = run("--live")
    assert report["sent"] == len(run.calls) == index + 1
    assert report["dev"]["total"] == 11
    assert report["dev"]["unrun"] == min(11, 13 - index)
    assert report["dev"]["failed"] == int(index >= 3)
    assert report["receipts"][-1]["model_verified"] == (fault != "model")
    assert report["status"] == report["receipts"][-1]["status"]


@pytest.mark.parametrize("point", ["625 500", "500 625", "350 500", "500 350"])
def test_p0_click_must_land_inside_half_open_square(run, point):
    def answer(i):
        reply = _reply(i)
        if i == 2:
            message = reply["choices"][0]["message"]
            message["content"] = message["content"].replace("500 500", point)
        return reply

    run.answer = answer
    assert run("--live")["status"] == "control_failed"
    assert len(run.calls) == 3


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"prompt_tokens": True, "completion_tokens": 1, "total_tokens": 2},
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 3},
        {"prompt_tokens": 1, "completion_tokens": 513, "total_tokens": 514},
        {"prompt_tokens": 4097, "completion_tokens": 1, "total_tokens": 4098},
        {"prompt_tokens_details": {"cached_tokens": 1301}},
        {"completion_tokens_details": {"reasoning_tokens": 51}},
    ],
)
def test_missing_inconsistent_or_out_of_bounds_usage_stops(run, usage):
    reply = _reply(0)
    if usage and "total_tokens" not in usage:
        usage = reply["usage"] | usage
    run.answer = lambda i: reply | {"usage": usage}
    report = run("--live")
    assert report["sent"] == 1
    assert report["status"] in ("invalid_usage", "usage_exceeded")


@pytest.mark.parametrize(
    "data",
    [
        b'{"model": "x", "model": "y"}',
        b'{"junk": NaN}',
        b"\xff",
        b"[" * 3000,
        b" " * 65536 + json.dumps(_reply(0)).encode(),
        {"error": {"message": PRIVATE}, **_reply(0)},
        {"choices": [None], **{"model": MODEL, "usage": _reply(0)["usage"]}},
    ],
)
def test_rejects_malformed_or_oversized_replies_without_echo(run, data):
    run.answer = lambda i: data
    assert run("--live")["sent"] == len(run.calls) == 1


@pytest.mark.parametrize("status", [301, 307, 401, 429, 500])
def test_neither_redirect_nor_retry(run, status):
    run.status = status
    assert run("--live")["status"] == "http_error"
    assert len(run.connections) == len(run.calls) == 1


@pytest.mark.parametrize(
    "error", [TimeoutError, ConnectionError, http.client.HTTPException]
)
def test_unknown_outcome_charged_no_retries_or_secret_in_errors(run, error):
    def answer(i):
        if i == 4:
            raise error(PRIVATE)
        return _reply(i)

    run.answer = answer
    report = run("--live")
    assert report["reserved_microfen"] == 465920 * 5
    assert report["unknown_usage"] == 1
    assert report["sent"] == len(run.calls) == 5
    assert report["status"] == (
        "timeout" if error is TimeoutError else "transport_error"
    )
    assert report["dev"]["failed"] == 1 and report["dev"]["unrun"] == 9


def test_withdrawal_during_handshake_preserves_reservation_without_sending(run):
    run.on_connect = lambda config: config.chmod(0o644)
    report = run("--live")
    assert report["sent"] == 0 and not run.calls
    assert report["reserved_microfen"] == 465920
    assert report["status"] == "not_authorized"
    assert report["receipts"][0]["sent"] is False


def test_withdrawal_after_send_stops_with_observed_usage(run, tmp_path):
    def answer(i):
        (tmp_path / ".env").unlink()
        return _reply(i)

    run.answer = answer
    report = run("--live")
    assert report["status"] == "not_authorized"
    assert report["estimated_microfen"] == 1300 * 80 + 50 * 270
    assert report["sent"] == 1


def test_actual_gateway_body_is_rechecked_before_dispatch(run, monkeypatch):
    from deskagent.models.doubao import DoubaoGUIModel

    original = DoubaoGUIModel._send

    def tampered(self, body):
        body["tools"] = []
        return original(self, body)

    monkeypatch.setattr(DoubaoGUIModel, "_send", tampered)
    report = run("--live")
    assert report["status"] == "invalid_request"
    assert report["sent"] == len(run.calls) == len(run.connections) == 2
    assert report["reserved_microfen"] == 2 * 465920


def test_default_script_invocation_is_offline():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-B", "scripts/verify_ark.py"],
        env={"PYTHONPATH": "src"},
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert result.stderr == b""
    assert json.loads(result.stdout)["status"] == "offline"


def test_disabled_driver_never_opens_a_batch(run, monkeypatch):
    monkeypatch.setattr(ark_guard, "_main_root", lambda: pytest.fail("opened batch"))
    assert verify_ark._run(ark_inputs.cases(), False, []) == "offline"
    assert not run.connections and not run.seal.exists()


def test_invalid_plan_is_rejected_before_any_live_state(run, monkeypatch):
    monkeypatch.setattr(test_api, "CLICK_PROMPT", PRIVATE)
    assert run("--live")["status"] == "invalid_plan"
    assert not run.connections and not run.seal.exists()


def test_wrong_model_cannot_turn_provider_counts_into_a_price(run):
    run.answer = lambda i: _reply(i) | {"model": PRIVATE}
    report = run("--live")
    assert report["status"] == "model_mismatch"
    assert report["receipts"][0]["input_tokens"] == 1300
    assert report["unknown_usage"] == 0 and report["unknown_cost"] == 1
    assert report["estimated_microfen"] is None
    assert report["known_estimated_microfen"] == 0


def test_confirmed_zero_is_preserved_but_impossible_success_stops(run):
    usage = {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}
    run.answer = lambda i: _reply(i) | {"usage": usage}
    report = run("--live")
    assert report["status"] == "invalid_usage"
    assert report["receipts"][0]["output_tokens"] == 0
    assert report["estimated_microfen"] is None


def test_live_receipt_persistence_failure_stops_immediately(run, monkeypatch):
    def fail(*args):
        raise OSError(PRIVATE)

    monkeypatch.setattr(ark_guard.Batch, "record", fail)
    report = run("--live")
    assert report["sent"] == len(run.calls) == 1
    assert report["status"] == "record_failed"
    assert run("--live")["sent"] == 0


@pytest.mark.parametrize("cached", [None, 0, 400, 1300])
def test_cost_uses_verified_cache_and_counts_reasoning_only_once(run, cached):
    def answer(i):
        reply = _reply(i)
        usage = reply["usage"]
        if cached is None:
            del usage["prompt_tokens_details"], usage["completion_tokens_details"]
        else:
            usage["prompt_tokens_details"]["cached_tokens"] = cached
        return reply

    run.answer = answer
    report = run("--live", code=0)
    receipt = report["receipts"][0]
    assert receipt["cached_tokens"] == cached
    assert receipt["reasoning_tokens"] == (10 if cached is not None else None)
    assert receipt["http_status"] == 200
    expected = (1300 - (cached or 0)) * 80 + (cached or 0) * 16 + 50 * 270
    assert receipt["estimated_microfen"] == expected
    assert report["estimated_microfen"] == expected * len(run.calls)
    assert json.loads(run.seal.read_text().splitlines()[2])["receipt"] == receipt


@pytest.mark.parametrize("status", [401, 403, 429, "401", True, 99, 600])
def test_record_only_valid_http_status_numbers_without_remote_body(run, status):
    run.status = status
    run.answer = lambda i: {"error": PRIVATE}
    receipt = run("--live")["receipts"][0]
    assert receipt["http_status"] == (status if status in (401, 403, 429) else None)
    assert receipt["estimated_microfen"] is None
