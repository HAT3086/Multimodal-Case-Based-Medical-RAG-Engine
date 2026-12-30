"""Offline unit tests for GeminiVLMClient, LocalOllamaVLMClient, and SlidingWindowRateLimiter."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors as genai_errors
from PIL import Image

from medrag.config import Settings
from medrag.vlm import (
    GeminiVLMClient,
    LabeledImage,
    LocalOllamaVLMClient,
    SlidingWindowRateLimiter,
    VLMConfigurationError,
    VLMRateLimitError,
    create_vlm_client,
)


def _make_fake_gemini_response(
    text: str,
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
    total_tokens: int = 165,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        candidates=[],
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=completion_tokens,
            total_token_count=total_tokens,
        ),
    )


class _FakeGeminiSDKClient:
    """Drop-in stub mimicking ``google.genai.Client.models.generate_content``."""

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_sliding_window_rate_limiter() -> None:
    now = 100.0
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    limiter = SlidingWindowRateLimiter(
        max_requests=2,
        window_seconds=60.0,
        clock=fake_clock,
        sleeper=fake_sleep,
    )
    assert limiter.acquire() == 0.0
    now = 110.0
    assert limiter.acquire() == 0.0
    # 3rd request must wait until t=160.0 (50s remaining)
    waited = limiter.acquire()
    assert waited == pytest.approx(50.0)
    assert sleeps == [pytest.approx(50.0)]

    # Disabled limiter (rpm=0) never sleeps
    disabled = SlidingWindowRateLimiter(max_requests=0, clock=fake_clock, sleeper=fake_sleep)
    assert disabled.acquire() == 0.0
    assert len(sleeps) == 1


def test_gemini_client_validation_and_redaction(tmp_path: Path) -> None:
    with pytest.raises(VLMConfigurationError):
        GeminiVLMClient(api_key="   ", cache_dir=tmp_path / "c1")

    secret = "AQ.SECRET-DUMMY-TOKEN-DO-NOT-LEAK"
    client = GeminiVLMClient(api_key=secret, model="gemini-3.5-flash-lite", rpm=12, cache_dir=tmp_path / "c2")
    assert client.is_available() is True
    assert secret not in json.dumps(client.info())
    assert secret not in repr(client)
    assert client.info()["rpm"] == 12
    assert client.info()["thinking_budget"] is None


def test_gemini_client_multimodal_and_cache(tmp_path: Path) -> None:
    payload = json.dumps({"summary": "Consistent with meningioma.", "cited_case_ids": ["MPX1001"]})
    fake_sdk = _FakeGeminiSDKClient([_make_fake_gemini_response(payload)])

    client = GeminiVLMClient(
        api_key="AQ.dummy-key",
        model="gemini-3.5-flash-lite",
        rpm=0,
        cache_dir=tmp_path / "gemini_cache",
        client=fake_sdk,
    )
    img = Image.new("RGBA", (64, 48), color=(30, 60, 90, 255))

    r1 = client.generate(
        system_prompt="You are a radiology research assistant.",
        user_prompt="Analyze [Case MPX1001].",
        images=[LabeledImage(image=img, label="query_axial_t1")],
        temperature=0.0,
        max_tokens=256,
        json_mode=True,
    )
    assert len(fake_sdk.calls) == 1
    assert r1.cached is False
    assert r1.provider == "gemini"
    assert r1.parsed_json == {"summary": "Consistent with meningioma.", "cited_case_ids": ["MPX1001"]}
    assert r1.usage.prompt_tokens == 120
    assert r1.usage.completion_tokens == 45
    assert r1.usage.total_tokens == 165

    call = fake_sdk.calls[0]
    assert call["model"] == "gemini-3.5-flash-lite"
    assert call["config"].system_instruction == "You are a radiology research assistant."
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].thinking_config is None
    assert call["contents"][0] == "[Image 1: query_axial_t1]"
    assert call["contents"][1].inline_data.mime_type == "image/png"
    assert call["contents"][1].inline_data.data.startswith(b"\x89PNG")
    assert call["contents"][2] == "Analyze [Case MPX1001]."

    # Repeat call hits SHA-256 disk cache
    r2 = client.generate(
        system_prompt="You are a radiology research assistant.",
        user_prompt="Analyze [Case MPX1001].",
        images=[LabeledImage(image=img, label="query_axial_t1")],
        temperature=0.0,
        max_tokens=256,
        json_mode=True,
    )
    assert len(fake_sdk.calls) == 1
    assert r2.cached is True
    assert r2.cache_key == r1.cache_key

    # Explicit thinking_budget attaches ThinkingConfig
    tb_sdk = _FakeGeminiSDKClient([_make_fake_gemini_response(payload)])
    tb_client = GeminiVLMClient(
        api_key="AQ.dummy-key",
        model="gemini-3.5-flash-lite",
        rpm=0,
        thinking_budget=128,
        cache_dir=tmp_path / "gemini_tb_cache",
        client=tb_sdk,
    )
    tb_client.generate(system_prompt="sys", user_prompt="u", json_mode=True)
    assert tb_sdk.calls[0]["config"].thinking_config.thinking_budget == 128


def test_gemini_client_backoff_and_error_classification(tmp_path: Path) -> None:
    err_429 = genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED"}})
    err_503 = genai_errors.APIError(503, {"error": {"message": "Service unavailable"}})
    ok_resp = _make_fake_gemini_response('{"summary": "recovered"}')

    sleeps: list[float] = []
    fake_sdk = _FakeGeminiSDKClient([err_429, err_503, ok_resp])
    client = GeminiVLMClient(
        api_key="AQ.dummy",
        rpm=0,
        max_retries=3,
        base_backoff_seconds=1.5,
        max_backoff_seconds=10.0,
        cache_dir=tmp_path / "retry_ok",
        client=fake_sdk,
        sleeper=sleeps.append,
        jitter_fn=lambda: 0.0,
    )
    res = client.generate(system_prompt="s", user_prompt="u", json_mode=True)
    assert res.parsed_json == {"summary": "recovered"}
    assert len(fake_sdk.calls) == 3
    assert sleeps == [pytest.approx(1.5), pytest.approx(3.0)]

    # Exhausted 429 raises VLMRateLimitError
    sleeps_429: list[float] = []
    exhausted_sdk = _FakeGeminiSDKClient([err_429, err_429])
    exhausted_client = GeminiVLMClient(
        api_key="AQ.dummy",
        rpm=0,
        max_retries=1,
        base_backoff_seconds=1.0,
        cache_dir=tmp_path / "retry_429",
        client=exhausted_sdk,
        sleeper=sleeps_429.append,
        jitter_fn=lambda: 0.0,
    )
    with pytest.raises(VLMRateLimitError):
        exhausted_client.generate(system_prompt="s", user_prompt="u")
    assert len(exhausted_sdk.calls) == 2
    assert sleeps_429 == [pytest.approx(1.0)]

    # 401 fails fast with VLMConfigurationError and zero retries/sleeps
    err_401 = genai_errors.APIError(401, {"error": {"message": "UNAUTHENTICATED"}})
    sleeps_401: list[float] = []
    auth_sdk = _FakeGeminiSDKClient([err_401])
    auth_client = GeminiVLMClient(
        api_key="AQ.bad",
        rpm=0,
        max_retries=3,
        cache_dir=tmp_path / "auth_fail",
        client=auth_sdk,
        sleeper=sleeps_401.append,
    )
    with pytest.raises(VLMConfigurationError):
        auth_client.generate(system_prompt="s", user_prompt="u")
    assert len(auth_sdk.calls) == 1
    assert sleeps_401 == []


def test_local_ollama_client_resizing_and_cache(tmp_path: Path) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(payload)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"summary": "local ok"}'}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LocalOllamaVLMClient(
        base_url="http://localhost:11434/v1",
        model="qwen2.5vl:3b",
        max_image_side=448,
        cache_dir=tmp_path / "local_cache",
        http_client=http_client,
    )
    big_rgba = Image.new("RGBA", (1024, 512), color=(20, 40, 60, 255))

    r1 = client.generate(
        system_prompt="sys",
        user_prompt="Describe scan",
        images=[LabeledImage(big_rgba, "query_scan")],
        json_mode=True,
    )
    assert len(captured_payloads) == 1
    assert r1.cached is False
    assert r1.provider == "local"
    assert r1.parsed_json == {"summary": "local ok"}
    assert r1.usage.total_tokens == 100

    # Verify resized RGB JPEG data URL
    parts = captured_payloads[0]["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "[Image 1: query_scan]"}
    data_url = parts[1]["image_url"]["url"]
    assert data_url.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
    assert decoded.mode == "RGB"
    assert decoded.size == (448, 224)

    # Repeat hits disk cache
    r2 = client.generate(
        system_prompt="sys",
        user_prompt="Describe scan",
        images=[LabeledImage(big_rgba, "query_scan")],
        json_mode=True,
    )
    assert len(captured_payloads) == 1
    assert r2.cached is True
    assert r2.cache_key == r1.cache_key
    http_client.close()


def test_local_ollama_client_retries_json_fallback_and_connect_error(tmp_path: Path) -> None:
    # 1. Retry HTTP 503 then succeed
    responses_503 = [
        httpx.Response(503, text="busy"),
        httpx.Response(200, json={"choices": [{"message": {"content": '{"summary": "ok"}'}}]}),
    ]
    sleeps: list[float] = []
    client_503 = LocalOllamaVLMClient(
        cache_dir=tmp_path / "l1",
        max_retries=2,
        base_backoff_seconds=1.0,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda req: responses_503.pop(0))),
        sleeper=sleeps.append,
    )
    r = client_503.generate(system_prompt="s", user_prompt="u", json_mode=True)
    assert r.parsed_json == {"summary": "ok"}
    assert sleeps == [pytest.approx(1.0)]

    # 2. HTTP 400 with response_format triggers one retry without response_format
    seen_has_rf: list[bool] = []

    def rf_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        has_rf = "response_format" in body
        seen_has_rf.append(has_rf)
        if has_rf:
            return httpx.Response(400, text="response_format not supported")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"summary": "fallback"}'}}]})

    client_rf = LocalOllamaVLMClient(
        cache_dir=tmp_path / "l2",
        http_client=httpx.Client(transport=httpx.MockTransport(rf_handler)),
    )
    r_rf = client_rf.generate(system_prompt="s", user_prompt="u", json_mode=True)
    assert seen_has_rf == [True, False]
    assert r_rf.parsed_json == {"summary": "fallback"}

    # 3. ConnectError fails fast with actionable message mentioning `ollama pull`
    def connect_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client_conn = LocalOllamaVLMClient(
        cache_dir=tmp_path / "l3",
        http_client=httpx.Client(transport=httpx.MockTransport(connect_err_handler)),
    )
    with pytest.raises(VLMConfigurationError, match="ollama pull"):
        client_conn.generate(system_prompt="s", user_prompt="u")
    assert client_conn.is_available() is False

    # 4. is_available() returns True on 200
    client_ok = LocalOllamaVLMClient(
        cache_dir=tmp_path / "l4",
        http_client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"data": []}))),
    )
    assert client_ok.is_available() is True


def test_factory_returns_real_clients(tmp_path: Path) -> None:
    cfg_gemini = Settings(
        _env_file=None,
        vlm_provider="auto",
        gemini_api_key="AQ.dummy-key",
        cache_dir=tmp_path / "cg",
    )
    g_client = create_vlm_client(cfg_gemini, probe_local=False)
    assert isinstance(g_client, GeminiVLMClient)

    cfg_local = Settings(
        _env_file=None,
        vlm_provider="local",
        cache_dir=tmp_path / "cl",
    )
    l_client = create_vlm_client(cfg_local, probe_local=False)
    assert isinstance(l_client, LocalOllamaVLMClient)
