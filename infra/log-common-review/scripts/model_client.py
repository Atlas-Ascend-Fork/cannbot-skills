# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""OpenAI-compatible JSON client for diff review prompts."""

import http.client
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request


REVIEW_MODEL = "glm-5.3-flash"
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _completion_url(api_base):
    try:
        parts = urllib.parse.urlsplit(api_base.strip())
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
        ):
            raise ValueError
    except ValueError:
        raise ValueError("LLM_API_BASE must be an HTTP(S) API base URL") from None
    path = parts.path.rstrip("/") + "/chat/completions"
    return parts._replace(path=path, fragment="").geturl()


def _json_object(value, error):
    try:
        decoded = json.loads(value)
    except (ValueError, RecursionError):
        raise ValueError(error) from None
    if not isinstance(decoded, dict):
        raise ValueError(error)
    return decoded


def _token_usage(usage):
    usage = usage if isinstance(usage, dict) else {}
    return {
        key: usage[key] if type(usage.get(key)) is int and usage[key] >= 0 else None
        for key in TOKEN_FIELDS
    }


def _record_envelope(record, envelope):
    model = envelope.get("model")
    record["response_model"] = model if isinstance(model, str) else None
    record["usage"] = _token_usage(envelope.get("usage"))
    usage = envelope.get("usage")
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    record["cached_prompt_tokens"] = (
        cached if type(cached) is int and cached >= 0 else None
    )


def _completion_content(envelope):
    try:
        choice = envelope["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ValueError("Model API response has no completion content") from None
    if choice.get("finish_reason") == "length":
        raise ValueError("Model completion was truncated")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Model API response has no completion content")
    content = content.strip()
    fenced = re.fullmatch(r"```(?:json)?[^\S\n]*\n(.*?)\n?```", content, re.I | re.S)
    if fenced:
        content = fenced.group(1)
    return _json_object(content, "Model completion is not a JSON object")


class ModelClient:
    """Submit review prompts and return parsed JSON objects."""

    def __init__(
        self,
        api_base: str,
        api_key: str,
        model: str,
        timeout: float = 90,
        retries: int = 1,
        reasoning_effort=None,
        no_sampling: bool = False,
    ):
        if not api_key.strip() or not api_key.isascii() or not api_key.isprintable():
            raise ValueError("LLM_API_KEY must contain a valid API key")
        if model != REVIEW_MODEL:
            raise ValueError(f"The review model must be {REVIEW_MODEL}")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be a positive finite number")
        if type(retries) is not int or retries < 0:
            raise ValueError("Retries must be a non-negative integer")
        self.url = _completion_url(api_base)
        self.api_key = api_key.strip()
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.no_sampling = no_sampling
        self.attempts = []
        self.timeout = timeout
        self.retries = retries
        self.opener = urllib.request.build_opener(_NoRedirect())

    def __call__(self, prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        if self.reasoning_effort:
            payload.update(
                thinking={"type": "enabled"}, reasoning_effort=self.reasoning_effort
            )
        if self.no_sampling:
            payload["do_sample"] = False
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        for attempt in range(self.retries + 1):
            record = dict(
                attempt=attempt + 1,
                response_model=None,
                usage=_token_usage(None),
                http_status=None,
                ok=False,
            )
            start = time.monotonic()
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    record["http_status"] = response.status
                    body = response.read()
            except urllib.error.HTTPError as exc:
                record["http_status"] = exc.code
                with exc:
                    try:
                        _record_envelope(
                            record, _json_object(exc.read(), "Invalid error response")
                        )
                    except (ValueError, OSError, http.client.HTTPException):
                        pass
                failure = f"Model API request failed with HTTP {exc.code}"
                if exc.code != 429 and not 500 <= exc.code <= 599:
                    raise RuntimeError(failure) from None
            except (OSError, http.client.HTTPException):
                failure = "Model API connection failed"
            except ValueError:
                raise RuntimeError("Model API request is invalid") from None
            else:
                envelope = _json_object(body, "Model API response is not a JSON object")
                _record_envelope(record, envelope)
                if record["response_model"] != REVIEW_MODEL:
                    raise ValueError(
                        f"Model API response must identify model {REVIEW_MODEL}"
                    )
                content = _completion_content(envelope)
                record["ok"] = True
                return content
            finally:
                record["elapsed_seconds"] = time.monotonic() - start
                self.attempts.append(record)
            if attempt < self.retries:
                time.sleep(min(0.25 * (attempt + 1), 1))
        raise RuntimeError(failure)
