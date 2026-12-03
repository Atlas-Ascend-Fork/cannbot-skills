# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 CANN-Tools contributors
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import sys
import threading
import traceback
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def completion(content, finish_reason="stop", model="glm-5.3-flash", usage=None):
    choice = {
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish_reason,
    }
    envelope = {"choices": [choice]}
    if model is not None:
        envelope["model"] = model
    if usage is not None:
        envelope["usage"] = usage
    return 200, json.dumps(envelope)


@contextmanager
def model_server(*responses):
    pending = iter(responses)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def handle(self):
            self.raw_requestline = self.rfile.readline(65537)
            if not self.parse_request():
                return
            if self.command != "POST":
                self.send_error(405)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(
                (self.path, self.headers["Authorization"], json.loads(body))
            )
            response = next(pending, (500, "unexpected request"))
            if response is None:
                return
            status, content = response
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(content.encode("utf-8"))

        def log_message(self, _format, *_args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/", requests
        finally:
            server.shutdown()
            thread.join()


class ModelClientTest(unittest.TestCase):
    def test_sends_chat_completion_and_parses_fenced_json(self):
        from model_client import ModelClient

        with model_server(completion('```json\n{"logs": []}\n```')) as (url, requests):
            result = ModelClient(url, "local-key", "glm-5.3-flash")("review diff")

        self.assertEqual(result, {"logs": []})
        self.assertEqual(
            requests,
            [
                (
                    "/v1/chat/completions",
                    "Bearer local-key",
                    {
                        "model": "glm-5.3-flash",
                        "messages": [{"role": "user", "content": "review diff"}],
                        "response_format": {"type": "json_object"},
                    },
                )
            ],
        )

    def test_retries_rate_limit_server_error_and_disconnect(self):
        from model_client import ModelClient

        with model_server(
            (429, "rate limited"),
            (503, "unavailable"),
            None,
            completion('{"issues": []}'),
        ) as (url, requests):
            client = ModelClient(url, "local-key", "glm-5.3-flash", retries=3)
            result = client("review")

        self.assertEqual(result, {"issues": []})
        self.assertEqual(len(requests), 4)
        self.assertEqual([row["attempt"] for row in client.attempts], [1, 2, 3, 4])
        self.assertEqual(
            [row["ok"] for row in client.attempts], [False, False, False, True]
        )
        self.assertTrue(all(row["elapsed_seconds"] >= 0 for row in client.attempts))
        self.assertIsNone(client.attempts[-1]["usage"]["total_tokens"])

    def test_low_effort_can_be_selected_for_gateway_timeouts(self):
        from model_client import ModelClient

        with model_server(completion('{"logs": []}')) as (url, requests):
            client = ModelClient(
                url,
                "local-key",
                "glm-5.3-flash",
                reasoning_effort="low",
                no_sampling=True,
            )
            client("review")
        self.assertEqual(requests[0][2]["reasoning_effort"], "low")
        self.assertIs(requests[0][2]["do_sample"], False)

    def test_review_model_is_fixed_and_validated_on_the_response(self):
        from model_client import ModelClient

        usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        for model in ("another-model", None):
            with (
                self.subTest(model=model),
                model_server(completion('{"logs":[]}', model=model, usage=usage)) as (
                    url,
                    requests,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "glm-5.3-flash"):
                    ModelClient(url, "local-key", "another-model")
                client = ModelClient(url, "local-key", "glm-5.3-flash")
                with self.assertRaisesRegex(ValueError, "glm-5.3-flash"):
                    client("review")
                self.assertEqual(len(requests), 1)
                self.assertEqual(client.attempts[0]["response_model"], model)
                self.assertEqual(client.attempts[0]["usage"], usage)
                self.assertFalse(client.attempts[0]["ok"])

    def test_fails_at_retry_limit(self):
        from model_client import ModelClient

        with model_server(
            (503, "unavailable"), (503, "unavailable"), completion('{"issues": []}')
        ) as (url, requests):
            with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                ModelClient(url, "local-key", "glm-5.3-flash", retries=1)("review")

        self.assertEqual(len(requests), 2)

    def test_client_error_omits_key_diff_and_response_body(self):
        from model_client import ModelClient

        with model_server((400, "secret-key private-diff raw-provider-error")) as (
            url,
            requests,
        ):
            with self.assertRaisesRegex(RuntimeError, "HTTP 400") as failed:
                ModelClient(url, "secret-key", "glm-5.3-flash", retries=3)(
                    "private-diff"
                )

        self.assertEqual(len(requests), 1)
        error = failed.exception
        emitted = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        for secret in ("secret-key", "private-diff", "raw-provider-error"):
            self.assertNotIn(secret, emitted)

    def test_rejects_non_object_and_truncated_output(self):
        from model_client import ModelClient

        for reply in (
            completion('["raw-model-text"]'),
            completion('{"issues": []}', finish_reason="length"),
            completion("raw-model-text"),
            (200, "raw-model-text"),
        ):
            with self.subTest(reply=reply), model_server(reply) as (url, requests):
                with self.assertRaises((ValueError, RuntimeError)) as failed:
                    ModelClient(url, "local-key", "glm-5.3-flash")("review")

                self.assertEqual(len(requests), 1)
                error = failed.exception
                emitted = "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                )
                self.assertNotIn("raw-model-text", emitted)
