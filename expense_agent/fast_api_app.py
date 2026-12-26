"""Local ambient FastAPI service for the expense-approval workflow.

Accepts Pub/Sub push trigger messages at ``POST /apps/{app_name}/trigger/pubsub``,
normalizes fully-qualified subscription paths down to short names so session
records stay readable, and feeds each message into the ADK 2.0 graph workflow.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from google.adk.cli.fast_api import get_fast_api_app

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

_PUBSUB_TRIGGER_PATH_RE = re.compile(r"^/apps/[^/]+/trigger/pubsub/?$")
_DEFAULT_SUBSCRIPTION = "pubsub-caller"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _verify_local_trigger_request(request: Request) -> None:
    """Allow unauthenticated Pub/Sub trigger calls only from local loopback.

    Set ``TRIGGER_OIDC_AUDIENCE`` (and ``TRIGGER_OIDC_SERVICE_ACCOUNTS``) in
    deployed environments so ADK verifies Google-signed OIDC bearer tokens.
    """
    client_host = request.client.host if request.client else ""
    if client_host not in _LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail="Local dev trigger endpoint only accepts loopback requests.",
        )

# Local development defaults: keep telemetry off-cloud and use console logging.
OTEL_TO_CLOUD = False
AGENT_DIR = os.path.dirname(os.path.abspath(__file__))


def normalize_subscription_name(raw: str | None) -> str:
    """Reduce a fully-qualified Pub/Sub subscription path to its short name.

    Examples:
        ``"projects/my-proj/subscriptions/expense-sub"`` -> ``"expense-sub"``
        ``"expense-sub"`` -> ``"expense-sub"``
        ``None`` or ``""`` -> ``"pubsub-caller"``
    """
    if not raw:
        return _DEFAULT_SUBSCRIPTION
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        return _DEFAULT_SUBSCRIPTION
    return cleaned.rsplit("/", 1)[-1]


class NormalizePubSubSubscriptionMiddleware:
    """Pure ASGI middleware that normalizes Pub/Sub subscription paths.

    ADK's built-in ``/apps/{app_name}/trigger/pubsub`` endpoint derives session
    ``user_id`` directly from ``req.subscription`` (replacing ``/`` with ``--``).
    Rewriting ``subscription`` to its short name keeps session records readable.
    """

    def __init__(
        self,
        app: Callable[
            [
                dict[str, Any],
                Callable[[], Awaitable[dict[str, Any]]],
                Callable[[dict[str, Any]], Awaitable[None]],
            ],
            Awaitable[None],
        ],
    ) -> None:
        self.app = app

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or not _PUBSUB_TRIGGER_PATH_RE.match(scope.get("path", ""))
        ):
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        more_body = True
        while more_body:
            message = await receive()
            chunks.append(message.get("body", b""))
            more_body = message.get("more_body", False)
        body_bytes = b"".join(chunks)

        new_scope = scope
        if body_bytes:
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                payload = None

            if isinstance(payload, dict):
                raw_sub = payload.get("subscription")
                sub_value = raw_sub if isinstance(raw_sub, str) else None
                short_sub = normalize_subscription_name(sub_value)
                if raw_sub != short_sub:
                    payload["subscription"] = short_sub
                    body_bytes = json.dumps(payload).encode("utf-8")
                    headers = [
                        (k, v)
                        for k, v in scope.get("headers", [])
                        if k.lower() != b"content-length"
                    ]
                    headers.append((b"content-length", str(len(body_bytes)).encode()))
                    new_scope = {**scope, "headers": headers}
                    logger.info(
                        "Normalized Pub/Sub subscription '%s' -> '%s'",
                        raw_sub,
                        short_sub,
                    )

        body_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return await receive()

        await self.app(new_scope, replay_receive, send)


def create_app() -> FastAPI:
    """Create the ambient FastAPI application backed by ``expense_agent``."""
    allow_origins = (
        [origin.strip() for origin in os.getenv("ALLOW_ORIGINS", "").split(",") if origin.strip()]
        or None
    )
    session_service_uri = os.getenv("SESSION_SERVICE_URI") or None
    trigger_oidc_audience = os.getenv("TRIGGER_OIDC_AUDIENCE") or None
    trigger_oidc_service_accounts = (
        [
            sa.strip()
            for sa in os.getenv("TRIGGER_OIDC_SERVICE_ACCOUNTS", "").split(",")
            if sa.strip()
        ]
        or None
    )
    trigger_auth_verifier = (
        None if trigger_oidc_audience else _verify_local_trigger_request
    )
    if trigger_auth_verifier is not None:
        logger.warning(
            "TRIGGER_OIDC_AUDIENCE is not set; accepting /trigger/pubsub calls from loopback only."
        )

    fastapi_app: FastAPI = get_fast_api_app(
        agents_dir=AGENT_DIR,
        web=True,
        allow_origins=allow_origins,
        session_service_uri=session_service_uri,
        otel_to_cloud=OTEL_TO_CLOUD,
        trigger_sources=["pubsub"],
        trigger_oidc_audience=trigger_oidc_audience,
        trigger_oidc_service_accounts=trigger_oidc_service_accounts,
        trigger_auth_verifier=trigger_auth_verifier,
    )
    fastapi_app.title = "ambient-expense-agent"
    fastapi_app.description = (
        "Ambient Pub/Sub-driven web service for the ADK 2.0 expense-approval workflow."
    )
    fastapi_app.add_middleware(NormalizePubSubSubscriptionMiddleware)

    @fastapi_app.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    logger.info(
        "Initialized ambient expense service (agents_dir=%s, otel_to_cloud=%s, trigger_sources=['pubsub'])",
        AGENT_DIR,
        OTEL_TO_CLOUD,
    )
    return fastapi_app


app: FastAPI = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    host = os.getenv("HOST", "0.0.0.0")
    logger.info("Starting ambient expense service on %s:%d", host, port)
    uvicorn.run(app, host=host, port=port)
