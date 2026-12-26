"""Deterministic unit tests for the ambient Pub/Sub FastAPI service."""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from expense_agent.fast_api_app import (
    OTEL_TO_CLOUD,
    create_app,
    normalize_subscription_name,
)


@pytest.fixture
def ambient_app(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SESSION_SERVICE_URI", "memory://")
    return create_app()


def _encode_pubsub_push(
    expense: dict[str, Any],
    subscription: str = "projects/my-project/subscriptions/expense-sub",
    message_id: str = "msg-001",
) -> dict[str, Any]:
    encoded = base64.b64encode(json.dumps(expense).encode("utf-8")).decode("utf-8")
    return {
        "message": {
            "data": encoded,
            "messageId": message_id,
            "publishTime": "2026-12-20T15:00:00Z",
        },
        "subscription": subscription,
    }


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("projects/my-project/subscriptions/expense-sub", "expense-sub"),
        ("projects/my-project/subscriptions/expense-sub/", "expense-sub"),
        ("  projects/p/subscriptions/sub-1  ", "sub-1"),
        ("expense-sub", "expense-sub"),
        ("", "pubsub-caller"),
        ("   ", "pubsub-caller"),
        (None, "pubsub-caller"),
    ],
)
def test_normalize_subscription_name(raw: str | None, expected: str) -> None:
    assert normalize_subscription_name(raw) == expected


def test_otel_to_cloud_disabled_for_local_service() -> None:
    assert OTEL_TO_CLOUD is False


def test_health_endpoint(ambient_app) -> None:
    with TestClient(ambient_app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_pubsub_trigger_normalizes_subscription_and_runs_workflow(ambient_app) -> None:
    expense = {
        "amount": 42.5,
        "submitter": "bob@company.com",
        "category": "meals",
        "description": "Team coffee",
        "date": "2026-12-20",
    }
    push_body = _encode_pubsub_push(
        expense,
        subscription="projects/demo-proj/subscriptions/expenses-push-test",
        message_id="msg-unit-42",
    )

    with TestClient(ambient_app) as client:
        trigger_resp = client.post(
            "/apps/expense_agent/trigger/pubsub",
            json=push_body,
        )
        assert trigger_resp.status_code == 200
        assert trigger_resp.json() == {"status": "success"}

        sessions_resp = client.get(
            "/apps/expense_agent/users/expenses-push-test/sessions"
        )
        assert sessions_resp.status_code == 200
        sessions = sessions_resp.json()
        assert len(sessions) >= 1

        # Confirm the raw full subscription path was NOT used as the session user_id.
        raw_user = "projects--demo-proj--subscriptions--expenses-push-test"
        raw_resp = client.get(f"/apps/expense_agent/users/{raw_user}/sessions")
        assert raw_resp.status_code == 200
        assert raw_resp.json() == []

        matching = [
            s
            for s in sessions
            if s.get("state", {}).get("trigger_delivery", {}).get("id") == "msg-unit-42"
        ]
        assert len(matching) == 1
        state = matching[0]["state"]
        assert state["trigger_delivery"]["subscription"] == "expenses-push-test"
        assert state["final_decision"] == "approved"


def test_pubsub_trigger_malformed_json_returns_422(ambient_app) -> None:
    with TestClient(ambient_app) as client:
        resp = client.post(
            "/apps/expense_agent/trigger/pubsub",
            content=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
    assert resp.status_code == 422
