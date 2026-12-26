"""Deterministic unit tests for the expense_agent ADK 2.0 graph Workflow."""

from __future__ import annotations

import base64
import json
from typing import Any

import pytest
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.runners import InMemoryRunner
from google.adk.workflow import Workflow
from google.genai import types

from expense_agent.agent import (
    ExpenseReview,
    app,
    auto_approve,
    handle_parse_error,
    parse_expense_email,
    process_decision,
    request_approval,
    review_agent,
    root_agent,
    route_by_amount,
)
from expense_agent.config import config
from expense_agent.tools import emit_expense_alert


def _encode_pubsub_event(expense: dict[str, Any]) -> str:
    encoded = base64.b64encode(json.dumps(expense).encode("utf-8")).decode("utf-8")
    return json.dumps({"data": encoded})


def _text_message(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def test_config_defaults() -> None:
    assert config.model == "gemini-3.5-flash-lite"
    assert config.review_threshold == 100.0


def test_workflow_structure_and_resumability() -> None:
    assert isinstance(root_agent, Workflow)
    assert app.resumability_config is not None
    assert app.resumability_config.is_resumable is True

    node_names = {node.name for node in root_agent.graph.nodes}
    assert {
        "parse_expense_email",
        "handle_parse_error",
        "route_by_amount",
        "auto_approve",
        "review_agent",
        "request_approval",
        "process_decision",
    }.issubset(node_names)
    assert review_agent.output_schema is ExpenseReview
    assert review_agent.mode == "single_turn"


def test_emit_expense_alert_validation_and_log(capsys: pytest.CaptureFixture[str]) -> None:
    bad_amount = emit_expense_alert("alice@co.com", -5.0, "meals", "negative test")
    assert bad_amount["status"] == "error"

    bad_submitter = emit_expense_alert("   ", 150.0, "travel", "missing submitter")
    assert bad_submitter["status"] == "error"

    bad_summary = emit_expense_alert("alice@co.com", 150.0, "travel", "")
    assert bad_summary["status"] == "error"

    result = emit_expense_alert("alice@co.com", 250.0, "travel", "Round-number claim")
    assert result["status"] == "alert_emitted"
    log_line = json.loads(capsys.readouterr().out.strip())
    assert log_line["severity"] == "WARNING"
    assert log_line["alert_type"] == "expense_review"
    assert log_line["amount"] == 250.0


def test_parse_expense_email_formats() -> None:
    sample = {
        "amount": 42.5,
        "submitter": "bob@company.com",
        "category": "meals",
        "description": "Team coffee",
        "date": "2026-12-20",
    }

    b64_ev = parse_expense_email(_encode_pubsub_event(sample))
    assert b64_ev.actions.route == "PARSED"
    assert b64_ev.output == sample

    dict_ev = parse_expense_email(json.dumps({"data": sample}))
    assert dict_ev.actions.route == "PARSED"
    assert dict_ev.output == sample

    str_ev = parse_expense_email(json.dumps({"data": json.dumps(sample)}))
    assert str_ev.actions.route == "PARSED"
    assert str_ev.output == sample


@pytest.mark.parametrize(
    "raw_payload",
    [
        "not json at all",
        json.dumps(["not", "an", "object"]),
        json.dumps({"attributes": {"source": "test"}}),
        json.dumps({"data": "!!!not-base64-or-json!!!"}),
        json.dumps({"data": {"submitter": "a@b.com"}}),
        json.dumps({"data": {"amount": "oops"}}),
        json.dumps({"data": {"amount": -10}}),
    ],
)
def test_parse_expense_email_invalid_routes_away_from_approval(raw_payload: str) -> None:
    ev = parse_expense_email(raw_payload)
    assert ev.actions.route == "INVALID"
    assert ev.output["status"] == "error"


def test_route_by_amount_threshold_boundary() -> None:
    under = route_by_amount({"amount": 99.99, "submitter": "a@co.com"})
    assert under.actions.route == "AUTO_APPROVE"
    assert under.actions.state_delta["expense_data"]["amount"] == 99.99

    exact = route_by_amount({"amount": 100.0, "submitter": "a@co.com"})
    assert exact.actions.route == "NEEDS_REVIEW"
    assert exact.actions.state_delta["expense_data"]["amount"] == 100.0

    over = route_by_amount({"amount": 250.0, "submitter": "a@co.com"})
    assert over.actions.route == "NEEDS_REVIEW"


@pytest.mark.asyncio
async def test_workflow_auto_approves_under_threshold_without_llm() -> None:
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name=app.name, user_id="test_user"
    )
    payload = _encode_pubsub_event(
        {
            "amount": 45.0,
            "submitter": "bob@company.com",
            "category": "meals",
            "description": "Team lunch",
            "date": "2026-12-20",
        }
    )

    events = [
        event
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=_text_message(payload),
        )
    ]

    node_names = [e.node_name for e in events if e.node_name]
    assert "parse_expense_email" in node_names
    assert "route_by_amount" in node_names
    assert "auto_approve" in node_names
    assert "review_agent" not in node_names

    auto_event = next(e for e in events if e.node_name == "auto_approve")
    assert auto_event.output["status"] == "approved"
    assert auto_event.output["amount"] == 45.0


@pytest.mark.asyncio
async def test_workflow_rejects_malformed_event_without_auto_approve() -> None:
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(
        app_name=app.name, user_id="test_user"
    )

    events = [
        event
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=_text_message(json.dumps({"data": "corrupt"})),
        )
    ]

    node_names = [e.node_name for e in events if e.node_name]
    assert "handle_parse_error" in node_names
    assert "auto_approve" not in node_names
    assert "route_by_amount" not in node_names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply_payload", "expected_status"),
    [
        ({"decision": "approve"}, "approved"),
        ({"decision": "reject"}, "rejected"),
        ({"result": json.dumps({"decision": "approve"})}, "approved"),
        ({"result": "reject"}, "rejected"),
        ({"decision": "maybe"}, "unknown"),
    ],
)
async def test_hitl_pause_and_resume_flow(
    reply_payload: dict[str, Any], expected_status: str
) -> None:
    def stub_review(node_input: dict[str, Any]) -> Event:
        return Event(
            output=ExpenseReview(
                amount=node_input["amount"],
                submitter=node_input["submitter"],
                category=node_input["category"],
                risk_level="medium",
                risk_factors=["round amount"],
                recommendation="escalate",
                summary="Requires manager sign-off.",
            ).model_dump()
        )

    hitl_workflow = Workflow(
        name="expense_processor_hitl_test",
        edges=[
            ("START", parse_expense_email),
            (
                parse_expense_email,
                {
                    "PARSED": route_by_amount,
                    "INVALID": handle_parse_error,
                },
            ),
            (
                route_by_amount,
                {
                    "AUTO_APPROVE": auto_approve,
                    "NEEDS_REVIEW": stub_review,
                },
            ),
            (stub_review, request_approval, process_decision),
        ],
    )
    hitl_app = App(
        name="hitl_test",
        root_agent=hitl_workflow,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )

    runner = InMemoryRunner(app=hitl_app)
    session = await runner.session_service.create_session(
        app_name=hitl_app.name, user_id="manager"
    )
    expense = {
        "amount": 250.0,
        "submitter": "alice@company.com",
        "category": "travel",
        "description": "Flight to NYC",
        "date": "2026-12-20",
    }

    first_run = [
        event
        async for event in runner.run_async(
            user_id="manager",
            session_id=session.id,
            new_message=_text_message(json.dumps({"data": expense})),
        )
    ]

    interrupt_call = None
    for event in first_run:
        for fc in event.get_function_calls():
            if fc.name == "adk_request_input":
                interrupt_call = fc
                break

    assert interrupt_call is not None, "Workflow should pause with adk_request_input"
    assert not any(e.node_name == "process_decision" for e in first_run)

    resume_msg = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=interrupt_call.id,
                    name=interrupt_call.name,
                    response=reply_payload,
                )
            )
        ],
    )
    resumed_run = [
        event
        async for event in runner.run_async(
            user_id="manager",
            session_id=session.id,
            new_message=resume_msg,
        )
    ]

    decision_event = next(e for e in resumed_run if e.node_name == "process_decision")
    assert decision_event.output["status"] == expected_status
    assert decision_event.output["amount"] == 250.0
    assert decision_event.output["submitter"] == "alice@company.com"
