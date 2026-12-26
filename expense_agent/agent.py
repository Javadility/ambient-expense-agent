"""Ambient expense-approval agent built with the ADK 2.0 graph Workflow API.

Flow:
- Expenses arrive as JSON events with details under ``data`` (base64-encoded
  for real Pub/Sub or plain JSON for local testing).
- ``security_checkpoint`` runs immediately after parsing: scrubs PII (SSNs and
  credit-card numbers) before data reaches state, logs, the LLM, or human
  approval, and routes suspected prompt-injection attempts straight to
  ``request_approval`` as a flagged security event (bypassing both
  ``auto_approve`` and ``review_agent``).
- Clean expenses proceed to ``route_by_amount``:
  - Under ``config.review_threshold`` (default $100): auto-approved in Python,
    no LLM call.
  - At or above ``config.review_threshold``: ``review_agent`` assesses risk and
    calls ``emit_expense_alert``, then ``request_approval`` pauses with
    ``RequestInput`` for a human decision, and ``process_decision`` records it.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Generator
from typing import Any, Literal

from google.adk.agents import Agent
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.models import Gemini
from google.adk.workflow import Workflow
from google.genai import types
from pydantic import BaseModel, Field

from .config import config
from .security import scan_description
from .tools import emit_expense_alert

# ---------------------------------------------------------------------------
# Schemas for structured data flowing between nodes
# ---------------------------------------------------------------------------


class ExpenseData(BaseModel):
    """Normalized expense fields extracted from an incoming event."""

    amount: float = Field(description="Expense amount in USD")
    submitter: str = Field(description="Email or name of the submitter")
    category: str = Field(description="Expense category, e.g. travel, meals")
    description: str = Field(description="What the expense is for")
    date: str = Field(description="Date of the expense (YYYY-MM-DD)")


class ExpenseReview(BaseModel):
    """Structured risk review returned by ``review_agent``."""

    amount: float = Field(description="Expense amount in USD")
    submitter: str = Field(description="Email or name of the submitter")
    category: str = Field(description="Expense category")
    risk_level: Literal["low", "medium", "high"] = Field(
        description="Assessed risk level"
    )
    risk_factors: list[str] = Field(
        default_factory=list,
        description="Specific risk signals found in the expense report",
    )
    recommendation: Literal["approve", "request-more-info", "escalate"] = Field(
        description="Suggested action for the human reviewer"
    )
    summary: str = Field(description="Concise rationale for the human reviewer")


# ---------------------------------------------------------------------------
# Deterministic function nodes
# ---------------------------------------------------------------------------


def parse_expense_email(node_input: str) -> Event:
    """Parse an incoming JSON event and extract ``ExpenseData``.

    Accepts events whose ``data`` key is either a base64-encoded JSON string
    (real Pub/Sub push) or plain JSON (dict or JSON string for local testing).
    Routes to ``PARSED`` on valid data or ``INVALID`` so malformed payloads
    never fall through to auto-approval.
    """
    try:
        envelope = json.loads(node_input)
    except (json.JSONDecodeError, TypeError):
        return Event(
            route="INVALID",
            output={"status": "error", "error": f"Invalid JSON: {str(node_input)[:200]}"},
        )

    if not isinstance(envelope, dict):
        return Event(
            route="INVALID",
            output={"status": "error", "error": "Event payload must be a JSON object."},
        )

    data = envelope.get("data")
    if data is None:
        return Event(
            route="INVALID",
            output={"status": "error", "error": "Missing 'data' key in event payload."},
        )

    if isinstance(data, str):
        try:
            decoded = base64.b64decode(data, validate=True).decode("utf-8")
            data = json.loads(decoded)
        except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                return Event(
                    route="INVALID",
                    output={
                        "status": "error",
                        "error": f"Failed to decode 'data': {data[:200]}",
                    },
                )

    if not isinstance(data, dict):
        return Event(
            route="INVALID",
            output={
                "status": "error",
                "error": "Decoded 'data' field must be a JSON object.",
            },
        )

    try:
        amount = float(data["amount"])
    except (KeyError, TypeError, ValueError):
        return Event(
            route="INVALID",
            output={
                "status": "error",
                "error": "Expense 'data' must include a numeric 'amount'.",
            },
        )

    if amount < 0:
        return Event(
            route="INVALID",
            output={
                "status": "error",
                "error": f"Expense amount cannot be negative: {amount}",
            },
        )

    expense = ExpenseData(
        amount=amount,
        submitter=str(data.get("submitter") or "unknown"),
        category=str(data.get("category") or "other"),
        description=str(data.get("description") or ""),
        date=str(data.get("date") or ""),
    )
    return Event(route="PARSED", output=expense.model_dump())


def handle_parse_error(node_input: dict[str, Any]) -> Event:
    """Log and surface malformed event payloads without approving them."""
    error_message = node_input.get("error", "Invalid expense payload")
    log_entry = {
        "severity": "ERROR",
        "message": f"Expense event rejected: {error_message}",
        "status": "error",
    }
    print(json.dumps(log_entry), flush=True)
    return Event(
        output={"status": "error", "error": error_message},
        message=f"Could not process expense event: {error_message}",
    )


def security_checkpoint(node_input: dict[str, Any]) -> Event:
    """Scrub PII and block prompt-injection attempts before routing or LLM review.

    Sanitizes ``description`` in Python so SSNs and credit-card numbers never
    reach downstream state, logs, ``review_agent``, or ``request_approval``.
    Expenses with prompt-injection signals bypass both ``auto_approve`` and
    ``review_agent`` and route straight to ``request_approval`` flagged as a
    security event.
    """
    scan = scan_description(str(node_input.get("description", "")))
    sanitized_expense = {**node_input, "description": scan.sanitized_description}

    amount = float(sanitized_expense.get("amount", 0))
    submitter = str(sanitized_expense.get("submitter", "unknown"))
    category = str(sanitized_expense.get("category", "other"))

    if scan.redacted_categories:
        redaction_log = {
            "severity": "WARNING",
            "message": (
                f"Redacted PII categories ({', '.join(scan.redacted_categories)}) "
                f"from expense description submitted by {submitter}."
            ),
            "alert_type": "pii_redaction",
            "redacted_categories": scan.redacted_categories,
            "amount": amount,
            "submitter": submitter,
            "category": category,
        }
        print(json.dumps(redaction_log), flush=True)

    if scan.is_flagged:
        security_event = {
            "event_type": "prompt_injection_detected",
            "signals": scan.injection_signals,
            "redacted_categories": scan.redacted_categories,
            "bypassed_llm": True,
        }
        security_log = {
            "severity": "ERROR",
            "message": (
                f"Security event: prompt injection detected in expense from "
                f"{submitter} (${amount:.2f}); bypassed LLM review."
            ),
            "alert_type": "security_event",
            "security_event": True,
            "event_type": "prompt_injection_detected",
            "signals": scan.injection_signals,
            "redacted_categories": scan.redacted_categories,
            "bypassed_llm": True,
            "amount": amount,
            "submitter": submitter,
            "category": category,
        }
        print(json.dumps(security_log), flush=True)

        risk_factors = [
            f"security_event: prompt_injection ({', '.join(scan.injection_signals)})"
        ]
        if scan.redacted_categories:
            risk_factors.append(
                f"pii_redacted ({', '.join(scan.redacted_categories)})"
            )
        security_review = {
            "amount": amount,
            "submitter": submitter,
            "category": category,
            "risk_level": "high",
            "risk_factors": risk_factors,
            "recommendation": "escalate",
            "summary": (
                "Flagged as a security event due to suspected prompt-injection "
                "instructions in the description. Bypassed automated approval "
                "and LLM review; requires manual human inspection."
            ),
            "security_event": True,
            "injection_signals": scan.injection_signals,
        }
        return Event(
            route="SECURITY_FLAG",
            output=security_review,
            state={
                "expense_data": sanitized_expense,
                "redacted_categories": scan.redacted_categories,
                "security_event": security_event,
            },
        )

    return Event(
        route="CLEAN",
        output=sanitized_expense,
        state={
            "expense_data": sanitized_expense,
            "redacted_categories": scan.redacted_categories,
            "security_event": None,
        },
    )


def route_by_amount(node_input: dict[str, Any]) -> Event:
    """Route expenses strictly in Python using ``config.review_threshold``.

    Emits ``expense_data`` via ``Event(..., state=...)`` so the state write is
    persisted and replay-safe across the HITL pause/resume boundary.
    """
    amount = float(node_input.get("amount", 0))
    route = "NEEDS_REVIEW" if amount >= config.review_threshold else "AUTO_APPROVE"
    return Event(
        route=route,
        output=node_input,
        state={"expense_data": node_input},
    )


def auto_approve(node_input: dict[str, Any]) -> Event:
    """Auto-approve a low-value expense immediately with no LLM call."""
    summary = (
        f"Auto-approved ${node_input['amount']:.2f} expense "
        f"from {node_input['submitter']} ({node_input['category']})."
    )
    log_entry = {
        "severity": "INFO",
        "message": summary,
        "decision": "approved",
        "amount": node_input["amount"],
        "submitter": node_input["submitter"],
        "category": node_input["category"],
    }
    print(json.dumps(log_entry), flush=True)
    return Event(
        output={"status": "approved", "decision": "approved", **node_input},
        state={"final_decision": "approved"},
        message=summary,
    )


# ---------------------------------------------------------------------------
# LLM review node (reached only when amount >= config.review_threshold)
# ---------------------------------------------------------------------------

review_agent = Agent(
    name="review_agent",
    model=Gemini(
        model=config.model,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    mode="single_turn",
    input_schema=ExpenseData,
    output_schema=ExpenseReview,
    output_key="review_result",
    instruction="""You are an expense risk-review agent. You only receive expenses
that policy has already flagged for review.

Analyze the expense and:
1. Check for risk factors such as an unusual category for the amount, a vague
   description, suspiciously round numbers, very high value (>$1000), or
   potential policy violations.
2. Call `emit_expense_alert` with the submitter, amount, category, and a brief
   risk summary explaining why this expense needs human review.
3. Return the structured review matching the output schema.""",
    tools=[emit_expense_alert],
)


# ---------------------------------------------------------------------------
# Human-in-the-loop pause and outcome recording
# ---------------------------------------------------------------------------


def request_approval(
    node_input: dict[str, Any], ctx: Context
) -> Generator[RequestInput, None, None]:
    """Pause the workflow until a human approves or rejects the expense.

    ``rerun_on_resume`` defaults to ``False`` for function nodes, so the human's
    reply becomes this node's output and flows straight into ``process_decision``.
    """
    expense = ctx.state.get("expense_data", {})
    redacted_categories = ctx.state.get("redacted_categories", [])
    security_event = ctx.state.get("security_event")

    message = (
        "Security event detected: expense bypassed LLM review and requires "
        "manual manager approval. Approve or reject."
        if security_event
        else "Expense requires manager approval. Approve or reject."
    )
    payload: dict[str, Any] = {
        "expense": expense,
        "review": node_input,
        "redacted_categories": redacted_categories,
    }
    if security_event:
        payload["security_event"] = security_event

    yield RequestInput(
        interrupt_id="expense_approval",
        message=message,
        payload=payload,
    )


def _extract_decision(raw_reply: Any) -> Literal["approved", "rejected", "unknown"]:
    """Normalize a HITL reply into ``approved``, ``rejected``, or ``unknown``."""
    value = raw_reply
    if isinstance(value, dict) and "result" in value and "decision" not in value:
        value = value["result"]

    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("{"):
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                value = stripped
        else:
            value = stripped

    if isinstance(value, dict):
        decision_text = str(value.get("decision", "")).strip().lower()
    elif isinstance(value, str):
        decision_text = value.strip().lower()
    else:
        return "unknown"

    if decision_text in {"approve", "approved", "yes"}:
        return "approved"
    if decision_text in {"reject", "rejected", "deny", "denied", "no"}:
        return "rejected"
    return "unknown"


def process_decision(node_input: Any, ctx: Context) -> Event:
    """Record the human's approval or rejection and emit the final outcome."""
    status = _extract_decision(node_input)
    expense = ctx.state.get("expense_data", {})

    submitter = expense.get("submitter", "unknown")
    amount = float(expense.get("amount", 0))
    category = expense.get("category", "")
    description = expense.get("description", "")
    date = expense.get("date", "")

    severity = "INFO" if status == "approved" else "WARNING"
    redacted_categories = ctx.state.get("redacted_categories", [])
    security_event = ctx.state.get("security_event")
    log_entry: dict[str, Any] = {
        "severity": severity,
        "message": f"Expense {status} by reviewer: ${amount:.2f} from {submitter}",
        "decision": status,
        "amount": amount,
        "submitter": submitter,
        "category": category,
    }
    if redacted_categories:
        log_entry["redacted_categories"] = redacted_categories
    if security_event:
        log_entry["security_event"] = True
        log_entry["event_type"] = security_event.get("event_type")
    print(json.dumps(log_entry), flush=True)

    parts = [f"${amount:.2f} expense from {submitter} is {status}."]
    if description:
        parts.append(f'"{description}" ({category}) on {date}.')
    if status == "approved":
        parts.append("Recorded for reimbursement.")
    elif status == "rejected":
        parts.append("Recorded as rejected; submitter may resubmit with details.")
    else:
        parts.append("Unrecognized decision received; expense was not approved.")
    summary = " ".join(parts)

    output: dict[str, Any] = {
        "status": status,
        "decision": status,
        "message": summary,
        "amount": amount,
        "submitter": submitter,
        "category": category,
        "description": description,
        "date": date,
    }
    if redacted_categories:
        output["redacted_categories"] = redacted_categories
    if security_event:
        output["security_event"] = security_event

    return Event(
        output=output,
        state={"final_decision": status},
        message=summary,
    )


# ---------------------------------------------------------------------------
# Graph-based Workflow — the root agent
# ---------------------------------------------------------------------------

root_agent = Workflow(
    name="expense_processor",
    edges=[
        ("START", parse_expense_email),
        (
            parse_expense_email,
            {
                "PARSED": security_checkpoint,
                "INVALID": handle_parse_error,
            },
        ),
        (
            security_checkpoint,
            {
                "CLEAN": route_by_amount,
                "SECURITY_FLAG": request_approval,
            },
        ),
        (
            route_by_amount,
            {
                "AUTO_APPROVE": auto_approve,
                "NEEDS_REVIEW": review_agent,
            },
        ),
        (review_agent, request_approval, process_decision),
    ],
)

app = App(
    name="expense_agent",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
)
