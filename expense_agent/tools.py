"""Tools used by the expense review LLM agent."""

import json


def emit_expense_alert(
    submitter: str,
    amount: float,
    category: str,
    risk_summary: str,
) -> dict[str, object]:
    """Emit a structured log alerting reviewers to a high-value expense.

    Structured JSON printed to stdout is captured by Cloud Logging on Cloud Run,
    where a log-based metric and alert policy can trigger notifications.

    Args:
        submitter: Email or identifier of the person who submitted the expense.
        amount: Expense amount in USD.
        category: Expense category (for example, travel or meals).
        risk_summary: Brief explanation of why the expense needs human review.

    Returns:
        Confirmation dict when the alert is emitted, or an error dict describing
        invalid input so the model can explain what went wrong.
    """
    if amount < 0:
        return {
            "status": "error",
            "message": (
                f"Invalid negative amount: {amount}. Provide a non-negative USD amount."
            ),
        }
    if not submitter.strip():
        return {
            "status": "error",
            "message": (
                "Submitter is empty. Provide the submitter's email or identifier."
            ),
        }
    if not risk_summary.strip():
        return {
            "status": "error",
            "message": (
                "Risk summary is empty. Explain why this expense requires human review."
            ),
        }

    log_entry = {
        "severity": "WARNING",
        "message": (
            f"Expense review alert: ${amount:.2f} from {submitter} — {risk_summary}"
        ),
        "alert_type": "expense_review",
        "submitter": submitter,
        "amount": amount,
        "category": category or "other",
        "risk_summary": risk_summary,
    }
    print(json.dumps(log_entry), flush=True)
    return {
        "status": "alert_emitted",
        "submitter": submitter,
        "amount": amount,
        "category": category or "other",
    }
