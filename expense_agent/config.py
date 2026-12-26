"""Centralized configuration for the ambient expense-approval agent."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ExpenseAgentConfig:
    """Configuration values for the expense-approval workflow."""

    model: str = field(
        default_factory=lambda: os.getenv("MODEL_NAME") or "gemini-3.5-flash-lite"
    )
    review_threshold: float = field(
        default_factory=lambda: float(os.getenv("REVIEW_THRESHOLD") or "100.0")
    )


config = ExpenseAgentConfig()
