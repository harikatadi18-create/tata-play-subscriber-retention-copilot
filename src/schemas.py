
from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict


class TicketExtraction(BaseModel):
    """Validated structured information extracted from a support ticket."""

    model_config = ConfigDict(extra="forbid")

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


class PolicyAnswer(BaseModel):
    """Structured response from the policy assistant."""

    answer: str
    source_documents: list[str] = Field(default_factory=list)
    is_supported: bool


class RetentionRecommendation(BaseModel):
    """Validated retention recommendation."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


class TicketClassification(BaseModel):
    """Validated ticket classification."""

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]
    explanation: str

class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool
