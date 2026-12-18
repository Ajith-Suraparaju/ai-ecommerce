"""Prompt-engineering patterns applied to customer reviews.

Each technique is a small, testable function; the playground lets you run the
same review through all of them and compare outputs / token usage.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SYSTEM_ANALYST = (
    "You are a senior e-commerce customer-experience analyst. Be concise, factual and "
    "never invent data that is not in the input."
)

FEW_SHOT = [
    ("Arrived two weeks late and the box was crushed.", "negative"),
    ("Exactly as described, fast delivery!", "positive"),
    ("Product is okay, nothing special.", "neutral"),
]


class ReviewInsight(BaseModel):
    """Schema for structured extraction (JSON mode / constrained decoding)."""

    sentiment: Literal["positive", "neutral", "negative"]
    issues: list[Literal["late_delivery", "damaged", "wrong_item", "poor_quality",
                         "not_received", "price_freight", "seller_communication", "none"]]
    refund_or_exchange_requested: bool
    urgency: int = Field(ge=1, le=5, description="1 = no action, 5 = escalate now")
    suggested_reply: str = Field(description="Short, empathetic reply to the customer")


def zero_shot(review: str) -> str:
    return f"Classify the sentiment of this customer review as positive, neutral or negative.\nReview: {review}\nAnswer with one word."


def few_shot(review: str) -> str:
    shots = "\n".join(f"Review: {r}\nSentiment: {s}" for r, s in FEW_SHOT)
    return f"{shots}\nReview: {review}\nSentiment:"


def chain_of_thought(review: str) -> str:
    return (
        "Analyse the review step by step:\n1) What happened to the order?\n2) What does the "
        "customer feel?\n3) Which operational team should act (logistics, quality, seller, none)?\n"
        f"Finish with a line 'FINAL: <team>'.\n\nReview: {review}"
    )


def structured(review: str) -> str:
    return f"Extract structured insight from this review for the CX dashboard.\nReview: {review}"


TECHNIQUES = {"zero_shot": zero_shot, "few_shot": few_shot,
              "chain_of_thought": chain_of_thought, "structured": structured}
