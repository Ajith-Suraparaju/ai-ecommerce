"""Domain exceptions. The API layer maps these to clean HTTP responses."""
from __future__ import annotations


class EcomAIError(Exception):
    """Base class for all project errors."""

    status_code: int = 500

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class DataNotFoundError(EcomAIError):
    status_code = 404


class SchemaValidationError(EcomAIError):
    status_code = 422


class LLMUnavailableError(EcomAIError):
    """Raised when no API key is configured or the provider fails."""

    status_code = 503


class ModelNotTrainedError(EcomAIError):
    status_code = 409


class UnsafeQueryError(EcomAIError):
    """Raised when the text-to-SQL guardrail rejects a statement."""

    status_code = 400


class RateLimitedError(EcomAIError):
    """A visitor asked too often (per-visitor / per-IP daily limit or cooldown)."""

    status_code = 429


class BudgetExhaustedError(EcomAIError):
    """The playground-wide daily LLM budget is used up."""

    status_code = 503
