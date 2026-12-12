"""Pluggable request assessment and deterministic offline implementation."""

from typing import Protocol

from sonde.agent.state import ClarifyingQuestion, HiringRequest, RequestAssessment


class AssessmentUnavailable(RuntimeError):
    """Expected assessment failure with a safe, user-facing message."""


class RequestClarifier(Protocol):
    """Shared contract for the offline and model-backed assessors."""

    def assess(self, request: HiringRequest) -> RequestAssessment: ...


_VAGUE = {"", "any", "anything", "anywhere", "not sure", "unsure", "idk", "unknown", "n/a"}
_BROAD_ROLES = {"engineer", "developer", "manager", "analyst", "consultant", "specialist"}
_BROAD_LOCATIONS = {"texas", "california", "india", "united states", "usa", "us", "uk"}


class RuleBasedClarifier:
    """Conservative offline mode, not a model or comprehensive location classifier.

    It demonstrates both graph routes offline. Explicit scope such as 'Entire state of
    Texas' is accepted; unknown location names are not guessed or silently changed.
    """

    def assess(self, request: HiringRequest) -> RequestAssessment:
        questions: list[ClarifyingQuestion] = []
        role = request.role.casefold()
        location = request.location.casefold()
        if role in _VAGUE or role in _BROAD_ROLES:
            questions.append(
                ClarifyingQuestion(
                    field="role",
                    prompt="What specific job title or specialization are you hiring for?",
                )
            )
        if location in _VAGUE or location in _BROAD_LOCATIONS:
            questions.append(
                ClarifyingQuestion(
                    field="location",
                    prompt="Which city, region, or entire area should the search cover?",
                )
            )
        return RequestAssessment(questions=questions)


def required_questions(request: HiringRequest) -> list[ClarifyingQuestion]:
    """Enforce a small deterministic ambiguity guard in both offline and live modes.

    The same known vague or underspecified values must trigger clarification regardless
    of model output. Explicitly scoped regions and specific roles pass the guard; the
    model can still identify other ambiguities not covered by this limited policy.
    """
    return RuleBasedClarifier().assess(request).questions
