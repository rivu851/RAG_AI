"""Step 2: find missing business information and ask for it. Never invents rules, capabilities or credentials.

Deterministic completeness rules decide what is *critical*; the analyzer's own open questions are added as
non-critical follow-ups. Multiple rounds are supported; after `maxRounds` the request is returned with
`exhausted=True` so the caller stops generating and hands the gaps to a human."""

from __future__ import annotations

from app.schemas.agent import AgentRequirements, ClarificationQuestion, ClarificationRequest


def _q(id_: str, question: str, reason: str, critical: bool = True) -> ClarificationQuestion:
    return ClarificationQuestion(id=id_, question=question, reason=reason, critical=critical)


def find_gaps(req: AgentRequirements) -> list[ClarificationQuestion]:
    qs: list[ClarificationQuestion] = []
    if not req.businessObjective.strip():
        qs.append(_q("business_objective", "What is the main business goal this agent should achieve?", "No objective was stated."))
    if not req.intents:
        qs.append(_q("supported_intents", "What kinds of requests should the agent handle (for example: answer product questions, track orders, capture leads)?", "No supported intents were found."))
    if any(i.kind == "knowledge" for i in req.intents) and not req.knowledgeSources:
        qs.append(_q("knowledge_sources", "Which documents or website pages should the agent use as its source of truth?", "Knowledge-based intents need a knowledge source."))
    for i in req.intents:
        if i.kind == "action" and not i.capability:
            qs.append(_q(f"capability_{i.name}"[:60], f"What exact action should the agent perform for '{i.name}', and in which system?", "The action's tool capability is unknown."))
    action_intents = [i for i in req.intents if i.kind == "action"]
    for i in action_intents:
        if i.capability and not req.integrations and i.capability not in req.requiredToolCapabilities:
            qs.append(_q(f"integration_{i.name}"[:60], f"Which system or API should the agent use for '{i.name}'?", "No integration was named for this action."))
    if req.sensitiveOperations and req.approvalRequired is None:
        qs.append(_q("approval_policy", f"Should a human approve these actions before they run: {', '.join(req.sensitiveOperations[:5])}? Who approves them?", "Sensitive operations were mentioned without an approval policy."))
    if any(s.type in ("email", "phone") for s in req.inputRequirements) and any("lead" in (i.capability or i.name) for i in req.intents) and not req.leadConsentText:
        qs.append(_q("lead_consent", "What consent statement should the agent show before storing a visitor's contact details?", "Collecting personal data requires explicit consent wording."))
    if any("order" in (i.capability or i.name) for i in action_intents) and not req.verificationMethod:
        qs.append(_q("customer_verification", "How should the agent verify that the customer owns the order (for example: order id plus the email on the order)?", "Order data is personal; verification rules were not given."))
    if not req.escalationConditions:
        qs.append(_q("escalation", "When should the agent hand a conversation to a human?", "No escalation rule was given.", critical=False))
    for n, text in enumerate(req.openQuestions[:5]):
        qs.append(_q(f"open_{n + 1}", text, "Raised while analysing the description.", critical=False))
    seen, out = set(), []
    for q in qs:
        if q.id not in seen:
            seen.add(q.id); out.append(q)
    return out


def request_clarification(req: AgentRequirements, *, round_no: int = 1, max_rounds: int = 3) -> ClarificationRequest | None:
    """Return a CLARIFICATION_REQUIRED request while critical information is missing, else None.
    Non-critical questions are included only when a request is needed anyway."""
    gaps = find_gaps(req)
    if not any(q.critical for q in gaps):
        return None
    return ClarificationRequest(round=round_no, maxRounds=max_rounds, questions=gaps, exhausted=round_no >= max_rounds)
