
from typing import TypedDict, Literal


AgentName = Literal[
    "log_analyst",
    "threat_intel",
    "knowledge_agent",
]


class SupervisorPlan(TypedDict):
    batches: list[list[AgentName]]
    rationale: str
    investigation_complete: bool


class VerificationResult(TypedDict):
    status: Literal[
        "supported",
        "partially_supported",
        "insufficient_evidence",
    ]
    confidence: float
    supported_claims: list[str]
    unsupported_claims: list[str]
    evidence_gaps: list[str]
    recommendation: str


class State(TypedDict):
    # User's original task
    task: str

    # Outputs from individual agents
    log_analysis: str
    threat_intelligence: str
    knowledge_findings: str

    # Verifier output
    verification_result: VerificationResult

    # Report Writer output
    final_report: str

    # Supervisor orchestration fields
    supervisor_plan: SupervisorPlan
    investigation_round: int
