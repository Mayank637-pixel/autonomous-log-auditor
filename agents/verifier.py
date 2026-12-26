
from pydantic import BaseModel, Field
from typing import Literal

from langchain_core.messages import SystemMessage, HumanMessage

from config import llm
from state import State


class VerificationResult(BaseModel):
    status: Literal[
        "supported",
        "partially_supported",
        "insufficient_evidence",
    ]

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the verification assessment",
    )

    supported_claims: list[str]
    unsupported_claims: list[str]
    evidence_gaps: list[str]

    recommendation: str


SYSTEM_PROMPT = """
You are the Verifier Agent in a cybersecurity investigation system.

Independently verify the findings from:
- Log Analyst
- Threat Intelligence Agent
- Knowledge Agent

Rules:
- Do not blindly trust another agent's conclusions.
- Distinguish observed facts from inferences and speculation.
- Failed login attempts alone do not prove account compromise.
- Never invent evidence.
- Identify missing evidence and contradictions.
- Use the status:
  supported, partially_supported, or insufficient_evidence.
- Confidence represents confidence in your verification assessment,
  not confidence that an attack occurred.
- Do not perform containment or remediation actions.
"""


structured_llm = llm.with_structured_output(
    VerificationResult
)


def verifier_node(state: State):
    context = f"""
Investigation task:
{state["task"]}

Log Analyst findings:
{state.get("log_analysis", "")}

Threat Intelligence findings:
{state.get("threat_intelligence", "")}

Knowledge Agent findings:
{state.get("knowledge_findings", "")}

Verify the findings independently.
"""

    result = structured_llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]
    )

    print("\n[VERIFIER] Structured verification completed")
    print(result.model_dump())

    return {
        "verification_result": result.model_dump()
    }
