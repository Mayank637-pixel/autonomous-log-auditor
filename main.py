
from graph import graph




task = input("\nEnter your security investigation task: ").strip()
initial_state = {
    "task": task,

    "log_analysis": "",
    "threat_intelligence": "",
    "knowledge_findings": "",

    "verification_result": {
        "status": "insufficient_evidence",
        "confidence": 0.0,
        "supported_claims": [],
        "unsupported_claims": [],
        "evidence_gaps": [],
        "recommendation": "",
    },

    "final_report": "",

    "supervisor_plan": {
        "batches": [],
        "rationale": "",
        "investigation_complete": False,
    },

    "investigation_round": 0,
}

result = graph.invoke(initial_state)
