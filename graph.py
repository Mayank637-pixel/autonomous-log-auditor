
from langgraph.graph import StateGraph, START, END

from state import State

from agents.supervisor import supervisor_node
from agents.dispatcher import dispatch_node

from agents.verifier import verifier_node
from agents.report_writer import report_writer_node


MAX_INVESTIGATION_ROUNDS = 3


# --------------------------------------------------
# Routing
# --------------------------------------------------

def route_after_supervisor(state: State):

    current_round = state.get("investigation_round", 0)
    plan = state.get("supervisor_plan", {})

    batches = plan.get("batches", [])

    # Stop if the investigation reached its limit.
    if current_round >= MAX_INVESTIGATION_ROUNDS:
        print("\n[ROUTER] Maximum investigation rounds reached.")
        return "report_writer"

    # Stop if the Supervisor does not request further work.
    if not batches:
        print("\n[ROUTER] No additional agents selected.")
        return "report_writer"

    return "dispatcher"


# --------------------------------------------------
# Graph
# --------------------------------------------------

builder = StateGraph(State)

builder.add_node("supervisor", supervisor_node)
builder.add_node("dispatcher", dispatch_node)
builder.add_node("verifier", verifier_node)
builder.add_node("report_writer", report_writer_node)


builder.add_edge(START, "supervisor")


builder.add_conditional_edges(
    "supervisor",
    route_after_supervisor,
    {
        "dispatcher": "dispatcher",
        "report_writer": "report_writer",
    },
)


builder.add_edge("dispatcher", "verifier")

# After verification, the Supervisor gets another chance
# to decide whether more investigation is necessary.
builder.add_edge("verifier", "supervisor")

builder.add_edge("report_writer", END)


graph = builder.compile()
