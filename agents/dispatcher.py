
from concurrent.futures import ThreadPoolExecutor, as_completed

from state import State

from agents.log_analyst import log_analyst_node
from agents.threat_intel import threat_intel_node
from agents.knowledge_agent import knowledge_agent_node


AGENT_REGISTRY = {
    "log_analyst": log_analyst_node,
    "threat_intel": threat_intel_node,
    "knowledge_agent": knowledge_agent_node,
}


def dispatch_node(state: State):

    plan = state["supervisor_plan"]
    batches = plan["batches"]

    print("\n[DISPATCHER] Executing Supervisor plan...")

    updated_state = {}

    for batch_number, batch in enumerate(batches, start=1):

        print(f"\n[DISPATCHER] Batch {batch_number}: {batch}")

        batch_results = {}

        # Run all agents in this batch concurrently.
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:

            futures = {}

            for agent_name in batch:

                agent_function = AGENT_REGISTRY[agent_name]

                # Each agent receives the current state,
                # including results from previous batches.
                agent_input = {
                    **state,
                    **updated_state,
                }

                future = executor.submit(
                    agent_function,
                    agent_input,
                )

                futures[future] = agent_name

            for future in as_completed(futures):

                agent_name = futures[future]

                try:
                    result = future.result()

                    batch_results.update(result)

                    print(
                        f"[DISPATCHER] {agent_name} completed."
                    )

                except Exception as e:

                    print(
                        f"[DISPATCHER] {agent_name} failed: {e}"
                    )

        # Merge completed results before the next batch.
        updated_state.update(batch_results)

    current_round = state.get("investigation_round", 0)

    updated_state["investigation_round"] = current_round + 1

    return updated_state
