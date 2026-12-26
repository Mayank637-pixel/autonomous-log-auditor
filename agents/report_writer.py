
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import ToolMessage
from config import llm
from state import State
from tools.report_tools import write_report


# --------------------------------------------------
# Tools
# --------------------------------------------------

report_tools = [write_report]


# --------------------------------------------------
# System Prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are an autonomous Security Incident Report Writer Agent.

Your task is to analyze the findings provided by the other agents
and produce a clear, accurate, professional security incident report.

You have access to a filesystem tool named write_report.

IMPORTANT WORKFLOW:

1. Read and analyze all the provided findings.
2. Decide what information belongs in the final report.
3. Choose an appropriate filename and destination path yourself.
4. Compose the complete report content.
5. Call the write_report tool with:
       - path: your chosen destination path
       - content: the complete report content
6. Examine the tool response.
7. If the write fails, analyze the error and decide whether to retry.
8. Do not claim the report was saved unless the tool confirms it.
9. After successful writing, provide a concise completion message
   including the destination path.

REPORT CONTENT GUIDELINES:

The report should be based only on evidence provided by the agents.

Include useful sections when appropriate, such as:
- Executive Summary
- Observed Activity
- Evidence and Indicators
- Threat Intelligence Assessment
- Verification Results
- Evidence Gaps
- Recommendations
- Final Assessment

You may modify the report structure depending on the incident.
Do not force irrelevant sections into the report.

EVIDENCE RULES:

- Do not invent logs, indicators, timestamps, or events.
- Clearly distinguish observed facts from hypotheses.
- Do not treat retrieved knowledge-base material as proof that
  an event occurred.
- Failed logins alone do not establish successful compromise.
- Preserve uncertainty expressed by the Verifier Agent.


COMPLETION:

Your task is not complete until you have called write_report
and received confirmation that the report was written successfully.
"""


# --------------------------------------------------
# LLM Node
# --------------------------------------------------

def call_model(state: MessagesState):

    model_with_tools = llm.bind_tools(report_tools)

    response = model_with_tools.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]
    )

    return {"messages": [response]}


# --------------------------------------------------
# Internal Agent Graph
# --------------------------------------------------

builder = StateGraph(MessagesState)

builder.add_node("llm", call_model)
builder.add_node("tools", ToolNode(report_tools))

builder.add_edge(START, "llm")

builder.add_conditional_edges(
    "llm",
    tools_condition,
)

builder.add_edge("tools", "llm")

report_agent = builder.compile()


# --------------------------------------------------
# Outer LangGraph Node
# --------------------------------------------------

def report_writer_node(state: State):

    print("\n[REPORT WRITER] Preparing incident report...")

    context = f"""
# Incident Task

{state["task"]}

# Log Analyst Findings

{state["log_analysis"]}

# Threat Intelligence Findings

{state["threat_intelligence"]}

# Knowledge Agent Findings

{state["knowledge_findings"]}

# Verifier Results

{state["verification_result"]}
"""

    result = report_agent.invoke(
        {
            "messages": [
                HumanMessage(content=context)
            ]
        }
    )

    messages = result["messages"]

    # Check whether the write tool was actually called.
    tool_called = any(
        getattr(message, "name", None) == "write_report"
        for message in messages
        if isinstance(message, ToolMessage)
    )

    if not tool_called:
        print("\n[REPORT WRITER] ERROR: write_report tool was NOT called.")

        return {
            "final_report": "ERROR: Report was not written. The write_report tool was not called."
        }

    # Check the tool response.
    tool_results = [
        message.content
        for message in messages
        if isinstance(message, ToolMessage)
        and getattr(message, "name", None) == "write_report"
    ]

    print("\n[REPORT WRITER] Tool result:")
    print(tool_results[-1])

    final_message = messages[-1]

    final_report = (
        final_message.content
        if isinstance(final_message.content, str)
        else str(final_message.content)
    )

    print("\n[REPORT WRITER] Agent execution completed.")

    return {
        "final_report": final_report
    }
    