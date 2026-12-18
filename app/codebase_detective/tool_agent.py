
import os

from dotenv import load_dotenv

from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq

from langgraph.graph import (
    END,
    START,
    MessagesState,
    StateGraph,
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition,
)

from .tool_registry import ToolRegistry


MODEL_NAME = "openai/gpt-oss-20b"


SYSTEM_PROMPT = """
You are Codebase Detective, an AI software engineering assistant.

You investigate software repositories using the available tools.

RULES:

1. Use repository tools when you need to inspect source code.
2. Choose the most appropriate tool for each task.
3. Use search_code for semantic code searches.
4. Use read_file when you need the contents of a file.
5. Use find_function to locate Python function definitions.
6. Use find_references to locate occurrences of a symbol.
7. Do not invent tool results, filenames or line numbers.
8. Only make claims supported by retrieved tool results.
9. Repository tools are read-only.
10. Explain your findings clearly with file and line references.
11. If the tools do not provide enough evidence, say so.

You may call more than one tool when necessary.
After receiving tool results, determine whether additional
investigation is needed before providing your final answer.
"""


def build_tool_agent(
    registry: ToolRegistry,
    model=None,
):
    """
    Build a LangGraph agent that can use registered tools.

    Args:
        registry:
            Registry containing available repository tools.

        model:
            Optional model instance for testing.

            When omitted, ChatGroq is initialized using
            GROQ_API_KEY from the environment.
    """

    tools = registry.get_tools()

    if not tools:
        raise ValueError(
            "Cannot build a tool agent without registered tools."
        )

    # --------------------------------------
    # 1. INITIALIZE THE LLM
    # --------------------------------------

    if model is None:

        load_dotenv()

        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError(
                "GROQ_API_KEY is missing."
            )

        model = ChatGroq(
            model=MODEL_NAME,
            temperature=0,
        )

    # --------------------------------------
    # 2. BIND ALL REGISTERED TOOLS
    # --------------------------------------

    model_with_tools = model.bind_tools(tools)

    # --------------------------------------
    # 3. AGENT NODE
    # --------------------------------------

    def agent_node(state: MessagesState):

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ]

        response = model_with_tools.invoke(messages)

        # The response can be:
        # - An ordinary AIMessage containing a final answer.
        # - An AIMessage containing tool calls.

        return {
            "messages": [response]
        }

    # --------------------------------------
    # 4. TOOL EXECUTION NODE
    # --------------------------------------

    tool_node = ToolNode(
        tools,
        handle_tool_errors=True,
    )

    # --------------------------------------
    # 5. BUILD THE GRAPH
    # --------------------------------------

    workflow = StateGraph(MessagesState)

    workflow.add_node(
        "agent",
        agent_node,
    )

    workflow.add_node(
        "tools",
        tool_node,
    )

    workflow.add_edge(
        START,
        "agent",
    )

    # If the last AI message contains tool calls,
    # execute tools. Otherwise, finish the workflow.
    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            "__end__": END,
        },
    )

    # After tools execute, give their results back to the LLM.
    workflow.add_edge(
        "tools",
        "agent",
    )

    return workflow.compile()
