from time import perf_counter
from typing import Protocol

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import Nodes
from src.agent.state import AgentState
from src.contracts import CorpusIdentity, Response


class Assistant(Protocol):
    def run(self, question: str, *, request_id: str) -> Response: ...


class GraphAssistant:
    def __init__(self, nodes: Nodes, corpus: CorpusIdentity, index_version: str):
        self.corpus = corpus
        self.index_version = index_version
        graph = StateGraph(AgentState)
        graph.add_edge(START, "normalize_query")
        for name in ("normalize_query", "plan", "validate_action", "execute_tool", "generate",
                     "validate_answer", "retry", "finalize"):
            graph.add_node(name, getattr(nodes, name))

        def route(next_node, *, retry=False):
            def after(state):
                if state["status"] is None:
                    return next_node
                if retry and state["status"] == "UNANSWERABLE":
                    return "retry"
                return "finalize"
            return after

        graph.add_conditional_edges("normalize_query", route("plan"))
        graph.add_conditional_edges("plan", route("validate_action"))
        graph.add_conditional_edges("validate_action", route("execute_tool"))
        graph.add_conditional_edges("execute_tool", route("generate", retry=True))
        graph.add_conditional_edges("generate", route("validate_answer", retry=True))
        graph.add_conditional_edges("validate_answer", route("finalize", retry=True))
        graph.add_conditional_edges("retry", route("plan"))
        graph.add_edge("finalize", END)
        self.graph = graph.compile()

    def run(self, question: str, *, request_id: str) -> Response:
        state = AgentState(
            request_id=request_id, started=perf_counter(), question=question, search_query="",
            corpus=self.corpus, index_version=self.index_version, action=None, raw_action=None,
            tool_history=(), result=None, hits=(), context=(), context_prompt_tokens=0,
            raw_answer=None, answer=None, attempts=0, tool_calls=0, generator_calls=0,
            trace=(), status=None, error=None, response=None, stop_reason="", feedback=None,
        )
        return self.graph.invoke(state, config={"recursion_limit": 32})["response"]
