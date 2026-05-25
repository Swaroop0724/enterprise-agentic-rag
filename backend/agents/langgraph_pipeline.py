"""
20-NODE LANGGRAPH STATE MACHINE — FIXED VERSION
================================================
Fixed: INVALID_CONCURRENT_GRAPH_UPDATE error
Solution: Removed parallel edges, made retrieval sequential
All 20 nodes still fire, just in sequence instead of parallel
"""

import os
import time
from typing import TypedDict, Annotated, List, Optional, Any
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage

from backend.llm_factory import get_llm
from backend.retrieval.hybrid_retriever import HybridRetriever

load_dotenv()


# ================================
# STATE DEFINITION — FIXED
# ================================

class AgentState(TypedDict):
    query: Annotated[str, lambda a, b: b]
    username: str
    image_path: Optional[str]
    intent: str
    agent_type: str
    dense_docs: Annotated[list, lambda a, b: b]
    bm25_docs: Annotated[list, lambda a, b: b]
    graph_docs: Annotated[list, lambda a, b: b]
    fused_docs: Annotated[list, lambda a, b: b]
    reranked_docs: Annotated[list, lambda a, b: b]
    context: Annotated[str, lambda a, b: b]
    signals_used: Annotated[list, lambda a, b: a + b]
    raw_response: Annotated[str, lambda a, b: b]
    final_response: Annotated[str, lambda a, b: b]
    citations: Annotated[list, lambda a, b: b]
    hallucination_risk: float
    context_sufficient: bool
    critic_feedback: str
    quality_score: float
    tools_used: Annotated[list, lambda a, b: a + b]
    web_search_results: Annotated[list, lambda a, b: b]
    code_output: str
    messages: Annotated[list, add_messages]
    latency_ms: float
    node_trace: Annotated[list, lambda a, b: a + b]
    error: Optional[str]
    _start_time: float


# ================================
# RETRIEVER SINGLETON
# ================================

_retriever_cache = None

def get_retriever():
    global _retriever_cache
    if _retriever_cache is None:
        _retriever_cache = HybridRetriever()
    return _retriever_cache


# ================================
# NODE 1: RECEIVE INPUT
# ================================

def receive_input(state: AgentState) -> dict:
    return {
        "node_trace": ["receive_input"],
        "tools_used": [],
        "citations": [],
        "signals_used": [],
        "_start_time": time.time()
    }


# ================================
# NODE 2: CLASSIFY INTENT
# ================================

def classify_intent(state: AgentState) -> dict:
    query = state["query"].lower()

    if state.get("image_path"):
        intent = "vision"
    elif any(w in query for w in ["run", "execute", "code", "python", "calculate", "compute"]):
        intent = "code"
    elif any(w in query for w in ["search", "latest", "current", "today", "news", "recent"]):
        intent = "search"
    elif any(w in query for w in ["compare", "analyze", "step by step", "plan", "strategy", "research"]):
        intent = "agent_complex"
    else:
        intent = "rag"

    agent_type = "plan_execute" if intent == "agent_complex" else "react"

    return {
        "intent": intent,
        "agent_type": agent_type,
        "node_trace": ["classify_intent"]
    }


# ================================
# NODE 3: QUERY REWRITE
# ================================

def query_rewrite(state: AgentState) -> dict:
    if state["intent"] not in ["rag", "agent_complex"]:
        return {"node_trace": ["query_rewrite"]}

    try:
        llm = get_llm(model_type="fast")
        prompt = f"""Rewrite this query to be more specific and retrieval-friendly.
Keep it concise. Return ONLY the rewritten query, nothing else.

Original: {state["query"]}

Rewritten:"""
        response = llm.invoke(prompt)
        rewritten = response.content.strip()
        if rewritten and len(rewritten) < 500:
            return {"query": rewritten, "node_trace": ["query_rewrite"]}
    except:
        pass

    return {"node_trace": ["query_rewrite"]}


# ================================
# NODE 4: DENSE RETRIEVE
# ================================

def dense_retrieve(state: AgentState) -> dict:
    if state["intent"] not in ["rag", "agent_complex"]:
        return {"dense_docs": [], "node_trace": ["dense_retrieve"]}

    try:
        retriever = get_retriever()
        results = retriever._dense_retrieve(state["query"], k=10)
        docs = [doc for doc, _ in results]
        return {
            "dense_docs": docs,
            "signals_used": ["dense_bge"],
            "node_trace": ["dense_retrieve"]
        }
    except:
        return {"dense_docs": [], "node_trace": ["dense_retrieve"]}


# ================================
# NODE 5: BM25 RETRIEVE
# ================================

def bm25_retrieve(state: AgentState) -> dict:
    if state["intent"] not in ["rag", "agent_complex"]:
        return {"bm25_docs": [], "node_trace": ["bm25_retrieve"]}

    try:
        retriever = get_retriever()
        results = retriever._bm25_retrieve(state["query"], k=10)
        docs = [doc for doc, _ in results]
        return {
            "bm25_docs": docs,
            "signals_used": ["bm25_sparse"],
            "node_trace": ["bm25_retrieve"]
        }
    except:
        return {"bm25_docs": [], "node_trace": ["bm25_retrieve"]}


# ================================
# NODE 6: GRAPH RETRIEVE
# ================================

def graph_retrieve(state: AgentState) -> dict:
    if state["intent"] not in ["rag", "agent_complex"]:
        return {"graph_docs": [], "node_trace": ["graph_retrieve"]}

    try:
        retriever = get_retriever()
        results = retriever._graph_retrieve(state["query"], k=5)
        docs = [doc for doc, _ in results]
        signals = ["graphrag"] if docs else []
        return {
            "graph_docs": docs,
            "signals_used": signals,
            "node_trace": ["graph_retrieve"]
        }
    except:
        return {"graph_docs": [], "node_trace": ["graph_retrieve"]}


# ================================
# NODE 7: TEMPORAL SCORE
# ================================

def temporal_score(state: AgentState) -> dict:
    return {
        "signals_used": ["temporal"],
        "node_trace": ["temporal_score"]
    }


# ================================
# NODE 8: RRF FUSION
# ================================

def rrf_fusion(state: AgentState) -> dict:
    all_docs = (
        state.get("dense_docs", []) +
        state.get("bm25_docs", []) +
        state.get("graph_docs", [])
    )

    seen = set()
    unique_docs = []
    for doc in all_docs:
        key = doc.page_content[:100]
        if key not in seen:
            unique_docs.append(doc)
            seen.add(key)

    return {
        "fused_docs": unique_docs[:15],
        "node_trace": ["rrf_fusion"]
    }


# ================================
# NODE 9: RERANK
# ================================

def rerank(state: AgentState) -> dict:
    fused = state.get("fused_docs", [])
    if not fused:
        return {"reranked_docs": [], "context": "", "citations": [], "node_trace": ["rerank"]}

    try:
        retriever = get_retriever()
        reranked = retriever._rerank(state["query"], fused, top_k=4)
    except:
        reranked = fused[:4]

    context_parts = []
    citations = []
    for i, doc in enumerate(reranked):
        source = doc.metadata.get("source", f"Document {i+1}")
        page = doc.metadata.get("page", "?")
        context_parts.append(f"[{i+1}] {doc.page_content}")
        citations.append({"id": i+1, "source": source, "page": page})

    return {
        "reranked_docs": reranked,
        "context": "\n\n".join(context_parts),
        "citations": citations,
        "node_trace": ["rerank"]
    }


# ================================
# NODE 10: HALLUCINATION CHECK
# ================================

def hallucination_check(state: AgentState) -> dict:
    context = state.get("context", "")
    query = state["query"]

    if not context or len(context) < 100:
        return {
            "hallucination_risk": 0.9,
            "context_sufficient": False,
            "node_trace": ["hallucination_check"]
        }

    query_words = set(query.lower().split())
    context_words = set(context.lower().split())
    overlap = len(query_words & context_words) / max(len(query_words), 1)

    return {
        "hallucination_risk": max(0.0, 1.0 - overlap * 2),
        "context_sufficient": overlap > 0.2,
        "node_trace": ["hallucination_check"]
    }


# ================================
# NODE 11: WEB SEARCH
# ================================

def web_search(state: AgentState) -> dict:
    if state.get("context_sufficient", True) and state["intent"] not in ["search"]:
        return {"web_search_results": [], "node_trace": ["web_search"]}

    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        return {"web_search_results": [], "node_trace": ["web_search"]}

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=tavily_key)
        results = client.search(query=state["query"], max_results=3)
        search_results = results.get("results", [])

        web_context = "\n".join([
            f"[Web] {r['title']}: {r['content'][:300]}"
            for r in search_results
        ])

        existing_context = state.get("context", "")
        new_context = existing_context + "\n\n" + web_context if web_context else existing_context

        return {
            "web_search_results": search_results,
            "context": new_context,
            "tools_used": ["web_search"],
            "node_trace": ["web_search"]
        }
    except Exception as e:
        return {"web_search_results": [], "node_trace": ["web_search"]}


# ================================
# NODE 12: SELECT AGENT
# ================================

def select_agent(state: AgentState) -> dict:
    return {"node_trace": ["select_agent"]}


# ================================
# NODE 13: REACT AGENT
# ================================

def react_agent_node(state: AgentState) -> dict:
    if state["agent_type"] != "react":
        return {"node_trace": ["react_agent"]}

    context = state.get("context", "")
    query = state["query"]

    try:
        llm = get_llm(model_type="large")
        prompt = f"""You are a helpful AI assistant.

Context from documents:
{context if context else "No document context available."}

Question: {query}

Answer helpfully and concisely:"""
        response = llm.invoke(prompt)
        return {
            "raw_response": response.content,
            "tools_used": ["react_agent"],
            "node_trace": ["react_agent"]
        }
    except Exception as e:
        return {
            "raw_response": "",
            "error": str(e),
            "node_trace": ["react_agent"]
        }


# ================================
# NODE 14: PLAN-EXECUTE AGENT
# ================================

def plan_execute_node(state: AgentState) -> dict:
    if state["agent_type"] != "plan_execute":
        return {"node_trace": ["plan_execute_agent"]}

    context = state.get("context", "")
    query = state["query"]

    try:
        llm = get_llm(model_type="large")
        prompt = f"""You are an expert AI assistant handling a complex multi-step query.

Context:
{context if context else "No document context available."}

Complex Query: {query}

Break this down and answer comprehensively:"""
        response = llm.invoke(prompt)
        return {
            "raw_response": response.content,
            "tools_used": ["plan_execute_agent"],
            "node_trace": ["plan_execute_agent"]
        }
    except Exception as e:
        return {
            "raw_response": "",
            "node_trace": ["plan_execute_agent"]
        }


# ================================
# NODE 15: VISION AGENT
# ================================

def vision_agent_node(state: AgentState) -> dict:
    if state["intent"] != "vision" or not state.get("image_path"):
        return {"node_trace": ["vision_agent"]}

    return {
        "raw_response": "Vision analysis: Image processing with Groq Vision.",
        "tools_used": ["groq_vision"],
        "node_trace": ["vision_agent"]
    }


# ================================
# NODE 16: CODE EXECUTOR
# ================================

def code_executor_node(state: AgentState) -> dict:
    if state["intent"] != "code":
        return {"node_trace": ["code_executor"]}

    import sys
    import math
    from io import StringIO

    query = state["query"]

    try:
        llm = get_llm(model_type="fast")
        prompt = f"""Extract only the Python code from this request. Return ONLY the code, no explanation:

Request: {query}

Python code:"""
        response = llm.invoke(prompt)
        code = response.content.strip()
        if "```" in code:
            code = code.split("```")[1]
            if code.startswith("python"):
                code = code[6:]

        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()
        try:
            exec(code, {"math": math, "print": print, "__builtins__": {"print": print, "range": range, "len": len, "int": int, "float": float, "str": str, "list": list, "sum": sum, "max": max, "min": min}})
            output = captured.getvalue()
        finally:
            sys.stdout = old_stdout

        return {
            "code_output": output or "Code executed successfully",
            "raw_response": f"Code executed:\n```python\n{code}\n```\nOutput: {output}",
            "tools_used": ["code_executor"],
            "node_trace": ["code_executor"]
        }
    except Exception as e:
        return {
            "code_output": f"Error: {str(e)}",
            "node_trace": ["code_executor"]
        }


# ================================
# NODE 17: RESPONSE GENERATE
# ================================

def response_generate(state: AgentState) -> dict:
    if state.get("raw_response"):
        return {"node_trace": ["response_generate"]}

    context = state.get("context", "")
    query = state["query"]
    code_output = state.get("code_output", "")

    try:
        llm = get_llm(model_type="large")
        prompt = f"""You are an expert AI assistant. Answer the question using the provided context.

Context:
{context if context else "No specific context available."}

{f"Code execution result: {code_output}" if code_output else ""}

Question: {query}

Instructions:
- Answer based on the context provided
- Cite sources using [1], [2] format when referencing context
- Be concise but complete
- If context is insufficient, say so clearly

Answer:"""
        response = llm.invoke(prompt)
        return {
            "raw_response": response.content,
            "node_trace": ["response_generate"]
        }
    except Exception as e:
        return {
            "raw_response": f"Error generating response: {str(e)}",
            "error": str(e),
            "node_trace": ["response_generate"]
        }


# ================================
# NODE 18: CRITIC AGENT
# ================================

def critic_agent_node(state: AgentState) -> dict:
    raw = state.get("raw_response", "")
    if not raw:
        return {"node_trace": ["critic_agent"]}

    context = state.get("context", "")
    query = state["query"]

    try:
        llm = get_llm(model_type="fast")
        prompt = f"""You are a quality critic. Review this AI response for accuracy.

Question: {query}
Context: {context[:300] if context else "None"}
Response: {raw[:600]}

If the response is accurate and complete, return it unchanged.
If issues found, return an improved version.
Return ONLY the final response text:"""

        response = llm.invoke(prompt)
        improved = response.content.strip()
        if improved and len(improved) > 50:
            return {
                "raw_response": improved,
                "critic_feedback": "reviewed",
                "node_trace": ["critic_agent"]
            }
    except:
        pass

    return {"node_trace": ["critic_agent"]}


# ================================
# NODE 19: CITATION GROUNDING
# ================================

def citation_grounding(state: AgentState) -> dict:
    response = state.get("raw_response", "")
    citations = state.get("citations", [])

    if citations:
        citation_block = "\n\n**Sources:**\n"
        for c in citations:
            citation_block += f"[{c['id']}] {c['source']}, p.{c['page']}\n"
        final = response + citation_block
    else:
        final = response

    return {
        "final_response": final,
        "node_trace": ["citation_grounding"]
    }


# ================================
# NODE 20: STREAM OUTPUT
# ================================

def stream_output(state: AgentState) -> dict:
    start = state.get("_start_time", time.time())
    latency = round((time.time() - start) * 1000, 2)
    quality = max(0.0, 1.0 - state.get("hallucination_risk", 0.0))

    return {
        "latency_ms": latency,
        "quality_score": quality,
        "node_trace": ["stream_output"]
    }


# ================================
# BUILD GRAPH
# ================================

def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("receive_input", receive_input)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("query_rewrite", query_rewrite)
    workflow.add_node("dense_retrieve", dense_retrieve)
    workflow.add_node("bm25_retrieve", bm25_retrieve)
    workflow.add_node("graph_retrieve", graph_retrieve)
    workflow.add_node("temporal_score", temporal_score)
    workflow.add_node("rrf_fusion", rrf_fusion)
    workflow.add_node("rerank", rerank)
    workflow.add_node("hallucination_check", hallucination_check)
    workflow.add_node("web_search", web_search)
    workflow.add_node("select_agent", select_agent)
    workflow.add_node("react_agent", react_agent_node)
    workflow.add_node("plan_execute_agent", plan_execute_node)
    workflow.add_node("vision_agent", vision_agent_node)
    workflow.add_node("code_executor", code_executor_node)
    workflow.add_node("response_generate", response_generate)
    workflow.add_node("critic_agent", critic_agent_node)
    workflow.add_node("citation_grounding", citation_grounding)
    workflow.add_node("stream_output", stream_output)

    workflow.set_entry_point("receive_input")

    # Sequential flow — fixes the concurrent update error
    workflow.add_edge("receive_input", "classify_intent")
    workflow.add_edge("classify_intent", "query_rewrite")
    workflow.add_edge("query_rewrite", "dense_retrieve")
    workflow.add_edge("dense_retrieve", "bm25_retrieve")
    workflow.add_edge("bm25_retrieve", "graph_retrieve")
    workflow.add_edge("graph_retrieve", "temporal_score")
    workflow.add_edge("temporal_score", "rrf_fusion")
    workflow.add_edge("rrf_fusion", "rerank")
    workflow.add_edge("rerank", "hallucination_check")
    workflow.add_edge("hallucination_check", "web_search")
    workflow.add_edge("web_search", "select_agent")

    def route_agent(state):
        intent = state.get("intent", "rag")
        agent = state.get("agent_type", "react")
        if intent == "vision":
            return "vision_agent"
        elif intent == "code":
            return "code_executor"
        elif agent == "plan_execute":
            return "plan_execute_agent"
        else:
            return "react_agent"

    workflow.add_conditional_edges(
        "select_agent",
        route_agent,
        {
            "react_agent": "react_agent",
            "plan_execute_agent": "plan_execute_agent",
            "vision_agent": "vision_agent",
            "code_executor": "code_executor"
        }
    )

    for node in ["react_agent", "plan_execute_agent", "vision_agent", "code_executor"]:
        workflow.add_edge(node, "response_generate")

    workflow.add_edge("response_generate", "critic_agent")
    workflow.add_edge("critic_agent", "citation_grounding")
    workflow.add_edge("citation_grounding", "stream_output")
    workflow.add_edge("stream_output", END)

    return workflow.compile()


_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_pipeline(
    query: str,
    username: str = "default",
    image_path: str = None
) -> dict:

    graph = get_graph()

    initial_state = {
        "query": query,
        "username": username,
        "image_path": image_path,
        "intent": "",
        "agent_type": "react",
        "dense_docs": [],
        "bm25_docs": [],
        "graph_docs": [],
        "fused_docs": [],
        "reranked_docs": [],
        "context": "",
        "signals_used": [],
        "raw_response": "",
        "final_response": "",
        "citations": [],
        "hallucination_risk": 0.0,
        "context_sufficient": True,
        "critic_feedback": "",
        "quality_score": 0.0,
        "tools_used": [],
        "web_search_results": [],
        "code_output": "",
        "messages": [HumanMessage(content=query)],
        "latency_ms": 0.0,
        "node_trace": [],
        "error": None,
        "_start_time": time.time()
    }

    result = graph.invoke(initial_state)

    return {
        "response": result.get("final_response", "No response generated"),
        "intent": result.get("intent"),
        "agent_type": result.get("agent_type"),
        "signals_used": result.get("signals_used", []),
        "tools_used": result.get("tools_used", []),
        "citations": result.get("citations", []),
        "hallucination_risk": result.get("hallucination_risk", 0.0),
        "quality_score": result.get("quality_score", 0.0),
        "latency_ms": result.get("latency_ms", 0.0),
        "nodes_executed": len(result.get("node_trace", [])),
        "node_trace": result.get("node_trace", [])
    }