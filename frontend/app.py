import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main-title{font-size:1.8rem;font-weight:700;background:linear-gradient(90deg,#667eea,#764ba2);
-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.metric-row{display:flex;gap:12px;margin:8px 0}
.badge{background:#1e1e2e;color:#a9b1d6;padding:2px 10px;border-radius:20px;font-size:11px;margin:2px}
.signal-on{background:#1a3a2a;color:#4ade80;padding:2px 8px;border-radius:4px;font-size:11px;margin:2px}
.signal-off{background:#2a1a1a;color:#666;padding:2px 8px;border-radius:4px;font-size:11px;margin:2px;opacity:0.5}
</style>
""", unsafe_allow_html=True)

# ================================
# SESSION STATE
# ================================
for k, v in {
    "messages": [],
    "total_queries": 0,
    "avg_latencies": [],
    "hallucination_scores": [],
    "signals_counts": [],
    "nodes_executed": []
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ================================
# SIDEBAR
# ================================
with st.sidebar:
    st.markdown("## ⚙️ System Config")
    st.markdown("**Free APIs Only**")

    groq_key = st.text_input("Groq API Key", type="password",
        value=__import__('os').getenv("GROQ_API_KEY", ""))
    tavily_key = st.text_input("Tavily API Key", type="password",
        value=__import__('os').getenv("TAVILY_API_KEY", ""))

    if groq_key:
        __import__('os').environ["GROQ_API_KEY"] = groq_key
    if tavily_key:
        __import__('os').environ["TAVILY_API_KEY"] = tavily_key

    st.markdown("---")
    st.markdown("### 📊 Live Metrics")

    if st.session_state.avg_latencies:
        avg_lat = sum(st.session_state.avg_latencies) / len(st.session_state.avg_latencies)
        avg_hal = sum(st.session_state.hallucination_scores) / max(len(st.session_state.hallucination_scores), 1)
        avg_sig = sum(st.session_state.signals_counts) / max(len(st.session_state.signals_counts), 1)
        avg_nodes = sum(st.session_state.nodes_executed) / max(len(st.session_state.nodes_executed), 1)

        col1, col2 = st.columns(2)
        col1.metric("Queries", st.session_state.total_queries)
        col2.metric("Avg Latency", f"{int(avg_lat)}ms")
        col1.metric("Hallucination", f"{avg_hal*100:.0f}%")
        col2.metric("Avg Signals", f"{avg_sig:.1f}/4")
        st.metric("Avg Nodes Fired", f"{avg_nodes:.0f}/20")
    else:
        st.caption("Ask a question to see live metrics")

    st.markdown("---")
    st.markdown("### 📄 Documents")
    uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded:
        docs_dir = Path(__file__).parent.parent / "documents"
        docs_dir.mkdir(exist_ok=True)
        fp = docs_dir / uploaded.name
        with open(fp, "wb") as f:
            f.write(uploaded.read())
        with st.spinner("Ingesting + building knowledge graph..."):
            try:
                from backend.ingest import ingest_documents
                n = ingest_documents()
                st.success(f"✅ Indexed {n} chunks + graph built")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    if st.button("🧪 Run Evaluation", use_container_width=True):
        with st.spinner("Running 18-metric evaluation..."):
            try:
                from backend.evaluation.dashboard import EvaluationDashboard
                d = EvaluationDashboard()
                results = d.run_full_benchmark(n=5)
                st.json({k: v for k, v in results.items() if k != "detailed_results"})
            except Exception as e:
                st.error(f"Eval error: {e}")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.session_state.avg_latencies = []
        st.session_state.hallucination_scores = []
        st.session_state.signals_counts = []
        st.session_state.nodes_executed = []
        st.rerun()

# ================================
# MAIN UI
# ================================
st.markdown('<h1 class="main-title">🚀 Enterprise Multimodal Agentic RAG</h1>', unsafe_allow_html=True)
st.markdown("*20-node LangGraph · 4-signal hybrid retrieval · GraphRAG · 18-metric evaluation · 100% free APIs*")
st.divider()

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            cols = st.columns([3, 1, 1, 1, 1])
            with cols[0]:
                signals = meta.get("signals_used", [])
                signal_html = ""
                for sig in ["dense_bge", "bm25_sparse", "graphrag", "temporal"]:
                    cls = "signal-on" if sig in signals else "signal-off"
                    label = {"dense_bge": "Dense", "bm25_sparse": "BM25",
                             "graphrag": "Graph", "temporal": "Temporal"}[sig]
                    signal_html += f'<span class="{cls}">{label}</span>'
                st.markdown(signal_html, unsafe_allow_html=True)
            with cols[1]:
                st.caption(f"⚡ {meta.get('latency_ms', 0):.0f}ms")
            with cols[2]:
                hal = meta.get("hallucination_risk", 0)
                color = "🟢" if hal < 0.3 else "🟡" if hal < 0.6 else "🔴"
                st.caption(f"{color} Hal: {hal:.2f}")
            with cols[3]:
                st.caption(f"🧠 {meta.get('agent_type', 'react')}")
            with cols[4]:
                st.caption(f"📍 {meta.get('nodes_executed', 0)}/20 nodes")

# Chat input
if prompt := st.chat_input("Ask anything — documents, web, code, images..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running 20-node pipeline..."):
            try:
                from backend.agents.langgraph_pipeline import run_pipeline
                result = run_pipeline(prompt, username="user")
                response = result.get("response", "No response")
                st.markdown(response)

                # Show retrieval signals
                signals = result.get("signals_used", [])
                signal_html = ""
                for sig in ["dense_bge", "bm25_sparse", "graphrag", "temporal"]:
                    cls = "signal-on" if sig in signals else "signal-off"
                    label = {"dense_bge":"Dense","bm25_sparse":"BM25","graphrag":"Graph","temporal":"Temporal"}[sig]
                    signal_html += f'<span class="{cls}">{label}</span>'
                st.markdown(signal_html, unsafe_allow_html=True)

                cols = st.columns(4)
                cols[0].caption(f"⚡ {result.get('latency_ms', 0):.0f}ms")
                hal = result.get("hallucination_risk", 0)
                color = "🟢" if hal < 0.3 else "🟡" if hal < 0.6 else "🔴"
                cols[1].caption(f"{color} Hallucination: {hal:.2f}")
                cols[2].caption(f"🧠 Agent: {result.get('agent_type', 'react')}")
                cols[3].caption(f"📍 Nodes: {result.get('nodes_executed', 0)}/20")

                # Update stats
                st.session_state.total_queries += 1
                st.session_state.avg_latencies.append(result.get("latency_ms", 0))
                st.session_state.hallucination_scores.append(result.get("hallucination_risk", 0))
                st.session_state.signals_counts.append(len(result.get("signals_used", [])))
                st.session_state.nodes_executed.append(result.get("nodes_executed", 0))

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "meta": result
                })

            except Exception as e:
                err = f"❌ Error: {e}\n\nCheck your .env file has GROQ_API_KEY set."
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
