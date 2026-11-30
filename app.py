"""
BookMind — Streamlit AI Textbook Companion Interface
Offline Question-Answering System for 'Object-Oriented Modeling and Design with UML' (2nd Ed.)
"""

import streamlit as st
from config import EMBEDDING_MODEL_NAME, LLM_MODEL, TOP_K_FINAL
from rag import RAGPipeline

# Page configuration
st.set_page_config(
    page_title="BookMind — AI Textbook Companion",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling: Modern Academic Dark Navy Aesthetic
st.markdown(
    """
    <style>
    /* Global Background & Font */
    .stApp {
        background-color: #0B0F19;
        color: #E2E8F0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Sidebar Background */
    [data-testid="stSidebar"] {
        background-color: #0F172A !important;
        border-right: 1px solid #1E293B;
    }

    /* Header Container */
    .brand-container {
        padding: 1.25rem 1.5rem;
        background: linear-gradient(135deg, #131D31 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .brand-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 1rem;
        font-weight: 400;
        color: #94A3B8;
        margin-top: 0.35rem;
    }
    .badge-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.75rem;
    }
    .hero-pill {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        background-color: rgba(59, 130, 246, 0.15);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    .hero-pill-green {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    /* Citation Badges */
    .citation-container {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.4rem;
        margin-bottom: 0.8rem;
    }
    .citation-tag {
        display: inline-block;
        background-color: #1E293B;
        color: #93C5FD;
        border: 1px solid #3B82F6;
        padding: 0.25rem 0.65rem;
        border-radius: 12px;
        font-size: 0.82rem;
        font-weight: 500;
    }

    /* Backend Badges */
    .backend-tag-qwen {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 0.2rem 0.55rem;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .backend-tag-slm {
        display: inline-block;
        background-color: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 0.2rem 0.55rem;
        border-radius: 8px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }

    /* Passage Card */
    .passage-box {
        background-color: #0F172A;
        border-left: 3px solid #3B82F6;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.8rem;
        font-size: 0.86rem;
        color: #CBD5E1;
        line-height: 1.55;
    }

    /* Sidebar Headings */
    .sidebar-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.15rem;
    }
    .sidebar-sub {
        font-size: 0.82rem;
        color: #94A3B8;
        margin-bottom: 1rem;
    }

    /* Expander Dark Styling */
    div[data-testid="stExpander"] {
        border: 1px solid #1E293B !important;
        border-radius: 8px !important;
        background-color: #0D1322 !important;
        margin-bottom: 0.6rem;
    }
    div[data-testid="stExpander"] details summary {
        color: #E2E8F0 !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Initializing BookMind hybrid index...")
def get_rag_pipeline():
    """Loads and caches the hybrid retriever and generation backends in memory."""
    pipeline = RAGPipeline()
    pipeline.retriever.load()
    return pipeline


# Pipeline initialization with error protection
pipeline = None
init_error = None
try:
    pipeline = get_rag_pipeline()
except Exception as e:
    init_error = str(e)

# ==========================================
# 1. SIDEBAR: Compact, Functional & Clean
# ==========================================
with st.sidebar:
    # 1.1 Branding
    st.markdown('<div class="sidebar-header">📚 BookMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">AI Textbook Companion for OOAD</div>', unsafe_allow_html=True)

    # 1.2 New Chat Action
    if st.button("🧹 Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("<hr style='margin: 0.75rem 0; border-color: #1E293B;'>", unsafe_allow_html=True)

    # 1.3 Generation Backend Selector
    st.markdown("**Generation Backend**")
    backend_choice = st.radio(
        "Active Generation Engine:",
        options=[
            "Ollama Qwen3 4B (Verified)",
            "BookMind Custom SLM (Experimental)",
        ],
        index=0,
        help="Choose between reliable Qwen3 4B via Ollama or our locally trained 3.22M parameter BookMindTransformer v2.",
        label_visibility="collapsed",
    )
    backend_key = "custom_slm" if "Custom" in backend_choice else "qwen"

    # 1.4 Backend Status Pill
    if backend_key == "qwen":
        st.markdown(
            """
            <div style="background-color: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 8px; padding: 0.5rem 0.75rem; margin: 0.3rem 0 1rem 0;">
                <span style="color: #34D399; font-weight: 600; font-size: 0.82rem;">🟢 Ollama Qwen3 4B Active</span>
                <div style="color: #94A3B8; font-size: 0.73rem; margin-top: 0.2rem;">Local Apple Silicon • Grounded Synthesis</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div style="background-color: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.3); border-radius: 8px; padding: 0.5rem 0.75rem; margin: 0.3rem 0 1rem 0;">
                <span style="color: #FBBF24; font-weight: 600; font-size: 0.82rem;">⚡ Custom BookMind-SLM v2 Active</span>
                <div style="color: #94A3B8; font-size: 0.73rem; margin-top: 0.2rem;">3.22M Params (MPS) • Experimental Local Model</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 1.5 Quick Textbook Topics (Sample Questions)
    st.markdown("**💡 Quick Textbook Topics**")
    sample_queries = [
        "What is object-oriented modeling?",
        "Explain the difference between aggregation and composition.",
        "What is polymorphism and how does dynamic binding support it?",
        "What is the purpose of statecharts in dynamic modeling?",
        "How are classes mapped to tables in relational databases?",
    ]
    for idx, sq in enumerate(sample_queries):
        btn_label = sq if len(sq) <= 40 else sq[:37] + "..."
        if st.button(btn_label, key=f"sq_{idx}", use_container_width=True):
            st.session_state["queued_query"] = sq
            st.rerun()

    st.markdown("<hr style='margin: 0.75rem 0; border-color: #1E293B;'>", unsafe_allow_html=True)

    # 1.6 Developer Diagnostics (Collapsed by default)
    with st.expander("🛠️ System Diagnostics", expanded=False):
        st.caption(
            f"- **Corpus:** 501 pages (377 chunks)\n"
            f"- **Embeddings:** `{EMBEDDING_MODEL_NAME}`\n"
            f"- **Dense Index:** FAISS (384-dim, cosine)\n"
            f"- **Sparse Index:** BM25 (RRF $k=60$)\n"
            f"- **Custom SLM:** `bookmind_sft_v2_best.pt`\n"
            f"- **Hardware:** Apple Silicon Metal (MPS)"
        )


# ==========================================
# 2. MAIN HEADER & BRANDING
# ==========================================
st.markdown(
    """
    <div class="brand-container">
        <h1 class="brand-title">📚 BookMind</h1>
        <div class="brand-subtitle">Your AI-powered textbook companion for <i>Object-Oriented Modeling and Design with UML</i> (2nd Edition)</div>
        <div class="badge-pill-row">
            <span class="hero-pill-green">Verified Textbook Grounding</span>
            <span class="hero-pill">100% Offline Local Inference</span>
            <span class="hero-pill">Hybrid RRF Retrieval (FAISS + BM25)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if init_error:
    st.error(
        f"⚠️ **Initialization Error:** Could not initialize the BookMind RAG pipeline.\n\n"
        f"Details: `{init_error}`\n\n"
        "Please ensure `data/vectorstore/` contains valid FAISS, BM25, and metadata index files."
    )
    st.stop()


# ==========================================
# 3. CONVERSATION STATE & RENDERING
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

# Single unified loop: render complete conversation history
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(f"**{msg['content']}**")
        else:
            backend_used = msg.get("backend", "qwen")
            if backend_used == "custom_slm":
                st.markdown('<span class="backend-tag-slm">⚡ BookMind-SLM v2 (Experimental)</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="backend-tag-qwen">🟢 Ollama Qwen3 4B (Verified)</span>', unsafe_allow_html=True)

            # 1. Concise Grounded Answer (Primary view)
            st.markdown(msg["content"])

            # 2. Clean Source Citations
            if msg.get("citations"):
                st.markdown("<div style='margin-top: 0.4rem; font-size: 0.85rem; font-weight: 600; color: #94A3B8;'>Sources:</div>", unsafe_allow_html=True)
                cit_html = "".join([f'<span class="citation-tag">📖 {cit}</span>' for cit in msg["citations"]])
                st.markdown(f'<div class="citation-container">{cit_html}</div>', unsafe_allow_html=True)

            # 3. User-Controlled Detailed Explanation (Collapsed by Default)
            with st.expander("📖 Want a detailed explanation? Expand here.", expanded=False):
                if msg.get("detailed_answer"):
                    st.markdown(msg["detailed_answer"])
                else:
                    if st.button("✨ Generate In-Depth Academic Breakdown", key=f"btn_det_{idx}"):
                        with st.spinner("Synthesizing comprehensive academic breakdown from textbook passages..."):
                            det_text, _ = pipeline.generate_detailed(
                                question=msg["question"],
                                context_text=msg["context_text"],
                                citations=msg.get("citations", []),
                                backend=backend_used,
                            )
                            msg["detailed_answer"] = det_text
                            st.rerun()

            # 4. Verified Textbook Evidence Expander (Collapsed by Default)
            if msg.get("retrieved_chunks"):
                chunks = msg["retrieved_chunks"]
                with st.expander(f"🔍 View {len(chunks)} Verified Textbook Passages", expanded=False):
                    for c_idx, chunk in enumerate(chunks, 1):
                        p_start = chunk.get("page_start")
                        p_end = chunk.get("page_end")
                        p_str = f"Page {p_start}" if p_start == p_end else f"Pages {p_start}–{p_end}"
                        flags = []
                        if chunk.get("contains_table"):
                            flags.append("📊 Table")
                        if chunk.get("contains_figure"):
                            flags.append("🖼️ Figure")
                        if chunk.get("contains_code"):
                            flags.append("💻 Code")
                        flag_str = f" [{' | '.join(flags)}]" if flags else ""

                        st.markdown(
                            f"""
                            <div class="passage-box">
                                <b>Passage {c_idx}: {chunk.get('chapter', 'General')}, {chunk.get('section', '')} ({p_str})</b>{flag_str}<br>
                                <div style="margin-top: 0.3rem; white-space: pre-wrap;">{chunk['text']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )


# ==========================================
# 4. CHAT INPUT & EXECUTION
# ==========================================
user_query = st.chat_input("Ask a question about Object-Oriented Modeling and Design...")
if "queued_query" in st.session_state and st.session_state["queued_query"]:
    user_query = st.session_state.pop("queued_query")

if user_query:
    clean_query = user_query.strip()
    if clean_query:
        # Append user question
        st.session_state.messages.append({"role": "user", "content": clean_query})

        # Query pipeline with spinner
        backend_label = "Custom BookMind-SLM v2" if backend_key == "custom_slm" else "Ollama Qwen3 4B"
        with st.spinner(f"Consulting textbook index & synthesizing concise answer via {backend_label}..."):
            result = pipeline.query(clean_query, top_k=TOP_K_FINAL, backend=backend_key)

        # Append assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "question": clean_query,
            "content": result["answer"],
            "citations": result.get("citations", []),
            "retrieved_chunks": result.get("retrieved_chunks", []),
            "context_text": result.get("context_text", ""),
            "detailed_answer": None,
            "backend": result.get("backend", backend_key),
        })

        # Rerun to cleanly render through the unified conversation loop
        st.rerun()
