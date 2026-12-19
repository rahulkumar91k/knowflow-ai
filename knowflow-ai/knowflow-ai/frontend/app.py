"""KnowFlow AI: Streamlit frontend. Run with: streamlit run frontend/app.py"""
import html
import json
import os

import pandas as pd
import requests
import streamlit as st

API = os.getenv("KNOWFLOW_API", "http://localhost:8000")
USER_AVATAR, BOT_AVATAR = "🧑‍💻", "✨"

st.set_page_config(page_title="KnowFlow AI", page_icon="✨", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Sora:wght@600;700&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 520px at 8% -8%, rgba(124,108,255,.28), transparent 60%),
    radial-gradient(760px 480px at 100% 2%, rgba(56,225,201,.16), transparent 55%),
    #080C1A;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 960px; padding-top: 2rem; padding-bottom: 6rem; }

/* sidebar */
[data-testid="stSidebar"] { background: rgba(16,22,51,.72); border-right: 1px solid rgba(255,255,255,.07); }
.brand { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.5rem; letter-spacing: -.02em;
  background: linear-gradient(95deg, #B7AEFF, #38E1C9); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.tagline { color: #8E97B8; font-size: .82rem; margin: .1rem 0 1rem; }
.pill { display: inline-flex; align-items: center; gap: .45rem; padding: .22rem .65rem; margin: 0 .35rem .35rem 0;
  border-radius: 999px; font-size: .76rem; color: #C9CFEA; background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09); }
.dot { width: 7px; height: 7px; border-radius: 50%; }
.dot.on { background: #38E1C9; box-shadow: 0 0 9px #38E1C9; }
.dot.off { background: #FF6B8A; box-shadow: 0 0 9px #FF6B8A; }

/* hero */
.hero { text-align: center; padding: 3.2rem 0 1.6rem; }
.hero h1 { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 2.9rem; letter-spacing: -.03em; line-height: 1.1; margin: 0 0 .9rem;
  background: linear-gradient(100deg, #FFFFFF 10%, #B7AEFF 55%, #38E1C9 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: #98A1C4; font-size: 1.05rem; max-width: 34rem; margin: 0 auto; line-height: 1.6; }

/* chat bubbles */
[data-testid="stChatMessage"] { border-radius: 20px; padding: 1rem 1.25rem; margin-bottom: .85rem;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.08); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: linear-gradient(135deg, rgba(124,108,255,.34), rgba(88,70,220,.2)); border-color: rgba(124,108,255,.45); }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { border-left: 3px solid #38E1C9; }
[data-testid="stChatInput"] { border-radius: 18px; border: 1px solid rgba(124,108,255,.55); background: rgba(16,22,51,.9);
  box-shadow: 0 0 28px rgba(124,108,255,.18); }

/* citations: the signature element */
.src { border: 1px solid rgba(255,255,255,.08); border-left: 3px solid #7C6CFF; background: rgba(8,12,26,.6);
  border-radius: 12px; padding: .7rem .95rem; margin: .55rem 0; }
.src-head { display: flex; align-items: center; gap: .55rem; font-size: .88rem; color: #E6E9F5; }
.chip { min-width: 1.5rem; text-align: center; padding: .05rem .4rem; border-radius: 7px; font-weight: 600; font-size: .78rem; color: #080C1A;
  background: linear-gradient(135deg, #B7AEFF, #38E1C9); }
.match { margin-left: auto; font-size: .76rem; color: #38E1C9; }
.src-text { margin-top: .5rem; color: #9AA3C6; font-size: .84rem; line-height: 1.55; }
.meta { color: #6F78A0; font-size: .76rem; margin-top: .3rem; }

/* metric cards */
.metric { padding: 1.1rem 1.2rem; border-radius: 18px; background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.08); margin-bottom: 1rem; }
.metric .v { font-family: 'Sora', sans-serif; font-size: 2rem; font-weight: 700; color: #F2F4FF; }
.metric .l { color: #8E97B8; font-size: .85rem; }

/* controls */
.stButton > button { border-radius: 12px; border: 1px solid rgba(255,255,255,.12); background: rgba(255,255,255,.05); color: #E6E9F5; }
.stButton > button:hover { border-color: #7C6CFF; color: #fff; }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #7C6CFF, #5B49E8); border: none; }
.docrow { padding: .15rem 0; }
.docname { font-weight: 500; color: #E6E9F5; }
.docsub { font-size: .78rem; color: #7F89AE; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("conv_id", None)
ss.setdefault("messages", [])
ss.setdefault("pending", None)


def call(method, path, timeout=60, **kwargs):
    """Call the backend. Returns (data, error_message)."""
    try:
        r = requests.request(method, f"{API}{path}", timeout=timeout, **kwargs)
    except requests.RequestException:
        return None, f"Cannot reach the backend at {API}. Start it with: uvicorn backend.main:app"
    if r.status_code >= 400:
        try:
            return None, str(r.json().get("detail", r.text))
        except ValueError:
            return None, r.text
    return (r.json() if r.content else {}), None


def pill(label, ok):
    return f'<span class="pill"><span class="dot {"on" if ok else "off"}"></span>{html.escape(label)}</span>'


def metric(value, label):
    return f'<div class="metric"><div class="v">{value}</div><div class="l">{label}</div></div>'


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            page = f" (page {s['page']})" if s.get("page") else ""
            excerpt = html.escape(s["text"][:420]) + ("…" if len(s["text"]) > 420 else "")
            st.markdown(
                f'<div class="src"><div class="src-head"><span class="chip">{i}</span>'
                f'<b>{html.escape(s["filename"])}</b>{page}'
                f'<span class="match">{s["score"]:.0%} match</span></div>'
                f'<div class="src-text">{excerpt}</div></div>',
                unsafe_allow_html=True,
            )


def stream_answer(question, state, placeholder):
    """Generator for st.write_stream: reads NDJSON events from /chat/stream."""
    payload = {"question": question, "conversation_id": ss.conv_id,
               "document_ids": ss.get("scope") or None, "mode": ss.get("mode", "hybrid")}
    first_token = True
    try:
        with requests.post(f"{API}/chat/stream", json=payload, stream=True, timeout=(5, 300)) as r:
            if r.status_code >= 400:
                yield f"⚠️ {r.json().get('detail', 'Request failed')}"
                return
            for line in r.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                kind = event["type"]
                if kind == "meta":
                    state["conversation_id"] = event["conversation_id"]
                elif kind == "sources":
                    state["sources"] = event["sources"]
                    n = len(event["sources"])
                    placeholder.markdown(f"🔎 *Found {n} relevant passage{'s' if n != 1 else ''}. Writing the answer…*")
                elif kind == "token":
                    if first_token:
                        placeholder.empty()
                        first_token = False
                    yield event["text"]
                elif kind == "error":
                    placeholder.empty()
                    yield f"⚠️ {event['message']}"
                elif kind == "done":
                    state["message_id"], state["latency_ms"] = event["message_id"], event["latency_ms"]
    except requests.RequestException:
        placeholder.empty()
        yield f"⚠️ Cannot reach the backend at {API}."


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown('<div class="brand">KnowFlow AI</div>'
                '<div class="tagline">Ask your documents. Everything stays on this machine.</div>',
                unsafe_allow_html=True)
    page = st.radio("Navigate", ["💬 Chat", "📚 Knowledge base", "📊 Insights"], label_visibility="collapsed")

    status, _ = call("GET", "/system/status", timeout=5)
    if status:
        ollama = status["ollama"]
        st.markdown(pill("Backend online", True) + pill("Ollama running", ollama["running"])
                    + pill(f"{ollama['model']} ready" if ollama["model_ready"] else f"{ollama['model']} missing",
                           ollama["model_ready"]), unsafe_allow_html=True)
        if ollama["running"] and not ollama["model_ready"]:
            st.caption(f"Run `ollama pull {ollama['model']}` in a terminal.")
        elif not ollama["running"]:
            st.caption("Start Ollama with `ollama serve`.")
    else:
        st.markdown(pill("Backend offline", False), unsafe_allow_html=True)
        st.caption("Start it with `uvicorn backend.main:app`.")

    if page == "💬 Chat":
        st.divider()
        if st.button("＋ New chat", use_container_width=True, type="primary"):
            ss.conv_id, ss.messages = None, []
            st.rerun()
        docs, _ = call("GET", "/documents")
        ready = {d["id"]: d["filename"] for d in (docs or []) if d["status"] == "ready"}
        ss.scope = st.multiselect("Search in", list(ready), format_func=ready.get, placeholder="All documents")
        ss.mode = st.selectbox("Retrieval", ["hybrid", "vector"],
                               format_func=lambda m: "Hybrid (semantic + keyword)" if m == "hybrid" else "Semantic only")
        convs, _ = call("GET", "/conversations")
        if convs:
            st.caption("Recent chats")
            for c in convs[:8]:
                if st.button(c["title"][:34], key=f"conv_{c['id']}", use_container_width=True):
                    data, _ = call("GET", f"/conversations/{c['id']}")
                    if data:
                        ss.conv_id = c["id"]
                        ss.messages = [{"role": m["role"], "content": m["content"], "sources": m["sources"],
                                        "message_id": m["id"], "latency_ms": m["latency_ms"]}
                                       for m in data["messages"]]
                        st.rerun()
            if ss.conv_id and st.button("🗑 Delete this chat", use_container_width=True):
                call("DELETE", f"/conversations/{ss.conv_id}")
                ss.conv_id, ss.messages = None, []
                st.rerun()


# ---------------- chat page ----------------
def chat_page():
    docs, _ = call("GET", "/documents")
    has_docs = any(d["status"] == "ready" for d in (docs or []))

    if not ss.messages:
        st.markdown('<div class="hero"><h1>Ask your documents anything.</h1>'
                    '<p>Every answer comes with the passage and page it was taken from. '
                    'Models and data run locally, so nothing leaves your computer.</p></div>',
                    unsafe_allow_html=True)
        if has_docs:
            cols = st.columns(3)
            ideas = ["How many leave days can I carry forward?", "What should I do if the VPN shows error 809?",
                     "How fast must a security incident be reported?"]
            for col, idea in zip(cols, ideas):
                if col.button(idea, use_container_width=True):
                    ss.pending = idea
                    st.rerun()
        else:
            st.info("No documents yet. Open **Knowledge base** and upload a PDF, DOCX, TXT or Markdown file.")

    for m in ss.messages:
        with st.chat_message(m["role"], avatar=USER_AVATAR if m["role"] == "user" else BOT_AVATAR):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources(m.get("sources"))
                mid = m.get("message_id")
                if mid:
                    a, b, c = st.columns([1, 1, 8])
                    if a.button("👍", key=f"up_{mid}"):
                        call("POST", "/feedback", json={"message_id": mid, "rating": 1})
                        st.toast("Thanks for the feedback")
                    if b.button("👎", key=f"down_{mid}"):
                        call("POST", "/feedback", json={"message_id": mid, "rating": -1})
                        st.toast("Thanks for the feedback")
                    if m.get("latency_ms"):
                        c.markdown(f'<div class="meta">answered in {m["latency_ms"] / 1000:.1f}s</div>',
                                   unsafe_allow_html=True)

    question = st.chat_input("Ask a question about your documents…") or ss.pending
    ss.pending = None
    if not question:
        return

    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        placeholder = st.empty()
        placeholder.markdown("🔎 *Searching your documents…*")
        state = {}
        answer = st.write_stream(stream_answer(question, state, placeholder))
    ss.conv_id = state.get("conversation_id", ss.conv_id)
    ss.messages.append({"role": "assistant", "content": answer, "sources": state.get("sources", []),
                        "message_id": state.get("message_id"), "latency_ms": state.get("latency_ms")})
    st.rerun()


# ---------------- knowledge base page ----------------
def knowledge_page():
    st.markdown("## Knowledge base")
    st.caption("Files are split into passages, embedded locally and stored in ChromaDB.")
    files = st.file_uploader("Add documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if files and st.button("Index documents", type="primary"):
        with st.spinner("Reading, chunking and embedding. The first run downloads a small embedding model."):
            results, err = call("POST", "/documents/upload", timeout=1800,
                                files=[("files", (f.name, f.getvalue())) for f in files])
        if err:
            st.error(err)
        else:
            for r in results:
                if r["status"] == "ready":
                    st.success(f"{r['filename']}: indexed {r['chunks']} passages")
                else:
                    st.warning(f"{r['filename']}: {r.get('error', r['status'])}")

    docs, err = call("GET", "/documents")
    if err:
        st.error(err)
        return
    query = st.text_input("Filter documents", placeholder="Type part of a file name")
    shown = [d for d in docs if query.lower() in d["filename"].lower()]
    if not shown:
        st.info("No documents to show yet.")
    for d in shown:
        c1, c2, c3, c4 = st.columns([5, 2, 1, 1])
        sub = f'{d["file_type"].upper()}, {d["file_size"] / 1024:.0f} KB, {d["chunk_count"]} passages'
        c1.markdown(f'<div class="docrow"><div class="docname">{html.escape(d["filename"])}</div>'
                    f'<div class="docsub">{sub}</div></div>', unsafe_allow_html=True)
        c2.markdown(pill(d["status"], d["status"] == "ready"), unsafe_allow_html=True)
        if d.get("error"):
            c2.caption(d["error"])
        if c3.button("↻", key=f"re_{d['id']}", help="Re-index"):
            with st.spinner("Re-indexing…"):
                call("POST", f"/documents/{d['id']}/reindex", timeout=900)
            st.rerun()
        if c4.button("🗑", key=f"del_{d['id']}", help="Delete"):
            call("DELETE", f"/documents/{d['id']}")
            st.rerun()


# ---------------- insights page ----------------
def insights_page():
    st.markdown("## Insights")
    data, err = call("GET", "/analytics")
    if err:
        st.error(err)
        return
    rated = data["feedback_up"] + data["feedback_down"]
    latency = f'{data["avg_latency_ms"] / 1000:.1f}s' if data["avg_latency_ms"] else "none yet"
    helpful = f'{data["feedback_up"] / rated:.0%}' if rated else "none yet"
    cols = st.columns(3)
    cards = [(data["documents"], "Documents"), (data["chunks"], "Indexed passages"),
             (data["conversations"], "Conversations"), (data["questions"], "Questions asked"),
             (latency, "Average answer time"), (helpful, "Rated helpful")]
    for i, (value, label) in enumerate(cards):
        cols[i % 3].markdown(metric(value, label), unsafe_allow_html=True)
    st.markdown("#### Most cited documents")
    if data["top_documents"]:
        frame = pd.DataFrame({"citations": [d["count"] for d in data["top_documents"]]},
                             index=[d["filename"] for d in data["top_documents"]])
        st.bar_chart(frame, color="#7C6CFF")
    else:
        st.caption("Ask a few questions and the most cited documents will show up here.")


{"💬 Chat": chat_page, "📚 Knowledge base": knowledge_page, "📊 Insights": insights_page}[page]()
