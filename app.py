"""Web UI for the PDF assistant. Start it with:  streamlit run app.py

Streamlit runs this whole file again after every click or message. Anything that must
survive between runs (the graph, the chat, a paused question) lives in st.session_state.
"""
import os
import tempfile
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

st.set_page_config(page_title="Ask your PDF", page_icon="📄")
st.title("Ask your PDF")
st.caption("Answers come from your PDF, with page numbers. The web is searched only if you say yes.")

# ------------------------------------------------------------------ 1. API keys
load_dotenv(".env")
missing = [key for key in ("GOOGLE_API_KEY", "TAVILY_API_KEY") if not os.environ.get(key)]
if missing:
    with st.form("keys"):
        st.write("Enter your API keys to start. They are kept in memory and not saved.")
        values = {key: st.text_input(key, type="password") for key in missing}
        if st.form_submit_button("Continue") and all(values.values()):
            os.environ.update(values)
            st.rerun()
    st.stop()

import rag  # imported here because it needs the API keys

# ---------------------------------------------------------------- 2. PDF upload
state = st.session_state
uploaded = st.sidebar.file_uploader("Your PDF", type="pdf")
if uploaded is None:
    st.info("Upload a PDF in the sidebar to start.")
    st.stop()

if state.get("file_id") != uploaded.file_id:  # a new PDF: index it once
    with tempfile.TemporaryDirectory() as folder, st.spinner("Reading the PDF. A long one can take a few minutes."):
        path = str(Path(folder) / "upload.pdf")
        Path(path).write_bytes(uploaded.getvalue())
        try:
            graph = rag.build_graph(rag.build_vector_store(path))
        except Exception as error:
            st.error(str(error).replace(path, uploaded.name))  # show the real file name
            st.stop()
    state.file_id, state.graph, state.messages, state.pending = uploaded.file_id, graph, [], None

st.sidebar.success(f"Ready: {uploaded.name}")


# -------------------------------------------------------------- 3. Chat helpers
def show(message):
    """Draw one chat message, with its origin and sources."""
    with st.chat_message(message["role"]):
        st.markdown(message["text"].replace("$", "\\$"))  # otherwise "$" starts a math formula
        if message.get("origin") == "PDF":
            st.caption(f"Origin: PDF | Pages: {', '.join(map(str, message['sources']))}")
        elif message.get("origin") == "web":
            st.caption("Origin: web | Sources:\n" + "\n".join(f"- <{url}>" for url in message["sources"]))
        elif message.get("origin") == "none":
            st.caption("Origin: none")


def run_graph(graph_input, config):
    """Start or resume the graph, then save its answer or its question to the user."""
    try:
        with st.spinner("Thinking..."):
            result = state.graph.invoke(graph_input, config)
    except Exception as error:
        text = f"Something went wrong: {error}"
        if "429" in str(error):
            text = "The per-minute limit was reached. Wait a minute, then ask again."
        state.messages.append({"role": "assistant", "text": text})
        return

    if "__interrupt__" in result:  # the graph paused in ask_user
        state.pending = {"config": config, "text": result["__interrupt__"][0].value}
    else:
        state.messages.append({"role": "assistant", "text": result["answer"],
                               "origin": result["origin"], "sources": result["sources"]})


# ---------------------------------------------------------------------- 4. Chat
for message in state.messages:
    show(message)

# The graph is paused: show the buttons and resume with the user's choice.
if state.pending:
    pending = state.pending
    with st.chat_message("assistant"):
        st.write(pending["text"])
        yes = st.button("Yes, search the web", type="primary")
        no = st.button("No")
        if yes or no:
            state.pending = None
            run_graph(Command(resume=yes), pending["config"])
            st.rerun()

question = st.chat_input("Ask a question about the PDF", disabled=state.pending is not None)
if question:
    state.messages.append({"role": "user", "text": question})
    show(state.messages[-1])
    # The thread_id tells the checkpointer which paused run to resume.
    run_graph({"question": question}, {"configurable": {"thread_id": str(uuid.uuid4())}})
    st.rerun()
