# main.py — Café Menu/Policy Q&A: imperative LangChain RAG mini-pipeline (Session 31 assignment)
#
# Deliberately IMPERATIVE, not LCEL. No "|" chain composition — every step is a plain function
# call in sequence: retrieve -> assemble delimited prompt -> call Groq -> return string.
# That makes each stage independently debuggable (print the docs, print the assembled prompt,
# print the raw Groq response) instead of a black-box pipe.
#
# Two-path structure, same as the RAG pattern from lecture31.py:
#   PREPARE (ingest)  — run once: load policies/ -> split -> embed -> store in Chroma
#   ANSWER (query)    — run per question: retrieve top-k -> build prompt -> generate
#
# PREREQUISITES:
#   python3 -m venv venv && source venv/bin/activate
#   pip install -r requirements.txt
#   echo 'GROQ_API_KEY=your-key-here' > .env

import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# ---------------------------------------------------------------------------
# CONSTANTS — same embedding model / collection name must be used at ingest and query time.
# ---------------------------------------------------------------------------
POLICY_DIR = Path("policies")
CHROMA_DIR = Path("chroma_db")
COLLECTION_NAME = "cafe_policy_docs"
EMBEDDING_MODEL = "thenlper/gte-large"
TOP_K = 2

# System message enforces the grounding rules: answer only from context, refuse honestly when
# the context doesn't cover it, and never leak the delimiter scaffolding into the reply.
RAG_SYSTEM_PROMPT = """You are a café assistant that answers questions about menu and store policy.
Answer ONLY using the information given in the ##context section below.
If the context does not contain the answer, reply exactly: I don't know
Never mention "context", "##context", "##question", or any delimiter in your reply.
Keep the answer short and factual — no invented details, no guessing, no outside knowledge."""


# ===========================================================================
# PREPARE / INGEST — load policies/, split, embed, store in Chroma. Returns a retriever.
# ===========================================================================
def build_retriever():
    loader = DirectoryLoader(
        str(POLICY_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} policy document(s) from '{POLICY_DIR}'")

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=40)
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunk(s)")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )
    print(f"Stored {len(chunks)} chunk(s) in collection '{COLLECTION_NAME}' at '{CHROMA_DIR}'")

    return vector_store.as_retriever(search_kwargs={"k": TOP_K})


# ===========================================================================
# ANSWER PATH — imperative: retrieve, format, assemble delimited prompt, generate.
# ===========================================================================
def format_docs(docs) -> str:
    """Join retrieved chunk text into one context string, blank line between chunks."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_user_message(context: str, question: str) -> str:
    """Delimited layout so the model can clearly separate retrieved facts from the ask."""
    return f"##context\n{context}\n\n##question\n{question}"


def answer_question(question: str, retriever, llm) -> str:
    # get_relevant_documents is the explicit imperative retrieval call for this assignment
    # (as opposed to invoking it inside an LCEL chain step).
    docs = retriever.get_relevant_documents(question)
    context = format_docs(docs)
    user_message = build_user_message(context, question)

    messages = [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as exc:  # noqa: BLE001 — any API/network failure must not crash the script
        return f"[error] could not generate an answer right now: {exc}"


# ===========================================================================
# DRIVER
# ===========================================================================
def main() -> None:
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set. Add it to a .env file: GROQ_API_KEY=your-key-here")

    retriever = build_retriever()
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    questions = [
        "What time does the café close on weekdays?",       # Q1 — in corpus (opening_hours.md)
        "What is the employee yoga class schedule?",         # Q2 — not in corpus, must refuse honestly
    ]

    print("=" * 72)
    for i, question in enumerate(questions, start=1):
        answer = answer_question(question, retriever, llm)
        print(f"\nQ{i}: {question}")
        print(f"A{i}: {answer}")

    print("=" * 72)


if __name__ == "__main__":
    main()
