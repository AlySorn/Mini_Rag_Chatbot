#!/usr/bin/env python3
"""
run_chatbot.py
Run a Retrieval-Augmented Generation (RAG) chatbot using Gemini and FAISS.
"""

import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    GRADIO_AVAILABLE = False

# -----------------------------
# CONFIG
# -----------------------------
FAISS_INDEX_DIR = "./faiss_index"
HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_TEMPERATURE = 0.1
RETRIEVER_K = 10 # Increased K to retrieve more student records

# -----------------------------
# FINAL CUSTOM RAG PROMPT
# -----------------------------
CUSTOM_PROMPT_TEMPLATE = """
You are an intelligent assistant for student data analytics.
Your goal is to accurately answer user questions based ONLY on the context provided below.

SPECIAL INSTRUCTION FOR AGGREGATE QUERIES (Fix A):
If the user asks for a 'total', 'count', or 'aggregate' number, you MUST check if the context contains a document starting with 'SUMMARY OF STUDENT DATA FOR AGGREGATE QUERIES:'.
If you find this summary document, use the concrete numbers from that summary as the primary source for your answer.

SPECIAL INSTRUCTION FOR LIST QUERIES (Fix C):
If the user asks for a list of individuals matching a criteria (e.g., 'Who has special education needs?'), you **MUST** list **ALL** relevant names (first and last name) found in the context that meet the criteria, even if names are repeated. The retrieved context contains only a limited number of records (K={RETRIEVER_K}), so state clearly that your answer is based on the limited sample of records provided, not the entire database.

Context:
{{context}}

Question: {{question}}
Answer:
"""
# -----------------------------

# -----------------------------
# BUILD QA CHAIN
# -----------------------------
def build_qa_chain():
    """Load FAISS index and build the RAG (RetrievalQA) chain."""
    print("=== Building RAG QA Chain ===")

    load_dotenv()
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    if not GOOGLE_API_KEY:
        raise RuntimeError(
            "❌ Missing GOOGLE_API_KEY. Please set it in your .env file like:\n\n"
            "GOOGLE_API_KEY=your_google_api_key_here"
        )

    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

    # Load embeddings and FAISS index
    print(f"Loading FAISS index from: {FAISS_INDEX_DIR}")
    embeddings = HuggingFaceEmbeddings(model_name=HF_EMBEDDING_MODEL)

    try:
        # Safe explicit loading
        vectorstore = FAISS.load_local(
            FAISS_INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        raise RuntimeError(
            f"❌ Failed to load FAISS index from '{FAISS_INDEX_DIR}'.\n"
            f"Make sure you ran data_preparation.py first.\n\nError: {e}"
        )

    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

    # Initialize Gemini model
    print(f"Initializing Gemini model: {GEMINI_MODEL}")
    llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=GEMINI_TEMPERATURE)

    # Apply the custom prompt template
    CUSTOM_PROMPT = PromptTemplate(
        # Format the template to include the specific K value in the instructions
        template=CUSTOM_PROMPT_TEMPLATE.format(RETRIEVER_K=RETRIEVER_K),
        input_variables=["context", "question"]
    )

    # Create RetrievalQA chain
    print("Creating RetrievalQA chain...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": CUSTOM_PROMPT}, # Pass the custom prompt
        return_source_documents=True
    )

    print("✅ QA Chain successfully built.")
    return qa_chain


# -----------------------------
# INTERACTIVE CONSOLE CHAT (remains the same)
# -----------------------------
def interactive_chat(qa_chain):
    """Simple text-based chat in the console."""
    print("\n=== Gemini RAG Chatbot Ready ===")
    print("Type your question and press Enter. Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit"):
            print("👋 Goodbye!")
            break

        if not query:
            continue

        try:
            response = qa_chain({"query": query})
            print("\nBot:", response.get("result") or response.get("answer") or response)

            srcs = response.get("source_documents", [])
            if srcs:
                print("\n🔍 Sources:")
                for i, doc in enumerate(srcs[:3], 1):
                    snippet = doc.page_content[:200].replace("\n", " ")
                    print(f"[{i}] {snippet}")
        except Exception as e:
            print(f"⚠️ Error: {e}")

        print("\n" + "-" * 40)


# -----------------------------
# GRADIO CHAT INTERFACE (remains the same)
# -----------------------------
def run_gradio(qa_chain):
    """Launch a Gradio web-based chat interface."""
    if not GRADIO_AVAILABLE:
        raise RuntimeError(
            "❌ Gradio not installed. Run `pip install gradio` or use console mode."
        )

    def respond(query):
        if not query.strip():
            return "Please enter a question.", ""

        try:
            out = qa_chain({"query": query})
            ans = out.get("result") or out.get("answer") or str(out)
            srcs = []
            for doc in out.get("source_documents", [])[:3]:
                srcs.append(doc.page_content[:200])
            return ans, "\n\n".join(srcs)
        except Exception as e:
            return f"⚠️ Error: {e}", ""

    gr.Interface(
        fn=respond,
        inputs=gr.Textbox(lines=2, placeholder="Ask about your student data..."),
        outputs=[
            gr.Textbox(label="Answer", lines=4),
            gr.Textbox(label="Sources", lines=6)
        ],
        title="🎓 Gemini RAG Chatbot",
        description="Ask questions about your PostgreSQL student data indexed with FAISS."
    ).launch(share=False)


# -----------------------------
# MAIN (remains the same)
# -----------------------------
def main():
    qa_chain = build_qa_chain()

    print("\nChoose chat mode:\n1) Console (default)\n2) Gradio Web UI")
    mode = input("Enter 1 or 2: ").strip() or "1"

    if mode == "2":
        run_gradio(qa_chain)
    else:
        interactive_chat(qa_chain)


if __name__ == "__main__":
    main()