import os
from pathlib import Path
import io

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from datasets import load_dataset
from docx import Document
from pptx import Presentation
from sentence_transformers import SentenceTransformer, util

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq


st.set_page_config(page_title="AI Career Assistant", page_icon="💼", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
BANNER_PATH = ASSETS_DIR / "banner7.png"
FAISS_DIR = BASE_DIR / "faiss_index"

# IMPORTANT: use the exact embedding model that was used to build this FAISS index.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"
RESUME_MODEL_NAME = "all-MiniLM-L6-v2"
# Groq retired llama-3.1-8b-instant and llama-3.3-70b-versatile for
# developer/free-tier usage in August 2026. Use a current production model.
GROQ_MODEL_NAME = "openai/gpt-oss-120b"

st.markdown("""
<style>
body { background-color: #0e1117; color: #ffffff; }
.stButton>button { background-color: #262730; color: white; border-radius: 10px; padding: .6em 1em; border: none; }
.stButton>button:hover { background-color: #333642; }
.stCard { border: 1px solid #333642; border-radius: 12px; padding: 10px; background-color: #1e1e2d; margin-top: 15px; }
.block-container { padding: 2rem; }
.main-centered-title { text-align: center; margin-top: 0 !important; margin-bottom: 1.5rem; font-size: 2.5em; color: #f0f0f5; }
</style>
""", unsafe_allow_html=True)


def get_groq_api_key():
    try:
        secret_value = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_value = ""
    return secret_value or os.getenv("GROQ_API_KEY", "")


@st.cache_data(show_spinner="Loading IT job-role dataset...")
def load_data():
    try:
        dataset = load_dataset("DevilsLord/It_job_roles_skills_certifications")
        data = dataset["train"].to_pandas()
        required = ["Job Title", "Job Description", "Skills", "Certifications"]
        for col in required:
            if col not in data.columns:
                data[col] = ""
            data[col] = data[col].fillna("").astype(str)
        data["combined"] = (
            data["Job Description"] + " " + data["Skills"] + " " + data["Certifications"]
        ).str.strip()
        return data
    except Exception as exc:
        st.warning(f"Could not load the Hugging Face dataset: {exc}")
        return pd.DataFrame(columns=required + ["combined"])


@st.cache_resource(show_spinner="Loading resume-matching model...")
def load_resume_model():
    return SentenceTransformer(RESUME_MODEL_NAME, device="cpu")


@st.cache_resource(show_spinner="Loading FAISS knowledge base...")
def load_faiss_vectorstore():
    index_file = FAISS_DIR / "index.faiss"
    metadata_file = FAISS_DIR / "index.pkl"
    if not index_file.is_file() or not metadata_file.is_file():
        return None, (
            f"FAISS index files missing. Expected: {index_file} and {metadata_file}. "
            "Place both index.faiss and index.pkl inside the project's faiss_index folder."
        )
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
        )
        store = FAISS.load_local(
            str(FAISS_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return store, None
    except Exception as exc:
        return None, f"FAISS could not be loaded: {exc}"


@st.cache_resource(show_spinner="Connecting to Groq and preparing RAG...")
def load_rag_chain(api_key):
    if not api_key:
        return None, "Groq API key is missing. Add GROQ_API_KEY to Streamlit Secrets."
    vectorstore, error = load_faiss_vectorstore()
    if vectorstore is None:
        return None, error
    try:
        llm = ChatGroq(
            groq_api_key=api_key,
            model=GROQ_MODEL_NAME,
            temperature=0.2,
            max_tokens=1200,
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        prompt = ChatPromptTemplate.from_template(
            """You are an expert IT career assistant. Answer using the retrieved context.
If the context does not contain the answer, say that the knowledge base does not
contain that exact information. Do not invent facts.

Context:
{context}

Question:
{question}

Give a clear, practical answer."""
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        chain = (
            {"context": retriever | format_docs, "question": lambda q: q}
            | prompt
            | llm
            | StrOutputParser()
        )
        return chain, None
    except Exception as exc:
        return None, f"Groq/RAG initialization failed: {exc}"


def extract_text(uploaded_file):
    ext = Path(uploaded_file.name).suffix.lower()
    content = uploaded_file.getvalue()
    try:
        if ext == ".txt":
            return content.decode("utf-8", errors="ignore")
        if ext == ".pdf":
            with fitz.open(stream=content, filetype="pdf") as pdf:
                return "\n".join(page.get_text("text") for page in pdf)
        if ext == ".docx":
            doc = Document(io.BytesIO(content))
            return "\n".join(p.text for p in doc.paragraphs)
        if ext == ".pptx":
            prs = Presentation(io.BytesIO(content))
            parts = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        parts.append(shape.text)
            return "\n".join(parts)
    except Exception as exc:
        st.error(f"Could not read this file: {exc}")
    return ""


with st.spinner("Initializing AI models and data..."):
    jobs_df = load_data()

try:
    resume_model = load_resume_model()
except Exception as exc:
    resume_model = None
    st.error(f"Resume model failed to load: {exc}")

groq_key = get_groq_api_key()
rag_chain, rag_error = load_rag_chain(groq_key)

st.sidebar.title("🌙 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📄 Resume Matcher", "💬 Chatbot"], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("AI-Powered Resume–Job Matching & Career Q&A")


if page == "🏠 Home":
    st.markdown('<h1 class="main-centered-title">🧠 AI-Powered Career Assistant</h1>', unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;margin-top:-15px;'>Welcome to your <b>AI-driven Resume–Job Matcher & Chatbot</b>!</p>", unsafe_allow_html=True)
    col1, col2 = st.columns([3, 1])
    with col1:
        if BANNER_PATH.is_file():
            st.image(str(BANNER_PATH), use_container_width=True)
        else:
            st.info(f"Optional banner not found: {BANNER_PATH}. Add assets/banner7.png to show it.")
        st.markdown("### 🎯 Our Mission")
        st.markdown("""
This AI Career Assistant helps fresh graduates explore IT opportunities using
**Natural Language Processing**, **Sentence-BERT semantic matching**, and
**Retrieval-Augmented Generation (RAG)**.

Upload a resume to compare its content with IT job descriptions, or ask the chatbot
about job roles, skills, certifications, and career paths.
""")
        st.info("Use Resume Matcher to analyse a resume or Chatbot to ask a career question.")
        st.markdown("---")
        st.markdown("### 🚀 Core Features")
        st.markdown("""
- **Semantic Resume–Job Matching:** Sentence-BERT compares resume content with job descriptions.
- **RAG Career Chatbot:** FAISS retrieves relevant knowledge and Groq generates contextual answers.
- **Multi-format Resume Parsing:** PDF, DOCX, PPTX, and TXT support.
- **Career Guidance:** Explore job descriptions, required skills, and certifications.
""")
    with col2:
        st.markdown('<div class="stCard">', unsafe_allow_html=True)
        st.subheader("💡 Quick Info")
        st.markdown(f"**Total Job Roles:** `{len(jobs_df)}`")
        st.markdown("**Matcher:** Sentence-BERT")
        st.markdown(f"**Chatbot LLM:** `{GROQ_MODEL_NAME}`")
        st.markdown("**Vector Store:** FAISS")
        st.markdown("**Knowledge Base:** IT job descriptions, skills & certifications")
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("---")
        st.subheader("⚙️ How it Works")
        st.write("The matcher ranks job roles by cosine similarity. The chatbot retrieves relevant FAISS documents and passes them to Groq.")


elif page == "📄 Resume Matcher":
    st.markdown('<h2 class="main-centered-title">📄 AI Resume Matcher</h2>', unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Compare your resume with IT job roles using semantic similarity.</p>", unsafe_allow_html=True)
    st.divider()
    upload_col, info_col = st.columns([1.5, 2])
    with upload_col:
        st.subheader("1. Upload Your Resume")
        uploaded_file = st.file_uploader("Supported formats: PDF, DOCX, PPTX, TXT", type=["pdf", "docx", "pptx", "txt"])
    with info_col:
        st.subheader("2. How Matching Works")
        st.info("Sentence-BERT converts resume and job descriptions into embeddings. Cosine similarity ranks the closest roles. Scores indicate text similarity, not a guarantee of job suitability.")
    if uploaded_file:
        resume_text = extract_text(uploaded_file).replace("\n", " ").strip()
        if not resume_text:
            st.error("No readable text found. The file may be scanned, protected, or corrupted.")
        elif resume_model is None:
            st.error("Resume-matching model is unavailable.")
        elif jobs_df.empty:
            st.error("Job dataset could not be loaded. Check internet access and dataset availability.")
        else:
            with st.spinner("Analysing resume and finding the best matches..."):
                resume_vec = resume_model.encode(resume_text, convert_to_tensor=True)
                job_vecs = resume_model.encode(jobs_df["combined"].tolist(), convert_to_tensor=True, show_progress_bar=False)
                scores = util.cos_sim(resume_vec, job_vecs)[0].cpu().numpy()
                results = jobs_df.copy()
                results["Similarity"] = scores
                top = results.sort_values("Similarity", ascending=False).head(10)
            st.markdown("### ✨ Top Job Matches")
            for _, row in top.iterrows():
                score = float(row["Similarity"])
                icon = "🔥" if score >= 0.80 else ("⭐" if score >= 0.60 else "💡")
                with st.expander(f"{icon} {row['Job Title']} — Similarity: {score:.2%}"):
                    st.markdown("**📝 Job Description**")
                    st.write(row["Job Description"] or "Not available")
                    st.markdown("**🧩 Key Skills**")
                    st.write(row["Skills"] or "Not available")
                    st.markdown("**📜 Certifications**")
                    st.write(row["Certifications"] or "Not available")


elif page == "💬 Chatbot":
    st.markdown('<h2 class="main-centered-title">💬 IT Career Assistant Chatbot</h2>', unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Ask about IT roles, skills, certifications, and career paths.</p>", unsafe_allow_html=True)
    st.divider()
    if rag_chain is None:
        st.error(rag_error or "Chatbot could not be initialized.")
        st.info("Check the FAISS index, matching embedding model, and GROQ_API_KEY in Streamlit Secrets.")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Hello! I'm your AI Career Assistant. Ask me about IT roles, skills, certifications, or career paths."
        }]
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about IT careers...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the knowledge base and generating an answer..."):
                try:
                    answer = rag_chain.invoke(question)
                except Exception as exc:
                    answer = f"Sorry, the chatbot request failed. Check the Groq key, model access, and FAISS index. Details: {exc}"
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

    if st.button("Clear chat"):
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Chat cleared. What would you like to know about IT careers?"
        }]
        st.rerun()
