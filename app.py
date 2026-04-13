import streamlit as st
import os, uuid, logging, json
from dotenv import load_dotenv

# Load env
load_dotenv()

# ✅ MUST be before model loading
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Imports ---
from prompts import get_gita_prompt, generate_clarifying_questions
from eval_helper import evaluate_rag_response

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- CONFIG ---
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
CHUNKING_STRATEGY = f"recursive_{CHUNK_SIZE}_{CHUNK_OVERLAP}"

PINECONE_INDEX = os.getenv("PINECONE_INDEX_NAME")
GITA_NAMESPACE = os.getenv("GITA_NAMESPACE", "")

# --- STREAMLIT CONFIG ---
st.set_page_config(page_title="Gita AI Assistant", layout="wide", page_icon="🙏")

# --- CACHE EMBEDDINGS ---
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
       model_name="BAAI/bge-large-en-v1.5"
    )

embeddings = get_embeddings()

# --- LLM (OpenAI ONLY) ---
llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0
)

# --- LOAD GROUND TRUTH ---
def load_ground_truth(question):
    path = "eval/ground_truth.jsonl"
    if os.path.exists(path):
        with open(path, "r") as f:
            for line in f:
                data = json.loads(line)
                if data["question"].lower().strip() == question.lower().strip():
                    return data["ground_truth"]
    return None

# --- SIDEBAR ---
with st.sidebar:
    st.title("📂 Knowledge Base")
    mode = st.radio("Choose Mode:", ["Bhagavad Gita", "My Private PDF"])
    st.divider()

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.session_state.clarification_done = False
        st.session_state.pending_question = None
        st.rerun()

    if mode == "My Private PDF":
        uploaded_file = st.file_uploader("Upload a private PDF", type="pdf")

        if uploaded_file and st.button("Process & Start New Chat"):

            user_ns = f"user_{uuid.uuid4().hex[:8]}"
            st.session_state.current_namespace = user_ns
            st.session_state.messages = []

            with st.spinner("Analyzing your document..."):

                # Save temp file
                with open("temp.pdf", "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Load + chunk
                loader = PyPDFLoader("temp.pdf")
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=CHUNK_SIZE,
                    chunk_overlap=CHUNK_OVERLAP
                )
                docs = text_splitter.split_documents(loader.load())

                # Store in Pinecone
                PineconeVectorStore.from_documents(
                    docs,
                    embeddings,
                    index_name=PINECONE_INDEX,
                    namespace=user_ns
                )

                os.remove("temp.pdf")
                st.success("✅ Private PDF Indexed Successfully!")

# --- NAMESPACE HANDLING ---
if "current_namespace" not in st.session_state or mode == "Bhagavad Gita":
    st.session_state.current_namespace = GITA_NAMESPACE

st.title(f"🙏 {mode} Chat")

# --- VECTOR STORE ---
vectorstore = PineconeVectorStore(
    index_name=PINECONE_INDEX,
    embedding=embeddings,
    namespace=st.session_state.current_namespace
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# --- CHAT MEMORY ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- USER INPUT ---
if prompt := st.chat_input("Ask a question..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    # Flags
    if "clarification_done" not in st.session_state:
        st.session_state.clarification_done = False

    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    with st.chat_message("assistant"):

        # --- CLARIFICATION FLOW (ONLY PRIVATE MODE) ---
        if mode == "My Private PDF":

            if not st.session_state.clarification_done:
                questions = generate_clarifying_questions(prompt, llm)

                if questions:
                    st.session_state.clarification_done = True
                    st.session_state.pending_question = prompt

                    st.markdown("🤔 I need a bit more clarity:")
                    for q in questions:
                        st.markdown(f"- {q}")

                    st.stop()

            else:
                prompt = f"""
                Original question: {st.session_state.pending_question}
                User clarification: {prompt}

                Convert this into a precise query for document search.
                """
                st.session_state.clarification_done = False

        # --- RAG PIPELINE ---
        context_docs = retriever.invoke(prompt)
        context_text = "\n\n".join([doc.page_content for doc in context_docs])

        formatted_prompt = get_gita_prompt(context_text, prompt)
        response = llm.invoke(formatted_prompt)

        st.markdown(response.content)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response.content
        })

        # --- STRATEGY NAME ---
        current_strategy = st.session_state.get("current_namespace", "default")

        # --- EVALUATION ---
        gt_text = load_ground_truth(prompt)

        try:
            evaluate_rag_response(
                question=prompt,
                answer=response.content,
                contexts=context_docs,
                strategy_name=current_strategy,
                chunking_strategy=CHUNKING_STRATEGY,
                ground_truth=gt_text
            )
        except Exception as e:
            logging.error(f"Eval Logging Failed: {e}")