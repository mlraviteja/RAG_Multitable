# streamlit_app.py
import os
import streamlit as st

from query_engine import build_vector_store_from_pdf, query_rag, DEFAULT_PDF
from evaluation import calculate_f1, calculate_rouge_l

st.set_page_config(page_title="RAG over 3-page PDF tables", page_icon="📄", layout="wide")
st.title("📄 RAG over Multi-Page Tables (PDF)")

# --- API key input / Streamlit secrets ---
st.sidebar.header("🔐 OpenAI API key")
user_key = st.sidebar.text_input("OPENAI_API_KEY", type="password", help="Not stored; used for this session.")
if user_key:
    os.environ["OPENAI_API_KEY"] = user_key
elif "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

# --- PDF selection / upload ---
st.sidebar.header("📎 PDF Source")
uploaded = st.sidebar.file_uploader("Upload a PDF (optional)", type=["pdf"])
if uploaded is not None:
    PDF_PATH = "uploaded.pdf"
    with open(PDF_PATH, "wb") as f:
        f.write(uploaded.read())
else:
    PDF_PATH = DEFAULT_PDF
st.sidebar.write(f"Using: `{PDF_PATH}`")

# --- Build / Refresh index ---
if st.sidebar.button("⚙️ Build / Refresh Index"):
    with st.spinner("Building vector store from PDF tables..."):
        build_vector_store_from_pdf(PDF_PATH)
    st.sidebar.success("Index built!")

# --- Query UI ---
st.markdown("### 🔎 Ask a question about the PDF data")
query = st.text_input("Your question", "What is the percentage profit for Product B #1?")
top_k = st.slider("Top-K context chunks", 1, 10, 5)

if st.button("Get Answer"):
    try:
        with st.spinner("Retrieving and generating..."):
            answer, ctx = query_rag(query, top_k=top_k)
        st.subheader("✅ Answer")
        st.write(answer)
        with st.expander("Show Retrieved Context"):
            st.text(ctx)
    except Exception as e:
        st.error(f"{e}\nTip: Click 'Build / Refresh Index' first and ensure OPENAI_API_KEY is set.")

st.markdown("---")
st.markdown("### 📏 Evaluation (optional)")
c1, c2 = st.columns(2)
with c1:
    reference = st.text_area("Ground Truth / Expected Answer", height=120, placeholder="Paste the expected answer here...")
with c2:
    predicted = st.text_area("Model Answer (paste from above or edit)", height=120)

if st.button("Evaluate"):
    if not reference or not predicted:
        st.warning("Provide both Ground Truth and Model Answer.")
    else:
        f1 = calculate_f1(predicted, reference)
        rL = calculate_rouge_l(predicted, reference)
        st.write(f"**F1:** {f1:.3f}")
        st.write(f"**ROUGE-L:** {rL:.3f}")
