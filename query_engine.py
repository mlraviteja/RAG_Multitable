# query_engine.py
import os
from dotenv import load_dotenv
from openai import OpenAI

from pdf_extractor import extract_tables_from_pdf
from preprocessing import tables_to_text, chunk_text
from embedding import get_embeddings
from vector_store import (
    create_index, add_embeddings, save_index, save_texts,
    load_index, load_texts, search
)

load_dotenv()
_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY")) if os.getenv("OPENAI_API_KEY") else OpenAI()

DEFAULT_PDF = "multi_page_sales_report_3pages.pdf"

def build_vector_store_from_pdf(pdf_path: str = DEFAULT_PDF, chunk_len: int = 800):
    tables = extract_tables_from_pdf(pdf_path)
    text = tables_to_text(tables)
    chunks = chunk_text(text, max_len=chunk_len)

    embeddings = get_embeddings(chunks)
    dim = len(embeddings[0])
    index = create_index(dim)
    add_embeddings(index, embeddings)

    save_index(index)
    save_texts(chunks)

def _generate_answer(context: str, question: str, model: str = "gpt-4o-mini") -> str:
    prompt = (
        "You are a precise data QA assistant. Use the provided context only.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n"
        "Answer concisely and cite numbers exactly as shown in the context."
    )
    resp = _client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a precise data QA assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=400,
    )
    return resp.choices[0].message.content.strip()

def query_rag(query: str, top_k: int = 5):
    index = load_index()
    chunks = load_texts()

    q_emb = get_embeddings([query])[0]
    _, idxs = search(index, q_emb, top_k=top_k)

    context = "\n".join(chunks[i] for i in idxs)
    answer = _generate_answer(context, query)
    return answer, context
