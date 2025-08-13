from pdf_extractor import extract_tables_from_pdf
from preprocessing import tables_to_text, chunk_text
from embedding import get_embeddings
from vector_store import create_index, add_embeddings, save_index, save_texts, load_index, load_texts, search
from query_engine import generate_answer
from evaluation import f1_score, rouge_l_score

PDF_PATH = "multi_page_sales_report_3pages.pdf"

def build_vector_store():
    tables = extract_tables_from_pdf(PDF_PATH)
    print(f"Extracted {len(tables)} tables")

    text = tables_to_text(tables)
    chunks = chunk_text(text, max_len=500)
    print(f"Created {len(chunks)} chunks")

    embeddings = get_embeddings(chunks)
    dim = len(embeddings[0])

    index = create_index(dim)
    add_embeddings(index, embeddings)

    save_index(index)
    save_texts(chunks)
    print("Vector store built and saved")

def query_rag(query):
    index = load_index()
    texts = load_texts()

    query_emb = get_embeddings([query])[0]
    _, idxs = search(index, query_emb, top_k=5)
    context = "\n".join([texts[i] for i in idxs])

    answer = generate_answer(context, query)
    return answer, context

if __name__ == "__main__":
    build_vector_store()

    # Define ground truth Q&A pairs for evaluation
    ground_truths = {
        "What is the percentage profit for Product B?": "The percentage profit for Product B is 25%.",
        "What is the revenue for Product A in Q2?": "The revenue for Product A in Q2 is $500,000.",
        # Add more Q&A pairs here as needed
    }

    f1_scores = []
    rouge_scores = []

    for q, gt in ground_truths.items():
        print(f"\nQuery: {q}")
        pred, context = query_rag(q)
        print("Predicted Answer:", pred)
        print("Ground Truth:", gt)

        f1 = f1_score(pred, gt)
        rouge = rouge_l_score(pred, gt)

        f1_scores.append(f1)
        rouge_scores.append(rouge)

        print(f"F1 Score: {f1:.3f}")
        print(f"ROUGE-L Score: {rouge:.3f}")

    print("\nAverage F1 Score:", sum(f1_scores)/len(f1_scores))
    print("Average ROUGE-L Score:", sum(rouge_scores)/len(rouge_scores))
