# vector_store.py
import faiss
import numpy as np
import pickle

INDEX_FILE = "faiss.index"
TEXTS_FILE = "texts.pkl"

def create_index(dim: int):
    return faiss.IndexFlatL2(dim)

def add_embeddings(index, embeddings):
    arr = np.array(embeddings, dtype="float32")
    index.add(arr)

def search(index, query_embedding, top_k=5):
    q = np.array([query_embedding], dtype="float32")
    distances, indices = index.search(q, top_k)
    return distances[0], indices[0]

def save_index(index, path=INDEX_FILE):
    faiss.write_index(index, path)

def load_index(path=INDEX_FILE):
    return faiss.read_index(path)

def save_texts(texts, path=TEXTS_FILE):
    with open(path, "wb") as f:
        pickle.dump(texts, f)

def load_texts(path=TEXTS_FILE):
    with open(path, "rb") as f:
        return pickle.load(f)
