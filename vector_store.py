import faiss
import numpy as np
import pickle

def create_index(dim):
    return faiss.IndexFlatL2(dim)

def add_embeddings(index, embeddings):
    vectors = np.array(embeddings).astype('float32')
    index.add(vectors)

def save_index(index, fname="faiss.index"):
    faiss.write_index(index, fname)

def load_index(fname="faiss.index"):
    return faiss.read_index(fname)

def save_texts(texts, fname="texts.pkl"):
    with open(fname, "wb") as f:
        pickle.dump(texts, f)

def load_texts(fname="texts.pkl"):
    with open(fname, "rb") as f:
        return pickle.load(f)

def search(index, query_embedding, top_k=5):
    vec = np.array([query_embedding]).astype('float32')
    distances, indices = index.search(vec, top_k)
    return distances[0], indices[0]
