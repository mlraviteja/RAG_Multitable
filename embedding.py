# embedding.py
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
_api_key = os.getenv("OPENAI_API_KEY")
if not _api_key:
    # In Streamlit Cloud we’ll use st.secrets; the app sets env before calls.
    pass
_client = OpenAI(api_key=_api_key) if _api_key else OpenAI()

def get_embeddings(texts, model="text-embedding-3-large"):
    """
    Compute embeddings for a list of strings. Returns List[List[float]].
    """
    resp = _client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]


