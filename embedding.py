from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_embeddings(text_list):
    response = client.embeddings.create(
        input=text_list,
        model="text-embedding-3-large"
    )
    return [item.embedding for item in response.data]

