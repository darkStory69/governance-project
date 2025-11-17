from openai import OpenAI
import os
import numpy as np
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_embedding(text):
    res = client.embeddings.create(model="text-embedding-3-large", input=text)
    return np.array(res.data[0].embedding)