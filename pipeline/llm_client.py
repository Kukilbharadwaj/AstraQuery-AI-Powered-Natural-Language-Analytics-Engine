import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq


load_dotenv()


def new_llm(temperature: float, max_tokens: int):
    if "GROQ_API_KEY" not in os.environ:
        return None
    return ChatGroq(model="llama-3.1-8b-instant", temperature=temperature, max_tokens=max_tokens)
