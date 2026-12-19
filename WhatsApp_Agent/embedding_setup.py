##########################################

from langchain_openai import AzureOpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv(override=True)

def get_azure_embedding_model():
    return AzureOpenAIEmbeddings(
        azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )

def get_gemini_embedding_model():
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


from langchain_openai import OpenAIEmbeddings

def get_euri_embedding():
    return OpenAIEmbeddings(
        model="euri-embedding",
        api_key=os.environ["EURI_API_KEY"],
        base_url="https://api.euron.one/api/v1/euri",
        check_embedding_ctx_length=False,  # send raw text, not OpenAI token ids
    )