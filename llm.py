from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import dotenv
import os

dotenv.load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0, max_tokens=None, timeout=None, max_retries=2, google_api_key=GOOGLE_API_KEY)

def get_embedding_model():
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2", google_api_key=GOOGLE_API_KEY)