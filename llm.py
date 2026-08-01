from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import dotenv
import os

dotenv.load_dotenv()

import streamlit as st

def _get_api_key():
    api_key = st.session_state.get("gemini_api_key", "").strip()
    if not api_key:
        raise ValueError("Gemini API Key is missing! Please enter it in the sidebar.")
    return api_key

def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0, max_tokens=None, timeout=None, max_retries=2, google_api_key=_get_api_key())

def get_embedding_model():
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2", google_api_key=_get_api_key())