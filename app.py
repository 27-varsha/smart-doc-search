# app.py
import os
import streamlit as st
import requests
import json
from dotenv import load_dotenv
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient

# Load environment variables from .env file
load_dotenv()

COLLECTION_NAME = "my_collection"

# --- Function to call Ollama for summarization ---
def get_ollama_summary(text_to_summarize):
    """
    Makes an API call to the local Ollama server to get a summary.
    Includes basic error handling for connection and response issues.
    """
    url = "http://localhost:11434/api/generate"
    prompt = f"Summarize the following text in a concise paragraph:\n\n{text_to_summarize}"
    
    payload = {
        "model": "llama3",
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(url, data=json.dumps(payload))
        response.raise_for_status()
        data = response.json()
        return data.get("response", "No summary found.")
    except requests.exceptions.RequestException as e:
        return f"Error connecting to Ollama: {e}. Please ensure Ollama is running and the model is downloaded."
    except json.JSONDecodeError:
        return "Error decoding response from Ollama. The response may not have been valid JSON."


# --- Main Streamlit App ---

st.title("🔍 Smart Document Search")
st.markdown("---")

# --- Initialize models and clients with error handling ---
try:
    # Initialize embedding model
    embedding_model = SentenceTransformerEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Initialize Qdrant client
    client = QdrantClient(
        url=os.getenv("url"),
        api_key=os.getenv("api")
    )
    
    # Load vector store from existing collection
    vector_store = Qdrant(
        client=client,
        collection_name=COLLECTION_NAME,
        embeddings=embedding_model
    )
    st.sidebar.success("✅ Qdrant and Embeddings initialized!")

except Exception as e:
    st.error(f"Failed to initialize Qdrant client or embeddings. Please check your `.env` file and collection name. Error: {e}")
    vector_store = None # Ensure vector_store is None if initialization fails


# --- Main UI logic ---
if vector_store:
    query = st.text_input("Enter your query:")
    summarize_button = st.button("Summarize All Results")
    
    if query:
        # Use a spinner while fetching results
        with st.spinner("Searching for documents..."):
            try:
                results = vector_store.similarity_search(query, k=3)
            except Exception as e:
                st.error(f"An error occurred during the similarity search. Please check your Qdrant configuration. Error: {e}")
                results = []
        
        if results:
            full_text_to_summarize = ""
            st.subheader("🔍 Top Results:")
            for i, doc in enumerate(results, 1):
                st.markdown(f"**Result {i}:**")
                st.write(doc.page_content)
                st.markdown("---")
                full_text_to_summarize += doc.page_content + "\n\n"
            
            # Handle the summarization button click
            if summarize_button and full_text_to_summarize:
                with st.spinner("Generating summary with Ollama..."):
                    summary = get_ollama_summary(full_text_to_summarize)
                    st.subheader("📝 Summary:")
                    st.write(summary)
        else:
            st.warning("No results found for your query.")