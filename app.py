# app.py  —  Lecture Q&A Assistant (RAG)

import streamlit as st
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

# ---- Load API Key ----
load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

# ---- Page setup ----
st.set_page_config(page_title="Lecture Q&A Assistant", page_icon="📘")
st.title("📘 Lecture Q&A Assistant")
st.write("Ask questions about your AI Applications lectures powered by RAG.")

# ---- Load lecture data ----
@st.cache_resource
def load_vector_db():
    with open("Lectures/All_Lecture_Summaries.txt", "r") as f:
        text = f.read()

    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.create_documents([text])

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_KEY)
    db = FAISS.from_documents(docs, embeddings)
    return db

db = load_vector_db()

# ---- Build RAG chain ----
qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=OPENAI_KEY),
    chain_type="stuff",
    retriever=db.as_retriever()
)

# ---- User input ----
query = st.text_input("🔍 Ask a question about the lectures:")

if query:
    with st.spinner("Searching and thinking..."):
        answer = qa.run(query)
    st.markdown("### 🧠 Answer")
    st.write(answer)
