# rag_console.py

from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

# Load your API key from .env file
load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

# 1️⃣ Load the lecture summaries
with open("Lectures/All_Lecture_Summaries.txt", "r") as f:
    text = f.read()

# 2️⃣ Split into chunks
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs = splitter.create_documents([text])

# 3️⃣ Build the FAISS knowledge base
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_KEY)
db = FAISS.from_documents(docs, embeddings)

# 4️⃣ Create retrieval-QA chain
qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(model_name="gpt-4o-mini", temperature=0, openai_api_key=OPENAI_KEY),
    chain_type="stuff",
    retriever=db.as_retriever()
)

# 5️⃣ Interactive Q&A loop
print("\n📘 Lecture Q&A Assistant ready!  Type 'exit' to quit.\n")
while True:
    q = input("❓ Ask a question: ")
    if q.lower() == "exit":
        print("Goodbye!")
        break
    ans = qa.run(q)
    print(f"\n🧠 {ans}\n")
