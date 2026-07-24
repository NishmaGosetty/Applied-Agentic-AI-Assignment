import os
from pathlib import Path
from dotenv import load_dotenv

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

from google import genai

# ==========================================
# Load API Key
# ==========================================

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API Key not found!")

print("✅ API Key Loaded Successfully")

# Gemini Client
client = genai.Client(api_key=api_key)

# ==========================================
# Read PDF
# ==========================================

print("📖 Reading PDF...")

reader = PdfReader("sample.pdf")

text = ""

for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text

print("✅ PDF Loaded Successfully")

# ==========================================
# Split into Chunks
# ==========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(text)

print(f"✅ Total Chunks Created: {len(chunks)}")

# ==========================================
# Create Embeddings
# ==========================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)

# ==========================================
# Load or Create FAISS Database
# ==========================================

if os.path.exists("faiss_index"):

    print("✅ Loading Existing FAISS Index...")

    vector_db = FAISS.load_local(
        "faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    print("📦 Creating FAISS Index...")

    vector_db = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings
    )

    vector_db.save_local("faiss_index")

    print("✅ FAISS Index Created & Saved!")

# ==========================================
# RAG Chatbot
# ==========================================

print("\n" + "=" * 60)
print("        RAG QUESTION ANSWERING SYSTEM")
print("=" * 60)

while True:

    question = input("\nAsk a question (type 'exit' to quit): ")

    if question.lower() == "exit":
        print("\nThank you!")
        break

    # Retrieve relevant document chunks
    docs = vector_db.similarity_search(question, k=4)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful AI assistant.

Answer the question ONLY using the information provided in the context below.

If the answer is not available in the context, reply exactly:

"I couldn't find that information in the document."

Context:
{context}

Question:
{question}
"""

    try:
        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt
        )

        print("\n" + "=" * 60)
        print("ANSWER")
        print("=" * 60)
        print(response.text)

    except Exception as e:
        print("\nError:", e)