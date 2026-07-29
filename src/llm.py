from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

print("Loading Embedding Model...")

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

# ============================================================
# LOAD FAISS
# ============================================================

print("Loading FAISS Index...")

db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# ============================================================
# LOAD LLM
# ============================================================

print("Loading LLM...")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0
)

"""
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)
"""

print("\nBaseball RAG Ready!")
print("Ketik 'exit' untuk keluar.\n")

# ============================================================
# CHAT LOOP
# ============================================================

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        break

    # --------------------------------------------------------
    # Retrieve Top-3 Chunks
    # --------------------------------------------------------

    results = db.similarity_search_with_score(question, k=5)
    docs = [doc for doc, score in results]

    context = "\n\n".join(
    doc.page_content
    for doc in docs
    )

    prompt = f"""
You are a baseball rules assistant.

Answer ONLY from the retrieved context.
Do not use your own knowledge.
If the context does not contain the answer, reply exactly:
"I don't know."

Keep the answer concise.

Context:
{context}

Question:
{question}

Answer:
"""

    # --------------------------------------------------------
    # LLM
    # --------------------------------------------------------

    response = llm.invoke(prompt)

    if isinstance(response.content, list):
        answer = "".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        answer = response.content

    print("\n===== Answer =====\n")
    print(answer)