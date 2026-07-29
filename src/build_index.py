from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

loader = PyPDFLoader("Data/2026-official-baseball-rules.pdf")

documents = loader.load()

print(f"Jumlah halaman : {len(documents)}")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    strip_whitespace=True,
    separators=[
        "\n\n",
        "\n",
        "Rule ",
        ". ",
        " ",
        ""
    ]
)

chunks = splitter.split_documents(documents)

for i, chunk in enumerate(chunks[:3]):
    print("=" * 80)
    print(chunk.metadata)
    print(chunk.page_content)

print(f"Jumlah chunk: {len(chunks)}")

lengths = [len(chunk.page_content) for chunk in chunks]

print(f"Chunk minimum : {min(lengths)}")
print(f"Chunk maksimum : {max(lengths)}")
print(f"Chunk rata-rata: {sum(lengths)/len(lengths):.1f}")

print("Membuat embedding..")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Membangun FAISS index...")

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local("faiss_index")

print("selesai")