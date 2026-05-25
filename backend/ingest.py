import os
from pathlib import Path
from datetime import datetime

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from backend.llm_factory import get_embeddings

ROOT = Path(__file__).parent.parent
DOCUMENTS_PATH = ROOT / "documents"
VECTORSTORE_PATH = ROOT / "vectorstore"

DOCUMENTS_PATH.mkdir(exist_ok=True)
VECTORSTORE_PATH.mkdir(exist_ok=True)


def ingest_documents(build_graph: bool = True):
    """
    Ingests all PDFs into ChromaDB + builds knowledge graph.
    """
    all_docs = []

    print("\n📄 Loading documents...")
    for file in DOCUMENTS_PATH.glob("*.pdf"):
        print(f"  Loading: {file.name}")
        loader = PyPDFLoader(str(file))
        docs = loader.load()
        # Add timestamp for temporal scoring
        for doc in docs:
            doc.metadata["timestamp"] = datetime.now().isoformat()
            doc.metadata["source"] = file.name
        all_docs.extend(docs)

    if not all_docs:
        print("⚠️ No PDFs found. Add PDFs to /documents folder.")
        return 0

    print(f"✅ Loaded {len(all_docs)} pages")

    # Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("CHUNK_SIZE", 1000)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 200))
    )
    chunks = splitter.split_documents(all_docs)
    print(f"✅ Created {len(chunks)} chunks")

    # Embed into ChromaDB
    print("\n🔢 Embedding with BGE-large...")
    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTORSTORE_PATH)
    )
    vectorstore.persist()
    print(f"✅ Stored in ChromaDB: {VECTORSTORE_PATH}")

    # Build knowledge graph
    if build_graph:
        print("\n🕸️ Building knowledge graph (GraphRAG)...")
        try:
            from backend.graph.knowledge_graph import KnowledgeGraph
            kg = KnowledgeGraph()
            kg.build_from_documents(chunks[:30])  # Limit to 30 chunks for speed
            print("✅ Knowledge graph built")
        except Exception as e:
            print(f"⚠️ Graph build skipped: {e}")

    print(f"\n✅ Ingestion complete! {len(chunks)} chunks indexed.")
    return len(chunks)


if __name__ == "__main__":
    ingest_documents()
