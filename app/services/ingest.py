import uuid
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient, models

from app.core.config import settings


def get_qdrant_client() -> QdrantClient:
    if settings.QDRANT_URL:
        return QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
        )
    return QdrantClient(path=settings.QDRANT_PATH)


def ensure_collection(client: QdrantClient) -> None:
    """Create the Qdrant collection with named Dense + BM25 vectors and an RBAC index."""
    if not client.collection_exists(settings.COLLECTION_NAME):
        client.create_collection(
            collection_name=settings.COLLECTION_NAME,
            vectors_config={
                "dense": models.VectorParams(
                    size=384,  # BAAI/bge-small-en-v1.5 outputs 384-dimensional vectors
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,  # Enables BM25 Inverse Document Frequency weighting
                )
            },
        )
        # Create a payload index so RBAC metadata filtering is fast and allowed in strict mode
        client.create_payload_index(
            collection_name=settings.COLLECTION_NAME,
            field_name="access_level",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        print(f"Created collection '{settings.COLLECTION_NAME}' with hybrid vectors & RBAC index.")
    else:
        print(f"Collection '{settings.COLLECTION_NAME}' already exists.")


def extract_and_chunk_pdf(pdf_path: Path, access_level: str) -> list[dict]:
    """Read a PDF page-by-page and split text into overlapping chunks with metadata."""
    reader = PdfReader(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )

    chunks = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if not text or not text.strip():
            continue

        for chunk_text in splitter.split_text(text):
            chunks.append(
                {
                    "text": chunk_text,
                    "source": pdf_path.name,
                    "page": page_num,
                    "access_level": access_level,
                }
            )
    return chunks


def ingest_directory(data_dir: Path = Path("data")) -> None:
    client = get_qdrant_client()
    ensure_collection(client)

    # Load local FastEmbed models (downloads automatically on first run)
    print("Loading embedding models...")
    dense_model = TextEmbedding(model_name=settings.DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=settings.SPARSE_MODEL)

    all_chunks: list[dict] = []
    for access_level in ["public", "hr_only"]:
        folder = data_dir / access_level
        if not folder.exists():
            continue
        for pdf_path in folder.glob("*.pdf"):
            print(f"Processing [{access_level}]: {pdf_path.name}")
            all_chunks.extend(extract_and_chunk_pdf(pdf_path, access_level))

    if not all_chunks:
        print("No PDFs found in data/public or data/hr_only. Add PDFs and retry.")
        return

    print(f"Generating dense + BM25 embeddings for {len(all_chunks)} chunks...")
    texts = [c["text"] for c in all_chunks]
    dense_vectors = list(dense_model.embed(texts))
    sparse_vectors = list(sparse_model.embed(texts))

    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            vector={
                "dense": dense_vec.tolist(),
                "bm25": models.SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist(),
                ),
            },
            payload=chunk,
        )
        for chunk, dense_vec, sparse_vec in zip(all_chunks, dense_vectors, sparse_vectors)
    ]

    # Upload in batches of 100 to avoid network timeouts
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=settings.COLLECTION_NAME,
            points=points[i : i + batch_size],
        )

    print(f"Successfully uploaded {len(points)} chunks to Qdrant!")


if __name__ == "__main__":
    ingest_directory()