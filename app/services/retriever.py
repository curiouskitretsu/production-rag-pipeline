from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import models

from app.core.config import settings
from app.services.ingest import get_qdrant_client

# Load models once at module level so we don't reload them on every query
_dense_model = TextEmbedding(model_name=settings.DENSE_MODEL)
_sparse_model = SparseTextEmbedding(model_name=settings.SPARSE_MODEL)
_reranker = TextCrossEncoder(model_name=settings.RERANKER_MODEL)
_client = get_qdrant_client()


def build_rbac_filter(user_role: str) -> models.Filter:
    """Restrict search to allowed access levels based on the user's role."""
    allowed_levels = ["public", "hr_only"] if user_role == "hr" else ["public"]
    return models.Filter(
        must=[
            models.FieldCondition(
                key="access_level",
                match=models.MatchAny(any=allowed_levels),
            )
        ]
    )


def search_docs(
    query: str,
    user_role: str = "intern",
    top_k: int = 5,
    use_hybrid: bool = True,
    use_reranker: bool = True,
) -> list[dict]:
    """Retrieve and optionally rerank the most relevant document chunks."""
    rbac_filter = build_rbac_filter(user_role)
    dense_vec = list(_dense_model.embed([query]))[0].tolist()

    # Pull a wider candidate pool (20) if reranking, otherwise just top_k
    candidate_limit = 20 if use_reranker else top_k

    if use_hybrid:
        sparse_raw = list(_sparse_model.embed([query]))[0]
        sparse_vec = models.SparseVector(
            indices=sparse_raw.indices.tolist(),
            values=sparse_raw.values.tolist(),
        )
        # Hybrid Search: run Dense + BM25 in parallel and fuse with RRF
        response = _client.query_points(
            collection_name=settings.COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=rbac_filter,
                    limit=candidate_limit,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using="bm25",
                    filter=rbac_filter,
                    limit=candidate_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=candidate_limit,
        )
    else:
        # Baseline: Dense-only search (used later for before-vs-after evals)
        response = _client.query_points(
            collection_name=settings.COLLECTION_NAME,
            query=dense_vec,
            using="dense",
            query_filter=rbac_filter,
            limit=candidate_limit,
        )

    candidates = [point.payload for point in response.points if point.payload]
    if not candidates:
        return []

    if use_reranker:
        # Cross-Encoder scores each (query, chunk) pair directly for high precision
        texts = [c["text"] for c in candidates]
        scores = list(_reranker.rerank(query, texts))
        scored = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [
            {**chunk, "rerank_score": round(float(score), 4)}
            for chunk, score in scored[:top_k]
        ]

    return candidates[:top_k]