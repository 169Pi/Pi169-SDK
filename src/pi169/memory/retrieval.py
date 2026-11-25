from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from .embeddings import EmbeddingError, EmbeddingProvider
from .models import Memory, MemoryQuery, MemoryResult
from .storage import StorageBackend, StorageError
from .vector_store import VectorStore, VectorStoreError


class RetrievalError(Exception):
    """Raised when memory retrieval fails."""


class MemoryRetriever:
    """
    Semantic memory retrieval coordinator.

    Retrieval flow:

        query
          ↓
        embedding
          ↓
        FAISS
          ↓
        candidate memory IDs
          ↓
        SQLite
          ↓
        session isolation
          ↓
        memory_type filtering (optional)
          ↓
        similarity threshold
          ↓
        top-k results

    Responsibilities:
        - generate query embeddings
        - search the vector store
        - fetch actual memories from storage
        - enforce session isolation
        - apply optional metadata filtering (e.g., memory_type)
        - apply similarity threshold
        - return MemoryResult objects

    This class does NOT:
        - create memories
        - persist conversation messages
        - generate memory content
        - build model context
        - call the LLM
    """

    def __init__(
        self,
        storage: StorageBackend,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        *,
        default_top_k: int = 5,
        default_similarity_threshold: float = 0.70,
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("default_top_k must be greater than zero.")

        if not 0.0 <= default_similarity_threshold <= 1.0:
            raise ValueError(
                "default_similarity_threshold must be between 0.0 and 1.0."
            )

        if embedding_provider.dimension != vector_store.dimension:
            raise ValueError(
                "Embedding provider dimension does not match vector store dimension. "
                f"Embedding provider: {embedding_provider.dimension}, "
                f"vector store: {vector_store.dimension}."
            )

        self._storage = storage
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

        self._default_top_k = default_top_k
        self._default_similarity_threshold = default_similarity_threshold

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: MemoryQuery,
    ) -> list[MemoryResult]:
        """
        Retrieve memories relevant to a query.

        Args:
            query: MemoryQuery containing query text and retrieval constraints.

        Returns:
            MemoryResult objects ordered by descending similarity score.

        Raises:
            RetrievalError: If embedding, vector search, or storage access fails.
            ValueError: If required query fields are missing or invalid.
        """
        if not query.session_id:
            raise ValueError("session_id is required for memory retrieval.")

        query_text = self._get_query_text(query)
        if not query_text:
            return []

        top_k = self._get_top_k(query)
        threshold = self._get_similarity_threshold(query)
        memory_type = self._get_memory_type(query)

        if top_k <= 0:
            return []

        # --------------------------------------------------------------
        # 1. Generate query embedding
        # --------------------------------------------------------------

        try:
            query_embedding = self._embedding_provider.embed_one(query_text)
        except EmbeddingError as exc:
            raise RetrievalError("Failed to generate query embedding.") from exc

        # --------------------------------------------------------------
        # 2. Search FAISS
        # --------------------------------------------------------------

        candidate_k = max(top_k * 20, top_k)

        try:
            candidates = self._vector_store.search(
                vector=query_embedding,
                top_k=candidate_k,
            )
        except VectorStoreError as exc:
            raise RetrievalError("Failed to search vector store.") from exc

        print("\n[DEBUG] FAISS RETRIEVAL")
        print("query:", query_text)
        print("target session_id:", query.session_id)
        print("candidate_k requested:", candidate_k)
        print("number of FAISS candidates returned:", len(candidates))

        for memory_id, score in candidates:
            print(f"  candidate -> score={float(score):.4f} id={memory_id}")

        if not candidates:
            return []

        # --------------------------------------------------------------
        # 3. Fetch actual memory objects from SQLite
        # --------------------------------------------------------------

        memory_ids = [memory_id for memory_id, _ in candidates]

        try:
            memories = self._storage.get_memories_by_ids(memory_ids)
        except StorageError as exc:
            raise RetrievalError("Failed to fetch memories from storage.") from exc

        print("\n[DEBUG] SQLITE LOOKUP RESULT")
        for memory in memories:
            print(
                f"  SQLite memory -> id={memory.id} "
                f"session={memory.session_id} "
                f"content={memory.content!r}"
            )

        if not memories:
            return []

        # --------------------------------------------------------------
        # 4. Build lookup map
        # --------------------------------------------------------------

        memory_map = {memory.id: memory for memory in memories}

        # --------------------------------------------------------------
        # 5. Session isolation + similarity threshold + memory_type filter
        # --------------------------------------------------------------

        print("\n[DEBUG] FILTERING STEP-BY-STEP")
        results: list[MemoryResult] = []

        for memory_id, score in candidates:
            memory = memory_map.get(memory_id)

            if memory is None:
                print(f"  [DISCARD] ID {memory_id} missing in SQLite")
                continue

            # Mandatory session isolation check
            if memory.session_id != query.session_id:
                print(
                    f"  [DISCARD SESSION] id={memory.id} "
                    f"expected_session={query.session_id!r} "
                    f"actual_session={memory.session_id!r}"
                )
                continue

            print(
                f"  [MATCH SESSION] id={memory.id} "
                f"score={score:.4f} "
                f"threshold={threshold:.4f}"
            )

            # Optional memory_type filtering
            if memory_type is not None and memory.memory_type != memory_type:
                print(
                    f"  [DISCARD TYPE] id={memory.id} "
                    f"expected_type={memory_type} "
                    f"actual_type={memory.memory_type}"
                )
                continue

            # Similarity threshold check
            if score < threshold:
                print(
                    f"  [DISCARD THRESHOLD] id={memory.id} "
                    f"score={score:.4f} < threshold={threshold:.4f}"
                )
                continue

            print(f"  [ACCEPTED RESULT] id={memory.id} score={score:.4f}")
            results.append(
                MemoryResult(
                    memory=memory,
                    score=float(score),
                )
            )

            if len(results) >= top_k:
                break

        return results

    # ------------------------------------------------------------------
    # Batch retrieval
    # ------------------------------------------------------------------

    def retrieve_many(
        self,
        queries: Sequence[MemoryQuery],
    ) -> list[list[MemoryResult]]:
        """
        Retrieve memories for multiple queries.
        """
        return [self.retrieve(query) for query in queries]

    # ------------------------------------------------------------------
    # Access tracking
    # ------------------------------------------------------------------

    def mark_results_accessed(
        self,
        results: Sequence[MemoryResult],
    ) -> None:
        """
        Mark successfully retrieved memories as accessed in storage.
        """
        for result in results:
            try:
                self._storage.mark_memory_accessed(result.memory.id)
            except StorageError as exc:
                raise RetrievalError(
                    "Failed to update memory access metadata."
                ) from exc

    # ------------------------------------------------------------------
    # Configuration & Attribute Normalization Helpers
    # ------------------------------------------------------------------

    def _get_query_text(
        self,
        query: MemoryQuery,
    ) -> str:
        """Extract and normalize query text."""
        text = getattr(query, "query", None)

        if text is None:
            # Fallback compatibility if field is named `text`
            text = getattr(query, "text", None)

        if text is None:
            raise ValueError("MemoryQuery must contain query text.")

        if not isinstance(text, str):
            raise ValueError("MemoryQuery query text must be a string.")

        return text.strip()

    def _get_top_k(
        self,
        query: MemoryQuery,
    ) -> int:
        """Get query-specific top_k or fallback to default."""
        value = getattr(query, "top_k", None)

        if value is None:
            return self._default_top_k

        value = int(value)
        if value < 0:
            raise ValueError("MemoryQuery.top_k must be non-negative.")

        return value

    def _get_similarity_threshold(
        self,
        query: MemoryQuery,
    ) -> float:
        """Get query-specific similarity threshold or fallback to default."""
        value = getattr(query, "similarity_threshold", None)

        if value is None:
            return self._default_similarity_threshold

        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

        return value

    def _get_memory_type(
        self,
        query: MemoryQuery,
    ) -> str | None:
        """Extract and normalize memory_type filter string or Enum."""
        value = getattr(query, "memory_type", None)

        if value is None:
            return None

        return value.value if hasattr(value, "value") else str(value)


__all__ = [
    "MemoryRetriever",
    "RetrievalError",
]