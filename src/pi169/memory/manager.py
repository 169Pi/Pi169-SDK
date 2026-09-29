from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Sequence
from uuid import uuid4

from .context_builder import (
    ContextBuilder,
    DefaultContextBuilder,
)
from .embeddings import (
    EmbeddingProvider,
)
from .models import (
    Memory,
    MemoryQuery,
    MemoryResult,
    MemoryType,
    Message,
    Session,
)
from .retrieval import (
    MemoryRetriever,
)
from .storage import (
    MemoryNotFoundError,
    StorageBackend,
)
from .vector_store import (
    VectorStore,
)


class MemoryManagerError(Exception):
    """Base exception for memory manager errors."""


class MemoryManager:
    """
    Main orchestration layer for local session-based memory.

    Responsibilities:
        - Manage sessions and messages
        - Create memory records and handle deduplication
        - Generate embeddings and update FAISS vector index
        - Retrieve relevant memories using hybrid vector/filter strategies
        - Build model-ready context for completion pipelines
        - Rebuild the vector index from SQLite (Source of Truth)
        - Delete memories/sessions deterministically
    """

    def __init__(
        self,
        *,
        storage: StorageBackend,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        retriever: MemoryRetriever | None = None,
        context_builder: ContextBuilder | None = None,
        top_k: int = 5,
        similarity_threshold: float = 0.70,
        recent_messages: int = 10,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

        if recent_messages < 0:
            raise ValueError("recent_messages cannot be negative.")

        if embedding_provider.dimension != vector_store.dimension:
            raise ValueError(
                f"Embedding provider dimension ({embedding_provider.dimension}) "
                f"does not match vector store dimension ({vector_store.dimension})."
            )

        self._storage = storage
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

        self._top_k = top_k
        self._similarity_threshold = similarity_threshold
        self._recent_messages = recent_messages

        self._retriever = retriever or MemoryRetriever(
            storage=storage,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            default_top_k=top_k,
            default_similarity_threshold=similarity_threshold,
        )

        self._context_builder = context_builder or DefaultContextBuilder()

    # ==================================================================
    # Lifecycle
    # ==================================================================

    def initialize(self) -> None:
        """Initialize persistent storage and load the vector index."""
        self._storage.initialize()

        try:
            self._vector_store.load()
        except Exception as exc:
            raise MemoryManagerError(
                "Failed to load the memory vector index."
            ) from exc

    def close(self) -> None:
        """Persist the vector index and close storage."""
        try:
            self._vector_store.save()
        except Exception as exc:
            raise MemoryManagerError(
                "Failed to save the memory vector index."
            ) from exc
        finally:
            self._storage.close()

    # ==================================================================
    # Sessions
    # ==================================================================

    def get_or_create_session(
        self,
        session_id: str,
        *,
        metadata: dict | None = None,
    ) -> Session:
        """Get an existing session or create a new one."""
        if not session_id:
            raise ValueError("session_id cannot be empty.")

        session = self._storage.get_session(session_id)
        if session is not None:
            return session

        now = self._now()
        session = Session(
            session_id=session_id,
            created_at=now,
            updated_at=now,
            message_count=0,
            summary=None,
            metadata=metadata or {},
        )

        created_session = self._storage.create_session(session)
        self._storage.commit()
        return created_session

    def get_session(self, session_id: str) -> Session | None:
        """Get a session without creating it."""
        return self._storage.get_session(session_id)

    def delete_session(self, session_id: str) -> None:
        """Delete a session and its associated memory vectors."""
        memories = self._storage.get_memories(session_id)
        memory_ids = [memory.id for memory in memories]

        if memory_ids:
            self._vector_store.delete(memory_ids)

        self._storage.delete_session(session_id)
        self._storage.commit()
        self._vector_store.save()

    # ==================================================================
    # Messages
    # ==================================================================

    def save_message(self, message: Message) -> Message:
        """
        Persist a conversation message and commit storage atomically.

        Note: Storage handles incrementing message_count and updating session timestamp.
        """
        session = self._storage.get_session(message.session_id)
        if session is None:
            raise MemoryManagerError(
                f"Session '{message.session_id}' does not exist."
            )

        saved_message = self._storage.add_message(message)
        self._storage.commit()
        return saved_message

    def get_recent_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[Message]:
        """
        Return the most recent messages for a session in chronological order.
        """
        limit = self._recent_messages if limit is None else limit
        if limit <= 0:
            return []

        return self._storage.get_recent_messages(session_id, limit=limit)

    # ==================================================================
    # Memory Creation
    # ==================================================================

    def save_memory(
        self,
        *,
        session_id: str,
        content: str,
        memory_type: str | MemoryType,
        source_message_id: str | None = None,
        metadata: dict | None = None,
    ) -> Memory:
        """
        Create and persist a semantic memory record.
        """
        content = content.strip()
        if not content:
            raise ValueError("Memory content cannot be empty.")

        session = self._storage.get_session(session_id)
        if session is None:
            raise MemoryManagerError(
                f"Session '{session_id}' does not exist."
            )

        normalized_memory_type = (
            memory_type.value
            if isinstance(memory_type, MemoryType)
            else memory_type
        )

        content_hash = self._content_hash(content)

        existing_memory = self._storage.get_memory_by_hash(
            session_id=session_id,
            content_hash=content_hash,
        )
        if existing_memory:
            return existing_memory

        # Generate embedding vector
        try:
            embedding = self._embedding_provider.embed_one(content)
        except Exception as exc:
            raise MemoryManagerError(
                "Failed to generate memory embedding."
            ) from exc

        now = self._now()
        memory = Memory(
            id=str(uuid4()),
            session_id=session_id,
            content=content,
            memory_type=normalized_memory_type,
            source_message_id=source_message_id,
            created_at=now,
            updated_at=now,
            last_accessed_at=None,
            access_count=0,
            content_hash=content_hash,
            embedding_model=self._embedding_provider.model_name,
            embedding_dimension=self._embedding_provider.dimension,
            embedding_version=self._embedding_provider.version,
            metadata=metadata or {},
        )

        # SQLite is Primary Source of Truth
        try:
            self._storage.add_memory(memory)
            self._storage.commit()
        except Exception as exc:
            raise MemoryManagerError("Failed to persist memory in SQLite.") from exc

        # Update derived FAISS vector store
        try:
            self._vector_store.add(ids=[memory.id], vectors=[embedding])
            self._vector_store.save()
        except Exception as exc:
            raise MemoryManagerError(
                "Memory persisted in SQLite, but updating vector index failed. "
                "Run rebuild_index() to sync index."
            ) from exc

        return memory

    # ==================================================================
    # Retrieval
    # ==================================================================

    def retrieve(
        self,
        *,
        session_id: str,
        query: str,
        memory_type: str | MemoryType | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> list[MemoryResult]:
        """
        Retrieve memories relevant to a query, with optional memory_type filtering.
        """
        if not query or not query.strip():
            return []

        session = self._storage.get_session(session_id)
        if session is None:
            raise MemoryManagerError(
                f"Session '{session_id}' does not exist."
            )

        normalized_memory_type = (
            memory_type.value
            if isinstance(memory_type, MemoryType)
            else memory_type
        )

        memory_query = MemoryQuery(
            session_id=session_id,
            query=query.strip(),
            memory_type=normalized_memory_type,
            top_k=self._top_k if top_k is None else top_k,
            similarity_threshold=(
                self._similarity_threshold
                if similarity_threshold is None
                else similarity_threshold
            ),
        )

        return self._retriever.retrieve(memory_query)

    # ==================================================================
    # Context Building
    # ==================================================================

    def build_context(
        self,
        *,
        session_id: str,
        current_message: Message | None = None,
        query: str | None = None,
        memory_type: str | MemoryType | None = None,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        recent_messages: int | None = None,
    ) -> list[dict[str, str]]:
        """
        Build model-ready prompt context containing relevant memories, 
        recent dialogue history, and current message.
        """
        if current_message is not None:
            if current_message.session_id != session_id:
                raise ValueError("current_message belongs to a different session.")

            retrieval_query = (
                query if query is not None else current_message.content
            )
        else:
            retrieval_query = query or ""

        memories: list[MemoryResult] = []
        if retrieval_query.strip():
            memories = self.retrieve(
                session_id=session_id,
                query=retrieval_query,
                memory_type=memory_type,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )

        message_limit = (
            self._recent_messages if recent_messages is None else recent_messages
        )
        recent = self.get_recent_messages(session_id, limit=message_limit)

        if current_message is not None:
            recent = [msg for msg in recent if msg.id != current_message.id]

        return self._context_builder.build(
            memories=memories,
            recent_messages=recent,
            current_message=current_message,
        )

    # ==================================================================
    # Memory Access & Management
    # ==================================================================

    def get_memory(self, memory_id: str) -> Memory | None:
        """Get a memory by ID."""
        return self._storage.get_memory(memory_id)

    def delete_memory(self, memory_id: str) -> None:
        """Delete a memory from SQLite and FAISS."""
        memory = self._storage.get_memory(memory_id)
        if memory is None:
            raise MemoryNotFoundError(memory_id)

        self._storage.delete_memory(memory_id)
        self._storage.commit()
        self._vector_store.delete([memory_id])
        self._vector_store.save()

    def mark_memory_accessed(self, memory_id: str) -> None:
        """Mark a memory record as accessed and commit."""
        self._storage.mark_memory_accessed(memory_id)
        self._storage.commit()

    # ==================================================================
    # Vector Index Maintenance
    # ==================================================================

    def rebuild_index(self) -> None:
        """
        Rebuild the FAISS vector index cleanly from SQLite (Primary Source of Truth).
        """
        memories = self._storage.get_all_memories()

        if not memories:
            self._vector_store.clear()
            self._vector_store.save()
            return

        contents = [m.content for m in memories]
        try:
            embeddings = self._embedding_provider.embed(contents)
        except Exception as exc:
            raise MemoryManagerError(
                "Failed to batch generate embeddings while rebuilding vector index."
            ) from exc

        memory_ids = [m.id for m in memories]

        self._vector_store.rebuild(ids=memory_ids, vectors=embeddings)
        self._vector_store.save()

    # ==================================================================
    # Persistence & Helpers
    # ==================================================================

    def save(self) -> None:
        """Persist storage state and vector index."""
        self._storage.commit()
        self._vector_store.save()

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _content_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


__all__ = [
    "MemoryManager",
    "MemoryManagerError",
]