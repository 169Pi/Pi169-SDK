from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4


# ============================================================================
# Helpers
# ============================================================================


def _utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _parse_datetime(value: Any) -> datetime:
    """
    Convert a stored datetime value into a timezone-aware datetime.

    SQLite stores timestamps as ISO-8601 strings.
    """
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        dt = datetime.fromisoformat(value)
    else:
        raise ValueError(
            f"Invalid datetime value: {value!r}"
        )

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt


def _parse_json(
    value: Any,
    default: Any,
) -> Any:
    """Safely parse JSON stored in SQLite."""
    if value is None:
        return default

    if isinstance(value, (dict, list)):
        return value

    if isinstance(value, str):
        return json.loads(value)

    return default


# ============================================================================
# Memory Types
# ============================================================================


class MemoryType(str, Enum):
    """
    Type of information stored as semantic memory.

    V1 intentionally keeps this simple.
    """

    CONVERSATION = "conversation"
    FACT = "fact"
    PREFERENCE = "preference"
    DECISION = "decision"
    TASK = "task"
    OTHER = "other"


# ============================================================================
# Metadata
# ============================================================================


@dataclass
class MemoryMetadata:
    """
    Optional metadata associated with a memory.

    Metadata is intentionally flexible in V1.

    Examples:

        {
            "source": "conversation",
            "topic": "sdk",
        }
    """

    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None,
    ) -> "MemoryMetadata":
        return cls(
            data=dict(data or {})
        )

    def to_json(self) -> str:
        return json.dumps(
            self.data,
            ensure_ascii=False,
        )

    @classmethod
    def from_json(
        cls,
        value: str | None,
    ) -> "MemoryMetadata":
        if not value:
            return cls()

        data = json.loads(value)

        if not isinstance(data, dict):
            raise ValueError(
                "Memory metadata JSON must contain an object."
            )

        return cls(data=data)


# ============================================================================
# Session
# ============================================================================


@dataclass
class Session:
    """
    Persistent conversation session.

    A session is the isolation boundary for V1 memory retrieval.
    """

    session_id: str
    created_at: datetime = field(
        default_factory=_utc_now
    )
    updated_at: datetime = field(
        default_factory=_utc_now
    )
    message_count: int = 0
    summary: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError(
                "session_id cannot be empty."
            )

        if self.message_count < 0:
            raise ValueError(
                "message_count cannot be negative."
            )

        self.created_at = _parse_datetime(
            self.created_at
        )

        self.updated_at = _parse_datetime(
            self.updated_at
        )

    def touch(self) -> None:
        """Update the session's modification timestamp."""
        self.updated_at = _utc_now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "message_count": self.message_count,
            "summary": self.summary,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> "Session":
        return cls(
            session_id=str(data["session_id"]),
            created_at=_parse_datetime(
                data["created_at"]
            ),
            updated_at=_parse_datetime(
                data["updated_at"]
            ),
            message_count=int(
                data.get("message_count", 0)
            ),
            summary=data.get("summary"),
            metadata=dict(
                data.get("metadata") or {}
            ),
        )

    @classmethod
    def from_sqlite(
        cls,
        row: Mapping[str, Any],
    ) -> "Session":
        """
        Build a Session from a sqlite3.Row.
        """
        return cls(
            session_id=row["session_id"],
            created_at=_parse_datetime(
                row["created_at"]
            ),
            updated_at=_parse_datetime(
                row["updated_at"]
            ),
            message_count=int(
                row["message_count"] or 0
            ),
            summary=row["summary"],
            metadata=_parse_json(
                row["metadata"],
                {},
            ),
        )


# ============================================================================
# Message
# ============================================================================


@dataclass
class Message:
    """
    Original conversation message.

    Messages represent actual conversation history.

    Retrieved memories must NOT be stored as Message objects.
    """

    session_id: str
    role: str
    content: str

    id: str = field(
        default_factory=lambda: str(uuid4())
    )

    turn_id: str = field(
        default_factory=lambda: str(uuid4())
    )

    sequence: int = 0

    created_at: datetime = field(
        default_factory=_utc_now
    )

    token_count: int | None = None

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError(
                "message id cannot be empty."
            )

        if not self.session_id:
            raise ValueError(
                "session_id cannot be empty."
            )

        if not self.turn_id:
            raise ValueError(
                "turn_id cannot be empty."
            )

        if not self.role:
            raise ValueError(
                "message role cannot be empty."
            )

        if not isinstance(self.content, str):
            raise ValueError(
                "message content must be a string."
            )

        if not self.content.strip():
            raise ValueError(
                "message content cannot be empty."
            )

        if self.sequence < 0:
            raise ValueError(
                "message sequence cannot be negative."
            )

        if (
            self.token_count is not None
            and self.token_count < 0
        ):
            raise ValueError(
                "token_count cannot be negative."
            )

        self.created_at = _parse_datetime(
            self.created_at
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,
            "sequence": self.sequence,
            "created_at": self.created_at.isoformat(),
            "token_count": self.token_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> "Message":
        return cls(
            id=str(
                data.get("id") or uuid4()
            ),
            session_id=str(
                data["session_id"]
            ),
            turn_id=str(
                data.get("turn_id") or uuid4()
            ),
            role=str(data["role"]),
            content=str(data["content"]),
            sequence=int(
                data.get("sequence", 0)
            ),
            created_at=_parse_datetime(
                data.get(
                    "created_at",
                    _utc_now(),
                )
            ),
            token_count=(
                int(data["token_count"])
                if data.get("token_count") is not None
                else None
            ),
            metadata=dict(
                data.get("metadata") or {}
            ),
        )

    @classmethod
    def from_sqlite(
        cls,
        row: Mapping[str, Any],
    ) -> "Message":
        return cls(
            id=row["id"],
            session_id=row["session_id"],
            turn_id=row["turn_id"],
            role=row["role"],
            content=row["content"],
            sequence=int(row["sequence"]),
            created_at=_parse_datetime(
                row["created_at"]
            ),
            token_count=(
                int(row["token_count"])
                if row["token_count"] is not None
                else None
            ),
            metadata=_parse_json(
                row["metadata"],
                {},
            ),
        )


# ============================================================================
# Memory
# ============================================================================


@dataclass
class Memory:
    """
    Persistent semantic memory.

    SQLite stores the complete Memory object.

    FAISS stores only:
        vector + memory ID

    The embedding metadata is stored here so incompatible
    embeddings can be detected during index maintenance.
    """

    session_id: str
    content: str
    memory_type: str | MemoryType

    id: str = field(
        default_factory=lambda: str(uuid4())
    )

    source_message_id: str | None = None

    created_at: datetime = field(
        default_factory=_utc_now
    )

    updated_at: datetime = field(
        default_factory=_utc_now
    )

    last_accessed_at: datetime | None = None

    access_count: int = 0

    content_hash: str = ""

    embedding_model: str = ""

    embedding_dimension: int = 0

    embedding_version: str = ""

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError(
                "memory id cannot be empty."
            )

        if not self.session_id:
            raise ValueError(
                "session_id cannot be empty."
            )

        if not isinstance(self.content, str):
            raise ValueError(
                "memory content must be a string."
            )

        self.content = self.content.strip()

        if not self.content:
            raise ValueError(
                "memory content cannot be empty."
            )

        if isinstance(
            self.memory_type,
            MemoryType,
        ):
            self.memory_type = self.memory_type.value

        if not self.memory_type:
            raise ValueError(
                "memory_type cannot be empty."
            )

        if self.access_count < 0:
            raise ValueError(
                "access_count cannot be negative."
            )

        if self.embedding_dimension < 0:
            raise ValueError(
                "embedding_dimension cannot be negative."
            )

        self.created_at = _parse_datetime(
            self.created_at
        )

        self.updated_at = _parse_datetime(
            self.updated_at
        )

        if self.last_accessed_at is not None:
            self.last_accessed_at = _parse_datetime(
                self.last_accessed_at
            )

    def mark_accessed(self) -> None:
        """
        Update access statistics after successful retrieval/use.
        """
        self.access_count += 1
        self.last_accessed_at = _utc_now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "content": self.content,
            "memory_type": self.memory_type,
            "source_message_id": self.source_message_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_accessed_at": (
                self.last_accessed_at.isoformat()
                if self.last_accessed_at
                else None
            ),
            "access_count": self.access_count,
            "content_hash": self.content_hash,
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "embedding_version": self.embedding_version,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> "Memory":
        last_accessed_at = data.get(
            "last_accessed_at"
        )

        return cls(
            id=str(
                data.get("id") or uuid4()
            ),
            session_id=str(
                data["session_id"]
            ),
            content=str(
                data["content"]
            ),
            memory_type=str(
                data["memory_type"]
            ),
            source_message_id=data.get(
                "source_message_id"
            ),
            created_at=_parse_datetime(
                data.get(
                    "created_at",
                    _utc_now(),
                )
            ),
            updated_at=_parse_datetime(
                data.get(
                    "updated_at",
                    _utc_now(),
                )
            ),
            last_accessed_at=(
                _parse_datetime(last_accessed_at)
                if last_accessed_at
                else None
            ),
            access_count=int(
                data.get("access_count", 0)
            ),
            content_hash=str(
                data.get("content_hash", "")
            ),
            embedding_model=str(
                data.get("embedding_model", "")
            ),
            embedding_dimension=int(
                data.get(
                    "embedding_dimension",
                    0,
                )
            ),
            embedding_version=str(
                data.get("embedding_version", "")
            ),
            metadata=dict(
                data.get("metadata") or {}
            ),
        )

    @classmethod
    def from_sqlite(
        cls,
        row: Mapping[str, Any],
    ) -> "Memory":
        last_accessed_at = row[
            "last_accessed_at"
        ]

        return cls(
            id=row["id"],
            session_id=row["session_id"],
            content=row["content"],
            memory_type=row["memory_type"],
            source_message_id=row[
                "source_message_id"
            ],
            created_at=_parse_datetime(
                row["created_at"]
            ),
            updated_at=_parse_datetime(
                row["updated_at"]
            ),
            last_accessed_at=(
                _parse_datetime(last_accessed_at)
                if last_accessed_at
                else None
            ),
            access_count=int(
                row["access_count"] or 0
            ),
            content_hash=row["content_hash"],
            embedding_model=row[
                "embedding_model"
            ],
            embedding_dimension=int(
                row["embedding_dimension"]
            ),
            embedding_version=row[
                "embedding_version"
            ],
            metadata=_parse_json(
                row["metadata"],
                {},
            ),
        )


# ============================================================================
# Memory Relationship
# ============================================================================


@dataclass
class MemoryRelationship:
    """
    Relationship between two memories.

    This model is defined for future extensibility.

    V1 does not require a relationship table or graph-based retrieval.
    """

    source_memory_id: str
    target_memory_id: str
    relationship_type: str

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    created_at: datetime = field(
        default_factory=_utc_now
    )

    def __post_init__(self) -> None:
        if not self.source_memory_id:
            raise ValueError(
                "source_memory_id cannot be empty."
            )

        if not self.target_memory_id:
            raise ValueError(
                "target_memory_id cannot be empty."
            )

        if not self.relationship_type:
            raise ValueError(
                "relationship_type cannot be empty."
            )

        self.created_at = _parse_datetime(
            self.created_at
        )


# ============================================================================
# Memory Query
# ============================================================================


@dataclass
class MemoryQuery:
    """
    Query used by the retrieval layer.

    V1 retrieval is based on:

        semantic similarity
        +
        session isolation
        +
        similarity threshold
        +
        top-k

    There is intentionally no:
        - importance
        - retrieval_mode
    """

    session_id: str
    query: str

    top_k: int = 5

    similarity_threshold: float = 0.70

    memory_type: str | MemoryType | None = None

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError(
                "session_id cannot be empty."
            )

        if not isinstance(self.query, str):
            raise ValueError(
                "query must be a string."
            )

        self.query = self.query.strip()

        if not self.query:
            raise ValueError(
                "query cannot be empty."
            )

        if self.top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between 0.0 and 1.0."
            )

        if isinstance(
            self.memory_type,
            MemoryType,
        ):
            self.memory_type = self.memory_type.value


# ============================================================================
# Memory Result
# ============================================================================


@dataclass
class MemoryResult:
    """
    A retrieved memory and its semantic similarity score.
    """

    memory: Memory
    score: float

    def __post_init__(self) -> None:
        self.score = float(self.score)

        if not -1.0 <= self.score <= 1.0:
            raise ValueError(
                "Memory similarity score must be between "
                "-1.0 and 1.0."
            )

    @property
    def memory_id(self) -> str:
        """Convenience accessor for the memory ID."""
        return self.memory.id

    @property
    def content(self) -> str:
        """Convenience accessor for memory content."""
        return self.memory.content

    @property
    def session_id(self) -> str:
        """Convenience accessor for session ID."""
        return self.memory.session_id


# ============================================================================
# Public exports
# ============================================================================


__all__ = [
    "Session",
    "Message",
    "Memory",
    "MemoryType",
    "MemoryMetadata",
    "MemoryRelationship",
    "MemoryQuery",
    "MemoryResult",
]