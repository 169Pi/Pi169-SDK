from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class MemoryConfig:
    """
    Configuration for the local session-based memory system.

    Memory is opt-in. When disabled, the SDK behaves exactly
    as it did before memory support was added.
    """

    enabled: bool = False

    storage_path: str | Path = "~/.pi169/memory"

    top_k: int = 5
    similarity_threshold: float = 0.60
    recent_messages: int = 10

    fail_mode: str = "silent"

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError(
                "similarity_threshold must be between 0.0 and 1.0."
            )

        if self.recent_messages < 0:
            raise ValueError(
                "recent_messages cannot be negative."
            )

        if self.fail_mode not in {"silent", "strict"}:
            raise ValueError(
                "fail_mode must be either 'silent' or 'strict'."
            )

        self.storage_path = str(
            Path(self.storage_path).expanduser()
        )


__all__ = ["MemoryConfig"]