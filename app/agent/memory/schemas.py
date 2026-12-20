"""记忆数据结构。"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class MemoryType(str, Enum):
    PROFILE = "profile"  # 用户偏好/角色
    SEMANTIC = "semantic"  # 稳定事实
    EPISODIC = "episodic"  # 历史任务
    PROCEDURAL = "procedural"  # 做事方式/流程偏好


class MemoryCandidate(BaseModel):
    """LLM 抽取出的候选记忆。"""

    type: MemoryType
    content: str = Field(min_length=2, max_length=500)
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    ttl_days: int | None = Field(default=None, ge=1, le=3650)
    tags: list[str] = Field(default_factory=list)

    @field_validator("content")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()


class ExtractionResult(BaseModel):
    memories: list[MemoryCandidate] = Field(default_factory=list)


class MemoryItem(BaseModel):
    """落库后的记忆。"""

    id: str
    user_id: str = "default_user"
    type: MemoryType
    content: str
    normalized: str
    source: str = ""
    thread_id: str = ""
    confidence: float = 0.6
    importance: float = 0.5
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    last_used_at: str | None = None
    use_count: int = 0
    ttl_days: int | None = None
    superseded_by: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def review_status(self, now: datetime) -> str:
        """Shared decision for retrieval, vector sync and v5 maintenance."""
        if (
            not self.ttl_days
            or self.type != MemoryType.EPISODIC
            or self.metadata.get("policy") != "bounded-v1"
        ):
            return "unmanaged"
        start = datetime.fromisoformat(
            self.metadata.get("reviewed_at", self.created_at)
        )
        horizon = self.ttl_days * 86400
        if (now - start).total_seconds() < horizon:
            return "active"
        uses = self.use_count - self.metadata.get("review_uses", 0)
        recent = (
            self.last_used_at
            and (now - datetime.fromisoformat(self.last_used_at)).total_seconds()
            < horizon
        )
        return "renew" if recent and uses >= 2 else "retire"

    def is_expired(self) -> bool:
        if not self.ttl_days:
            return False
        created = datetime.fromisoformat(self.created_at)
        decision = self.review_status(datetime.now(timezone.utc))
        if decision != "unmanaged":
            return decision == "retire"
        age_days = (datetime.now(timezone.utc) - created).days
        return age_days > self.ttl_days


class MemoryQuery(BaseModel):
    user_id: str = "default_user"
    query: str = ""
    top_k: int = 5
    min_confidence: float = 0.3
    types: list[MemoryType] | None = None
