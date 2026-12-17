"""Bounded evidence-gap retrieval with an offline lexical coverage estimate."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from app.rag.index.tokenize import tokenize
from app.rag.types import RetrievalHit

_CLAUSE = re.compile(r"[，,；;？?。！!]|以及|相比|而且|而(?=[^已])|与|和")
_COMPARE = re.compile(r"对比|比较|对照|分别|差异|区别|各自|两[份者种]|同时|跨")
_GENERIC = frozenset(
    "报告 资料 文档 数据 情况 说明 解释 分别 各自 不同 多少 哪些 哪个 是否 什么 影响 结论".split()
)
Mode = Literal["single", "fixed", "adaptive"]
Search = Callable[[str], list[RetrievalHit]]


@dataclass
class SearchTrace:
    hits: list[RetrievalHit]
    queries: list[str]
    requirements: list[str]
    first_pass_coverage: list[float]
    promoted: bool = False


def _page_key(hit: RetrievalHit) -> tuple[str, str]:
    page = hit.chunk.metadata.get("page")
    return hit.chunk.doc_id, str(page) if page is not None else hit.chunk.chunk_id


def _unique_pages(hits: Sequence[RetrievalHit]) -> list[RetrievalHit]:
    indexed: dict[tuple[str, str], RetrievalHit] = {}
    for hit in hits:
        indexed.setdefault(_page_key(hit), hit)
    return list(indexed.values())


def _terms(text: str) -> set[str]:
    return {word for word in tokenize(text) if len(word) >= 2 and word not in _GENERIC}


def _requirements(query: str) -> list[str]:
    question = query.strip()
    parts = [s.strip() for s in _CLAUSE.split(question) if len(_terms(s)) >= 2]
    if _COMPARE.search(question) and len(parts) >= 2:
        return list(dict.fromkeys(parts))[:3]
    return [question]


def _coverage(words: set[str], hit: RetrievalHit) -> float:
    page = f"{hit.chunk.metadata.get('title', '')} {hit.chunk.text}".lower()
    return sum(word in page for word in words) / len(words) if words else 0.0


def search_with_evidence_check(
    query: str,
    retrieve: Search,
    *,
    mode: Mode = "adaptive",
    top_k: int = 5,
    coverage_threshold: float = 0.5,
    preserve_coverage: bool = False,
) -> SearchTrace:
    """Retrieve once, then optionally use one slot for a better-covered missing aspect."""
    first = _unique_pages(retrieve(query))[:top_k]
    requirements = _requirements(query)
    terms = [_terms(requirement) for requirement in requirements]
    coverage = [
        max((_coverage(words, hit) for hit in first), default=0.0) for words in terms
    ]
    trace = SearchTrace(first, [query], requirements, coverage)
    if mode == "single" or len(requirements) < 2 or top_k < 2:
        return trace

    target = len(requirements) - 1
    if mode == "adaptive":
        target = min(range(len(coverage)), key=coverage.__getitem__)
        if coverage[target] >= coverage_threshold:
            return trace

    followup = requirements[target]
    trace.queries.append(followup)
    existing = {_page_key(hit) for hit in first}
    for hit in retrieve(followup):
        if _page_key(hit) in existing:
            continue
        new_coverage = _coverage(terms[target], hit)
        if new_coverage > coverage[target] and new_coverage >= coverage_threshold:
            if preserve_coverage and len(first) == top_k:
                # Replace the lowest ranked page that is redundant for every
                # requirement. A hit can be indispensable even in last place.
                for index in reversed(range(len(first))):
                    candidate = [*first[:index], *first[index + 1:], hit]
                    if all(
                        max(_coverage(words, page) for page in candidate) >= previous
                        for words, previous in zip(terms, coverage, strict=True)
                    ):
                        trace.hits = candidate
                        break
                else:
                    continue
            else:
                trace.hits = [*first[: top_k - 1], hit]
            trace.promoted = True
            break
    return trace
