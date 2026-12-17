"""Evaluate the same PAR²-RAG ablations on both DeepResearch corpora."""

import argparse
import json
import math
import os
import re
from pathlib import Path
from statistics import mean
from time import perf_counter

import common  # noqa: F401 -- load repository and offline settings first
from challenge_fixture import build_fixture

from app.config import get_settings
from app.rag.embedders.local_bge import LocalBGEEmbedder
from app.rag.index.manager import build_index
from app.rag.index.tokenize import tokenize
from app.rag.par2 import PLAN, run_par2
from app.rag.pipeline import RagPipeline

CODE = re.compile(r"\b[A-Z]{2,}-\d{3,}\b")
SPLIT = re.compile(r"[，,；;？?。！!]|以及|分别|与|和")
STOP = set(
    "怎么 什么 多少 哪些 哪种 哪个 报告 文档 对比 比较 对照 说明 为什么 是不是 分别".split()
)
MODES = ("single", "anchor", "iterative", "full")


def terms(text):
    return {t for t in tokenize(text) if len(t) >= 2 and t not in STOP}


def aspects(question):
    parts = [p.strip() for p in SPLIT.split(question)]
    kept = [p for p in parts if len(terms(p)) >= 2 and len(p) >= 5]
    return kept[:3] if len(kept) > 1 else [question]


def controller(prompt, payload):
    """Corpus-independent lexical proxy. It has no access to corpus labels."""
    if prompt == PLAN:
        proposed = [p for p in aspects(payload) if p != payload]
        return json.dumps({"queries": proposed[:2]}, ensure_ascii=False)

    data = json.loads(payload)
    question = data["question"]
    evidence = data["passages"]
    requirements = aspects(question)
    content = [p["text"].lower() for p in evidence]
    known = set(CODE.findall(question))
    selected = []
    gaps = []
    for requirement in requirements:
        wanted = terms(requirement)
        if not wanted or not content:
            continue
        best = max(
            range(len(content)), key=lambda i: sum(t in content[i] for t in wanted)
        )
        overlap = sum(t in content[best] for t in wanted) / len(wanted)
        if overlap >= 0.55:
            selected.append(evidence[best]["id"])
        else:
            gaps.append((overlap, requirement))
    for p in evidence:
        new_ids = set(CODE.findall(p["text"])) - known
        if len(new_ids) == 1 and terms(question).intersection(terms(p["text"])):
            code = next(iter(new_ids))
            if sum(code in e["text"] for e in evidence) == 1:
                return json.dumps(
                    {
                        "selected": [p["id"], *selected],
                        "sufficient": False,
                        "next_query": f"{code} {question}",
                    },
                    ensure_ascii=False,
                )
    next_query = min(gaps)[1] if gaps else ""
    return json.dumps(
        {
            "selected": selected,
            "sufficient": bool(selected) and not gaps,
            "next_query": next_query,
        },
        ensure_ascii=False,
    )


def evaluate(name, pipeline, cases, complete):
    def retrieve(query):
        pages = {}
        for hit in pipeline.search(query, top_k=20, candidate_k=20):
            page = hit.chunk.metadata.get("page")
            key = (hit.chunk.doc_id, page) if page is not None else hit.chunk.chunk_id
            pages.setdefault(key, hit)
        return list(pages.values())

    rows = []
    for case in cases:
        order = (
            MODES[case["ordinal"] % len(MODES) :]
            + MODES[: case["ordinal"] % len(MODES)]
        )
        for mode in order:
            start = perf_counter()
            result = run_par2(
                case["query"], retrieve, complete, mode=mode, frontier_limit=5
            )
            elapsed = (perf_counter() - start) * 1000
            pages = [
                (h.chunk.metadata.get("title"), h.chunk.metadata.get("page"))
                for h in result.hits
            ]
            found = [
                any(t == g["title"] and p in g["pages"] for t, p in pages)
                for g in case["groups"]
            ]
            rows.append(
                dict(
                    suite=name,
                    id=case["id"],
                    track=case["track"],
                    mode=mode,
                    complete=all(found) if found else None,
                    hit=any(found) if found else None,
                    coverage=mean(found) if found else None,
                    pages=pages,
                    queries=result.queries,
                    controller_calls=result.controller_calls,
                    stop_reason=result.stop_reason,
                    ms=elapsed,
                )
            )
    return rows


def summarize(rows):
    summary = []
    for suite in ("reports", "synthetic"):
        suite_rows = [r for r in rows if r["suite"] == suite]
        baseline = {r["id"]: r for r in suite_rows if r["mode"] == "single"}
        tracks = ["all", *sorted({r["track"] for r in suite_rows})]
        for track in tracks:
            for mode in MODES:
                group = [
                    r
                    for r in suite_rows
                    if r["mode"] == mode and (track == "all" or track == r["track"])
                ]
                scored = [r for r in group if r["complete"] is not None]
                unanswerable = [r for r in group if r["complete"] is None]
                improvement = [
                    int(r["complete"]) - int(baseline[r["id"]]["complete"])
                    for r in scored
                ]
                timings = sorted(r["ms"] for r in group)
                summary.append(
                    dict(
                        suite=suite,
                        track=track,
                        mode=mode,
                        n=len(group),
                        scored=len(scored),
                        complete=sum(r["complete"] for r in scored),
                        hit=sum(r["hit"] for r in scored),
                        coverage=round(mean(r["coverage"] for r in scored), 4)
                        if scored
                        else None,
                        wins=improvement.count(1),
                        losses=improvement.count(-1),
                        mean_calls=round(mean(len(r["queries"]) for r in group), 3),
                        mean_controller_calls=round(
                            mean(r["controller_calls"] for r in group), 3
                        ),
                        p95_ms=round(timings[math.ceil(0.95 * len(timings)) - 1], 2),
                        unsupported=len(unanswerable),
                        false_sufficient=sum(
                            r["stop_reason"] == "sufficient" for r in unanswerable
                        )
                        if mode != "single" and unanswerable
                        else None,
                    )
                )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="Optional chat model served on loopback")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    args = parser.parse_args()
    complete = controller
    backend = "lexical"
    if args.model:
        from urllib.parse import urlsplit
        from langchain_openai import ChatOpenAI

        endpoint = urlsplit(args.base_url)
        if endpoint.hostname not in {"127.0.0.1", "::1"} or endpoint.scheme != "http":
            parser.error("--base-url must be a loopback HTTP endpoint")
        client = ChatOpenAI(
            model=args.model,
            base_url=args.base_url,
            api_key="local",
            temperature=0,
            max_retries=0,
            timeout=120,
        )

        def complete(system, payload):
            content = client.invoke([("system", system), ("human", payload)]).content
            return content if isinstance(content, str) else ""

        backend = "local-model"
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        DATA_DIR=str(args.output / "runtime"),
        OUTPUT_DIR=str(args.output / "runtime"),
        UPDATED_DIR=str(args.output / "runtime"),
        RAG_INDEX_DIR=str(args.index),
        TRACE_DIR=str(args.output / "runtime"),
        FIXTURE_DIR=str(args.output / "runtime"),
        RAG_BM25_WEIGHT="1",
        RAG_DENSE_WEIGHT="1",
        RAG_ENABLE_QUERY_REWRITE="false",
        RAG_ENABLE_LLM_RERANK="false",
    )
    get_settings.cache_clear()
    embedding = LocalBGEEmbedder(args.embedding_dir)
    report_pipeline = RagPipeline(
        args.index, version="v2", embedder=embedding, rerank=False
    )
    if report_pipeline.index.meta.get("embedder") != embedding.name:
        parser.error(
            "The reports index must have been built with the supplied local BGE model"
        )
    reports = [
        dict(row, ordinal=i, groups=row.get("evidence_groups", row["gold"]))
        for i, row in enumerate(common.read("retrieval_cases.jsonl"))
    ]
    chunks, challenge = build_fixture(expanded=True)
    synthetic = [
        dict(
            row,
            ordinal=i,
            groups=[dict(title=doc, pages=[1]) for doc in row["evidence"]],
        )
        for i, row in enumerate(challenge)
    ]
    assert len(reports) == len(synthetic) == 120
    index_dir = args.output / "synthetic_index"
    build_index(chunks, embedding, index_dir, version="v2", chunker="fixture")
    synthetic_pipeline = RagPipeline(
        index_dir, version="v2", embedder=embedding, rerank=False
    )

    rows = evaluate("reports", report_pipeline, reports, complete)
    rows.extend(evaluate("synthetic", synthetic_pipeline, synthetic, complete))
    assert len(rows) == len({(r["suite"], r["id"], r["mode"]) for r in rows}) == 960
    summaries = summarize(rows)
    (args.output / f"full_{backend}_results.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    (args.output / f"full_{backend}_summary.json").write_text(
        json.dumps(
            dict(backend=backend, model=args.model, metrics=summaries),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for row in summaries:
        if row["track"] in ("all", "cross_doc", "bridge"):
            print(row)


if __name__ == "__main__":
    main()
