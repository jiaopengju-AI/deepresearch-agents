"""Side-by-side controller check and native DeepResearch retrieval baselines."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from par2_full_eval import MODES, controller, evaluate
from par2_eval import fixture_controller
from challenge_fixture import build_fixture
from common import read

from app.config import get_settings
from app.rag.embedders.local_bge import LocalBGEEmbedder
from app.rag.index.manager import build_index
from app.rag.pipeline import RagPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-index", type=Path, required=True)
    parser.add_argument("--v3-index", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        DATA_DIR=str(args.output / "runtime"),
        OUTPUT_DIR=str(args.output / "runtime"),
        UPDATED_DIR=str(args.output / "runtime"),
        RAG_INDEX_DIR=str(args.v2_index),
        TRACE_DIR=str(args.output / "runtime"),
        FIXTURE_DIR=str(args.output / "runtime"),
        RAG_BM25_WEIGHT="1",
        RAG_DENSE_WEIGHT="1",
        RAG_ENABLE_QUERY_REWRITE="false",
        RAG_ENABLE_LLM_RERANK="false",
    )
    get_settings.cache_clear()
    embedding = LocalBGEEmbedder(args.embedding_dir)
    reports = read("retrieval_cases.jsonl")
    assert len(reports) == 120
    rows = []
    for version, path, rerank in (
        ("v1", args.v2_index, False),
        ("v2", args.v2_index, True),
        ("v3", args.v3_index, True),
    ):
        pipe = RagPipeline(path, version=version, embedder=embedding, rerank=rerank)
        if pipe.index.meta.get("embedder") != embedding.name:
            parser.error(f"{version} requires a matching local BGE index")
        for case in reports:
            start = perf_counter()
            pages = list(
                dict.fromkeys(
                    (hit.chunk.metadata.get("title"), hit.chunk.metadata.get("page"))
                    for hit in pipe.search(case["query"], top_k=20, candidate_k=20)
                )
            )[:5]
            ms = (perf_counter() - start) * 1000
            groups = case.get("evidence_groups", case["gold"])
            found = [
                any(t == g["title"] and p in g["pages"] for t, p in pages)
                for g in groups
            ]
            rows.append(
                dict(
                    suite="reports",
                    id=case["id"],
                    track=case["track"],
                    version=version,
                    pages=pages,
                    complete=all(found),
                    hit=any(found),
                    coverage=sum(found) / len(found),
                    ms=ms,
                )
            )
    chunks, cases = build_fixture(expanded=True)
    assert len(cases) == 120
    idx = args.output / "synthetic_index"
    build_index(chunks, embedding, idx, version="v2", chunker="fixture")
    pipe = RagPipeline(idx, version="v2", embedder=embedding, rerank=False)
    probes = [
        dict(
            case,
            ordinal=i,
            groups=[dict(title=doc, pages=[1]) for doc in case["evidence"]],
        )
        for i, case in enumerate(cases)
    ]
    paired = []
    for name, complete in (("fixture", fixture_controller), ("lexical", controller)):
        paired.extend(
            dict(row, controller=name)
            for row in evaluate("synthetic", pipe, probes, complete)
        )
    assert len(rows) == 360 and len(paired) == 960
    for name, items in (("native_baselines", rows), ("controller_comparison", paired)):
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items),
            encoding="utf-8",
        )
    for version in ("v1", "v2", "v3"):
        for track in ("all", "single", "multi", "cross_doc"):
            group = [
                r
                for r in rows
                if r["version"] == version and (track == "all" or r["track"] == track)
            ]
            print(
                version,
                track,
                len(group),
                sum(r["hit"] for r in group),
                sum(r["complete"] for r in group),
            )
    by_id = {c["id"]: c for c in cases}
    for name in ("fixture", "lexical"):
        group = [r for r in paired if r["controller"] == name]
        for mode in MODES:
            filtered = [r for r in group if r["mode"] == mode]
            bridge = [r for r in filtered if r["track"] == "bridge"]
            print(
                name,
                mode,
                "all",
                sum(r["complete"] is True for r in filtered),
                "bridge",
                sum(r["complete"] is True for r in bridge),
                "id_in_followup",
                sum(
                    any(by_id[r["id"]]["bridge_key"] in q for q in r["queries"][1:])
                    for r in bridge
                ),
            )


if __name__ == "__main__":
    main()
