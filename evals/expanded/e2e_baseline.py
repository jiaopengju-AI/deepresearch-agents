"""Capture the citation-verifier-off baseline through the actual task API."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx

from evals.expanded.e2e_cases import PILOT_ID, REPO, load_suite, read_cases


def configure(index: Path, output: Path) -> dict:
    settings = {
        "AGENT_BACKEND": "langgraph",
        "CONTEXT_STRATEGY": "v4",
        "MEMORY_STRATEGY": "v4",
        "RAG_VERSION": "v2",
        "RAG_INDEX_DIR": str(index),
        "RAG_TOP_K": "5",
        "RAG_CANDIDATE_K": "20",
        "EMBEDDING_BACKEND": "local",
        "RAG_ENABLE_QUERY_REWRITE": "false",
        "RAG_ENABLE_EVIDENCE_FOLLOWUP": "false",
        "RAG_ENABLE_LLM_RERANK": "false",
        "SEARCH_BACKEND": "fixture",
        "CHECKPOINT_BACKEND": "sqlite",
        "CHECKPOINT_PATH": str(output / "checkpoints.db"),
        "MEMORY_DB_PATH": str(output / "memory.db"),
        "TRACE_DIR": str(output / "traces"),
        "DATA_DIR": str(output / "data"),
        "ENABLE_TRACE": "true",
        "ENABLE_HITL": "true",
        "APPROVAL_REQUIRED_TOOLS": "generate_markdown,convert_md_to_pdf",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGSMITH_TRACING": "false",
    }
    os.environ.update(settings)
    return settings


def index_checksums(index, filenames):
    checksums = {}
    for name in filenames:
        with (index / name).open("rb") as source:
            checksums[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return checksums


async def run_case(client, case, timeout, output):
    thread_id = f"e2e-{case['id']}-{uuid4().hex}"
    task_url = f"/api/task/{thread_id}"
    report_name = f"{case['id']}.md"
    query = (
        f"{case['query']} 只依据本地知识库报告，给关键事实标注引用并列出来源与页码。"
        f"依据不足时写明缺口。请将报告保存为当前工作目录下的 {report_name}。"
    )
    started = monotonic()
    response = await client.post("/api/task", json={
        "thread_id": thread_id, "query": query, "user_id": thread_id,
    })
    response.raise_for_status()
    handled = set()
    events = []
    terminal = None
    status = "timeout"

    try:
        async with asyncio.timeout(timeout):
            while terminal is None:
                response = await client.get(f"/api/traces/{thread_id}")
                if response.status_code == 404:
                    await asyncio.sleep(0.5)
                    continue
                response.raise_for_status()
                events = response.json()["events"]
                last = events[-1]
                if last["event"] != "run_end":
                    await asyncio.sleep(0.5)
                    continue
                if last["status"] != "waiting_approval":
                    terminal = last
                    status = last["status"]
                    break
                approval = next(
                    event for event in reversed(events) if event["event"] == "approval_required"
                )
                calls = approval["data"]["payload"]["calls"]
                pending = frozenset(call["id"] for call in calls)
                if pending not in handled:
                    decisions = {
                        call["id"]: {
                            "approved": call["name"] == "generate_markdown",
                            "reason": "基线只批准写入本次评测的 Markdown 报告。",
                        }
                        for call in calls
                    }
                    response = await client.post(task_url + "/approve", json={"decisions": decisions})
                    response.raise_for_status()
                    handled.add(pending)
                await asyncio.sleep(0.5)
    except TimeoutError:
        await client.post(task_url + "/cancel")

    answer = next((event["data"]["result"] for event in reversed(events)
                   if event["event"] == "task_result"), None)
    session_dir = REPO / "app" / "output" / f"session_{thread_id}"
    artifacts = (terminal or {}).get("artifacts", [])
    report_path = session_dir / report_name
    if report_name in artifacts and report_path.is_file():
        (output / report_name).write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")
        report = report_name
    else:
        report = None
    return {
        "id": case["id"], "track": case["track"], "status": status, "trace_id": thread_id,
        "elapsed_seconds": round(monotonic() - started, 2),
        "answer": answer, "report": report, "artifacts": artifacts, "gold": case["gold"],
    }


async def run(cases, timeout, output):
    from app.agent.builder import close_checkpointer
    from app.api.server import app

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://eval") as client:
                response = await client.get("/api/health")
                response.raise_for_status()
                (output / "health.json").write_text(
                    json.dumps(response.json(), ensure_ascii=False, indent=2), encoding="utf-8",
                )
                with (output / "results.jsonl").open("x", encoding="utf-8") as results:
                    for case in cases:
                        row = await run_case(client, case, timeout, output)
                        results.write(json.dumps(row, ensure_ascii=False) + "\n")
                        results.flush()
                        print(f"{row['id']}: {row['status']}, report={bool(row['report'])}", flush=True)
                        if row["status"] in {"error", "timeout"}:
                            return 1
    finally:
        await close_checkpointer()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default=REPO / "data" / "index_local", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for one run")
    parser.add_argument("--timeout", default=240, type=int, help="Per-case deadline in seconds")
    parser.add_argument("--pilot", action="store_true", help="Run a report case outside the scored suite")
    args = parser.parse_args()
    index = args.index.resolve()
    required_files = ("meta.json", "chunks.jsonl", "vectors.npy", "vectors_chunks.jsonl", "bm25.pkl")
    missing = [name for name in required_files if not (index / name).is_file()]
    if missing:
        parser.error("Missing v2 index files: " + ", ".join(missing))
    meta = json.loads((index / "meta.json").read_text(encoding="utf-8"))
    if meta.get("version") != "v2" or meta.get("embedder") != "local_bge":
        parser.error("Expected a v2 index built with local BGE")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    cases = ([read_cases("retrieval_cases.jsonl")[PILOT_ID]]
             if args.pilot else load_suite()["reports"])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = configure(index, output)
    (output / "manifest.json").write_text(json.dumps({
        "arm": "baseline",
        "settings": settings,
        "index_sha256": index_checksums(index, required_files),
        "cases": cases,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return asyncio.run(run(cases, args.timeout, output))


if __name__ == "__main__":
    raise SystemExit(main())
