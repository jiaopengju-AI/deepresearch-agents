"""Run selected DeepResearch scenarios against a configured chat model."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import load_dotenv


def retrieval(model, multi):
    from app.rag.ingest import ingest
    from app.rag.pipeline import RagPipeline

    scratch = Path(__file__).resolve().parent / "results"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        source = Path(tmp) / "docs"
        source.mkdir()
        (source / "policy.md").write_text(
            "星河商店的退货政策见附件 RT-732。", encoding="utf8"
        )
        (source / "terms.md").write_text(
            "附件 RT-732 规定可退货期限为 17 天。", encoding="utf8"
        )
        index = Path(tmp) / "index"
        ingest(source, index, embedding="hash")
        pipeline = RagPipeline(index)
        query = (
            "星河商店的退货政策在哪个附件？"
            if multi
            else "附件 RT-732 允许几天内退货？"
        )
        evidence = pipeline.search_payload(query, top_k=1)["context"]
        if multi:
            code = model.invoke(f"{evidence}\n{query} 仅返回附件编号。").text.strip()
            if code != "RT-732":
                raise ValueError("first hop: unexpected attachment")
            query = f"附件 {code} 允许几天内退货？"
            evidence = pipeline.search_payload(query, top_k=1)["context"]
        if "17 天" not in evidence:
            raise ValueError("missing evidence")
        return (
            model.invoke(f"{evidence}\n{query} 仅返回阿拉伯数字。").text.strip() == "17"
        )


def context(model):
    from app.agent.context.strategies.v4_evidence import EvidenceContextStrategy
    from evals.expanded.context_continuation import synthetic_cases, trajectory
    from evals.expanded.context_live import score

    case = next(
        c
        for c in synthetic_cases()
        if c.split == "holdout" and c.state != "insufficient"
    )
    messages = trajectory(case)
    messages[0] = messages[0].model_copy(
        update={
            "content": messages[0].content
            + (
                " 只输出 JSON，字段为 status（answerable 或 insufficient）、answer 和 quotes（逐字原文数组）。"
            )
        }
    )
    result = EvidenceContextStrategy(recover=True).compress(
        messages, max_tokens=450, max_tool_tokens=200, thread_id=case.id
    )
    return score(case, model.invoke(result.messages).text)["joint_correct"] is True


def memory(model):
    from evals.runners.run_memory import DATASET, run_case

    case = next(
        row
        for row in map(json.loads, DATASET.read_text(encoding="utf8").splitlines())
        if row["id"] == "m01"
    )
    result = run_case(case, "llm")
    return bool(result["recall"] and result["change_ok"] and not result["stale_rate"])


def main():
    tests = {
        "retrieval": lambda m: retrieval(m, False),
        "multihop": lambda m: retrieval(m, True),
        "context": context,
        "memory": memory,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*tests, "all"], default="all")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_QWEN_MAX"):
        if not os.getenv(key):
            parser.error(f"Missing {key}")
    from app.agent.llm import model

    failed = []
    for name, test in tests.items():
        if args.case not in (name, "all"):
            continue
        try:
            ok = test(model)
        except Exception as exc:
            print(name, type(exc).__name__)
            ok = False
        print(name, "PASS" if ok else "FAIL")
        if not ok:
            failed.append(name)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
