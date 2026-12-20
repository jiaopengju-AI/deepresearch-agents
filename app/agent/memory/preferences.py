"""Explicit user intent gates persistence. BGE matches paraphrases to curated examples."""

import logging
import re
from functools import cached_property

import numpy as np

from .scope import requests_history

SLOTS = {
    "language": {"中文": "汉语|中文", "英文": "英语|英文", "日语": "日语|日文"},
    "format": {
        "表格": "表格|表格化",
        "要点": "要点|分点|列表",
        "纯文本": "纯文本",
        "段落": "段落",
    },
    "depth": {
        "深度研究": "深入分析|深度分析|深度研究|深入研究|深挖|深度调研",
        "快速概览": "快速概览|快速浏览|简要概述|简要分析",
    },
    "source": {
        "优先官方来源": "官方来源|官方数据|官方资料|官网|政府公报|官方发布",
        "优先学术论文": "学术论文|期刊论文|学术文献",
        "优先内部资料": "内部资料|本地知识库|内部报告",
        "优先财报": "公司财报|财报|上市公司年报",
    },
    "style": {
        "通俗易懂": "通俗|大白话|口语化",
        "专业严谨": "严谨|学术风格|专业风格",
        "简洁": "简洁|精炼|言简意赅",
    },
    "citation": {
        "标注页码": "标注页码|附页码|注明页码",
        "附原文链接": "附链接|原文链接|引用链接",
    },
    "structure": {
        "结论先行": "结论先行|先说结论|先给结论",
        "先分析后结论": "先分析后结论|最后给结论",
    },
}
EXAMPLES = {
    ("depth", "深度研究"): [
        "请把原因和背后的机制一层层分析透",
        "深入剖析根本原因并交叉验证证据",
    ],
    ("depth", "快速概览"): ["用几句话让我快速了解全貌", "只概括重点让我快速了解大概"],
    ("style", "通俗易懂"): ["用小白也能听懂的话解释", "用外行人也听得懂的话解释"],
    ("style", "专业严谨"): ["用正式的学术语言撰写", "采用专业准确的术语撰写"],
    ("source", "优先官方来源"): [
        "优先采用主管部门发布的第一手信息",
        "优先引用政府部门公布的统计数字",
    ],
    ("source", "优先学术论文"): [
        "优先引用经过同行评审的研究成果",
        "优先查找学术期刊上的研究",
    ],
    ("structure", "结论先行"): ["开头就告诉我最终的判断", "把最终答案放在最前面"],
}
STABLE = re.compile(
    "以后|今后|每次|一直用|长期使用|我喜欢|我的偏好|习惯用|默认|从现在起|长期偏好|我偏好|我习惯|始终|总是|请记住|都要"
)
TEMP = re.compile("这次|本次|这一次|本轮|这一轮|暂时|临时|仅限")
REVOKE = re.compile("撤回|取消|忘掉|忘记|清除|不再")
NEGATIVE = re.compile(
    "不要|不用|不需要|禁止|避免|别用|不喜欢|不想|不使用|不偏好|无需|不能|不看"
)
LABELS = {
    "语言": "language",
    "格式": "format",
    "研究深度": "depth",
    "信息来源": "source",
    "来源": "source",
    "表达风格": "style",
    "风格": "style",
    "引用": "citation",
    "结构": "structure",
}


def literal(text):
    return {
        k: {v for v, pattern in options.items() if re.search(pattern, text)}
        for k, options in SLOTS.items()
    }


def dimensions(text):
    return {k for k, values in literal(text).items() if values}


def unit(rows):
    arr = np.asarray(rows, dtype=float)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-10)


class PreferenceParser:
    def __init__(self, encoder):
        self.encoder = encoder

    @cached_property
    def anchors(self):
        return unit(
            self.encoder.embed([s for examples in EXAMPLES.values() for s in examples])
        )

    def classify(self, text):
        if self.encoder is None or len(text) < 5:
            return None
        try:
            scores = (
                (self.anchors @ unit(self.encoder.embed([text]))[0])
                .reshape(len(EXAMPLES), -1)
                .max(axis=1)
            )
            first, second = np.argsort(scores)[-2:][::-1]
            if scores[first] >= 0.80 and scores[first] - scores[second] >= 0.035:
                return list(EXAMPLES)[first]
        except Exception:
            logging.getLogger(__name__).warning(
                "Preference encoder unavailable", exc_info=True
            )
        return None

    def parse(self, text):
        """Return overridden dimensions and ordered durable operations."""
        overrides = set()
        ops = []
        stable = False
        text = re.sub(
            r"([，,。；;！!？?\n、]|^)([^，,。；;！!？?\n、]+)[?？]", r"\1？", text
        )
        text = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"', "", text)
        for part in re.split(r"([，,。；;！!？?\n、])", text):
            if part in ("。", "；", ";", "！", "!", "？", "?", "\n"):
                stable = False
                continue
            if len(part.strip()) < 2:
                continue
            if requests_history(part) or re.search(
                "是否|能否|吗|什么|哪些|如何|[“「]", part
            ):
                stable = False
                continue
            temporary = bool(TEMP.search(part))
            if temporary:
                stable = False
            elif STABLE.search(part):
                stable = True
            found = literal(part)
            # A research subject like "查公司财报" is not a source preference.
            if not re.search(
                "优先|引用|参考|依据|来源|为准|只用|采用|使用|偏好|依赖|首选|只看|默认|取消|不再",
                part,
            ):
                found["source"].clear()
            revoke = REVOKE.search(part) and (
                "偏好" in part or "默认" in part or "不再" in part
            )
            if revoke:
                for label, key in LABELS.items():
                    if label in part and not found[key]:
                        found[key].add("*")
            if (
                not any(found.values())
                and (stable or temporary)
                and not REVOKE.search(part)
            ):
                match = self.classify(STABLE.sub("", TEMP.sub("", part)).strip())
                if match:
                    found[match[0]].add(match[1])
            for key, values in found.items():
                if not values:
                    continue
                overrides.add(key)
                if temporary or len(values) != 1 or NEGATIVE.search(part):
                    continue
                if revoke or (stable and not REVOKE.search(part)):
                    ops.append((key, next(iter(values)), bool(revoke)))
            if revoke:
                stable = False
        return overrides, ops
