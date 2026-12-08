"""LLM 评审团：3 个独立 judge 并发评审，按置信度加权分流。

每个 judge 输出：
- approve：通过/不通过的结论
- confidence：对自身结论的置信度（0~1，越高越确信）
- evidence：恰好三条支持结论的证据

分流规则（人工审批是例外而非常态）：
- 三票一致通过 → 自动通过，跳过人工
- 两票通过、唯一反对者置信度低于阈值 → 自动通过（低置信异议不阻断）
- 其余情况（多数反对、或高置信反对）→ 升级人工审批
"""

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from aiwiki.llm import chat_json
from aiwiki.sources import ContextBundle

REVIEW_LOG_FILENAME = ".review_log.jsonl"
DEFAULT_JUDGES = 3
DEFAULT_CONFIDENCE_THRESHOLD = 0.6
JUDGE_TEMPERATURE = 0.7

# 分流结论（显式结构化字段，避免与评审状态语义混淆）
AUTO_APPROVE = "auto_approve"
HUMAN_REVIEW = "human_review"

# 三个独立视角：同一套通过标准下各自侧重不同，保证评审多样性
JUDGE_PERSONAS = [
    "你是内容完整性评审，重点检查主题覆盖面、素材利用率，以及是否存在该有却缺失的页面。",
    "你是结构逻辑评审，重点检查章节分组是否合理、页面边界是否重叠、阅读顺序是否清晰。",
    "你是事实与规范评审，重点检查内容是否有素材依据、术语是否一致、slug 与内链等格式是否合规。",
]

OUTLINE_CRITERIA = """评审对象是一份 wiki 大纲（JSON，含 audience 和 pages）。
通过标准（须全部满足）：
1. 页面覆盖主题的核心方面，且每个页面都能在给定素材或主题描述中找到依据。
2. section 分组合理，不存在两个页面内容高度重叠。
3. 页面粒度适中（5-12 页），首页 slug 为 index，其余 slug 为英文小写连字符格式且唯一。
4. 每页 summary 清楚说明该页要回答的问题。"""

SAMPLE_CRITERIA = """评审对象是 wiki 首页样片（Markdown 正文）。
通过标准（须全部满足）：
1. 事实陈述均能在给定素材中找到依据，没有编造的数据、引用或来源。
2. 以一级标题开头，二三级标题结构清晰，中文表达通顺。
3. 内链只指向可用内链清单中的页面，格式为 [标题](./slug.md)，且首页链接到其余页面。
4. 内容贴合页面目标 summary，无跑题，无空洞套话。"""

VERDICT_SCHEMA = """只输出 JSON 对象：
{"approve": true 或 false,
 "confidence": 0.0 到 1.0 之间的浮点数，表示你对自己结论的信心，数值越高表示越确信，
 "evidence": ["证据一", "证据二", "证据三"]}
要求：
1. evidence 必须恰好三条，每条一句话，必须是支持 approve 结论的具体证据
   （通过时引用素材中的具体事实，否决时指出具体的缺陷位置或事实偏差），不要空泛评价。
2. confidence 要如实反映把握程度，证据越充分置信度越高；不要默认给高分。"""


@dataclass
class Verdict:
    persona: str
    approve: bool
    confidence: float
    evidence: list[str] = field(default_factory=list)


@dataclass
class ReviewResult:
    stage: str
    round_index: int
    verdicts: list[Verdict]

    @property
    def approve_count(self) -> int:
        return sum(1 for verdict in self.verdicts if verdict.approve)

    @property
    def rejecters(self) -> list[Verdict]:
        return [verdict for verdict in self.verdicts if not verdict.approve]

    def decision(self, confidence_threshold: float) -> str:
        """按分流规则返回 auto_approve 或 human_review。"""
        if not self.verdicts:
            return HUMAN_REVIEW
        if not self.rejecters:
            return AUTO_APPROVE  # 全票通过
        if (
            len(self.rejecters) == 1
            and self.approve_count > len(self.rejecters)
            and self.rejecters[0].confidence < confidence_threshold
        ):
            return AUTO_APPROVE  # 唯一反对者信心不足，多数通过成立
        return HUMAN_REVIEW

    def reason(self, confidence_threshold: float) -> str:
        """人可读的分流原因，与 decision 一并落日志。"""
        if not self.verdicts:
            return "无有效评审结果，升级人工"
        if not self.rejecters:
            return f"{len(self.verdicts)} 票一致通过，自动放行"
        if len(self.rejecters) == 1 and self.approve_count > len(self.rejecters):
            dissenter = self.rejecters[0]
            if dissenter.confidence < confidence_threshold:
                return (
                    f"{self.approve_count} 票通过、1 票反对，反对者置信度 {dissenter.confidence:.2f} "
                    f"< 阈值 {confidence_threshold:.2f}，低置信异议不阻断，自动放行"
                )
            return (
                f"{self.approve_count} 票通过、1 票反对，但反对者置信度 {dissenter.confidence:.2f} "
                f">= 阈值 {confidence_threshold:.2f}，高置信分歧，升级人工"
            )
        return (
            f"仅 {self.approve_count} 票通过、{len(self.rejecters)} 票反对，多数否决，升级人工"
        )

    def feedback_text(self) -> str:
        """汇总反对意见与证据，作为自动反思重做或人工拒绝后修订重写的输入。"""
        lines = ["评审团未予自动通过，评审证据汇总如下："]
        for index, verdict in enumerate(self.verdicts, start=1):
            tag = "通过" if verdict.approve else "反对"
            lines.append(
                f"\n评审 {index}（{tag}，置信度 {verdict.confidence:.2f}）视角：{verdict.persona}"
            )
            for evidence in verdict.evidence:
                lines.append(f"- 证据：{evidence}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "round": self.round_index,
            "approve_count": self.approve_count,
            "verdicts": [
                {
                    "persona": verdict.persona,
                    "approve": verdict.approve,
                    "confidence": verdict.confidence,
                    "evidence": verdict.evidence,
                }
                for verdict in self.verdicts
            ],
        }


def _parse_verdict(persona: str, data: dict) -> Verdict:
    """解析并约束模型输出：置信度钳制到 [0,1]，证据最多保留三条。"""
    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = min(1.0, max(0.0, confidence))
    raw_ev = data.get("evidence")
    if isinstance(raw_ev, list):
        evidence = [str(item) for item in raw_ev][:3]
    elif raw_ev is not None and str(raw_ev).strip():
        evidence = [str(raw_ev)]
    else:
        evidence = []
    return Verdict(
        persona=persona,
        approve=bool(data.get("approve")),
        confidence=confidence,
        evidence=evidence,
    )


def _judge_system(persona: str, criteria: str) -> str:
    return f"{persona}\n{criteria}\n{VERDICT_SCHEMA}"


async def _one_judge(
    persona: str, criteria: str, user_prompt: str, semaphore: asyncio.Semaphore
) -> Verdict:
    async with semaphore:
        data = await asyncio.to_thread(
            chat_json,
            _judge_system(persona, criteria),
            user_prompt,
            JUDGE_TEMPERATURE,
        )
    return _parse_verdict(persona, data)


async def _panel(
    stage: str, round_index: int, criteria: str, user_prompt: str, judges: int
) -> ReviewResult:
    personas = (JUDGE_PERSONAS * ((judges // len(JUDGE_PERSONAS)) + 1))[:judges]
    semaphore = asyncio.Semaphore(judges)
    verdicts = await asyncio.gather(
        *(_one_judge(persona, criteria, user_prompt, semaphore) for persona in personas)
    )
    return ReviewResult(stage=stage, round_index=round_index, verdicts=list(verdicts))


async def review_outline(
    bundle: ContextBundle, outline: dict, round_index: int = 0, judges: int = DEFAULT_JUDGES
) -> ReviewResult:
    user_prompt = (
        f"## 主题\n{bundle.topic}\n\n"
        f"## 可用素材\n{bundle.render()}\n\n"
        f"## 待评审大纲（JSON）\n{json.dumps(outline, ensure_ascii=False, indent=2)}"
    )
    return await _panel("outline", round_index, OUTLINE_CRITERIA, user_prompt, judges)


async def review_sample(
    bundle: ContextBundle,
    page: dict,
    content: str,
    round_index: int = 0,
    judges: int = DEFAULT_JUDGES,
    *,
    link_map: str,
) -> ReviewResult:
    user_prompt = (
        f"## 页面目标\n{page['title']}：{page['summary']}\n\n"
        f"## 可用素材\n{bundle.render()}\n\n"
        f"## 可用内链清单\n{link_map}\n\n"
        f"## 待评审样片（Markdown）\n{content}"
    )
    return await _panel("sample", round_index, SAMPLE_CRITERIA, user_prompt, judges)


def append_review_log(
    out_dir: Path, result: ReviewResult, confidence_threshold: float | None = None
) -> Path:
    """评审记录追加落 JSONL；传入阈值时同时记录分流结论与原因，保证路由可追溯。"""
    log_path = out_dir / REVIEW_LOG_FILENAME
    record = {"time": datetime.now().isoformat(timespec="seconds"), **result.to_dict()}
    if confidence_threshold is not None:
        record["confidence_threshold"] = confidence_threshold
        record["decision"] = result.decision(confidence_threshold)
        record["reason"] = result.reason(confidence_threshold)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return log_path
