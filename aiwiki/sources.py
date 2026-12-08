"""素材聚合：主题描述 + 本地文档（PDF/DOCX/Markdown/文本）+ mem0 记忆。

输出统一的 ContextBundle，并序列化为 JSON 落盘，
让 outline / sample / generate 各阶段复用同一份素材，保证可复现。
"""

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf4llm
from docx import Document

from memory_client import build_memory

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".md", ".markdown", ".txt", ".rst"}

# 字符预算，按粗略 1 汉字 ≈ 1 token 控制上下文长度
DOC_BUDGET_CHARS = 48_000
MEM0_BUDGET_CHARS = 8_000


@dataclass
class SourceDoc:
    name: str
    kind: str  # pdf / docx / text
    content: str


@dataclass
class ContextBundle:
    topic: str
    docs: list[SourceDoc] = field(default_factory=list)
    memories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ContextBundle":
        return cls(
            topic=data["topic"],
            docs=[SourceDoc(**item) for item in data.get("docs", [])],
            memories=list(data.get("memories", [])),
        )

    def render(self) -> str:
        """渲染成给 LLM 的带标签素材文本。"""
        parts = [f"# 主题\n{self.topic}"]
        if self.memories:
            parts.append(
                "# 历史记忆（来自 mem0）\n" + "\n".join(f"- {m}" for m in self.memories)
            )
        for index, doc in enumerate(self.docs, start=1):
            parts.append(f"# 参考文档 {index}：{doc.name}（{doc.kind}）\n{doc.content}")
        return "\n\n".join(parts)


def _load_pdf(path: Path) -> str:
    return pymupdf4llm.to_markdown(str(path))


def _load_docx(path: Path) -> str:
    document = Document(str(path))
    lines = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_document(path: Path) -> SourceDoc:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return SourceDoc(name=path.name, kind="pdf", content=_load_pdf(path))
    if suffix == ".docx":
        return SourceDoc(name=path.name, kind="docx", content=_load_docx(path))
    return SourceDoc(name=path.name, kind="text", content=_load_text(path))


def collect_documents(paths: list[Path]) -> list[SourceDoc]:
    """支持传入文件或目录；目录递归收集受支持的文件类型。"""
    files: list[Path] = []
    for raw in paths:
        if raw.is_dir():
            files.extend(
                p for p in sorted(raw.rglob("*"))
                if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
            )
        elif raw.is_file():
            files.append(raw)
    return [load_document(path) for path in files]


def collect_memories(topic: str, top_k: int = 10) -> list[str]:
    user_id = os.environ.get("MEM0_USER_ID", "default")
    results = build_memory().search(topic, top_k=top_k, filters={"user_id": user_id})
    memories = [item["memory"] for item in results.get("results", [])]
    budgeted: list[str] = []
    used = 0
    for memory in memories:
        if used + len(memory) > MEM0_BUDGET_CHARS:
            break
        budgeted.append(memory)
        used += len(memory)
    return budgeted


def _apply_doc_budget(docs: list[SourceDoc]) -> list[SourceDoc]:
    if not docs:
        return docs
    quota = max(1, DOC_BUDGET_CHARS // len(docs))
    result: list[SourceDoc] = []
    for doc in docs:
        content = doc.content
        if len(content) > quota:
            content = content[:quota] + "\n\n[...内容过长，已截断...]\n"
        result.append(SourceDoc(name=doc.name, kind=doc.kind, content=content))
    return result


def build_bundle(
    topic: str,
    doc_paths: list[Path] | None = None,
    use_mem0: bool = True,
    mem0_top_k: int = 10,
) -> ContextBundle:
    docs = _apply_doc_budget(collect_documents(doc_paths or []))
    memories = collect_memories(topic, top_k=mem0_top_k) if use_mem0 else []
    return ContextBundle(topic=topic, docs=docs, memories=memories)
