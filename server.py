"""mem0 本地记忆的 MCP 入口（stdio 协议）。LLM 和嵌入模型走 OpenAI 兼容接口，记忆数据全部保存在本机。"""

import os

from mcp.server.fastmcp import FastMCP

from memory_client import build_memory


memory = build_memory()
USER_ID = os.environ.get("MEM0_USER_ID", "default")

server = FastMCP("mem0")

@server.tool()
def add_memory(text: str) -> str:
    """保存一条需要长期记住的信息，例如用户偏好、项目约定或已确认的决定。"""
    result = memory.add(text, user_id=USER_ID)
    events = [r.get("event") for r in result.get("results", [])]
    return f"done: {events}"

@server.tool()
def search_memory(query: str, top_k: int = 5) -> list[dict]:
    """按语义检索已保存的记忆。回答涉及用户偏好、历史决定或项目背景之前应先调用。"""
    results = memory.search(query, top_k=top_k, filters={"user_id": USER_ID})
    return [{"id": r["id"], "memory": r["memory"]} for r in results["results"]]

@server.tool()
def list_memories(top_k: int = 100) -> list[dict]:
    """列出已保存的全部记忆。"""
    results = memory.get_all(top_k=top_k, filters={"user_id": USER_ID})
    return [{"id": r["id"], "memory": r["memory"]} for r in results["results"]]

@server.tool()
def delete_memory(memory_id: str) -> str:
    """按 ID 删除一条记忆，ID 可从 search_memory 或 list_memories 的结果中获得。"""
    memory.delete(memory_id)
    return memory_id

if __name__ == "__main__":
    server.run(transport="stdio")
