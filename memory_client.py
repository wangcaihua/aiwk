"""mem0 本地 Memory 客户端的统一构建入口。

server.py（MCP 服务）与 aiwiki（AI wiki 生成工具）共用同一份配置，
避免向量库路径、模型参数在多处重复维护。
"""

import os

from mem0 import Memory

from envcfg import api_key, base_url, embed_dims, embed_model, llm_model


def build_memory() -> Memory:
    """按 .env 中的方舟 OpenAI 兼容配置构建本地 mem0 Memory。"""
    return Memory.from_config(
        {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": llm_model,
                    "api_key": api_key,
                    "openai_base_url": base_url,
                    "temperature": 0.1,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": {
                    "model": embed_model,
                    "api_key": api_key,
                    "openai_base_url": base_url,
                    # 必须与嵌入模型实际输出的维度一致
                    "embedding_dims": embed_dims,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": os.path.expanduser("~/.mem0/qdrant"),
                    "collection_name": "mem0",
                },
            },
        }
    )
