"""
下载本地模型到 models/ 目录
============================
项目用到两个模型：
- embed  BAAI/bge-small-zh-v1.5    嵌入模型，把文本变成向量（约 96 MB）
- rerank BAAI/bge-reranker-base    重排序模型，给「问题-片段」对打分（约 1.1 GB）

为什么不用 HuggingFace 自动下载：国内直连 huggingface.co 基本连不上，
hf-mirror.com 虽然能通但实测只有 0.1 MB/s，魔搭（ModelScope）快得多。

下载后代码会优先用本地模型，不联网也能跑。

用法：
    python download_model.py           # 只下嵌入模型（老用法不变）
    python download_model.py rerank    # 只下重排序模型
    python download_model.py all       # 两个都下
"""

import sys
from pathlib import Path

import requests

MODELS = {
    "embed": {
        "repo": "BAAI/bge-small-zh-v1.5",
        "dir": "bge-small-zh-v1.5",
        # sentence-transformers 加载一个嵌入模型所需的文件
        "files": [
            "config.json",
            "config_sentence_transformers.json",
            "modules.json",
            "sentence_bert_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
            "1_Pooling/config.json",
        ],
    },
    "rerank": {
        "repo": "BAAI/bge-reranker-base",
        "dir": "bge-reranker-base",
        # cross-encoder 只需要模型权重 + 分词器，不需要 Pooling 配置
        "files": [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
        ],
    },
}

ROOT = Path(__file__).parent


def download_one(base: str, target_dir: Path, rel_path: str) -> bool:
    dst = target_dir / rel_path
    url = f"{base}/{rel_path}"

    # 已存在且大小一致就跳过
    try:
        head = requests.head(url, allow_redirects=True, timeout=30)
        remote_size = int(head.headers.get("Content-Length", 0))
        if dst.exists() and remote_size and dst.stat().st_size == remote_size:
            print(f"  跳过 {rel_path}（已存在）")
            return True
    except Exception:
        remote_size = 0

    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"  下载 {rel_path} ...", end="", flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            got = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1024 * 512):
                    f.write(chunk)
                    got += len(chunk)
                    if got % (50 * 1024 * 1024) < 1024 * 512:
                        print(f" {got / 1e6:.0f}MB", end="", flush=True)
        tmp.replace(dst)
        print(f" 完成 ({got / 1e6:.1f} MB)")
        return True
    except Exception as e:
        tmp.unlink(missing_ok=True)
        print(f" 失败：{type(e).__name__} {e}")
        return False


def fetch(key: str) -> bool:
    cfg = MODELS[key]
    target_dir = ROOT / "models" / cfg["dir"]
    base = f"https://modelscope.cn/models/{cfg['repo']}/resolve/master"
    print(f"\n[{key}] {cfg['repo']} → {target_dir}")
    ok = True
    for f in cfg["files"]:
        if not download_one(base, target_dir, f):
            ok = False
    if ok:
        print(f"[{key}] 模型已就绪：{target_dir}")
    else:
        print(f"[{key}] 有文件下载失败，请重试")
    return ok


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "embed"
    keys = list(MODELS) if arg == "all" else [arg]
    if any(k not in MODELS for k in keys):
        print(f"未知参数：{arg}，可选：{', '.join(MODELS)} 或 all")
        return 2
    ok = all([fetch(k) for k in keys])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
