"""
下载 BGE 中文嵌入模型到本地 models/ 目录
==========================================
为什么不用 HuggingFace 自动下载：国内直连 huggingface.co 基本连不上，
hf-mirror.com 虽然能通但实测只有 0.1 MB/s，魔搭（ModelScope）有 1 MB/s 左右。

下载后 rag_tool.py 会优先用本地模型，不联网也能跑。

用法：python download_model.py
"""

import sys
from pathlib import Path

import requests

REPO = "BAAI/bge-small-zh-v1.5"
TARGET_DIR = Path(__file__).parent / "models" / "bge-small-zh-v1.5"
BASE = f"https://modelscope.cn/models/{REPO}/resolve/master"

# sentence-transformers 加载一个 BGE 模型所需的文件
FILES = [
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
]


def download_one(rel_path: str) -> bool:
    dst = TARGET_DIR / rel_path
    url = f"{BASE}/{rel_path}"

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
                    if got % (20 * 1024 * 1024) < 1024 * 512:
                        print(f" {got / 1e6:.0f}MB", end="", flush=True)
        tmp.replace(dst)
        print(f" 完成 ({got / 1e6:.1f} MB)")
        return True
    except Exception as e:
        tmp.unlink(missing_ok=True)
        print(f" 失败：{type(e).__name__} {e}")
        return False


def main():
    print(f"目标目录：{TARGET_DIR}")
    ok = True
    for f in FILES:
        if not download_one(f):
            ok = False
    if ok:
        print(f"\n模型已就绪：{TARGET_DIR}")
    else:
        print("\n有文件下载失败，请重试 python download_model.py")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
