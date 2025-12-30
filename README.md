# finance-rag-mini

契約書（NDA）条文を対象にした  
**Embedding検索 + 根拠提示 +（任意で）ローカルLLM生成** のミニRAGデモです。

OpenAI API不要。Ollama を使えば **完全無料**で動作します。

## 主な機能
- 契約条文CSVのチャンク化
- ローカルEmbeddingによる意味検索
- スコア付きTopK条文抽出
- 根拠条文に基づく回答生成（Ollama）

## 実行例
```bash
PYTHONPATH=src python -m rag.cli ingest
PYTHONPATH=src python -m rag.cli build-index
export TOKENIZERS_PARALLELISM=false
PYTHONPATH=src python -m rag.cli ask "守秘義務はどこ？" --topk 5 --threshold 0.30 --answer --llm

使い方
1. チャンク作成
PYTHONPATH=src python -m rag.cli ingest

2. Embeddingインデックス作成
PYTHONPATH=src python -m rag.cli build-index

3. 質問（検索＋生成）
export TOKENIZERS_PARALLELISM=false
PYTHONPATH=src python -m rag.cli ask "守秘義務はどこ？" --topk 5 --threshold 0.30 --answer --llm

設計のポイント

Embedding検索により「守秘義務 / 秘密保持」などの言い換えに対応

回答生成は 検索された条文のみを根拠に使用

APIに依存せず、ローカル環境で再現可能

注意

本リポジトリはデモ目的です。
法的助言ではありません。必ず原文をご確認ください。

tignore
# Python
__pycache__/
*.py[cod]
*.pyd
*.so
*.egg-info/
dist/
build/

# venv
.venv/

# env
.env

# data artifacts
data/processed/
*.npy
(base) iMac:finance-rag-mini masako$ git init
Initialized empty Git repository in /Users/masako/DANA/finance-rag-mini/.git/
(base) iMac:finance-rag-mini masako$ git status
On branch main

No commits yet

Untracked files:
  (use "git add <file>..." to include in what will be committed)
        .env.example
        .gitignore
        README.md
        data/
        requirements.txt
        src/

nothing added to commit but untracked files present (use "git add" to track)
(base) iMac:finance-rag-mini masako$ 