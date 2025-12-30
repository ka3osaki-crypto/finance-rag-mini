from __future__ import annotations
from typing import List, Dict, Optional
import os
import requests
from dotenv import load_dotenv

load_dotenv(".env")

def generate_answer_template(query: str, hits: List[Dict]) -> str:
    if not hits:
        return (
            "該当する条文が見つかりませんでした（閾値以上の一致なし）。\n"
            "別の言い回しで質問するか、閾値を下げて再検索してください。"
        )

    lines = []
    lines.append(f"問：{query}")
    lines.append("")
    lines.append("結論（検索結果ベース）：")
    lines.append("守秘義務に関連しそうな条文として、以下が該当します。")
    lines.append("")
    lines.append("根拠条文：")
    for h in hits:
        lines.append(f"- {h['article_id']}（score={h['score']:.3f}）：{h['chunk_text']}")
    lines.append("")
    lines.append("注意：これは検索結果の抜粋であり、法的助言ではありません。原文を確認してください。")
    return "\n".join(lines)

def _format_context(hits: List[Dict]) -> str:
    return "\n".join(f"[{h['article_id']}] {h['chunk_text']}" for h in hits)

def generate_answer_llm(
    query: str,
    hits: List[Dict],
    model: Optional[str] = None,
    base_url: str = "http://localhost:11434",
) -> str:
    if not hits:
        return generate_answer_template(query, hits)

    model = model or os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    system = (
        "あなたは契約書（NDA）の条文検索アシスタントです。"
        "必ず提示された根拠条文だけを根拠に回答し、推測で断定しないでください。"
        "質問が『〜はどこ？』の場合は、定義条文よりも『義務・禁止・制限・存続』の条文を優先して引用してください。"
        "（例：管理義務、第三者開示禁止、目的外利用禁止、存続期間、従業員/委託先への開示条件）"
        "返還義務・差止請求・定義は補助として扱ってください。"
    )

    user = (
        f"質問：{query}\n\n"
        "根拠条文（この範囲だけを根拠にすること。根拠にない推測は禁止）：\n"
        f"{_format_context(hits)}\n\n"
        "次の形式で、日本語で必ず出力してください（見出し・順番を変えない／空欄禁止）。\n\n"
        "【回答】\n"
        "（2〜4行で要点。『守秘義務＝何をしてはいけない/何をしなければならないか』を中心に）\n\n"
        "【根拠条文】\n"
        "・[条番号] その条文が示す義務/禁止を一言で（最大1行）\n"
        "・[条番号] （最大1行）\n"
        "・[条番号] （最大1行）\n\n"
        "【注意】\n"
        "これは法的助言ではありません。原文を確認してください。\n"
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 260},
    }

    try:
        r = requests.post(f"{base_url}/api/chat", json=payload, timeout=180)
        r.raise_for_status()
        data = r.json()
        content = (data.get("message", {}) or {}).get("content", "")
        content = (content or "").strip()
        return content if content else generate_answer_template(query, hits)
    except Exception as e:
        return generate_answer_template(query, hits) + f"\n\n[Local LLM error: {type(e).__name__}]"
