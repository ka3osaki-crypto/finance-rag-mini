import argparse
from .ingest import ingest
from .embed_index import build_index
from .retrieve import retrieve
from .generate import generate_answer_template, generate_answer_llm

DEFAULT_ST_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def main():
    p = argparse.ArgumentParser(prog="rag.cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="Create chunks.csv from documents.csv")

    p_build = sub.add_parser("build-index", help="Embed chunks and save embeddings.npy")
    p_build.add_argument("--model", default=None, help="SentenceTransformer model name (optional)")

    p_ask = sub.add_parser("ask", help="Retrieve topK relevant articles for a query")
    p_ask.add_argument("query", help="User query string")
    p_ask.add_argument("--topk", type=int, default=None, help="Top K results")
    p_ask.add_argument("--threshold", type=float, default=None, help="Similarity threshold")
    p_ask.add_argument("--model", default=None, help="SentenceTransformer model name (optional)")
    p_ask.add_argument("--answer", action="store_true", help="Print consolidated answer")
    p_ask.add_argument("--llm", action="store_true", help="Use LLM to generate the answer (needs OPENAI_API_KEY)")

    args = p.parse_args()

    if args.cmd == "ingest":
        ingest()

    elif args.cmd == "build-index":
        build_index(args.model) if args.model else build_index()

    elif args.cmd == "ask":
        model_name = args.model if args.model else DEFAULT_ST_MODEL
        hits = retrieve(args.query, top_k=args.topk, threshold=args.threshold, model_name=model_name)

        if not hits:
            print("No hits above threshold.")
            return

        for h in hits:
            print("-" * 60)
            base = h.get("score_base", None)
            if base is not None:
                print(f"score(hybrid): {h['score']:.3f}  score(embed): {base:.3f}")
            else:
                print(f"score: {h['score']:.3f}")
            print(f"title: {h['title']} / article_id: {h['article_id']}")
            print(f"text: {h['chunk_text']}")

        if args.answer:
            print("\n" + "=" * 60)
            if args.llm:
                print(generate_answer_llm(args.query, hits))
            else:
                print(generate_answer_template(args.query, hits))

    else:
        p.error("Unknown command")

if __name__ == "__main__":
    main()
