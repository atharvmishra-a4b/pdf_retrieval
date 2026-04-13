#!/usr/bin/env python3
"""
Batch-evaluate RAG over eval/ground_truth.jsonl using the same stack as app.py.

Writes one JSONL line per question under logs/<strategy>/metrics.jsonl (via eval_helper).

Usage (from this directory):
  pip install -r requirements.txt
  export OPENAI_API_KEY=...
  export PINECONE_API_KEY=...   # if your Pinecone client needs it
  export PINECONE_INDEX_NAME=your-index
  # Optional: namespace where the Gita vectors live (must match ingest)
  export GITA_NAMESPACE=

  python run_eval.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
load_dotenv(ROOT / ".env")

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Match app.py retrieval / generation settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
CHUNKING_STRATEGY = f"recursive_{CHUNK_SIZE}_{CHUNK_OVERLAP}"
RETRIEVER_K = 5


def main() -> int:
    index_name = os.getenv("PINECONE_INDEX_NAME")
    if not index_name:
        print("Set PINECONE_INDEX_NAME in .env or the environment.", file=sys.stderr)
        return 1

    ground_truth_path = ROOT / "eval" / "ground_truth.jsonl"
    if not ground_truth_path.is_file():
        print(f"Missing {ground_truth_path}", file=sys.stderr)
        return 1

    from langchain_openai import ChatOpenAI
    from langchain_pinecone import PineconeVectorStore
    from langchain_community.embeddings import HuggingFaceEmbeddings

    from prompts import get_gita_prompt
    from eval_helper import evaluate_rag_response

    namespace = os.getenv("GITA_NAMESPACE", "")
    strategy_name = namespace if namespace else "default"

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    vectorstore = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        namespace=namespace,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})

    rows = []
    with open(ground_truth_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    print(f"Evaluating {len(rows)} questions (namespace={namespace!r}) ...")

    # Fail fast if this namespace has no vectors (common: ingest used namespace v11, eval uses "")
    for probe in ("Krishna", "Arjuna", "yoga"):
        if retriever.invoke(probe):
            break
    else:
        print(
            "\nERROR: Pinecone returned zero chunks for this namespace.\n"
            "  • If you ran ingest.py as shipped, vectors are in namespace **v11**.\n"
            "    Add to .env:  GITA_NAMESPACE=v11\n"
            "  • Or re-ingest with the namespace you want and set GITA_NAMESPACE to match.\n",
            file=sys.stderr,
        )
        return 1

    for i, row in enumerate(rows, 1):
        question = row["question"]
        reference = row["ground_truth"]
        print(f"[{i}/{len(rows)}] {question[:70]}...")

        context_docs = retriever.invoke(question)
        if not context_docs:
            print(
                f"  WARNING: no retrieval for this question — metrics will look like "
                f"faithfulness=0 (same as empty-context RAG).",
                file=sys.stderr,
            )
        prompt = get_gita_prompt(
            "\n\n".join(d.page_content for d in context_docs),
            question,
        )
        response = llm.invoke(prompt)
        answer = response.content

        evaluate_rag_response(
            question=question,
            answer=answer,
            contexts=context_docs,
            strategy_name=strategy_name,
            chunking_strategy=CHUNKING_STRATEGY,
            ground_truth=reference,
        )

    log_file = ROOT / "logs" / strategy_name / "metrics.jsonl"
    print(f"Done. Metrics appended to: {log_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
