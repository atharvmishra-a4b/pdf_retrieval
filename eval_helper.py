import os
import json
import logging
from dotenv import load_dotenv
from datetime import datetime

from ragas import evaluate
from datasets import Dataset
from ragas.metrics import Faithfulness, ResponseRelevancy, ContextPrecision, AnswerCorrectness

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# ✅ OpenAI LLM (judge)
ragas_llm = ChatOpenAI(
    model="gpt-3.5-turbo",
    temperature=0
)

# ✅ Embeddings (sentence-transformers)
eval_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def evaluate_rag_response(
    question,
    answer,
    contexts,
    strategy_name,
    chunking_strategy,
    ground_truth=None
):
    """
    Evaluate RAG response and log results
    """

    try:
        data = {
    "question": [question],
    "answer": [answer],
    "contexts": [[doc.page_content for doc in contexts]],
    }

        metrics = [
            Faithfulness(llm=ragas_llm),
            ResponseRelevancy(llm=ragas_llm),
        ]

        if ground_truth:
            data["reference"] = [ground_truth]
            metrics.append(ContextPrecision(llm=ragas_llm))
            metrics.append(AnswerCorrectness(llm=ragas_llm))

        dataset = Dataset.from_dict(data)

        result = evaluate(
            dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=eval_embeddings
        )

        save_metrics_to_json(
            question,
            answer,
            result,
            strategy_name,
            chunking_strategy
        )

        return result

    except Exception as e:
        logging.error(f"Evaluation failed: {e}")
        return None


def save_metrics_to_json(
    question,
    answer,
    result,
    strategy_name,
    chunking_strategy
):
    log_dir = os.path.join("logs", strategy_name)
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, "metrics.jsonl")

    try:
        scores_dict = {}

        # ✅ METHOD 1: Preferred (latest ragas)
        try:
            df = result.to_pandas()
            if not df.empty:
                scores_dict = df.iloc[0].to_dict()
        except Exception:
            pass

        # ✅ METHOD 2: Direct scores fallback
        if not scores_dict and hasattr(result, "scores"):
            try:
                scores_dict = result.scores[0]
            except Exception:
                pass

        # ✅ METHOD 3: Last fallback (string)
        if not scores_dict:
            scores_dict = {"raw_output": str(result)}

        # Convert safely
        clean_scores = {}
        for k, v in scores_dict.items():
            try:
                clean_scores[k] = float(v)
            except:
                clean_scores[k] = str(v)

        log_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "strategy": strategy_name,
            "chunking_strategy": chunking_strategy,
            "question": question,
            "answer": answer,
            "scores": clean_scores
        }

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_data) + "\n")

        print("✅ Metrics saved successfully")

    except Exception as e:
        logging.error(f"Failed to save metrics: {e}")