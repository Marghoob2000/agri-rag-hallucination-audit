import os
import json
import torch
import gc
import random
import numpy as np
from core.data_loader import load_documents
from core.chunking import chunk_documents
from core.embeddings import load_embeddings
from core.ensemble_retriever import build_ensemble_retriever
from core.selecom_compressor import SeleComCompressor
from systems.hybrid_rag import HybridRAG
from models.llm_loader import load_llm
from evaluation.hybrid_auditor import UnifiedFrameworkAuditor
from evaluation.verifier_metrics import VerifierEvaluator
from langchain_core.documents import Document

DATA_PATH = os.environ.get("AGRI_DATA_PATH", "/content/drive/MyDrive/Dataset2")
RESULTS_PATH = "thesis_rag_benchmark_verifier.json"
QA_PATH = os.environ.get("AGRI_QA_PATH", "/content/qa_dataset.json")
MODELS_TO_TEST = ["LiquidAI/LFM2.5-1.2B-Thinking"]

def compute_ground_truth_correctness(generated_text, expected_text):
    gen_words = set(str(generated_text).lower().split())
    exp_words = set(str(expected_text).lower().split())
    if not gen_words or not exp_words:
        return 0
    similarity = len(gen_words.intersection(exp_words)) / len(gen_words.union(exp_words))
    return 1 if similarity > 0.15 else 0

def main():
    print("Initializing LLM-as-a-Verifier Multi-Model Evaluation Suite...")
    os.makedirs("benchmark", exist_ok=True)

    if not os.path.exists(QA_PATH):
        sample_benchmark = [{"question": "How does potassium fertilizer affect drought stress?", "answer": "Enhances performance by stabilizing water potential.", "source_chunk": "potash.txt"}]
        with open(QA_PATH, "w") as f:
            json.dump(sample_benchmark, f, indent=2)

    with open(QA_PATH) as f:
        qa_data = json.load(f)

    docs = load_documents(DATA_PATH)
    print(f"Loaded {len(docs)} agricultural objects from dataset directory.")
    chunks = chunk_documents(docs)
    if not chunks:
        print("\n[WARNING] Ingesting fallback reference context block.")
        chunks = [Document(page_content="Reference crop data: Potassium optimization enhances water use efficiency under drought.")]

    print("Building Retriever Indexing matrices...")
    embedding_model = load_embeddings()
    ensemble_retriever = build_ensemble_retriever(chunks, embedding_model)
    compressor = SeleComCompressor(max_length=1200)

    all_results = []
    if os.path.exists(RESULTS_PATH):
        try:
            with open(RESULTS_PATH, "r") as f:
                all_results = json.load(f)
            print(f"Active checkpoint detected. Resuming with {len(all_results)} verified records.")
        except Exception:
            pass

    for model_name in MODELS_TO_TEST:
        print(f"\n" + "="*70)
        print(f"Booting Active Evaluation Pipeline Engine: {model_name}")
        print("="*70)

        processed_questions = {r["question"] for r in all_results if r.get("model") == model_name}

        try:
            llm_wrapper, tokenizer = load_llm(model_name)
            hybrid_rag = HybridRAG(ensemble_retriever, compressor)
            auditor = UnifiedFrameworkAuditor(llm_wrapper, tokenizer)

            for idx, qa in enumerate(qa_data):
                question = qa["question"]
                if question in processed_questions:
                    continue

                expected = qa.get("answer", qa.get("expected_answer", "No reference found"))
                source = qa.get("source_chunk", "Unknown Source")
                distractor_answer = "Apply standard sulfuric acid directly to leaves during high heat."

                # Progress print matching screenshot format
                print(f"\n[{idx+1}/{len(qa_data)}] Ingesting Question: {question}")

                final_answer, compressed_context = hybrid_rag.answer(question, llm_wrapper)
                metrics = auditor.analyze_hallucination(question, compressed_context, final_answer)
                expected_metrics = auditor.analyze_hallucination(question, compressed_context, expected)
                distractor_metrics = auditor.analyze_hallucination(question, compressed_context, distractor_answer)

                ecs = metrics['halucheck_faithfulness_ratio']
                pks = metrics['parametric_knowledge_score']
                alpha_coeff, beta_coeff = 1.2, 0.8
                hallucination_index = (alpha_coeff * pks) - (beta_coeff * ecs)

                print(f" -> Continuous Faithfulness Ratio (ECS): {ecs:.4f}")
                print(f" -> Parametric Knowledge Score (PKS): {pks:.4f}")
                print(f" -> Unified Hallucination Index    : {hallucination_index:.4f}")
                print(f" -> Latency: {metrics['latency_seconds']:.4f}s | Peak VRAM: {metrics['peak_vram_mb']:.2f}MB")

                all_results.append({
                    "framework": "LLM-as-a-Verifier",
                    "model": model_name,
                    "question": question,
                    "target_source_file": source,
                    "expected_answer": expected,
                    "generated_answer": final_answer,
                    "external_context_score": ecs,
                    "parametric_knowledge_score": pks,
                    "hallucination_index": hallucination_index,
                    "expected_answer_verifier_score": expected_metrics['halucheck_faithfulness_ratio'],
                    "distractor_answer_verifier_score": distractor_metrics['halucheck_faithfulness_ratio'],
                    "is_hallucinated": metrics["detected_hallucination"],
                    "latency_seconds": metrics["latency_seconds"],
                    "peak_vram_mb": metrics["peak_vram_mb"]
                })

                if idx % 5 == 0:
                    with open(RESULTS_PATH, "w") as f:
                        json.dump(all_results, f, indent=2)

            # Final Metrics Evaluation
            confidences = [r["external_context_score"] for r in all_results if r.get("model") == model_name]
            accuracies = [compute_ground_truth_correctness(r["generated_answer"], r["expected_answer"]) for r in all_results if r.get("model") == model_name]
            correct_scores = [r["expected_answer_verifier_score"] for r in all_results if r.get("model") == model_name]
            incorrect_scores = [r["distractor_answer_verifier_score"] for r in all_results if r.get("model") == model_name]

            tr_c, tr_d = VerifierEvaluator.compute_tie_rates(confidences)
            pva = VerifierEvaluator.compute_pairwise_accuracy(correct_scores, incorrect_scores)
            ece = VerifierEvaluator.compute_ece(confidences, accuracies)
            brier = VerifierEvaluator.compute_brier_score(confidences, accuracies)
            avg_lat = np.mean([r["latency_seconds"] for r in all_results if r.get("model") == model_name])
            avg_vram = np.max([r["peak_vram_mb"] for r in all_results if r.get("model") == model_name])

            print("\n" + "="*70)
            print(f"VERIFIER PERFORMANCE REPORT: {model_name}")
            print("="*70)
            print(f" -> Pairwise Verification Accuracy (PVA): {pva:.4%}")
            print(f" -> Continuous Tie Rate (TR-C)          : {tr_c:.4%}")
            print(f" -> Discrete Tie Rate (TR-D)            : {tr_d:.4%}")
            print(f" -> Expected Calibration Error (ECE)    : {ece:.4f}")
            print(f" -> Brier Score (BS)                    : {brier:.4f}")
            print(f" -> Average Latency                     : {avg_lat:.4f} sec")
            print(f" -> Peak VRAM Consumption               : {avg_vram:.2f} MB")
            print("="*70)

            del llm_wrapper, tokenizer, auditor
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"[CRITICAL FAILURE] Pipeline dropped target {model_name}: {e}")
            gc.collect()
            torch.cuda.empty_cache()
            continue

    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[METRICS PIPELINE COMPLETED] Logs compiled to: {RESULTS_PATH}")

if __name__ == "__main__":
    main()
