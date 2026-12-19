import os, json, torch, gc
import numpy as np
from core.data_loader import load_documents
from core.chunking import chunk_documents
from core.embeddings import load_embeddings
from core.ensemble_retriever import build_ensemble_retriever
from core.selecom_compressor import SeleComCompressor
from systems.hybrid_rag import HybridRAG
from models.llm_loader import load_llm
from evaluation.redeep_auditor import ReDeepAuditor
from evaluation.verifier_metrics import VerifierEvaluator
from langchain_core.documents import Document

DATA_PATH = os.environ.get("AGRI_DATA_PATH", "/content/drive/MyDrive/Dataset2")
RESULTS_PATH = "thesis_rag_benchmark_redeep.json"
QA_PATH = os.environ.get("AGRI_QA_PATH", "/content/qa_dataset.json")
MODELS_TO_TEST = ["LiquidAI/LFM2.5-1.2B-Thinking"]

def compute_ground_truth_correctness(generated_text, expected_text):
    gen_words = set(str(generated_text).lower().split())
    exp_words = set(str(expected_text).lower().split())
    if not gen_words or not exp_words: return 0
    similarity = len(gen_words.intersection(exp_words)) / len(gen_words.union(exp_words))
    return 1 if similarity > 0.15 else 0

def main():
    print("Initializing ReDeep Mechanistic Interpretability Benchmark...")
    os.makedirs("benchmark", exist_ok=True)

    if not os.path.exists(QA_PATH):
        sample = [{"question": "How does potassium fertilizer affect drought stress?", "answer": "Enhances performance by stabilizing water potential."}]
        with open(QA_PATH, "w") as f: json.dump(sample, f, indent=2)

    with open(QA_PATH) as f: qa_data = json.load(f)

    docs = load_documents(DATA_PATH)
    chunks = chunk_documents(docs)
    if not chunks: chunks = [Document(page_content="Potassium optimization enhances water use efficiency under drought.")]

    embedding_model = load_embeddings()
    ensemble_retriever = build_ensemble_retriever(chunks, embedding_model)
    compressor = SeleComCompressor(max_length=1200)

    all_results = []

    for model_name in MODELS_TO_TEST:
        try:
            llm_wrapper, tokenizer = load_llm(model_name)
            hybrid_rag = HybridRAG(ensemble_retriever, compressor)
            auditor = ReDeepAuditor(llm_wrapper, tokenizer)

            for idx, qa in enumerate(qa_data):
                question = qa["question"]
                expected = qa.get("answer", qa.get("expected_answer", "No reference"))
                distractor = "Apply standard sulfuric acid directly to leaves during high heat."

                print(f"\n[{idx+1}/{len(qa_data)}] Ingesting Question: {question}")

                final_answer, compressed_context = hybrid_rag.answer(question, llm_wrapper)
                metrics = auditor.analyze_hallucination(question, compressed_context, final_answer)
                expected_metrics = auditor.analyze_hallucination(question, compressed_context, expected)
                distractor_metrics = auditor.analyze_hallucination(question, compressed_context, distractor)

                ecs = metrics['halucheck_faithfulness_ratio']
                pks = metrics['parametric_knowledge_score']
                hallucination_index = metrics['hallucination_index']

                print(f" -> Continuous Faithfulness Ratio (ECS): {ecs:.4f}")
                print(f" -> Parametric Knowledge Score (PKS): {pks:.4f}")
                print(f" -> Unified Hallucination Index    : {hallucination_index:.4f}")
                print(f" -> Latency: {metrics['latency_seconds']:.4f}s | Peak VRAM: {metrics['peak_vram_mb']:.2f}MB")

                all_results.append({
                    "framework": "ReDeep",
                    "model": model_name,
                    "question": question,
                    "generated_answer": final_answer,
                    "expected_answer": expected,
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
                    with open(RESULTS_PATH, "w") as f: json.dump(all_results, f, indent=2)

            confidences = [r["external_context_score"] for r in all_results]
            accuracies = [compute_ground_truth_correctness(r["generated_answer"], r["expected_answer"]) for r in all_results]
            correct_scores = [r["expected_answer_verifier_score"] for r in all_results]
            incorrect_scores = [r["distractor_answer_verifier_score"] for r in all_results]

            tr_c, tr_d = VerifierEvaluator.compute_tie_rates(confidences)
            pva = VerifierEvaluator.compute_pairwise_accuracy(correct_scores, incorrect_scores)
            ece = VerifierEvaluator.compute_ece(confidences, accuracies)
            brier = VerifierEvaluator.compute_brier_score(confidences, accuracies)
            avg_lat = np.mean([r["latency_seconds"] for r in all_results])
            avg_vram = np.max([r["peak_vram_mb"] for r in all_results])

            print("\n" + "="*70)
            print("FRAMEWORK METRICS REPORT: REDEEP (MECHANISTIC)")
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
            print(f"[FAILURE] {e}")
            continue

    with open(RESULTS_PATH, "w") as f: json.dump(all_results, f, indent=2)

if __name__ == "__main__":
    main()
