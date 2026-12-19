import torch
import numpy as np
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class HaluCheckAuditor:
    def __init__(self, nli_model_name="cross-encoder/nli-deberta-v3-base"):
        print(f"Booting HaluCheck AutoFactNLI Entailment Engine: {nli_model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name)
        if torch.cuda.is_available():
            self.nli_model = self.nli_model.cuda()
        self.nli_model.eval()

    def _decompose_atomic_facts(self, text):
        """Stage 2: Decomposes responses into atomic facts."""
        sentences = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 8]
        return sentences if sentences else [text]

    def analyze_hallucination(self, query, context, response):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()

        if "</think>" in response:
            clean_response = response.split("</think>")[-1].strip()
        else:
            clean_response = response

        atomic_facts = self._decompose_atomic_facts(clean_response)
        fact_scores = []

        for fact in atomic_facts:
            inputs = self.tokenizer(context, fact, return_tensors="pt", truncation=True, max_length=512)
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.nli_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                entailment_prob = float(probs[-1].cpu().numpy()) if probs.shape[0] == 3 else float(probs[0].cpu().numpy())
                fact_scores.append(entailment_prob)

        ecs = float(np.mean(fact_scores)) if fact_scores else 0.0
        pks = 1.0 - ecs
        detected_hallucination = ecs < 0.50

        latency = time.time() - start_time
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        return {
            "halucheck_faithfulness_ratio": ecs,
            "parametric_knowledge_score": pks,
            "detected_hallucination": detected_hallucination,
            "atomic_fact_scores": fact_scores,
            "latency_seconds": latency,
            "peak_vram_mb": peak_vram_mb
        }
