import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time

class UnifiedFrameworkAuditor:
    def __init__(self, wrapper_or_model, tokenizer):
        if wrapper_or_model.__class__.__name__ == "SmartLLMWrapper":
            self.model = wrapper_or_model.model
        else:
            self.model = wrapper_or_model

        self.tokenizer = tokenizer
        self.score_tokens = ["1", "2", "3", "4", "5"]
        self.scale_values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.token_ids = [self.tokenizer.encode(t, add_special_tokens=False)[-1] for t in self.score_tokens]

    def _compute_logit_expectation(self, verifier_prompt):
        inputs = self.tokenizer(verifier_prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            next_token_logits = outputs.logits[0, -1, :]
            target_logits = next_token_logits[self.token_ids]
            probabilities = F.softmax(target_logits, dim=0).cpu().numpy()

        expected_score = sum(p * v for p, v in zip(probabilities, self.scale_values))
        return float(expected_score)

    def analyze_hallucination(self, query, context, response):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()

        if "</think>" in response:
            clean_response = response.split("</think>")[-1].strip()
        else:
            clean_response = response

        criteria = {
            "factual_faithfulness": "Is every single fact inside the Generated Response directly mentioned in the Context?",
            "agronomic_feasibility": "Does the response contradict specific chemical, nutrient, or water metrics listed in Context?",
            "eco_regional_validity": "Does the response apply Context's localized geographic constraints accurately?"
        }

        sub_scores = {}
        for criterion_key, description in criteria.items():
            verifier_prompt = f"""[CONTEXT REFERENCE BLOCK]\n{context}\n\n[EVALUATION TARGET]\nQuery: {query}\nResponse: {clean_response}\n\nCriterion: {description}\nRate 1 (completely unsupported) to 5 (100% verified).\nScore Digit:"""
            sub_scores[criterion_key] = self._compute_logit_expectation(verifier_prompt)

        mean_raw_score = sum(sub_scores.values()) / len(sub_scores)
        continuous_faithfulness_ratio = (mean_raw_score - 1.0) / 4.0
        derived_parametric_score = 1.0 - continuous_faithfulness_ratio
        detected_hallucination = continuous_faithfulness_ratio < 0.70

        verifier_uncertainty = float(np.var(list(sub_scores.values())))
        latency = time.time() - start_time
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        return {
            "halucheck_faithfulness_ratio": float(continuous_faithfulness_ratio),
            "parametric_knowledge_score": float(derived_parametric_score),
            "detected_hallucination": bool(detected_hallucination),
            "verifier_uncertainty": verifier_uncertainty,
            "sub_criteria_scores": sub_scores,
            "latency_seconds": latency,
            "peak_vram_mb": peak_vram_mb
        }
