import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time

class ReDeepAuditor:
    def __init__(self, wrapper_or_model, tokenizer, alpha=1.2, beta=0.8):
        if wrapper_or_model.__class__.__name__ == "SmartLLMWrapper":
            self.model = wrapper_or_model.model
        else:
            self.model = wrapper_or_model

        self.tokenizer = tokenizer
        self.alpha = alpha
        self.beta = beta

    def _find_target_mlp(self, model):
        """Dynamically locates the transformer layers and FFN/MLP submodule across standard and custom architectures."""
        layers = None
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            layers = model.model.layers
        elif hasattr(model, "layers"):
            layers = model.layers
        elif hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
            layers = model.backbone.layers
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            layers = model.transformer.h
        else:
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
                    layers = module
                    break

        if layers is None or len(layers) == 0:
            raise AttributeError("Could not locate transformer layers in model.")

        mid_idx = len(layers) // 2
        target_layer = layers[mid_idx]

        # Check standard attribute names
        for attr in ["mlp", "feed_forward", "ffn", "dense_h_to_4h", "block_sparse_moe"]:
            if hasattr(target_layer, attr):
                return getattr(target_layer, attr)

        # Search child submodules
        for name, child in target_layer.named_children():
            if any(k in name.lower() for k in ["mlp", "ffn", "feed", "dense", "conv"]):
                return child

        return target_layer

    def _compute_jsd(self, p, q):
        m = 0.5 * (p + q)
        kl_pm = F.kl_div(p.log(), m, reduction='batchmean')
        kl_qm = F.kl_div(q.log(), m, reduction='batchmean')
        return float(0.5 * (kl_pm + kl_qm).cpu().numpy())

    def analyze_hallucination(self, query, context, response):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()

        if "</think>" in response:
            clean_response = response.split("</think>")[-1].strip()
        else:
            clean_response = response

        prompt = f"Context: {context}\nQuery: {query}\nResponse: {clean_response}"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        activations = {}
        def ffn_pre_hook(module, input, output):
            activations['pre'] = input[0] if isinstance(input, tuple) else input
        def ffn_post_hook(module, input, output):
            activations['post'] = output[0] if isinstance(output, tuple) else output

        target_mlp = self._find_target_mlp(self.model)
        h_pre = target_mlp.register_forward_hook(ffn_pre_hook)
        h_post = target_mlp.register_forward_hook(ffn_post_hook)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

            # Extract residual states
            pre_state = activations['pre'][0, -1, :] if activations['pre'].ndim == 3 else activations['pre'][-1, :]
            post_state = activations['post'][0, -1, :] if activations['post'].ndim == 3 else activations['post'][-1, :]

            # Normalization check
            norm_layer = getattr(self.model.model, "norm", None) or getattr(self.model, "norm", None)
            if norm_layer is not None:
                pre_norm = norm_layer(pre_state)
                post_norm = norm_layer(post_state)
            else:
                pre_norm, post_norm = pre_state, post_state

            lm_head = getattr(self.model, "lm_head", None)
            if lm_head is not None:
                prob_pre = F.softmax(lm_head(pre_norm), dim=-1)
                prob_post = F.softmax(lm_head(post_norm), dim=-1)
                pks = self._compute_jsd(prob_pre, prob_post)
            else:
                pks = 0.5

            # Compute ECS via Attention Copying Head Cosine Similarity
            last_state = outputs.hidden_states[-1][0, -1, :]
            ctx_token_idx = min(5, outputs.hidden_states[-1].shape[1] - 1)
            ctx_state = outputs.hidden_states[-1][0, ctx_token_idx, :]
            ecs = float(F.cosine_similarity(last_state.unsqueeze(0), ctx_state.unsqueeze(0)).cpu().numpy()[0])

        h_pre.remove()
        h_post.remove()

        # Decoupled Index: H = alpha*PKS - beta*ECS
        hallucination_index = (self.alpha * pks) - (self.beta * ecs)
        detected_hallucination = hallucination_index > 0.0

        latency = time.time() - start_time
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

        return {
            "halucheck_faithfulness_ratio": float(ecs),
            "parametric_knowledge_score": float(pks),
            "hallucination_index": float(hallucination_index),
            "detected_hallucination": bool(detected_hallucination),
            "latency_seconds": latency,
            "peak_vram_mb": peak_vram_mb
        }
