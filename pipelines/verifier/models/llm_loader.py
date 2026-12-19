import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class SmartLLMWrapper:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def __call__(self, messages_or_prompt, temperature=0.1, do_sample=False, **kwargs):
        if isinstance(messages_or_prompt, list):
            prompt = self.tokenizer.apply_chat_template(messages_or_prompt, tokenize=False, add_generation_prompt=True)
        else:
            prompt = messages_or_prompt
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_length = inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": 1024,
            "repetition_penalty": 1.1,
            "pad_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
        gen_kwargs.update(kwargs)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        generated_tokens = outputs[0][input_length:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

def load_llm(model_name):
    print(f"Loading tokenizer handle for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Loading weights matrix for {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    model.eval()
    return SmartLLMWrapper(model, tokenizer), tokenizer
