import argparse
import hashlib
import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from core.data_loader import load_documents
from core.chunking import chunk_documents
from models.llm_loader import load_llm


DEFAULT_DATA_PATH = "/hdd2/sines/dsmll/margoob.sines/cotton_hallucination_thesis/Dataset2/"
DEFAULT_OUTPUT_PATH = "benchmark/qa_dataset.json"
DEFAULT_MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
DEFAULT_TARGET_TOTAL_PAIRS = 1000
DEFAULT_PAIRS_PER_CHUNK = 4
DEFAULT_MAX_CHUNKS = 400
DEFAULT_MAX_RETRIES = 3
DEFAULT_SAVE_EVERY = 3
DEFAULT_MAX_NEW_TOKENS = 1024


def normalize_text(text: str) -> str:
    """Normalize model output before parsing."""
    if text is None:
        return ""

    text = str(text)

    # Remove chain-of-thought tags if the model emits them.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)

    # Remove markdown fences.
    text = text.replace("```json", "```")
    text = text.replace("```", "")

    return text.strip()


def _valid_qa_item(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and isinstance(item.get("question"), str)
        and isinstance(item.get("answer"), str)
        and item.get("question").strip() != ""
        and item.get("answer").strip() != ""
    )


def _coerce_items(parsed: Any) -> List[Dict[str, Any]]:
    """Convert a parsed JSON object into a list of QA dicts if possible."""
    if isinstance(parsed, list):
        items = parsed
    elif isinstance(parsed, dict):
        if isinstance(parsed.get("qa_pairs"), list):
            items = parsed["qa_pairs"]
        elif isinstance(parsed.get("items"), list):
            items = parsed["items"]
        elif "question" in parsed and "answer" in parsed:
            items = [parsed]
        else:
            return []
    else:
        return []

    clean_items = []
    for item in items:
        if _valid_qa_item(item):
            clean_items.append(item)
    return clean_items


def extract_json_candidates(text: str) -> List[Any]:
    """
    Try to decode JSON objects/arrays from arbitrary text.
    Returns all valid JSON objects found, in order of appearance.
    """
    cleaned = normalize_text(text)
    if not cleaned:
        return []

    decoder = json.JSONDecoder()
    candidates = []

    # Scan for any JSON starting point and attempt raw decode there.
    for idx, ch in enumerate(cleaned):
        if ch not in "[{":
            continue
        try:
            obj, end = decoder.raw_decode(cleaned[idx:])
            candidates.append(obj)
        except json.JSONDecodeError:
            continue

    return candidates


def parse_qa_from_text(text: str) -> List[Dict[str, Any]]:
    """Extract QA pairs from raw model text."""
    candidates = extract_json_candidates(text)

    for candidate in candidates:
        items = _coerce_items(candidate)
        if items:
            return items

    # Fallback: try to find individual dict-like blocks.
    cleaned = normalize_text(text)
    dict_blocks = re.findall(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    recovered: List[Dict[str, Any]] = []
    for block in dict_blocks:
        try:
            obj = json.loads(block)
            if _valid_qa_item(obj):
                recovered.append(obj)
        except Exception:
            continue

    return recovered


def make_item_hash(question: str, answer: str) -> str:
    """Canonical hash for duplicate removal."""
    normalized = re.sub(r"\s+", " ", f"{question.strip().lower()}||{answer.strip().lower()}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def enrich_item(item: Dict[str, Any], source_file: str) -> Dict[str, Any]:
    """Standardize a QA item and attach metadata."""
    return {
        "question": str(item.get("question", "")).strip(),
        "answer": str(item.get("answer", "")).strip(),
        "source_chunk": source_file,
        "task_type": "question_answering",
    }


def build_generation_prompt(context_text: str, source_file: str, pairs_per_chunk: int) -> str:
    """Create a strict prompt for structured QA generation."""
    return f"""You are a dataset generation engine.

Rules:
- Return ONLY a valid JSON array.
- Do NOT include explanations, markdown, code fences, or <think> tags.
- Do NOT copy the passage verbatim as the answer unless necessary.
- Use only facts supported by the passage.
- Generate exactly {pairs_per_chunk} distinct question-answer pairs.
- Every item must have these keys exactly:
  "question", "answer", "source_chunk", "task_type"

Passage:
{context_text}

Return this shape exactly:
[
  {{
    "question": "Question text?",
    "answer": "Answer text.",
    "source_chunk": "{source_file}",
    "task_type": "question_answering"
  }}
]"""


def build_repair_prompt(raw_output: str, source_file: str, pairs_per_chunk: int) -> str:
    """Ask the model to repair malformed output into valid JSON."""
    raw_output = raw_output[:8000]  # keep the repair prompt bounded
    return f"""Convert the following text into a valid JSON array.

Rules:
- Return ONLY JSON.
- No markdown.
- No commentary.
- No <think> tags.
- Keep only QA items with keys: question, answer, source_chunk, task_type.
- If there are more than {pairs_per_chunk} valid QA items, keep the first {pairs_per_chunk}.
- If there are fewer, return as many valid items as possible.

Target source_chunk value:
{source_file}

Text to repair:
{raw_output}"""


def ensure_output_dir(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def load_existing_pairs(output_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(output_path):
        return []
    try:
        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            cleaned = []
            for item in data:
                if _valid_qa_item(item):
                    cleaned.append(enrich_item(item, item.get("source_chunk", "unknown_doc.txt")))
            return cleaned
    except Exception:
        pass
    return []


def save_pairs(output_path: str, pairs: Sequence[Dict[str, Any]]) -> None:
    ensure_output_dir(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(list(pairs), f, ensure_ascii=False, indent=2)


def maybe_select_chunks(chunks: Sequence[Any], max_chunks: int) -> List[Any]:
    """Evenly sample chunks across the corpus."""
    total = len(chunks)
    if total == 0:
        return []

    if total <= max_chunks:
        return list(chunks)

    step = max(1, total // max_chunks)
    selected = list(chunks[::step])[:max_chunks]

    # If slicing left us short, top up from the end.
    if len(selected) < max_chunks:
        needed = max_chunks - len(selected)
        selected.extend(list(chunks[-needed:]))

    return selected[:max_chunks]


def generate_for_chunk(
    llm,
    chunk,
    source_file: str,
    pairs_per_chunk: int,
    max_new_tokens: int,
    max_retries: int,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Generate QA pairs for one chunk, with retries and repair passes."""
    context_text = getattr(chunk, "page_content", "")
    prompt = build_generation_prompt(context_text, source_file, pairs_per_chunk)

    messages = [
        {
            "role": "system",
            "content": "You are a strict JSON-only data generation engine.",
        },
        {"role": "user", "content": prompt},
    ]

    last_raw = None

    for attempt in range(1, max_retries + 1):
        try:
            raw_output = llm(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                do_sample=False,
            )
            last_raw = raw_output
            items = parse_qa_from_text(raw_output)
            if items:
                return items[:pairs_per_chunk], raw_output
        except Exception as e:
            last_raw = f"[LLM ERROR] {e}"

        # Repair pass
        try:
            repair_messages = [
                {
                    "role": "system",
                    "content": "You return only valid JSON and nothing else.",
                },
                {
                    "role": "user",
                    "content": build_repair_prompt(last_raw or "", source_file, pairs_per_chunk),
                },
            ]
            repaired = llm(
                repair_messages,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                do_sample=False,
            )
            items = parse_qa_from_text(repaired)
            if items:
                return items[:pairs_per_chunk], repaired
        except Exception as e:
            last_raw = f"[REPAIR ERROR] {e}"

        time.sleep(0.3 * attempt)

    return [], last_raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a QA dataset from reference documents.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--target-total-pairs", type=int, default=DEFAULT_TARGET_TOTAL_PAIRS)
    parser.add_argument("--pairs-per-chunk", type=int, default=DEFAULT_PAIRS_PER_CHUNK)
    parser.add_argument("--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--shuffle", action="store_true", help="Shuffle selected chunks before generation.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Loading reference documents from path: {args.data_path}...")
    docs = load_documents(args.data_path)

    if not docs:
        print("[ERROR] No valid source documents discovered. Please check dataset path.")
        return

    chunks = chunk_documents(docs)
    total_chunks = len(chunks)
    print(f"Successfully loaded {total_chunks} raw context blocks.")

    selected_chunks = maybe_select_chunks(chunks, args.max_chunks)

    if args.shuffle:
        random.shuffle(selected_chunks)

    print(f"Allocating localized extraction engine: {args.model_name}...")
    llm, tokenizer = load_llm(args.model_name)

    generated_qa_pairs = load_existing_pairs(args.output_path)
    seen_hashes = {
        make_item_hash(item["question"], item["answer"])
        for item in generated_qa_pairs
    }

    if generated_qa_pairs:
        print(f"Checkpoint found! Resuming with {len(generated_qa_pairs)} existing pairs.")

    print(f"\nStarting batch generation loop (Target: {args.target_total_pairs} pairs)...")

    for idx, chunk in enumerate(selected_chunks, start=1):
        if len(generated_qa_pairs) >= args.target_total_pairs:
            print(f"\n[SUCCESS] Reached target size of {len(generated_qa_pairs)} pairs. Ending loop.")
            break

        source_name = getattr(chunk, "metadata", {}).get("source", "unknown_doc.txt")
        source_file = os.path.basename(source_name)

        print(f"[{idx}/{len(selected_chunks)}] Ingesting context from {source_file} | Total Generated so far: {len(generated_qa_pairs)}")

        items, raw_debug = generate_for_chunk(
            llm=llm,
            chunk=chunk,
            source_file=source_file,
            pairs_per_chunk=args.pairs_per_chunk,
            max_new_tokens=args.max_new_tokens,
            max_retries=args.max_retries,
        )

        added_in_chunk = 0
        for item in items:
            enriched = enrich_item(item, source_file)
            h = make_item_hash(enriched["question"], enriched["answer"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            generated_qa_pairs.append(enriched)
            added_in_chunk += 1

        if added_in_chunk > 0:
            print(f"   -> Extracted +{added_in_chunk} unique QA pairs from chunk.")
        else:
            print("   [Warning] No valid JSON QA pairs recovered from this chunk.")

        if raw_debug and added_in_chunk == 0:
            print("   [Debug] Last model output snippet:")
            print(raw_debug[:1200].replace("\n", "\n           "))

        if idx % args.save_every == 0 and generated_qa_pairs:
            save_pairs(args.output_path, generated_qa_pairs)
            print(f"   [Checkpoint] Saved {len(generated_qa_pairs)} pairs to {args.output_path}")

    if generated_qa_pairs:
        save_pairs(args.output_path, generated_qa_pairs)
        print(f"\n[FINAL STATUS] Production dataset saved successfully with {len(generated_qa_pairs)} entries at: {args.output_path}")
    else:
        print("\n[CRITICAL ERROR] Pipeline extracted 0 cumulative QA items.")

    del llm
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()