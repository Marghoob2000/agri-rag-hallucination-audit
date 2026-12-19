# Hallucination detection in agricultural RAG

The project runs one hybrid retrieval-augmented generation (RAG) pipeline over a corpus of cotton agronomy and irrigation documents. It audits the generated answers with three hallucination detectors:

| Auditor | Signal | Notebook |
|---|---|---|
| LLM-as-a-Verifier | Next-token logits over rating tokens 1–5 for three rubric criteria | `notebooks/notebook_1_llm_as_verifier.ipynb` |
| HaluCheck | Sentence-level natural language inference (NLI) with `cross-encoder/nli-deberta-v3-base` | `notebooks/notebook_2_halucheck.ipynb` |
| ReDeep | Forward hooks on an intermediate generator module (divergence and hidden-state cosine) | `notebooks/notebook_3_redeep.ipynb` |

Each auditor reports an External Context Score (ECS), which measures grounding in the retrieved evidence, and a Parametric Knowledge Score (PKS), which measures reliance on the model's internal memory. The two are combined into the Unified Hallucination Index (UHI):

$$H = 1.2\,\mathrm{PKS} - 0.8\,\mathrm{ECS}$$

A positive $H$ means that parametric reliance outweighs grounding.

![Pipeline overview](docs/framework_overview.png)

## Repository layout

```
notebooks/      The three Colab notebooks used for the thesis runs, with their outputs
pipelines/      The same code as plain Python, extracted from each notebook's %%writefile cells
  verifier/       LLM-as-a-Verifier
  halucheck/      HaluCheck
  redeep/         ReDeep
scripts/        generate_qa_dataset.py, which builds the QA benchmark
data/           qa_dataset.json (1,002 QA pairs) and the corpus manifest
results/        Per-record outputs of each auditor and the charts used in the paper
docs/           Figures
```

The three pipeline folders share the same structure (`core/`, `models/`, `systems/`, `evaluation/`), but the shared modules differ slightly between them. They are kept exactly as they ran in each notebook, not merged, so that each pipeline matches the results it produced.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The generator is `LiquidAI/LFM2.5-1.2B-Thinking`, which needs a recent `transformers`. A CUDA GPU is recommended. The code falls back to the CPU (in FP32), which is slow.

## Getting the source corpus

The retrieval corpus (`Dataset2/`) is **not** in this repository. Most of its 30 PDFs are papers, extension bulletins and books published by third parties under their own copyright, so they cannot be redistributed in a public repo. [`data/README.md`](data/README.md) lists every file with its size, page count and checksum.

You can get the corpus in either of two ways:

1. **Ask for access.** Open an issue on this repository and the authors can share the corpus privately for research use.
2. **Rebuild it.** Collect the documents listed in `data/README.md` and arrange them as:

   ```
   Dataset2/
   ├── files/     # 8 plain-text notes (.txt)
   └── outputs/   # 30 PDF documents
   ```

   Compare the SHA-256 prefixes with the manifest to confirm that you have the same files.

## Running

### On Google Colab (how the thesis runs were done)

1. **Upload the corpus to Google Drive.** In [Google Drive](https://drive.google.com), open *My Drive*, choose **New → Folder upload**, and upload your `Dataset2` folder. It must sit directly in *My Drive*, so that the PDFs end up in `My Drive/Dataset2/outputs/` and the text files in `My Drive/Dataset2/files/`. The notebooks read the corpus from `/content/drive/MyDrive/Dataset2`.
2. **Open a notebook in Colab.** Go to [colab.research.google.com](https://colab.research.google.com), choose **File → Open notebook → GitHub**, paste this repository's URL, and pick one of the files in `notebooks/`.
3. **Select a GPU.** Choose **Runtime → Change runtime type → T4 GPU** (or better).
4. **Run the first two cells.** The first installs the packages. The second mounts Google Drive; approve the access prompt.
5. **Add the benchmark file.** The notebooks expect it at `/content/qa_dataset.json`. Add a new cell after the Drive mount and run:

   ```python
   !wget -q https://raw.githubusercontent.com/Marghoob2000/agri-rag-hallucination-audit/main/data/qa_dataset.json -O /content/qa_dataset.json
   ```

   Colab clears `/content` when the runtime restarts, so run this cell again after every restart. If the file is missing, the experiment script writes a one-question sample benchmark there and runs on that instead.
6. **Run the remaining cells in order.** Each notebook writes its modules, runs the 1,002-question benchmark, saves `thesis_rag_benchmark_<method>.json`, and draws the charts. Download the results from the Colab file browser, or copy them to Drive, before the session ends.

### Locally

Run a pipeline from inside its folder, pointing it at the corpus and the benchmark:

```bash
cd pipelines/redeep            # or verifier, halucheck
export AGRI_DATA_PATH=/path/to/Dataset2
export AGRI_QA_PATH=../../data/qa_dataset.json
python run_experiments.py      # writes thesis_rag_benchmark_<method>.json here
python generate_thesis_charts.py
```

The two environment variables are the only change from the notebook code. Without them, the scripts use the original Colab paths. Check that `AGRI_QA_PATH` points at a file that exists: if it doesn't, the script writes a one-question sample benchmark there and runs on that instead. The verifier resumes from its results file if one exists, but HaluCheck and ReDeep start from scratch on every run.

**Regenerating the benchmark:** `generate_qa_dataset.py` imports the `core` and `models` modules, so run it with one of the pipeline folders on the path:

```bash
PYTHONPATH=pipelines/halucheck python scripts/generate_qa_dataset.py \
    --data-path /path/to/Dataset2 --output-path benchmark/qa_dataset.json
```

## Results

All results are from 1,002 records with `LiquidAI/LFM2.5-1.2B-Thinking` as the generator. Full per-record outputs are in `results/`.

| Auditor | Flag rule | Flagged | $H>0$ | Mean ECS | Mean UHI | Reference preferred over distractor |
|---|---|---:|---:|---:|---:|---:|
| LLM-as-a-Verifier | ECS < 0.70 | 74.75% | 55.79% | 0.5559 | 0.0883 | 49.65% |
| HaluCheck | ECS < 0.50 | 3.89% | 5.79% | 0.9083 | −0.6167 | 51.35% |
| ReDeep | H > 0 | 1.00% | 1.00% | 0.0984 | −0.0787 | 32.78% |

Read these as descriptions of how each auditor behaves, not as detection accuracy. The benchmark has no independent hallucination labels, and the implementation issues below affect what the scores mean.

## Known issues

The paper documents these issues. The code is left unchanged so that it matches the reported results.

- **HaluCheck reads the wrong NLI class.** `evaluation/halucheck_auditor.py` takes the last class probability. The checkpoint's class order is [contradiction, entailment, neutral], so the stored ECS is the neutral-class probability, not the entailment probability.
- **ReDeep's divergence is not a standard Jensen–Shannon divergence.** The `kl_div` arguments reverse the KL direction, and `batchmean` reduces over a one-dimensional vocabulary vector. The stored PKS stays near zero, so the cosine term drives the UHI.
- **ReDeep's ECS is a fixed-position hidden-state cosine** (final token against token 5). It does not measure attention-copying heads directly, and it can fall outside [0, 1].
- **The verifier's ECS is a normalized expected rubric rating**, not a calibrated probability of factuality.
- **The lexical proxy label** (Jaccard overlap > 0.15 between the response and the reference) is 0 for every record, so the stored ECE and Brier values do not measure calibration.
- **The three runs did not score identical responses.** ReDeep and HaluCheck match on 999 records. The verifier used a different prompt and a repetition penalty, and its responses differ on all 1,002.

## Citation

If you use this code, please cite the preprint:

```bibtex
@article{ahmad2026agrirag,
  title   = {Hallucination Detection in Agricultural Retrieval-Augmented Language Models:
             An Implementation Audit of Logit-Based, NLI-Based, and Mechanistic Verification},
  author  = {Ahmad, Syed Marghoob and Ul Jabbar, Absaar},
  journal = {Preprint submitted to Elsevier},
  year    = {2026}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The QA benchmark and the results files contain excerpts from third-party documents; their copyright stays with the original publishers.
