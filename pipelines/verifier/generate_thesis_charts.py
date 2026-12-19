import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

JSON_PATH = "thesis_rag_benchmark_verifier.json"
OUTPUT_IMAGE = "llm_verifier_evaluation_charts.png"

if not os.path.exists(JSON_PATH):
    print(f"[ERROR] Could not find {JSON_PATH}.")
    exit()

with open(JSON_PATH, "r") as f:
    df = pd.DataFrame(json.load(f))

df["Classification"] = df["is_hallucinated"].map({False: "Grounded", True: "Hallucinated"})
sns.set_theme(style="whitegrid", context="paper")
palette_colors = {"Grounded": "#1f77b4", "Hallucinated": "#d62728"}

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

sns.histplot(data=df, x="hallucination_index", hue="Classification", palette=palette_colors, kde=True, ax=ax1)
ax1.set_title("LLM-as-a-Verifier: Hallucination Index Distribution", weight="bold")

sns.scatterplot(data=df, x="external_context_score", y="parametric_knowledge_score", hue="Classification", palette=palette_colors, ax=ax2)
ax2.set_title("Context Score (ECS) vs Parametric Score (PKS)", weight="bold")

sns.boxplot(data=df, x="Classification", y="latency_seconds", palette=palette_colors, ax=ax3)
ax3.set_title("Verification Latency per Sample (Seconds)", weight="bold")

sns.barplot(data=df, x="Classification", y="peak_vram_mb", palette=palette_colors, ax=ax4)
ax4.set_title("Peak VRAM Usage (MB)", weight="bold")

plt.tight_layout()
plt.savefig(OUTPUT_IMAGE, dpi=300, bbox_inches="tight")
plt.close()
print(f"[SUCCESS] Figure compiled and saved to: '{OUTPUT_IMAGE}'")
