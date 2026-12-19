import json, os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

with open("thesis_rag_benchmark_redeep.json", "r") as f:
    df = pd.DataFrame(json.load(f))

df["Classification"] = df["is_hallucinated"].map({False: "Grounded", True: "Hallucinated"})
sns.set_theme(style="whitegrid")
palette_colors = {"Grounded": "#1f77b4", "Hallucinated": "#d62728"}

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

sns.histplot(data=df, x="hallucination_index", hue="Classification", palette=palette_colors, kde=True, ax=ax1)
ax1.set_title("ReDeep: Decoupled Hallucination Index Distribution", weight="bold")

sns.scatterplot(data=df, x="external_context_score", y="parametric_knowledge_score", hue="Classification", palette=palette_colors, ax=ax2)
ax2.set_title("ReDeep: Attention Copying (ECS) vs FFN JSD (PKS)", weight="bold")

sns.boxplot(data=df, x="Classification", y="latency_seconds", palette=palette_colors, ax=ax3)
ax3.set_title("Forward Hook Latency per Sample (Seconds)", weight="bold")

sns.barplot(data=df, x="Classification", y="peak_vram_mb", palette=palette_colors, ax=ax4)
ax4.set_title("Peak VRAM Usage (MB)", weight="bold")

plt.tight_layout()
plt.savefig("redeep_evaluation_charts.png", dpi=300)
print("[SUCCESS] Exported 'redeep_evaluation_charts.png'")
