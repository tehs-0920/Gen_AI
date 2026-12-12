
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoTokenizer, AutoModel


# ---------------------------------------------------------
# Function to Extract Real Attention Weights
# ---------------------------------------------------------

def extract_attention(model_id: str, sentence: str):

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModel.from_pretrained(
        model_id,
        output_attentions=True,
        attn_implementation="eager"
    )

    model.eval()

    inputs = tokenizer(sentence, return_tensors="pt")

    # Disable gradient computation
    with torch.no_grad():
        outputs = model(**inputs)

    # Extract attention weights
    attentions = outputs.attentions

    # Convert token IDs into readable tokens
    raw_tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )

    # Clean GPT-2 token labels
    clean_tokens = [
        tok.replace("Ġ", "·") for tok in raw_tokens
    ]

    return attentions, clean_tokens


# ---------------------------------------------------------
# Input Sentence
# ---------------------------------------------------------

sentence = (
    "The animal didn't cross the street because it was too tired."
)


# ---------------------------------------------------------
# Load BERT and GPT-2 Models
# ---------------------------------------------------------

print("Loading BERT model...")

bert_attn, bert_tokens = extract_attention(
    "bert-base-uncased", sentence
)

print("Loading GPT-2 model...")

gpt2_attn, gpt2_tokens = extract_attention(
    "gpt2", sentence
)

print("\nModels loaded successfully!")

print(
    f"BERT layers: {len(bert_attn)}, "
    f"tensor shape: {tuple(bert_attn[0].shape)}"
)

print(
    f"GPT-2 layers: {len(gpt2_attn)}, "
    f"tensor shape: {tuple(gpt2_attn[0].shape)}"
)


# ---------------------------------------------------------
# Visualization 1: BERT vs GPT-2 Attention
# ---------------------------------------------------------

layer_idx = 5
head_idx = 3

bert_matrix = bert_attn[layer_idx][0, head_idx].numpy()

gpt2_matrix = gpt2_attn[layer_idx][0, head_idx].numpy()

fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))


# BERT Heatmap

sns.heatmap(
    bert_matrix,
    xticklabels=bert_tokens,
    yticklabels=bert_tokens,
    cmap="Blues",
    vmin=0,
    vmax=1,
    ax=axes[0],
    cbar_kws={"label": "Attention Weight"}
)

axes[0].set_title(
    f"BERT (Encoder-Only) — Layer {layer_idx+1}, "
    f"Head {head_idx+1}\nBidirectional (Full Matrix)",
    fontsize=12,
    fontweight="bold"
)

axes[0].set_xlabel("Key Tokens (Attended To)")
axes[0].set_ylabel("Query Tokens (Attending From)")
axes[0].tick_params(axis="x", rotation=45)


# GPT-2 Heatmap

sns.heatmap(
    gpt2_matrix,
    xticklabels=gpt2_tokens,
    yticklabels=gpt2_tokens,
    cmap="Oranges",
    vmin=0,
    vmax=1,
    ax=axes[1],
    cbar_kws={"label": "Attention Weight"}
)

axes[1].set_title(
    f"GPT-2 (Decoder-Only) — Layer {layer_idx+1}, "
    f"Head {head_idx+1}\nCausal Masked (Lower-Triangular Matrix)",
    fontsize=12,
    fontweight="bold"
)

axes[1].set_xlabel("Key Tokens (Attended To)")
axes[1].set_ylabel("Query Tokens (Attending From)")
axes[1].tick_params(axis="x", rotation=45)


plt.tight_layout()

plt.savefig(
    "bert_vs_gpt2_attention.png",
    dpi=300
)

plt.show()


# ---------------------------------------------------------
# Visualization 2: BERT Multi-Head Attention
# First 4 Heads of Layer 1
# ---------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

for h in range(4):

    ax = axes[h // 2, h % 2]

    sns.heatmap(
        bert_attn[0][0, h].numpy(),
        xticklabels=bert_tokens,
        yticklabels=bert_tokens,
        cmap="YlGnBu",
        ax=ax
    )

    ax.set_title(
        f"BERT Layer 1 — Head {h+1}",
        fontweight="bold"
    )

    ax.set_xlabel("Key Tokens")
    ax.set_ylabel("Query Tokens")

    ax.tick_params(axis="x", rotation=45)


plt.tight_layout()

plt.savefig(
    "bert_multihead_grid.png",
    dpi=300
)

plt.show()


# ---------------------------------------------------------
# Experiment Completed
# ---------------------------------------------------------

print("\n======================================")
print("WEEK-9 EXPERIMENT COMPLETED!")
print("======================================")

print("Generated Visualization Files:")

print("1. bert_vs_gpt2_attention.png")
print("2. bert_multihead_grid.png")

print("======================================")
