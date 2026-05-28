import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Dummy dataset ──────────────────────────────────────────────
# 8 sentences, each 5 tokens, vocab of 20 words
batch_size = 8
seq_len    = 5
vocab_size = 20
d_model    = 16  # small so it runs fast

x = torch.randint(0, vocab_size, (batch_size, seq_len))  # (8, 5)

# ── Embedding ──────────────────────────────────────────────────
embedding = nn.Embedding(vocab_size, d_model)
x = embedding(x)  # (8, 5, 16)

# ── Scaled dot-product attention ───────────────────────────────
d_k = d_model

w_q = nn.Linear(d_model, d_k)
w_k = nn.Linear(d_model, d_k)
w_v = nn.Linear(d_model, d_k)

Q = w_q(x)  # (8, 5, 16)
K = w_k(x)  # (8, 5, 16)
V = w_v(x)  # (8, 5, 16)

scores  = Q @ K.transpose(-2, -1) / d_k ** 0.5  # (8, 5, 5)
weights = F.softmax(scores, dim=-1)              # (8, 5, 5)
attn_out = weights @ V                           # (8, 5, 16)

# ── Residual + LayerNorm ────────────────────────────────────────
norm1    = nn.LayerNorm(d_model)
x        = norm1(x + attn_out)   # (8, 5, 16)

# ── Feed forward ───────────────────────────────────────────────
ff = nn.Sequential(
    nn.Linear(d_model, d_model * 4),
    nn.ReLU(),
    nn.Linear(d_model * 4, d_model)
)

norm2 = nn.LayerNorm(d_model)
x     = norm2(x + ff(x))         # (8, 5, 16)

# ── Tests ──────────────────────────────────────────────────────
print("=== Transformer block tests ===")

# 1. output shape is correct
assert x.shape == (batch_size, seq_len, d_model), f"Wrong shape: {x.shape}"
print(f"[PASS] output shape: {x.shape}")

# 2. attention weights sum to 1 per token
weight_sums = weights.sum(dim=-1)
assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5), \
    "Attention weights don't sum to 1"
print(f"[PASS] attention weights sum to 1")

# 3. no NaNs or Infs in output
assert not torch.isnan(x).any(), "NaNs in output"
assert not torch.isinf(x).any(), "Infs in output"
print(f"[PASS] no NaNs or Infs")

# 4. layernorm output has mean ≈ 0 and std ≈ 1 per token
mean = x.mean(dim=-1)
std  = x.std(dim=-1)
assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-5), "Mean not ≈ 0"
assert torch.allclose(std,  torch.ones_like(std),  atol=1e-1), "Std not ≈ 1"
print(f"[PASS] layernorm mean ≈ 0, std ≈ 1")

print("\nAll tests passed.")
