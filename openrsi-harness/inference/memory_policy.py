"""EDITABLE: token-selection policy for HERMES (the only file the agent may change).

Contract
--------
select_keep_indices(ctx) -> list with one entry per layer; each entry is a
1-D sequence of int indices into that layer's CURRENT cache, telling which
ORIGINAL KV entries to keep. The frozen harness (policy_guard.py) checks the
indices, then crops the cache, re-indexes positions and adds HERMES's fixed
mean-summary slot on long-term layers. This file never sees the real cache.

ctx fields (read-only):
  attn_local, attn_global, attn_mixed : per-layer attention weights of the three
      pseudo-queries, each [batch, heads, q_len, cache_len + q_len]
  num_layers, kv_size, visual_start_idx, device
  short_term_threshold, long_term_threshold : HERMES layer groups (summary slot
      is added on layers >= long_term_threshold whenever something is evicted)
  layer_lengths : current cache length of each layer
  total_budget  : max sum over layers of (kept + summary slot)
  keys(l), values(l), positions(l) : COPIES of layer l's K, V, position ids

The default below is HERMES's own scoring, moved here unchanged.
"""
import torch
import torch.nn.functional as F


def select_keep_indices(ctx):
    device = ctx.device
    visual_start_idx = ctx.visual_start_idx
    attn_weights_local, attn_weights_global, attn_weights_mixed = ctx.attn_local, ctx.attn_global, ctx.attn_mixed
    num_layers = len(attn_weights_local)

    question_len_local = attn_weights_local[0].shape[2]
    question_len_global = attn_weights_global[0].shape[2]
    question_len_mixed = attn_weights_mixed[0].shape[2]

    total_budget = ctx.kv_size * num_layers
    budget_per_layer = [total_budget // num_layers] * num_layers
    budget_per_layer[-1] += total_budget - sum(budget_per_layer)

    layer_raw_scores = []
    layer_configs = []

    for layer_idx in range(num_layers):
        if layer_idx < ctx.short_term_threshold:
            layer_type = "short-term"
            layer_attn_weights = attn_weights_local[layer_idx]
            question_len = question_len_local
            layer_recency_alpha = 1
            k = 20
        elif layer_idx >= ctx.long_term_threshold:
            layer_type = "long-term"
            layer_attn_weights = attn_weights_global[layer_idx]
            question_len = question_len_global
            layer_recency_alpha = 0
            k = 0.0
        else:
            layer_type = "mid-term"
            layer_attn_weights = attn_weights_mixed[layer_idx]
            question_len = question_len_mixed
            progress = (layer_idx - ctx.short_term_threshold) / (ctx.long_term_threshold - ctx.short_term_threshold)
            layer_recency_alpha = 0.75 - 0.6 * progress
            k = 20 - 12 * progress

        visual_attn_weights = layer_attn_weights[0].mean(dim=0)[:, visual_start_idx:-1 * question_len].mean(dim=0)
        num_visual_tokens = visual_attn_weights.shape[0]
        layer_budget = budget_per_layer[layer_idx]
        if layer_type == 'long-term':
            layer_budget = max(0, layer_budget - 1)

        positions = torch.arange(num_visual_tokens, device=device, dtype=torch.float32)
        time_distances = (num_visual_tokens - 1 - positions) / max(num_visual_tokens - 1, 1)
        recency_weights = torch.exp(-k * time_distances)

        attn_norm = (visual_attn_weights - visual_attn_weights.min()) / \
                    (visual_attn_weights.max() - visual_attn_weights.min() + 1e-6)
        recency_norm = (recency_weights - recency_weights.min()) / \
                       (recency_weights.max() - recency_weights.min() + 1e-6)

        raw_score = attn_norm * (1 - layer_recency_alpha) + recency_norm * layer_recency_alpha
        layer_raw_scores.append(raw_score)
        layer_configs.append({'budget': min(layer_budget, num_visual_tokens), 'layer_type': layer_type})

    refined_scores = [s.clone() for s in layer_raw_scores]
    for i in range(len(refined_scores) - 2, -1, -1):
        current_type = layer_configs[i]['layer_type']
        if current_type == 'long-term':
            gamma = 0.4
        elif current_type == 'mid-term':
            gamma = 0.3
        else:
            gamma = 0.1
        score_current = refined_scores[i]
        score_next = refined_scores[i + 1]
        if score_current.shape[0] != score_next.shape[0]:
            score_next_interp = F.interpolate(score_next.view(1, 1, -1), size=score_current.shape[0],
                                              mode='linear', align_corners=False).view(-1)
            refined_scores[i] = (1 - gamma) * score_current + gamma * score_next_interp
        else:
            refined_scores[i] = (1 - gamma) * score_current + gamma * score_next

    keep_indices_all_layers = []
    for layer_idx, score in enumerate(refined_scores):
        actual_num_keep = layer_configs[layer_idx]['budget']
        topk_indices_relative = torch.topk(score, actual_num_keep, sorted=False)[1]
        topk_indices_absolute_sorted = torch.sort(topk_indices_relative + visual_start_idx)[0]
        keep_indices = torch.cat([torch.arange(visual_start_idx, device=device),
                                  topk_indices_absolute_sorted]).tolist()
        keep_indices_all_layers.append(keep_indices)
    return keep_indices_all_layers
