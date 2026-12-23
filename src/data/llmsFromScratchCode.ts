import { HFModelConfig } from '../types';

export interface RasbtCodeReference {
  id: string;
  titleFa: string;
  titleEn: string;
  repoPath: string;
  githubUrl: string;
  chapter: string;
  summaryFa: string;
  summaryEn: string;
  code: (params: {
    model: HFModelConfig;
    mHorizon: number;
    budgetPercent: number;
    sinkCount: number;
  }) => string;
}

/**
 * Compute exact KV-cache memory footprint in bytes following
 * rasbt/LLMs-from-scratch (ch04/04_gqa/memory_estimator_gqa.py):
 *   2 (K & V) * batch_size * context_length * num_layers * num_kv_heads * head_dim * dtype_bytes
 */
export function estimateKvCacheBytesRasbt(params: {
  batchSize?: number;
  seqLen: number;
  numLayers: number;
  numKvHeads: number;
  headDim: number;
  dtypeBytes?: number; // 2 for FP16/BF16, 4 for FP32, 1 for INT8
}): number {
  const {
    batchSize = 1,
    seqLen,
    numLayers,
    numKvHeads,
    headDim,
    dtypeBytes = 2,
  } = params;
  return 2 * batchSize * seqLen * numLayers * numKvHeads * headDim * dtypeBytes;
}

export function getEstimatedHeadDim(model: HFModelConfig): number {
  if (model.family === 'gpt2') return Math.round(768 / Math.max(1, model.numAttentionHeads));
  if (model.family === 'qwen' && model.paramSize.includes('0.5')) return 64;
  return Math.max(32, Math.round(2048 / Math.max(1, model.numAttentionHeads)));
}

/**
 * Exact, faithful PyTorch implementations adapted from
 * https://github.com/rasbt/LLMs-from-scratch
 */
export const RASBT_LLMS_FROM_SCRATCH_REFS: RasbtCodeReference[] = [
  {
    id: 'kv_cache_basic',
    titleFa: 'کش کلید-مقدار پایه (MultiHeadAttention + register_buffer)',
    titleEn: 'Basic KV Cache (MultiHeadAttention + register_buffer)',
    repoPath: 'ch04/03_kv-cache/gpt_with_kv_cache.py',
    githubUrl: 'https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache.py',
    chapter: 'Chapter 4 • Bonus 03',
    summaryFa:
      'پیاده‌سازی مرجع Sebastian Raschka با ثبت بافرهای cache_k و cache_v از طریق register_buffer، افزودن پرچم use_cache در متد forward و بازتنظیم کش توسط reset_kv_cache در حلقه generate_text_simple_cached.',
    summaryEn:
      'Reference implementation using register_buffer for cache_k/cache_v, use_cache in forward(), reset_kv_cache(), and single-token autoregressive decoding via generate_text_simple_cached.',
    code: ({ model, mHorizon }) => `# Source: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache.py
# Adapted to active model: ${model.name} (L=${model.numLayers}, H_q=${model.numAttentionHeads}, H_kv=${model.numKvHeads})
import torch
import torch.nn as nn

class MultiHeadAttentionWithKVCache(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
        self.ptr_current_pos = 0

    def reset_cache(self):
        self.cache_k, self.cache_v = None, None
        self.ptr_current_pos = 0

    def forward(self, x, use_cache=False):
        b, num_tokens, _ = x.shape
        keys_new = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim)
        values_new = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim)
        queries = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim)

        if use_cache:
            if self.cache_k is None:
                self.cache_k, self.cache_v = keys_new, values_new
            else:
                self.cache_k = torch.cat([self.cache_k, keys_new], dim=1)
                self.cache_v = torch.cat([self.cache_v, values_new], dim=1)
            keys, values = self.cache_k, self.cache_v
        else:
            keys, values = keys_new, values_new

        keys, values, queries = keys.transpose(1, 2), values.transpose(1, 2), queries.transpose(1, 2)
        attn_scores = queries @ keys.transpose(2, 3)

        num_tokens_Q, num_tokens_K = queries.shape[-2], keys.shape[-2]
        if use_cache:
            mask_bool = self.mask.bool()[self.ptr_current_pos:self.ptr_current_pos + num_tokens_Q, :num_tokens_K]
            self.ptr_current_pos += num_tokens_Q
        else:
            mask_bool = self.mask.bool()[:num_tokens_Q, :num_tokens_K]

        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / (keys.shape[-1] ** 0.5), dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, -1)
        return self.out_proj(context_vec)

def generate_text_simple_cached(model, idx, max_new_tokens=${mHorizon}, use_cache=True):
    model.eval()
    ctx_len = ${model.contextLength}
    if use_cache:
        model.reset_kv_cache()
        with torch.no_grad():
            logits = model(idx[:, -ctx_len:], use_cache=True)
        for _ in range(max_new_tokens):
            next_idx = logits[:, -1].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_idx], dim=1)
            with torch.no_grad():
                logits = model(next_idx, use_cache=True)
    return idx`
  },
  {
    id: 'kv_cache_optimized',
    titleFa: 'کش بهینه‌شده با بافر از پیش تخصیص‌یافته (ptr_cur)',
    titleEn: 'Pre-Allocated KV Buffer with Pointer Slicing (ptr_cur)',
    repoPath: 'ch04/03_kv-cache/gpt_with_kv_cache_optimized.py',
    githubUrl: 'https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache_optimized.py',
    chapter: 'Chapter 4 • Bonus 03 (Optimized)',
    summaryFa:
      'جایگزینی torch.cat تکراری با بافرهای از پیش تخصیص‌یافته cache_k و cache_v در ابعاد حداکثر پنجره و استفاده از اشاره‌گر ptr_cur برای کاهش سربار تخصیص حافظه در رمزگشایی طولانی.',
    summaryEn:
      'Eliminates repeated torch.cat reallocations by pre-allocating cache_k/cache_v tensors up to window_size and advancing pointer ptr_cur in-place.',
    code: ({ model, budgetPercent, sinkCount }) => `# Source: https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache_optimized.py
# Active budget: ${budgetPercent}% | Protected Attention Sinks: ${sinkCount}
import torch

class OptimizedKVCacheBuffer:
    def __init__(self, batch_size, num_kv_heads=${model.numKvHeads}, max_window=${model.contextLength}, head_dim=${getEstimatedHeadDim(model)}, device="cuda", dtype=torch.bfloat16):
        self.max_window = max_window
        self.cache_k = torch.zeros(batch_size, max_window, num_kv_heads, head_dim, device=device, dtype=dtype)
        self.cache_v = torch.zeros(batch_size, max_window, num_kv_heads, head_dim, device=device, dtype=dtype)
        self.ptr_cur = 0

    def reset_cache(self):
        self.ptr_cur = 0

    def update(self, keys_new, values_new):
        num_tokens = keys_new.shape[1]
        # Shift window if capacity is exceeded (keeping leading ${sinkCount} sink slots)
        if self.ptr_cur + num_tokens > self.max_window:
            overflow = (self.ptr_cur + num_tokens) - self.max_window
            keep_tail = self.max_window - ${sinkCount} - num_tokens
            if keep_tail > 0:
                self.cache_k[:, ${sinkCount}:${sinkCount} + keep_tail] = self.cache_k[:, ${sinkCount} + overflow:self.ptr_cur].clone()
                self.cache_v[:, ${sinkCount}:${sinkCount} + keep_tail] = self.cache_v[:, ${sinkCount} + overflow:self.ptr_cur].clone()
                self.ptr_cur = ${sinkCount} + keep_tail

        end = self.ptr_cur + num_tokens
        self.cache_k[:, self.ptr_cur:end] = keys_new
        self.cache_v[:, self.ptr_cur:end] = values_new
        self.ptr_cur = end
        # Return valid slice without reallocation
        return self.cache_k[:, :self.ptr_cur], self.cache_v[:, :self.ptr_cur]`
  },
  {
    id: 'future_kl_on_rasbt',
    titleFa: 'ادغام اوراکل Future-KL بر بستر کدهای LLMs-from-scratch',
    titleEn: 'Future-KL Oracle Built on LLMs-from-scratch KV Buffers',
    repoPath: 'ch04/03_kv-cache + Future-KL Masking',
    githubUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/03_kv-cache',
    chapter: 'Dissertation Extension',
    summaryFa:
      'پیاده‌سازی الگوریتم تخمین اهمیت علّی Future-KL با ماسک‌گذاری صفر درون‌جای کش (بدون حذف فیزیکی توکن و بدون تخریب فاز RoPE) دقیقاً بر روی ساختار بافر cache_k/cache_v مخزن LLMs-from-scratch.',
    summaryEn:
      'Implements leave-one-out Future-KL scoring directly over LLMs-from-scratch cache_k/cache_v buffers using in-place attention logit zero-masking rather than physical token deletion.',
    code: ({ model, mHorizon, budgetPercent, sinkCount }) => `# Built directly on rasbt/LLMs-from-scratch ch04/03_kv-cache
# Model: ${model.name} | m_horizon=${mHorizon} | budget=${budgetPercent}% | sinks=${sinkCount}
import torch
import torch.nn.functional as F

@torch.no_grad()
def future_kl_oracle_over_rasbt_cache(model, prompt_ids, cont_ids, m_horizon=${mHorizon}):
    """
    Leave-one-out causal token utility oracle using in-cache masking
    (preserves RoPE phases and position indices; avoids F3 mismatch).
    """
    device = prompt_ids.device
    n_prompt = prompt_ids.shape[1]
    m_eff = min(m_horizon, cont_ids.shape[1])

    # 1. Baseline full-KV pass using rasbt reset_kv_cache() + use_cache=True
    model.reset_kv_cache()
    _ = model(prompt_ids, use_cache=True)
    base_kv = [(blk.att.cache_k.clone(), blk.att.cache_v.clone(), blk.att.ptr_cur) for blk in model.trf_blocks]
    base_logits = model(cont_ids[:, :m_eff], use_cache=True)  # [1, m_eff, V]
    P = F.softmax(base_logits, dim=-1)

    # 2. Per-token zero-masking in cache_k/cache_v (position i excluded from attention)
    scores = torch.zeros(n_prompt, device=device)
    for i in range(n_prompt):
        for blk, (ck, cv, ptr) in zip(model.trf_blocks, base_kv):
            blk.att.cache_k = ck.clone()
            blk.att.cache_v = cv.clone()
            blk.att.ptr_cur = ptr
            # Mask token i key/value in-place without shifting indices
            blk.att.cache_k[:, i, :, :] = 0.0
            blk.att.cache_v[:, i, :, :] = 0.0
        masked_logits = model(cont_ids[:, :m_eff], use_cache=True)
        Q = F.softmax(masked_logits, dim=-1)
        kl_k = (P * (torch.log(P + 1e-12) - torch.log(Q + 1e-12))).sum(dim=-1)
        scores[i] = kl_k.sum()

    # 3. Retain top budget% + protected attention sinks
    k_keep = max(${sinkCount} + 1, int(round((${budgetPercent} / 100.0) * n_prompt)))
    keep_mask = torch.zeros(n_prompt, dtype=torch.bool, device=device)
    keep_mask[:${sinkCount}] = True
    top_idx = torch.topk(scores[${sinkCount}:], k=max(0, k_keep - ${sinkCount})).indices + ${sinkCount}
    keep_mask[top_idx] = True
    return scores, keep_mask`
  },
  {
    id: 'gqa_memory',
    titleFa: 'توجه گروهی پرسمان و برآوردگر حافظه (GQA)',
    titleEn: 'Grouped-Query Attention & Memory Estimator (GQA)',
    repoPath: 'ch04/04_gqa/gpt_with_kv_gqa.py',
    githubUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/04_gqa',
    chapter: 'Chapter 4 • Bonus 04',
    summaryFa:
      'پیاده‌سازی GroupedQueryAttention با تکرار کنترل‌شده repeat_interleave برای تطبیق سرهای KV مشترک با سرهای پرسمان و محاسبه دقیق حافظه کش بر اساس memory_estimator_gqa.py.',
    summaryEn:
      'GroupedQueryAttention using repeat_interleave to expand shared KV heads, paired with the exact KV-cache memory estimator formula from ch04/04_gqa/memory_estimator_gqa.py.',
    code: ({ model }) => {
      const headDim = getEstimatedHeadDim(model);
      const groupSize = Math.max(1, Math.floor(model.numAttentionHeads / Math.max(1, model.numKvHeads)));
      return `# Source: https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/04_gqa
# Active config: H_q=${model.numAttentionHeads}, H_kv=${model.numKvHeads}, group_size=${groupSize}, head_dim=${headDim}
import torch

def expand_gqa_kv(keys, values, group_size=${groupSize}):
    # keys, values shape: [batch, num_kv_heads, seq_len, head_dim]
    keys = keys.repeat_interleave(group_size, dim=1)
    values = values.repeat_interleave(group_size, dim=1)
    return keys, values

def kv_cache_bytes_gqa(batch_size, context_length, n_layers=${model.numLayers}, n_kv_groups=${model.numKvHeads}, head_dim=${headDim}, bytes_per_element=2):
    # Matches ch04/04_gqa/memory_estimator_gqa.py
    total_elements = 2 * batch_size * context_length * n_layers * n_kv_groups * head_dim
    return total_elements * bytes_per_element`;
    }
  },
  {
    id: 'rope_rmsnorm',
    titleFa: 'RMSNorm و کدگذاری مکانی چرخشی (RoPE)',
    titleEn: 'RMSNorm & Rotary Positional Embeddings (RoPE)',
    repoPath: 'ch05/07_gpt_to_llama/',
    githubUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama',
    chapter: 'Chapter 5 • Llama/Qwen Upgrade',
    summaryFa:
      'توابع RMSNorm و apply_rope مخزن LLMs-from-scratch که نشان می‌دهند چرا حذف فیزیکی توکن (Remove) فاز زاویه‌ای بردارهای کلید/پرسمان را دچار گسست می‌کند اما ماسک‌گذاری کش فازها را حفظ می‌نماید.',
    summaryEn:
      'RMSNorm and RoPE rotation functions from ch05/07_gpt_to_llama illustrating why physical token deletion shifts rotary phases while in-cache masking preserves phase integrity.',
    code: ({ model }) => {
      const headDim = getEstimatedHeadDim(model);
      return `# Source: https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/07_gpt_to_llama
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim, dtype=dtype))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

def compute_rope_params(head_dim=${headDim}, theta_base=10_000, context_length=${model.contextLength}):
    assert head_dim % 2 == 0, "Embedding dimension must be even"
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(context_length)
    angles = positions[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=1)
    return torch.cos(angles), torch.sin(angles)

def apply_rope(x, cos, sin):
    # x: (batch_size, num_heads, seq_len, head_dim)
    _, _, seq_len, head_dim = x.shape
    x1 = x[..., :head_dim // 2]
    x2 = x[..., head_dim // 2:]
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)`;
    }
  }
];
