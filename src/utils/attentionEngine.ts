import {
  HFModelConfig,
  PromptSample,
  LayerAttentionData,
  KVCacheBlock,
  LayerBudgetProfile,
  SlidingWindowConfig,
} from '../types';
import { estimateKvCacheBytesRasbt, getEstimatedHeadDim } from '../data/llmsFromScratchCode';
import {
  buildLayerHeadAttentionFromOptimizedCache,
  buildLayerBudgetProfilesFromModel,
} from './optimizedKvCacheEngine';

/**
 * Official code snippets & Sebastian Raschka's rasbt/LLMs-from-scratch + reasoning-from-scratch adapters
 */
export const METHOD_GITHUB_SNIPPETS: Record<
  string,
  {
    repo: string;
    paper: string;
    pythonCode: string;
    explanationFa: string;
    explanationEn: string;
  }
> = {
  rasbt_kv_cache: {
    repo: 'github.com/rasbt/LLMs-from-scratch (ch04/03_kv-cache)',
    paper: 'gpt_with_kv_cache_optimized.py — Pre-Allocated KV Buffer + ptr_cur',
    pythonCode: `# Source: ch04/03_kv-cache/gpt_with_kv_cache_optimized.py
self.register_buffer("cache_k", None, persistent=False)
self.register_buffer("cache_v", None, persistent=False)
self.ptr_cur = 0

def update_kv(self, keys_new, values_new, window_size):
    num_tokens = keys_new.shape[1]
    if self.ptr_cur + num_tokens > window_size:
        shift = (self.ptr_cur + num_tokens) - window_size
        self.cache_k[:, :-shift] = self.cache_k[:, shift:].clone()
        self.cache_v[:, :-shift] = self.cache_v[:, shift:].clone()
        self.ptr_cur = window_size - num_tokens
    end = self.ptr_cur + num_tokens
    self.cache_k[:, self.ptr_cur:end] = keys_new
    self.cache_v[:, self.ptr_cur:end] = values_new
    self.ptr_cur = end
    return self.cache_k[:, :self.ptr_cur], self.cache_v[:, :self.ptr_cur]`,
    explanationFa:
      'الگوی اصلی gpt_with_kv_cache_optimized.py با تخصیص یک‌باره cache_k/cache_v و برش با اشاره‌گر ptr_cur؛ پایهٔ فنی تمام ۲۵ روش و داور Future-KL.',
    explanationEn:
      'Core gpt_with_kv_cache_optimized.py pre-allocated buffer & ptr_cur slicing foundation used across all 25 methods and Future-KL.',
  },
  rasbt_gqa: {
    repo: 'github.com/rasbt/LLMs-from-scratch (ch04/04_gqa)',
    paper: 'Grouped-Query Attention & memory_estimator_gqa.py',
    pythonCode: `# Source: ch04/04_gqa/gpt_with_kv_gqa.py & memory_estimator_gqa.py
keys = keys.repeat_interleave(self.group_size, dim=1)
values = values.repeat_interleave(self.group_size, dim=1)

def kv_cache_bytes(batch_size, ctx_len, n_layers, n_kv_groups, head_dim, bytes_per_elem=2):
    return 2 * batch_size * ctx_len * n_layers * n_kv_groups * head_dim * bytes_per_elem`,
    explanationFa:
      'فرمول دقیق حافظه GQA و نگاشت سرهای پرسمان به گروه سرهای مشترک کلید-مقدار توسط repeat_interleave.',
    explanationEn:
      'GQA repeat_interleave expansion and exact memory estimator formula from ch04/04_gqa.',
  },
  rasbt_mla: {
    repo: 'github.com/rasbt/LLMs-from-scratch (ch04/05_mla)',
    paper: 'Multi-Head Latent Attention (DeepSeek-V2/V3 Latent KV Cache)',
    pythonCode: `# Source: ch04/05_mla/gpt_with_kv_mla.py
# Compress keys/values into low-rank latent vector c_KV before caching
c_kv = self.W_dkv(x)                  # [b, num_tokens, d_latent]
if use_cache:
    self.cache_c_kv[:, self.ptr_cur:end] = c_kv
    c_kv_all = self.cache_c_kv[:, :self.ptr_cur]
keys = self.W_uk(c_kv_all).view(b, -1, self.num_heads, self.head_dim)
values = self.W_uv(c_kv_all).view(b, -1, self.num_heads, self.head_dim)`,
    explanationFa:
      'در معماری MLA به جای ذخیره ماتریس‌های کامل K و V، تنها بردار نهفته فشرده c_KV در کش نگهداری می‌شود (کاهش چشمگیر حافظه پیش از هرگونه حذف توکن).',
    explanationEn:
      'MLA caches compressed latent vectors c_KV instead of full K/V heads, slashing cache memory prior to eviction.',
  },
  rasbt_swa_deltanet_dsa: {
    repo: 'github.com/rasbt/LLMs-from-scratch (ch04/06_swa, 08_deltanet, 09_dsa, 10_kv-sharing)',
    paper: 'Sliding Window, Gated DeltaNet, DeepSeek Sparse Attention & Cross-Layer KV Sharing',
    pythonCode: `# ch04/06_swa + 08_deltanet + 09_dsa + 10_kv-sharing
# 1) SWA: local window W alongside global layers
# 2) Gated DeltaNet (Qwen3.5): fixed state S_t = alpha_t * S_{t-1} + beta_t * k_t @ (v_t - S_{t-1} k_t)^T
# 3) DSA (DeepSeek-V3.2): lightning_indexer selects top_k indices per query before sparse attention
# 4) KV Sharing (Gemma-4): shared_kv = prev_kv_layer.cache_k[:, :ptr_cur]`,
    explanationFa:
      'مروری یکپارچه بر کرنل‌های مدرن کش در LLMs-from-scratch: پنجره لغزان (Gemma-3)، حالت ثابت دلتانت خطی (Qwen3.5)، اندیس‌گذار پراکنده DSA (DeepSeek-V3.2) و اشتراک کش بین‌لایه‌ای (Gemma-4).',
    explanationEn:
      'Modern Raschka KV variants: SWA (Gemma-3), fixed-state Gated DeltaNet (Qwen3.5), DSA top-k indexer (DeepSeek-V3.2), and Cross-Layer KV Sharing (Gemma-4).',
  },
  rasbt_reasoning: {
    repo: 'github.com/rasbt/reasoning-from-scratch (chC & chD) + ch05/11..18',
    paper: 'Qwen3/3.5, Gemma3/4, OLMo3, Tiny-Aya, Muon & Inference-Time Scaling',
    pythonCode: `# Source: reasoning-from-scratch/chC/01_main-chapter-code/chC_main.ipynb & chD_main.ipynb
from qwen3_model import Qwen3Model, KVCache
kv_cache = KVCache(n_layers=cfg["n_layers"])
# Inference-time scaling (chD): generate thinking trace within cached decoding loop
# Models covered in ch05: 11_qwen3, 12_gemma3, 13_olmo3, 15_tiny-aya, 16_qwen3.5, 17_gemma4`,
    explanationFa:
      'اتصال مستقیم پیاده‌سازی‌های فصل C و D کتاب reasoning-from-scratch (استدلال چندگامی و مقیاس‌دهی زمان استنتاج) به مدل‌های فصل ۵ (Qwen3/3.5، Gemma3/4، OLMo3، Tiny-Aya).',
    explanationEn:
      'Integrates reasoning-from-scratch chC/chD KVCache & thinking generation loops with ch05 model architectures.',
  },
  future_kl: {
    repo: 'Dissertation v4.5 Core (Guarded attention_mask)',
    paper: 'Future-KL Leave-One-Out Reference Judge (evict & remove guarded)',
    pythonCode: `# Guarded Future-KL over gpt_with_kv_cache_optimized.py
# Explicit all-ones attention_mask prevents transformers 5.20.2 sequence-boundary bug
model.reset_kv_cache()
_ = model(prompt_ids, attention_mask=torch.ones_like(prompt_ids), use_cache=True)
base_logits = model(Y_fixed, use_cache=True)
for i in range(n_prompt):
    # Mask slot i in cache_k / cache_v while retaining ptr_cur & position_ids
    scores[i] = kl_div(softmax(base_logits), softmax(masked_logits)).sum()`,
    explanationFa:
      'داور مرجع Future-KL نسخه v4.5 با گارد attention_mask صریح روی بافرهای از پیش تخصیص‌یافته؛ در آزمون گارد، همبستگی evict و remove به ۰.۸۸۲ و بین ۲۲ روش به ۰.۹۸۰ رسید.',
    explanationEn:
      'Guarded v4.5 Future-KL reference judge with explicit attention_mask guard over cache_k/cache_v (evict↔remove ρ=0.882).',
  },
  lukv: {
    repo: 'Tang et al., ICML 2026 [A][◐]',
    paper: 'LUKV: Long-Horizon Utility Head Budget Allocation',
    pythonCode: `# Guarded 3-Model Leader (Mean rho = 0.293 across Gemma/Qwen/Hermes)
head_util = anticipated_future_attn.mean(dim=-2) + head_var * upper_layer_gain
keep_rate_per_head = allocate_unequal_head_budgets(head_util, total_budget)`,
    explanationFa:
      'رتبه اول میانگین سه‌مدله در ارزیابی محافظت‌شده v4.5 (میانگین ρ = ۰.۲۹۳ روی Gemma، Qwen و Hermes).',
    explanationEn:
      'Ranks #1 by guarded 3-model mean correlation (0.293) via long-horizon unequal per-head budget allocation.',
  },
  snapkv: {
    repo: 'github.com/FasterDecoding/SnapKV (NeurIPS 2024)',
    paper: 'SnapKV: Observation Window 1D Pooled Voting [A][≡]',
    pythonCode: `obs_attn = attn_weights[:, :, -64:, :].mean(dim=-2)
smoothed = F.conv1d(obs_attn.view(-1, 1, N), torch.ones(1, 1, 5)/5, padding=2)
_, indices = torch.topk(smoothed.view_as(obs_attn), k=budget, dim=-1)`,
    explanationFa:
      'رای‌گیری پنجره ۶۴ توکنی انتهای پرامپت با هموارسازی یک‌بعدی؛ در رای‌گیری سراسری هم‌منحنی با PyramidKV است [≡].',
    explanationEn:
      'Trailing 64-token observation window with 1D convolution pooling; shares global rank curve with PyramidKV [≡].',
  },
  h2o: {
    repo: 'github.com/FMInference/H2O (NeurIPS 2023)',
    paper: 'H2O: Heavy-Hitter Oracle [A]',
    pythonCode: `score = attn_weights.sum(dim=-2)
hh_idx = torch.topk(score[:, :, :-recent_size], k=budget - recent_size, dim=-1).indices
retained = torch.cat([hh_idx, recent_indices], dim=-1)`,
    explanationFa:
      'در نسخه محافظت‌شده v4.5 صفر واژگونی نشان داد (روی Qwen مثبت ۰.۲۱۵ و روی Hermes ۰.۱۷۸)، اما در داوری Shapley همچنان منفی (-۰.۳۹۸) ماند.',
    explanationEn:
      'Guarded v4.5 shows positive correlation on Qwen (0.215) & Hermes (0.178), zero inversion, though still negative under Shapley (-0.398).',
  },
  streaming_llm: {
    repo: 'github.com/mit-han-lab/streaming-llm (ICLR 2024)',
    paper: 'StreamingLLM: 4 Attention Sinks + Rolling Window [A]',
    pythonCode: `# Implemented directly via gpt_with_kv_cache_optimized.py pointer left-shift
sink_k, sink_v = cache_k[:, :, :4], cache_v[:, :, :4]
recent_k, recent_v = cache_k[:, :, ptr_cur - (budget - 4):ptr_cur], ...`,
    explanationFa:
      'با رفع باگ ماسک در v4.5، StreamingLLM از رتبه ۱ ساختگی (۰.۶۵۲) به رتبه ۹ (میانگین ۰.۱۳۶) سقوط کرد.',
    explanationEn:
      'In guarded v4.5, StreamingLLM fell from bogus pre-guard #1 (0.652) to #9 (3-model mean 0.136).',
  },
};

export function generateLayerHeadAttention(
  promptSample: PromptSample,
  modelConfig: HFModelConfig,
  layerIndex: number,
  headIndex: number,
  slidingWindow: SlidingWindowConfig,
  retainedTokenIndices: Set<number>
): LayerAttentionData {
  return buildLayerHeadAttentionFromOptimizedCache(
    promptSample,
    modelConfig,
    layerIndex,
    headIndex,
    slidingWindow,
    retainedTokenIndices
  );
}

export function generateKVCacheBlocks(
  tokens: string[],
  evidenceIndices: Set<number>,
  retainedIndices: Set<number>,
  activeModel: HFModelConfig,
  currentLayer: number,
  currentKvHead: number,
  pageSize: number = 8
): { blocks: KVCacheBlock[]; totalBytes: number; retainedBytes: number; memorySavingsPercent: number } {
  const N = tokens.length;
  const blocks: KVCacheBlock[] = [];
  const numBlocks = Math.ceil(N / pageSize);
  const headDim = getEstimatedHeadDim(activeModel);
  const compRatio = activeModel.kvCompressionRatio ?? 1.0;

  const bytesPerToken =
    estimateKvCacheBytesRasbt({
      batchSize: 1,
      seqLen: 1,
      numLayers: 1,
      numKvHeads: 1,
      headDim,
      dtypeBytes: 2,
    }) * compRatio;
  const blockMemoryBytes = Math.round(pageSize * bytesPerToken);

  let activeBlocksCount = 0;

  for (let b = 0; b < numBlocks; b++) {
    const startIdx = b * pageSize;
    const endIdx = Math.min(N, (b + 1) * pageSize);
    const blockTokens: number[] = [];
    const blockTexts: string[] = [];

    let hasEvidence = false;
    let hasSink = false;
    let anyRetained = false;

    for (let i = startIdx; i < endIdx; i++) {
      blockTokens.push(i);
      blockTexts.push(tokens[i]);
      if (evidenceIndices.has(i)) hasEvidence = true;
      if (i < 4) hasSink = true;
      if (retainedIndices.has(i)) anyRetained = true;
    }

    let status: 'active' | 'evicted' | 'sink' | 'needle' = 'evicted';
    if (hasSink) status = 'sink';
    else if (hasEvidence && anyRetained) status = 'needle';
    else if (anyRetained) status = 'active';

    if (anyRetained) activeBlocksCount++;

    const keyNorm = hasSink ? 18.5 : hasEvidence ? 14.2 : 8.5 + (Math.sin(b * 3 + currentLayer) + 1) * 2;
    const valueNorm = hasSink
      ? 12.0
      : hasEvidence
      ? 16.8
      : 7.2 + (Math.cos(b * 4 + currentKvHead) + 1) * 2;

    blocks.push({
      blockId: b,
      layer: currentLayer,
      kvHead: currentKvHead,
      tokenIndices: blockTokens,
      tokenTexts: blockTexts,
      status,
      keyNorm: Number(keyNorm.toFixed(2)),
      valueNorm: Number(valueNorm.toFixed(2)),
      memoryBytes: blockMemoryBytes,
    });
  }

  const totalBytes = numBlocks * blockMemoryBytes * activeModel.numLayers * activeModel.numKvHeads;
  const retainedBytes =
    activeBlocksCount * blockMemoryBytes * activeModel.numLayers * activeModel.numKvHeads;
  const memorySavingsPercent =
    totalBytes > 0 ? Math.round(((totalBytes - retainedBytes) / totalBytes) * 100) : 0;

  return {
    blocks,
    totalBytes,
    retainedBytes,
    memorySavingsPercent,
  };
}

export function generateLayerBudgetProfiles(
  numLayers: number,
  baseBudgetPercent: number,
  modelConfig?: HFModelConfig
): LayerBudgetProfile[] {
  if (modelConfig) {
    return buildLayerBudgetProfilesFromModel(modelConfig, baseBudgetPercent);
  }
  const profiles: LayerBudgetProfile[] = [];
  for (let l = 0; l < numLayers; l++) {
    const layerFrac = l / Math.max(1, numLayers - 1);
    profiles.push({
      layer: l,
      uniformBudget: baseBudgetPercent,
      pyramidBudget: Math.max(
        5,
        Math.min(80, Math.round(baseBudgetPercent * (1.0 + 0.55 * (1.0 - 2.0 * layerFrac))))
      ),
      adaKvBudget: Math.max(
        8,
        Math.min(75, Math.round(baseBudgetPercent * (0.85 + 0.35 * Math.sin(layerFrac * Math.PI * 2 - 0.5))))
      ),
      streamingBudget: baseBudgetPercent,
      futureKlBudget: Math.max(
        10,
        Math.min(75, Math.round(baseBudgetPercent * (1.05 + 0.25 * Math.cos(layerFrac * Math.PI * 1.5))))
      ),
    });
  }
  return profiles;
}
