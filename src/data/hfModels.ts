import { HFModelConfig } from '../types';

/**
 * Strictly Sebastian Raschka's Reference Implementations:
 *  - https://github.com/rasbt/reasoning-from-scratch (chC & chD)
 *  - https://github.com/rasbt/LLMs-from-scratch (ch04/03..10 & ch05/11..18)
 */
export const DEFAULT_HF_MODELS: HFModelConfig[] = [
  {
    id: 'rasbt/Qwen3-0.6B-chC',
    name: 'Qwen 3 (0.6B • reasoning-from-scratch chC & ch05/11)',
    family: 'qwen',
    paramSize: '0.60B',
    contextLength: 40960,
    attentionType: 'GQA',
    numLayers: 28,
    numAttentionHeads: 16,
    numKvHeads: 8,
    vocabSize: 151936,
    persianFertility: 1.65,
    englishFertility: 1.15,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: true,
    hfUrl: 'https://github.com/rasbt/reasoning-from-scratch/blob/main/chC/01_main-chapter-code/chC_main.ipynb',
    rasbtRef: 'reasoning-from-scratch/chC & ch05/11_qwen3',
    kvCompressionRatio: 1.0,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'مدل مرجع Qwen3Model و KVCache از فصل C کتاب reasoning-from-scratch و ch05/11_qwen3 با RMSNorm، قفل QK-Norm و GQA (۱۶ به ۸).',
    descriptionEn:
      'Core Qwen3Model + KVCache from reasoning-from-scratch chC_main.ipynb & ch05/11_qwen3 with RMSNorm, QK-Norm, and GQA (16:8).'
  },
  {
    id: 'rasbt/Qwen3-4B-Thinking-chD',
    name: 'Qwen 3 (4B Thinking • reasoning-from-scratch chD)',
    family: 'qwen',
    paramSize: '4.02B',
    contextLength: 32768,
    attentionType: 'GQA',
    numLayers: 36,
    numAttentionHeads: 32,
    numKvHeads: 8,
    vocabSize: 151936,
    persianFertility: 1.65,
    englishFertility: 1.15,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/reasoning-from-scratch/blob/main/chD/chD_main.ipynb',
    rasbtRef: 'reasoning-from-scratch/chD & ch05/11_qwen3',
    kvCompressionRatio: 1.0,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'مدل استدلالی فصل D (chD_main.ipynb) با مقیاس‌دهی زمان استنتاج، زنجیره تفکر طولانی و گشتاور کش GQA (۳۲ به ۸).',
    descriptionEn:
      'Reasoning-from-scratch chD inference-time scaling model with extended thinking chains and GQA KV caching.'
  },
  {
    id: 'rasbt/GPT-KVCache-Optimized-ch04_03',
    name: 'GPT Optimized KV-Cache (ch04/03_kv-cache)',
    family: 'gpt2',
    paramSize: '124M',
    contextLength: 1024,
    attentionType: 'MHA',
    numLayers: 12,
    numAttentionHeads: 12,
    numKvHeads: 12,
    vocabSize: 50257,
    persianFertility: 5.1,
    englishFertility: 1.3,
    positionalEncoding: 'Absolute_Learned',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache_optimized.py',
    rasbtRef: 'ch04/03_kv-cache/gpt_with_kv_cache_optimized.py',
    kvCompressionRatio: 1.0,
    useQkNorm: false,
    usePostNorm: false,
    descriptionFa:
      'پیاده‌سازی پایه gpt_with_kv_cache_optimized.py با تخصیص ثابت بافرهای cache_k/cache_v، اشاره‌گر ptr_cur و شیفت لغزان.',
    descriptionEn:
      'Exact gpt_with_kv_cache_optimized.py MHA baseline with pre-allocated cache_k/cache_v buffers, ptr_cur, and rolling window shift.'
  },
  {
    id: 'rasbt/GPT-GQA-ch04_04',
    name: 'GPT GQA + Memory Estimator (ch04/04_gqa)',
    family: 'llama',
    paramSize: '355M',
    contextLength: 8192,
    attentionType: 'GQA',
    numLayers: 24,
    numAttentionHeads: 16,
    numKvHeads: 4,
    vocabSize: 50257,
    persianFertility: 2.4,
    englishFertility: 1.25,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/04_gqa',
    rasbtRef: 'ch04/04_gqa',
    kvCompressionRatio: 1.0,
    useQkNorm: false,
    usePostNorm: false,
    descriptionFa:
      'کرنل Grouped-Query Attention فصل ۴ بخش 04_gqa با repeat_interleave روی سرهای KV (۴ به ۱) و محاسبه دقیق VRAM.',
    descriptionEn:
      'Grouped-Query Attention kernel (ch04/04_gqa) using repeat_interleave and Raschka memory_estimator_gqa sizing.'
  },
  {
    id: 'rasbt/GPT-MLA-ch04_05',
    name: 'GPT Multi-Head Latent Attention (ch04/05_mla)',
    family: 'deepseek',
    paramSize: 'Latent-KV',
    contextLength: 32768,
    attentionType: 'MLA',
    numLayers: 24,
    numAttentionHeads: 16,
    numKvHeads: 1,
    vocabSize: 129280,
    persianFertility: 2.0,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/05_mla',
    rasbtRef: 'ch04/05_mla',
    kvCompressionRatio: 0.14,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'توجه نهفته چندسره MLA (بخش 05_mla): فشرده‌سازی کلید و مقدار در بردار نهفته c_KV پیش از ذخیره در کش (۸۶٪ صرفه‌جویی حافظه).',
    descriptionEn:
      'Multi-Head Latent Attention (ch04/05_mla): projects K/V into compressed latent vector c_KV before caching (~86% VRAM reduction).'
  },
  {
    id: 'rasbt/GPT-SWA-ch04_06',
    name: 'GPT Sliding Window Attention (ch04/06_swa)',
    family: 'gemma',
    paramSize: '410M',
    contextLength: 16384,
    attentionType: 'Hybrid_Sliding',
    numLayers: 24,
    numAttentionHeads: 16,
    numKvHeads: 4,
    vocabSize: 50257,
    persianFertility: 2.2,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/06_swa',
    rasbtRef: 'ch04/06_swa',
    kvCompressionRatio: 0.42,
    swaRatio: 2,
    useQkNorm: false,
    usePostNorm: false,
    descriptionFa:
      'معماری توجه پنجره لغزان SWA (بخش 06_swa) با محدودسازی پنجره محلی کش KV در لایه‌های لغزان و نگهداری لایه‌های سراسری.',
    descriptionEn:
      'Sliding Window Attention (ch04/06_swa) enforcing bounded local cache windows alongside periodic global attention layers.'
  },
  {
    id: 'rasbt/GPT-MoE-ch04_07',
    name: 'GPT Mixture of Experts (ch04/07_moe)',
    family: 'custom',
    paramSize: 'MoE-8x',
    contextLength: 16384,
    attentionType: 'MoE',
    numLayers: 24,
    numAttentionHeads: 16,
    numKvHeads: 4,
    vocabSize: 100278,
    persianFertility: 2.0,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/07_moe',
    rasbtRef: 'ch04/07_moe',
    kvCompressionRatio: 1.0,
    useQkNorm: false,
    usePostNorm: false,
    descriptionFa:
      'معماری ترکیب متخصصان تُنُک MoE (بخش 07_moe) با مسیریابی Top-2 در شبکه FFN و تاثیر غیرخطی روتر بر حساسیت حذف توکن‌ها.',
    descriptionEn:
      'Sparse Mixture-of-Experts architecture (ch04/07_moe) featuring Top-2 SwiGLU routing coupled with GQA KV buffers.'
  },
  {
    id: 'rasbt/GPT-DeltaNet-ch04_08',
    name: 'GPT Gated DeltaNet Linear Attention (ch04/08_deltanet)',
    family: 'qwen',
    paramSize: 'Delta-Linear',
    contextLength: 65536,
    attentionType: 'Hybrid_DeltaNet',
    numLayers: 24,
    numAttentionHeads: 16,
    numKvHeads: 4,
    vocabSize: 151936,
    persianFertility: 1.65,
    englishFertility: 1.15,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet',
    rasbtRef: 'ch04/08_deltanet',
    kvCompressionRatio: 0.25,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'کرنل Gated DeltaNet (بخش 08_deltanet) با به‌روزرسانی حالت بازگشتی خطی S_t و حذف رشد O(N) در ۷۵٪ لایه‌ها.',
    descriptionEn:
      'Gated DeltaNet recurrent linear attention (ch04/08_deltanet) with constant-memory associative matrix S_t across 3:1 layers.'
  },
  {
    id: 'rasbt/DeepSeek-DSA-ch04_09',
    name: 'DeepSeek Sparse Attention DSA (ch04/09_dsa)',
    family: 'deepseek',
    paramSize: 'DSA-Index',
    contextLength: 131072,
    attentionType: 'DSA',
    numLayers: 28,
    numAttentionHeads: 16,
    numKvHeads: 2,
    vocabSize: 129280,
    persianFertility: 2.0,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/09_dsa',
    rasbtRef: 'ch04/09_dsa',
    kvCompressionRatio: 0.35,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'توجه پراکنده DeepSeek (بخش 09_dsa) مجهز به Lightning Indexer برای گزینش Top-k توکن فعال پیش از محاسبه Softmax کامل.',
    descriptionEn:
      'DeepSeek Sparse Attention (ch04/09_dsa) with Lightning Indexer selecting Top-k active keys prior to attention.'
  },
  {
    id: 'rasbt/GPT-KVSharing-ch04_10',
    name: 'GPT Cross-Layer KV Sharing (ch04/10_kv-sharing)',
    family: 'gemma',
    paramSize: 'KV-Share',
    contextLength: 65536,
    attentionType: 'KV_Sharing',
    numLayers: 28,
    numAttentionHeads: 8,
    numKvHeads: 2,
    vocabSize: 262144,
    persianFertility: 1.8,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/10_kv-sharing',
    rasbtRef: 'ch04/10_kv-sharing',
    kvCompressionRatio: 0.5,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'اشتراک‌گذاری کش KV بین لایه‌ها (بخش 10_kv-sharing): لایه‌های بالایی بدون تخصیص کش مستقل از بافرهای لایه‌های قبلی استفاده می‌کنند.',
    descriptionEn:
      'Cross-Layer KV Cache Sharing (ch04/10_kv-sharing): upper layers directly reuse donor K/V buffers, cutting VRAM in half.'
  },
  {
    id: 'rasbt/Gemma3-4B-ch05_12',
    name: 'Gemma 3 (4B • ch05/12_gemma3 5:1 SWA)',
    family: 'gemma',
    paramSize: '4.30B',
    contextLength: 131072,
    attentionType: 'Hybrid_Sliding',
    numLayers: 34,
    numAttentionHeads: 8,
    numKvHeads: 4,
    vocabSize: 262144,
    persianFertility: 1.85,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/12_gemma3',
    rasbtRef: 'ch05/12_gemma3',
    kvCompressionRatio: 0.35,
    swaRatio: 5,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'پیاده‌سازی Gemma 3 در فصل ۵ (12_gemma3) با الگوی دقیق ۵ لایه پنجره لغزان محلی در برابر ۱ لایه توجه کامل سراسری و QK-Norm.',
    descriptionEn:
      'Gemma 3 implementation (ch05/12_gemma3) featuring exact 5:1 local SWA-to-global attention schedule and QK-Norm.'
  },
  {
    id: 'rasbt/OLMo3-7B-ch05_13',
    name: 'OLMo 3 (7B • ch05/13_olmo3 Post-Norm)',
    family: 'olmo',
    paramSize: '7.0B',
    contextLength: 65536,
    attentionType: 'Hybrid_Sliding',
    numLayers: 32,
    numAttentionHeads: 32,
    numKvHeads: 8,
    vocabSize: 100278,
    persianFertility: 2.1,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/13_olmo3',
    rasbtRef: 'ch05/13_olmo3',
    kvCompressionRatio: 0.45,
    swaRatio: 3,
    useQkNorm: true,
    usePostNorm: true,
    descriptionFa:
      'مدل تمام‌باز OLMo 3 (بخش 13_olmo3) با نرمال‌سازی Post-Norm، قفل QK-Norm و لایه‌های ترکیبی ۳ به ۱ پنجره لغزان.',
    descriptionEn:
      'OLMo 3 open architecture (ch05/13_olmo3) pairing Post-Norm RMSNorm residual scaling with QK-Norm and 3:1 sliding attention.'
  },
  {
    id: 'rasbt/TinyAya-3.35B-ch05_15',
    name: 'Cohere Tiny Aya (3.35B • ch05/15_tiny-aya)',
    family: 'cohere',
    paramSize: '3.35B',
    contextLength: 8192,
    attentionType: 'Hybrid_Sliding',
    numLayers: 36,
    numAttentionHeads: 16,
    numKvHeads: 4,
    vocabSize: 262144,
    persianFertility: 1.55,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/15_tiny-aya',
    rasbtRef: 'ch05/15_tiny-aya',
    kvCompressionRatio: 0.4,
    swaRatio: 3,
    useQkNorm: false,
    usePostNorm: false,
    descriptionFa:
      'مدل چندزبانه Tiny Aya (بخش 15_tiny-aya) با واژگان ۲۶۲ هزارتایی، کمترین خردشدگی توکن فارسی (1.55) و توجه ترکیبی ۳ به ۱.',
    descriptionEn:
      'Multilingual Cohere Tiny Aya (ch05/15_tiny-aya) with 262k vocab, lowest Persian fertility (1.55), and 3:1 sliding attention.'
  },
  {
    id: 'rasbt/Qwen3.5-9B-ch05_16',
    name: 'Qwen 3.5 (9B • ch05/16_qwen3.5 Hybrid DeltaNet)',
    family: 'qwen',
    paramSize: '9.0B',
    contextLength: 262144,
    attentionType: 'Hybrid_DeltaNet',
    numLayers: 32,
    numAttentionHeads: 16,
    numKvHeads: 4,
    vocabSize: 248320,
    persianFertility: 1.6,
    englishFertility: 1.15,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/16_qwen3.5',
    rasbtRef: 'ch05/16_qwen3.5 & ch04/08_deltanet',
    kvCompressionRatio: 0.25,
    swaRatio: 3,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'معماری هیبریدی Qwen 3.5 (بخش 16_qwen3.5) متشکل از ۷۵٪ لایه‌های Gated DeltaNet با حالت بازگشتی ثابت و ۲۵٪ لایه GQA کامل.',
    descriptionEn:
      'Qwen 3.5 hybrid architecture (ch05/16_qwen3.5) combining 3 linear-recurrent DeltaNet layers per 1 full GQA layer.'
  },
  {
    id: 'rasbt/Gemma4-E4B-ch05_17',
    name: 'Gemma 4 (E4B • ch05/17_gemma4 KV-Sharing)',
    family: 'gemma',
    paramSize: '4.5B',
    contextLength: 131072,
    attentionType: 'KV_Sharing',
    numLayers: 42,
    numAttentionHeads: 8,
    numKvHeads: 2,
    vocabSize: 262144,
    persianFertility: 1.8,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/17_gemma4',
    rasbtRef: 'ch05/17_gemma4 & ch04/10_kv-sharing',
    kvCompressionRatio: 0.5,
    swaRatio: 5,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'مدل Gemma 4 E4B (بخش 17_gemma4) مجهز به اشتراک کش بین‌لایه‌ای، لایه‌های پنجره لغزان و صرفه‌جویی ۵۰ درصدی بافر.',
    descriptionEn:
      'Gemma 4 E4B (ch05/17_gemma4) combining Cross-Layer KV-Sharing with sliding local layers and 50% cache footprint.'
  },
  {
    id: 'rasbt/GPT-Muon-ch05_18',
    name: 'GPT Muon Conditioned (ch05/18_muon)',
    family: 'custom',
    paramSize: '355M',
    contextLength: 8192,
    attentionType: 'GQA',
    numLayers: 24,
    numAttentionHeads: 16,
    numKvHeads: 4,
    vocabSize: 50257,
    persianFertility: 2.3,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/18_muon',
    rasbtRef: 'ch05/18_muon',
    kvCompressionRatio: 1.0,
    useQkNorm: true,
    usePostNorm: false,
    descriptionFa:
      'مدل آموزش‌دیده با بهینه‌ساز Muon (بخش 18_muon) با متعامدسازی طیفی ماتریس‌های وزن و پایداری بالای توجه سرها.',
    descriptionEn:
      'Baseline GPT conditioned with Newton-Schulz Muon matrix orthogonalization (ch05/18_muon) for isotropic head spectra.'
  }
];

export function estimateModelArchitecture(repoId: string): Partial<HFModelConfig> {
  const cleanId = repoId.toLowerCase();

  if (cleanId.includes('qwen3.5') || cleanId.includes('deltanet')) {
    return {
      family: 'qwen',
      attentionType: 'Hybrid_DeltaNet',
      numKvHeads: 4,
      vocabSize: 248320,
      persianFertility: 1.6,
      positionalEncoding: 'RoPE',
      contextLength: 262144,
      kvCompressionRatio: 0.25,
      useQkNorm: true,
      rasbtRef: 'ch05/16_qwen3.5'
    };
  }
  if (cleanId.includes('qwen')) {
    return {
      family: 'qwen',
      attentionType: 'GQA',
      numKvHeads: 8,
      vocabSize: 151936,
      persianFertility: 1.65,
      positionalEncoding: 'RoPE',
      contextLength: 40960,
      useQkNorm: true,
      rasbtRef: 'ch05/11_qwen3'
    };
  }
  if (cleanId.includes('mla')) {
    return {
      family: 'deepseek',
      attentionType: 'MLA',
      numKvHeads: 1,
      vocabSize: 129280,
      persianFertility: 2.0,
      positionalEncoding: 'RoPE',
      contextLength: 131072,
      kvCompressionRatio: 0.14,
      rasbtRef: 'ch04/05_mla'
    };
  }
  if (cleanId.includes('deepseek') || cleanId.includes('dsa')) {
    return {
      family: 'deepseek',
      attentionType: 'DSA',
      numKvHeads: 2,
      vocabSize: 129280,
      persianFertility: 2.0,
      positionalEncoding: 'RoPE',
      contextLength: 131072,
      kvCompressionRatio: 0.35,
      rasbtRef: 'ch04/09_dsa'
    };
  }
  if (cleanId.includes('olmo')) {
    return {
      family: 'olmo',
      attentionType: 'Hybrid_Sliding',
      numKvHeads: 8,
      vocabSize: 100278,
      persianFertility: 2.1,
      positionalEncoding: 'RoPE',
      contextLength: 65536,
      kvCompressionRatio: 0.45,
      useQkNorm: true,
      usePostNorm: true,
      rasbtRef: 'ch05/13_olmo3'
    };
  }
  if (cleanId.includes('aya')) {
    return {
      family: 'cohere',
      attentionType: 'Hybrid_Sliding',
      numKvHeads: 4,
      vocabSize: 262144,
      persianFertility: 1.55,
      positionalEncoding: 'RoPE',
      contextLength: 8192,
      kvCompressionRatio: 0.4,
      rasbtRef: 'ch05/15_tiny-aya'
    };
  }
  if (cleanId.includes('gemma-4') || cleanId.includes('gemma4') || cleanId.includes('kv-sharing')) {
    return {
      family: 'gemma',
      attentionType: 'KV_Sharing',
      numKvHeads: 2,
      vocabSize: 262144,
      persianFertility: 1.8,
      positionalEncoding: 'RoPE',
      contextLength: 131072,
      kvCompressionRatio: 0.5,
      useQkNorm: true,
      rasbtRef: 'ch05/17_gemma4'
    };
  }
  if (cleanId.includes('gemma')) {
    return {
      family: 'gemma',
      attentionType: 'Hybrid_Sliding',
      numKvHeads: 4,
      vocabSize: 262144,
      persianFertility: 1.85,
      positionalEncoding: 'RoPE',
      contextLength: 131072,
      kvCompressionRatio: 0.35,
      swaRatio: 5,
      useQkNorm: true,
      rasbtRef: 'ch05/12_gemma3'
    };
  }
  if (cleanId.includes('moe')) {
    return {
      family: 'custom',
      attentionType: 'MoE',
      numKvHeads: 4,
      vocabSize: 100278,
      persianFertility: 2.0,
      positionalEncoding: 'RoPE',
      contextLength: 16384,
      rasbtRef: 'ch04/07_moe'
    };
  }

  return {
    family: 'custom',
    attentionType: 'GQA',
    numKvHeads: 4,
    vocabSize: 64000,
    persianFertility: 2.1,
    positionalEncoding: 'RoPE',
    contextLength: 16384,
    rasbtRef: 'ch04/04_gqa'
  };
}
