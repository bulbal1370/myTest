import { HFModelConfig } from '../types';

export const DEFAULT_HF_MODELS: HFModelConfig[] = [
  {
    id: 'Qwen/Qwen2.5-0.5B-Instruct',
    name: 'Qwen 2.5 (0.5B Instruct)',
    family: 'qwen',
    paramSize: '0.49B',
    contextLength: 32768,
    attentionType: 'GQA',
    numLayers: 24,
    numAttentionHeads: 14,
    numKvHeads: 2,
    vocabSize: 151936,
    persianFertility: 1.7,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: true,
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct',
    descriptionFa: 'فوق‌العاده سبک، سریع و بهینه‌سازی‌شده برای زبان فارسی و انگلیسی با توکنایزر ۱۵۲ هزارتایی و نسبت سر توجه GQA (۱۴ به ۲).',
    descriptionEn: 'Ultra-lightweight 0.49B model with GQA (14 Q-heads to 2 KV-heads) and low Persian token fertility (1.7).'
  },
  {
    id: 'Qwen/Qwen2.5-1.5B-Instruct',
    name: 'Qwen 2.5 (1.5B Instruct)',
    family: 'qwen',
    paramSize: '1.54B',
    contextLength: 32768,
    attentionType: 'GQA',
    numLayers: 28,
    numAttentionHeads: 12,
    numKvHeads: 2,
    vocabSize: 151936,
    persianFertility: 1.7,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct',
    descriptionFa: 'مدل سبک ۱.۵ میلیارد پارامتری با دقت استدلال بالاتر در کارهای چندمرحله‌ای و زمینه‌های بلند تا ۳۲ هزار توکن.',
    descriptionEn: 'Compact 1.5B instruction model with rich reasoning capacity and long-context 32K window.'
  },
  {
    id: 'meta-llama/Llama-3.2-1B-Instruct',
    name: 'Llama 3.2 (1B Instruct)',
    family: 'llama',
    paramSize: '1.23B',
    contextLength: 131072,
    attentionType: 'GQA',
    numLayers: 16,
    numAttentionHeads: 32,
    numKvHeads: 8,
    vocabSize: 128256,
    persianFertility: 2.3,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct',
    descriptionFa: 'معماری مدرن متا با بافت ۱۲۸ هزار توکنی، توکنایزر tiktoken و نسبت GQA (۴ به ۱). مناسب برای سنجش فراموشی حافظه.',
    descriptionEn: 'Meta 1B model with massive 128K context window, RoPE positional encoding, and 8 KV heads.'
  },
  {
    id: 'google/gemma-2-2b-it',
    name: 'Gemma 2 (2B Instruct)',
    family: 'gemma',
    paramSize: '2.61B',
    contextLength: 8192,
    attentionType: 'Hybrid_Sliding',
    numLayers: 26,
    numAttentionHeads: 8,
    numKvHeads: 4,
    vocabSize: 256000,
    persianFertility: 1.9,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://huggingface.co/google/gemma-2-2b-it',
    descriptionFa: 'معماری ترکیبی گوگل (لایه کش محلی لغزان ۴K + لایه توجه کامل سراسری ۸K). نشان‌دهنده چالش لایه‌های sliding در تخلیه کش.',
    descriptionEn: 'Google hybrid model alternating sliding-window attention (4K) and global full attention (8K).'
  },
  {
    id: 'openai-community/gpt2',
    name: 'GPT-2 (Classic 124M Baseline)',
    family: 'gpt2',
    paramSize: '124M',
    contextLength: 1024,
    attentionType: 'MHA',
    numLayers: 12,
    numAttentionHeads: 12,
    numKvHeads: 12,
    vocabSize: 50257,
    persianFertility: 5.4,
    englishFertility: 1.3,
    positionalEncoding: 'Absolute_Learned',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://huggingface.co/openai-community/gpt2',
    descriptionFa: 'مدل خط پایه کلاسیک با توجه کامل MHA (۱۲ به ۱۲) و امبدینگ موقعیت مطلق. دارای خردشدگی شدید کلمات فارسی (۵.۴ توکن به ازای هر کلمه).',
    descriptionEn: 'Classic baseline with standard MHA and absolute position embeddings. Demonstrates severe Persian token fragmentation.'
  },
  {
    id: 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    name: 'TinyLlama (1.1B Chat)',
    family: 'llama',
    paramSize: '1.10B',
    contextLength: 2048,
    attentionType: 'GQA',
    numLayers: 22,
    numAttentionHeads: 32,
    numKvHeads: 4,
    vocabSize: 32000,
    persianFertility: 4.8,
    englishFertility: 1.3,
    positionalEncoding: 'RoPE',
    isLightweight: true,
    isDefault: false,
    hfUrl: 'https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    descriptionFa: 'مدل کوچک بر پایه معماری Llama-1/2 با توکنایزر ۳۲ هزارتایی SentencePiece و ۳ تریلیون توکن آموزش.',
    descriptionEn: 'Compact 1.1B model pre-trained on 3T tokens based on Llama architecture.'
  },
  {
    id: 'Qwen/Qwen2.5-3B-Instruct',
    name: 'Qwen 2.5 (3B Instruct - SDD Reference)',
    family: 'qwen',
    paramSize: '3.09B',
    contextLength: 32768,
    attentionType: 'GQA',
    numLayers: 36,
    numAttentionHeads: 16,
    numKvHeads: 2,
    vocabSize: 151936,
    persianFertility: 1.7,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://huggingface.co/Qwen/Qwen2.5-3B-Instruct',
    descriptionFa: 'مدل مرجع اصلی در آزمایش‌های SDD و اثبات یافته F2 و F3 (برتری اوراکل Future-KL با ۸۸.۴٪ پوشش شاهد).',
    descriptionEn: 'Core reference model from the SDD benchmark suite confirming Findings F2, F3 and F4.'
  },
  {
    id: 'Qwen/Qwen3-0.6B',
    name: 'Qwen 3 (0.6B - Reasoning-From-Scratch chC)',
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
    isDefault: false,
    hfUrl: 'https://huggingface.co/Qwen/Qwen3-0.6B',
    rasbtRef: 'ch05/11_qwen3 & reasoning-from-scratch/chC',
    kvCompressionRatio: 1.0,
    descriptionFa: 'مدل مرجع کتاب Reasoning From Scratch (پیوست C و D) و فصل ۵ (11_qwen3) با RMSNorm، قفل QK-Norm و GQA (۱۶ به ۸).',
    descriptionEn: 'Core model implemented from scratch in LLMs-from-scratch (ch05/11_qwen3) & reasoning-from-scratch (chC/chD) with QK-Norm and GQA.'
  },
  {
    id: 'Qwen/Qwen3-4B-Thinking',
    name: 'Qwen 3 (4B Thinking - Reasoning chD)',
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
    hfUrl: 'https://huggingface.co/Qwen/Qwen3-4B',
    rasbtRef: 'reasoning-from-scratch/chD',
    kvCompressionRatio: 1.0,
    descriptionFa: 'مدل استدلالی Qwen3 با قابلیت تولید زنجیره تفکر طولانی (مطابق chD_main.ipynb و الگوریتم Inference-Time Scaling با کش بهینه KV).',
    descriptionEn: 'Reasoning variant from chD_main.ipynb featuring extended thinking chains and GQA KV-cached decoding.'
  },
  {
    id: 'google/gemma-3-4b-it',
    name: 'Gemma 3 (4B - ch05/12_gemma3 5:1 SWA)',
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
    hfUrl: 'https://huggingface.co/google/gemma-3-4b-it',
    rasbtRef: 'ch05/12_gemma3 & ch04/06_swa',
    kvCompressionRatio: 0.35,
    descriptionFa: 'معماری ترکیبی Gemma 3 (پیاده‌سازی ch05/12_gemma3) با نسبت ۵ لایه پنجره لغزان محلی به ۱ لایه توجه کامل و کش بهینه.',
    descriptionEn: 'Gemma 3 architecture (ch05/12_gemma3) alternating 5 sliding-window layers per 1 global attention layer.'
  },
  {
    id: 'allenai/Olmo-3-7B-Instruct',
    name: 'OLMo 3 (7B - ch05/13_olmo3 Post-Norm)',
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
    hfUrl: 'https://huggingface.co/allenai/Olmo-3-1125-7B-Instruct',
    rasbtRef: 'ch05/13_olmo3',
    kvCompressionRatio: 0.45,
    descriptionFa: 'مدل تمام‌باز OLMo 3 (پیاده‌سازی ch05/13_olmo3) با نرمال‌سازی Post-Norm، قفل QK-Norm و لایه‌های ترکیبی پنجره لغزان و توجه کامل.',
    descriptionEn: 'Fully-open OLMo 3 architecture (ch05/13_olmo3) with Post-Norm, QK-Norm, and 3:1 sliding/full attention.'
  },
  {
    id: 'CohereLabs/tiny-aya-global',
    name: 'Tiny Aya (3.35B - ch05/15_tiny-aya)',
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
    hfUrl: 'https://huggingface.co/CohereLabs/tiny-aya-global',
    rasbtRef: 'ch05/15_tiny-aya',
    kvCompressionRatio: 0.4,
    descriptionFa: 'مدل چندزبانه Tiny Aya (پیاده‌سازی ch05/15_tiny-aya) با واژگان ۲۶۲ هزارتایی و پشتیبانی ممتاز از زبان فارسی و بافر پنجره لغزان ۳ به ۱.',
    descriptionEn: 'Multilingual 3.35B model (ch05/15_tiny-aya) with low Persian fertility (1.55) and 3:1 sliding/global attention.'
  },
  {
    id: 'Qwen/Qwen3.5-9B',
    name: 'Qwen 3.5 (9B - ch05/16_qwen3.5 DeltaNet)',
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
    hfUrl: 'https://huggingface.co/Qwen/Qwen3.5-9B',
    rasbtRef: 'ch05/16_qwen3.5 & ch04/08_deltanet',
    kvCompressionRatio: 0.25,
    descriptionFa: 'معماری هیبریدی Qwen 3.5 (پیاده‌سازی ch05/16_qwen3.5 و ch04/08_deltanet) شامل ۷۵٪ لایه‌های خطی Gated DeltaNet با حالت ثابت و ۲۵٪ توجه کامل.',
    descriptionEn: 'Hybrid linear-recurrent Qwen 3.5 architecture (ch05/16_qwen3.5) combining 3 Gated DeltaNet layers per 1 full GQA layer.'
  },
  {
    id: 'google/gemma-4-E4B-it',
    name: 'Gemma 4 (E4B - ch05/17_gemma4 KV-Sharing)',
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
    hfUrl: 'https://huggingface.co/google/gemma-4-E4B-it',
    rasbtRef: 'ch05/17_gemma4 & ch04/10_kv-sharing',
    kvCompressionRatio: 0.5,
    descriptionFa: 'نسل جدید Gemma 4 (پیاده‌سازی ch05/17_gemma4 و ch04/10_kv-sharing) مجهز به اشتراک‌گذاری کش KV بین لایه‌های متوالی و پنجره لغزان.',
    descriptionEn: 'Gemma 4 E4B (ch05/17_gemma4) featuring Cross-Layer KV Cache Sharing (ch04/10_kv-sharing) and hybrid sliding attention.'
  },
  {
    id: 'deepseek-ai/DeepSeek-V3.2-MLA-DSA',
    name: 'DeepSeek MLA + DSA (ch04/05_mla & 09_dsa)',
    family: 'deepseek',
    paramSize: 'MoE-Lite',
    contextLength: 131072,
    attentionType: 'MLA',
    numLayers: 28,
    numAttentionHeads: 16,
    numKvHeads: 1,
    vocabSize: 129280,
    persianFertility: 2.0,
    englishFertility: 1.2,
    positionalEncoding: 'RoPE',
    isLightweight: false,
    isDefault: false,
    hfUrl: 'https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/05_mla',
    rasbtRef: 'ch04/05_mla & ch04/09_dsa & ch04/07_moe',
    kvCompressionRatio: 0.14,
    descriptionFa: 'معماری فشرده‌ساز نهفته MLA، توجه تُنُک نمایه DSA و روتینگ MoE بر اساس فصل ۴ (بخش‌های 05_mla، 07_moe و 09_dsa).',
    descriptionEn: 'DeepSeek Multi-Head Latent Attention (ch04/05_mla) + Sparse Attention (ch04/09_dsa) + MoE routing (ch04/07_moe).'
  }
];

export function estimateModelArchitecture(repoId: string): Partial<HFModelConfig> {
  const cleanId = repoId.toLowerCase();

  if (cleanId.includes('qwen3.5')) {
    return {
      family: 'qwen',
      attentionType: 'Hybrid_DeltaNet',
      numKvHeads: 4,
      vocabSize: 248320,
      persianFertility: 1.6,
      positionalEncoding: 'RoPE',
      contextLength: 262144,
      kvCompressionRatio: 0.25
    };
  }
  if (cleanId.includes('qwen')) {
    return {
      family: 'qwen',
      attentionType: 'GQA',
      numKvHeads: 2,
      vocabSize: 151936,
      persianFertility: 1.7,
      positionalEncoding: 'RoPE',
      contextLength: 32768
    };
  }
  if (cleanId.includes('deepseek')) {
    return {
      family: 'deepseek',
      attentionType: 'MLA',
      numKvHeads: 1,
      vocabSize: 129280,
      persianFertility: 2.0,
      positionalEncoding: 'RoPE',
      contextLength: 131072,
      kvCompressionRatio: 0.14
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
      kvCompressionRatio: 0.45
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
      kvCompressionRatio: 0.4
    };
  }
  if (cleanId.includes('llama') || cleanId.includes('hermes')) {
    return {
      family: 'llama',
      attentionType: 'GQA',
      numKvHeads: 8,
      vocabSize: 128256,
      persianFertility: 2.3,
      positionalEncoding: 'RoPE',
      contextLength: 131072
    };
  }
  if (cleanId.includes('gemma-4')) {
    return {
      family: 'gemma',
      attentionType: 'KV_Sharing',
      numKvHeads: 2,
      vocabSize: 262144,
      persianFertility: 1.8,
      positionalEncoding: 'RoPE',
      contextLength: 131072,
      kvCompressionRatio: 0.5
    };
  }
  if (cleanId.includes('gemma')) {
    return {
      family: 'gemma',
      attentionType: 'Hybrid_Sliding',
      numKvHeads: 4,
      vocabSize: 256000,
      persianFertility: 1.9,
      positionalEncoding: 'RoPE',
      contextLength: 8192
    };
  }
  if (cleanId.includes('phi')) {
    return {
      family: 'phi',
      attentionType: 'MHA',
      numKvHeads: 32,
      vocabSize: 32064,
      persianFertility: 3.8,
      positionalEncoding: 'RoPE',
      contextLength: 4096
    };
  }
  if (cleanId.includes('gpt2') || cleanId.includes('distilgpt2')) {
    return {
      family: 'gpt2',
      attentionType: 'MHA',
      numKvHeads: 12,
      vocabSize: 50257,
      persianFertility: 5.4,
      positionalEncoding: 'Absolute_Learned',
      contextLength: 1024
    };
  }

  // Generic fallback
  return {
    family: 'custom',
    attentionType: 'GQA',
    numKvHeads: 4,
    vocabSize: 64000,
    persianFertility: 2.5,
    positionalEncoding: 'RoPE',
    contextLength: 8192
  };
}
