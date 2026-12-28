import { HFModelConfig, KVMethodInfo } from '../types';
import { estimateKvCacheBytesRasbt, getEstimatedHeadDim } from '../data/llmsFromScratchCode';

export interface QuantizationProfile {
  id: 'fp16' | 'bf16' | 'fp8_e4m3' | 'fp8_e5m2' | 'int4_kivi' | 'int2';
  name: string;
  bitsPerElement: number;
  bytesPerElement: number;
  descriptionFa: string;
  descriptionEn: string;
  perChannelScale: boolean;
  deltaNllPenalty: number;
  attnCosineFidelity: number;
  hardwareSupport: string;
}

export const QUANTIZATION_PROFILES: QuantizationProfile[] = [
  {
    id: 'fp16',
    name: 'FP16 (Half Precision)',
    bitsPerElement: 16,
    bytesPerElement: 2.0,
    descriptionFa: 'دقت ۱۶ بیت استاندارد IEEE 754؛ مبنای بدون افت کیفیت با مصرف حافظه کامل.',
    descriptionEn: 'Standard 16-bit half precision baseline. Full accuracy, highest memory footprint.',
    perChannelScale: false,
    deltaNllPenalty: 0.0,
    attnCosineFidelity: 1.0,
    hardwareSupport: 'All GPUs (T4, V100, RTX 30/40, A100, H100)',
  },
  {
    id: 'bf16',
    name: 'BF16 (Brain Floating Point)',
    bitsPerElement: 16,
    bytesPerElement: 2.0,
    descriptionFa: 'دقت ۱۶ بیت گوگل Brain با دامنه نمایی برابر با FP32؛ استاندارد اجرای آزمایش‌های v4.5.',
    descriptionEn: '16-bit Brain Float with FP32 exponent range; primary execution dtype for v4.5 runs.',
    perChannelScale: false,
    deltaNllPenalty: 0.0,
    attnCosineFidelity: 1.0,
    hardwareSupport: 'Ampere, Hopper, Ada Lovelace (RTX 30/40, A100, H100)',
  },
  {
    id: 'fp8_e4m3',
    name: 'FP8 (E4M3 - Hopper / Ada Native)',
    bitsPerElement: 8,
    bytesPerElement: 1.0,
    descriptionFa: '۸ بیتی با ۴ بیت نمایی و ۳ بیت مانتیس؛ کاهش ۵۰ درصدی کش با افت ناچیز.',
    descriptionEn: '8-bit float with 4 exponent and 3 mantissa bits. 50% KV memory reduction.',
    perChannelScale: true,
    deltaNllPenalty: 0.02,
    attnCosineFidelity: 0.994,
    hardwareSupport: 'NVIDIA H100, L40S, RTX 4090',
  },
  {
    id: 'fp8_e5m2',
    name: 'FP8 (E5M2 - Wide Dynamic Range)',
    bitsPerElement: 8,
    bytesPerElement: 1.0,
    descriptionFa: '۸ بیتی با ۵ بیت نمایی و ۲ بیت مانتیس؛ پایداری بالا در لایه‌های دارای Outlier اتنشن.',
    descriptionEn: '8-bit float with 5 exponent and 2 mantissa bits. Stability against attention outliers.',
    perChannelScale: true,
    deltaNllPenalty: 0.04,
    attnCosineFidelity: 0.988,
    hardwareSupport: 'NVIDIA H100, L40S, RTX 4090',
  },
  {
    id: 'int4_kivi',
    name: 'INT4 (KIVI - Per-Channel Key & Per-Token Value)',
    bitsPerElement: 4,
    bytesPerElement: 0.5,
    descriptionFa: 'کوانتایز ناهمسانگرد ۴ بیتی؛ کاهش ۷۵٪ حافظه KV Cache بدون حذف دائمی توکن‌ها.',
    descriptionEn: '4-bit per-channel Key + per-token Value quantization. 75% memory reduction.',
    perChannelScale: true,
    deltaNllPenalty: 0.08,
    attnCosineFidelity: 0.972,
    hardwareSupport: 'TensorRT-LLM, vLLM, SGLang, Marlin CUDA',
  },
  {
    id: 'int2',
    name: 'INT2 (Extreme Experimental 2-bit / KIVI Native)',
    bitsPerElement: 2,
    bytesPerElement: 0.25,
    descriptionFa: 'کوانتایز ۲ بیتی (مبنای روش KIVI ICML 2024)؛ صرفه‌جویی ۸۷.۵ درصدی بدون تخلیه گسسته.',
    descriptionEn: '2-bit quantization (native KIVI ICML 2024 mode); 87.5% cache saving.',
    perChannelScale: true,
    deltaNllPenalty: 0.28,
    attnCosineFidelity: 0.89,
    hardwareSupport: 'Custom CUDA Triton kernels',
  },
];

export interface GPUHardwareProfile {
  name: string;
  vramGb: number;
  bandwidthGbps: number;
  color: string;
}

export const GPU_HARDWARE_TARGETS: GPUHardwareProfile[] = [
  { name: 'NVIDIA RTX 4090', vramGb: 24, bandwidthGbps: 1008, color: '#f59e0b' },
  { name: 'NVIDIA RTX 3090', vramGb: 24, bandwidthGbps: 936, color: '#eab308' },
  { name: 'NVIDIA A100 (40GB)', vramGb: 40, bandwidthGbps: 1555, color: '#3b82f6' },
  { name: 'NVIDIA L40S (48GB)', vramGb: 48, bandwidthGbps: 864, color: '#8b5cf6' },
  { name: 'NVIDIA A100 (80GB)', vramGb: 80, bandwidthGbps: 2039, color: '#10b981' },
  { name: 'NVIDIA H100 SXM5 (80GB)', vramGb: 80, bandwidthGbps: 3350, color: '#06b6d4' },
];

export function calculateVramBreakdown(
  model: HFModelConfig,
  contextLength: number,
  batchSize: number,
  bytesPerElem: number,
  retentionRatio: number = 1.0
) {
  const paramCountNum = model.paramSize.endsWith('B')
    ? parseFloat(model.paramSize) * 1e9
    : parseFloat(model.paramSize) * 1e6;
  const modelWeightsGb = (paramCountNum * 2) / 1024 ** 3;

  const headDim = getEstimatedHeadDim(model);
  const archCompRatio = model.kvCompressionRatio ?? 1.0;

  // Compute exact KV cache footprint using rasbt/LLMs-from-scratch estimator + MLA/KV-Sharing factor
  const uncompressedKvBytes =
    estimateKvCacheBytesRasbt({
      batchSize,
      seqLen: contextLength,
      numLayers: model.numLayers,
      numKvHeads: model.numKvHeads,
      headDim,
      dtypeBytes: bytesPerElem,
    }) * archCompRatio;

  const uncompressedKvGb = uncompressedKvBytes / 1024 ** 3;
  const effectiveKvGb = uncompressedKvGb * retentionRatio;
  const activationsGb = Math.min(2.5, (batchSize * contextLength * 128 * 4) / 1024 ** 3 + 0.8);
  const totalVramGb = modelWeightsGb + effectiveKvGb + activationsGb;

  return {
    modelWeightsGb,
    uncompressedKvGb,
    effectiveKvGb,
    activationsGb,
    totalVramGb,
  };
}

export function generateLatexTable(
  methods: KVMethodInfo[],
  activeModel: HFModelConfig,
  mHorizon: number,
  budgetPercent: number
): string {
  const sorted = [...methods].sort((a, b) => a.futureKl - b.futureKl);

  let latex = `% ---------------------------------------------------------------------------\n`;
  latex += `% Table: Guarded v4.5 Evaluation of 25 KV-Cache Policies vs Future-KL Judge\n`;
  latex += `% Kernel: rasbt/LLMs-from-scratch gpt_with_kv_cache_optimized.py\n`;
  latex += `% Model: ${activeModel.name} (${activeModel.attentionType}, L=${activeModel.numLayers}, H_kv=${activeModel.numKvHeads})\n`;
  latex += `% Budget: ${budgetPercent}%, Future Horizon m: ${mHorizon}\n`;
  latex += `% ---------------------------------------------------------------------------\n`;
  latex += `\\begin{table*}[t]\n`;
  latex += `\\centering\n`;
  latex += `\\scriptsize\n`;
  latex += `\\caption{Guarded v4.5 comparative evaluation of 25 KV-cache policies against the causal \\textbf{Future-KL Reference Judge} on pre-allocated \\texttt{cache\\_k/cache\\_v} buffers. Lower $\\mathcal{D}_{\\mathrm{KL}}$ and $\\Delta\\mathrm{NLL}$ denote closer agreement.}\n`;
  latex += `\\label{tab:kv_cache_guarded_v45_${activeModel.family}}\n`;
  latex += `\\begin{tabular}{llccccc}\n`;
  latex += `\\toprule\n`;
  latex += `\\textbf{Method} & \\textbf{Category} & \\textbf{Venue} & $\\mathcal{D}_{\\mathrm{KL}} \\downarrow$ & $\\Delta\\mathrm{NLL} \\downarrow$ & \\textbf{Recall} $\\uparrow$ & \\textbf{KV Alloc} \\\\\n`;
  latex += `\\midrule\n`;

  sorted.forEach((m, idx) => {
    const isBest = idx === 0;
    const isSecond = idx === 1;
    const klFormatted = isBest
      ? `\\textbf{${m.futureKl.toFixed(4)}}`
      : isSecond
      ? `\\underline{${m.futureKl.toFixed(4)}}`
      : m.futureKl.toFixed(4);
    const nllFormatted = isBest
      ? `\\textbf{${m.deltaNll.toFixed(3)}}`
      : isSecond
      ? `\\underline{${m.deltaNll.toFixed(3)}}`
      : m.deltaNll.toFixed(3);
    const recallFormatted = `${(m.evidenceRecall * 100).toFixed(1)}\\%`;
    const cleanName = m.name.replace(/_/g, '\\_');
    const categoryName =
      m.category === 'oracle'
        ? 'Judge/Bound'
        : m.category === 'retained_kv'
        ? 'KV Eviction'
        : m.category === 'active_attention'
        ? 'Active Attn [C*]'
        : 'Baseline';

    latex += `${cleanName} & ${categoryName} & ${m.conference} & ${klFormatted} & ${nllFormatted} & ${recallFormatted} & ${Math.round(m.kvAllocRatio * 100)}\\% \\\\\n`;
  });

  latex += `\\bottomrule\n`;
  latex += `\\end{tabular}\n`;
  latex += `\\end{table*}\n`;
  return latex;
}

export function generateBibtex(): string {
  return `@misc{raschka2024llmsfromscratch,
  title={Build a Large Language Model (From Scratch) — gpt\\_with\\_kv\\_cache\\_optimized.py},
  author={Raschka, Sebastian},
  howpublished={\\url{https://github.com/rasbt/LLMs-from-scratch}},
  year={2024}
}

@article{future_kl_v45_2026,
  title={Future-KL: A Guarded Leave-One-Out Measurement Instrument for KV-Cache Eviction (Dissertation v4.5)},
  author={PhD Candidate and Research Evaluation Team},
  year={2026}
}

@inproceedings{xiao2024streamingllm,
  title={Efficient Streaming Language Models with Attention Sinks},
  author={Xiao, Guangxuan and Tian, Yuandong and Chen, Beidi and Han, Song and Lewis, Mike},
  booktitle={ICLR},
  year={2024}
}

@inproceedings{zhang2023h2o,
  title={H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models},
  author={Zhang, Zhenyu and Sheng, Ying and others},
  booktitle={NeurIPS},
  year={2023}
}

@inproceedings{li2024snapkv,
  title={SnapKV: LLM Knows What You Are Looking for Before Generation},
  author={Li, Yuhong and Huang, Yingbing and others},
  booktitle={NeurIPS},
  year={2024}
}

@inproceedings{cai2025pyramidkv,
  title={PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling},
  author={Cai, Zefan and Zhang, Yichi and others},
  booktitle={ICLR},
  year={2025}
}

@inproceedings{ge2024fastgen,
  title={Model Tells You What to Discard: Adaptive KV Cache Compression with FastGen},
  author={Ge, Suyu and Zhang, Yunan and others},
  booktitle={ICLR},
  year={2024}
}

@inproceedings{tang2024quest,
  title={Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference},
  author={Tang, Jiaming and Zhao, Yilong and others},
  booktitle={ICML},
  year={2024}
}

@inproceedings{tang2026lukv,
  title={LUKV: Long-Horizon Utility Head Budget Allocation for KV Cache Compression},
  author={Tang, Zhaorun and others},
  booktitle={ICML},
  year={2026}
}`;
}
