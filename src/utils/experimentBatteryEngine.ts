import { HFModelConfig, PromptSample } from '../types';
import { BENCHMARK_DATASETS } from '../data/datasets';
import {
  computeKendallTau,
  computeSpearmanRankCorrelation,
  runUnifiedOptimizedKvSimulation,
} from './optimizedKvCacheEngine';
import {
  computeSanityVerdictFromScores,
  computeX2Disentanglement,
  SanityVerdictLabel,
} from './statisticalVerdictEngine';

export type ExperimentGroupId = 'F3' | 'G3' | 'A3' | 'B3' | 'C3' | 'D3' | 'E3';

export interface BatteryExperimentSpec {
  id: string;
  group: ExperimentGroupId;
  indexNumber: number; // 1..30
  titleFa: string;
  titleEn: string;
  modelTarget: string;
  datasetSplit: string;
  capTokens: number;
  mHorizon: number;
  seed: number;
  recordedResultFa: string;
  recordedResultEn: string;
  recordedStatus: 'strong' | 'weak' | 'no_signal' | 'verified' | 'remediated' | 'analytical';
}

export interface LiveExperimentExecution {
  spec: BatteryExperimentSpec;
  liveVerdict: SanityVerdictLabel | 'verified';
  liveMetricLabel: string;
  liveMetricValue: string;
  rulesCompliant: boolean;
  runtimeMs: number;
}

/**
 * Complete Registry of all 30 Future-KL Dissertation Experiments (Groups F3..E3)
 * grounded in Section 4.3, F3-v2 Holm Retest, and Step 11/12 Guarded Reruns (v4.5).
 */
export const THIRTY_EXPERIMENTS_REGISTRY: BatteryExperimentSpec[] = [
  // F3: 14 Wide Sanity Checks (7 datasets × 2 Rasbt reference models: Gemma3-4B & Qwen3-0.6B/4B)
  { id: 'F3-01', group: 'F3', indexNumber: 1, titleFa: 'صحت داور — qa_short (rasbt/Gemma3-4B)', titleEn: 'Sanity — qa_short (rasbt/Gemma3-4B)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: 'TriviaQA (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'ضعیف (ترتیب برقرار، اختلاف متوسط)', recordedResultEn: 'Weak (monotone order)', recordedStatus: 'weak' },
  { id: 'F3-02', group: 'F3', indexNumber: 2, titleFa: 'صحت داور — math_cot (rasbt/Gemma3-4B)', titleEn: 'Sanity — math_cot (rasbt/Gemma3-4B)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: 'GSM8K (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'بی‌اثر (محدودیت افق پاسخ کوتاه مدل پایه)', recordedResultEn: 'No-effect (base horizon limit)', recordedStatus: 'no_signal' },
  { id: 'F3-03', group: 'F3', indexNumber: 3, titleFa: 'صحت داور — mcq (rasbt/Gemma3-4B)', titleEn: 'Sanity — mcq (rasbt/Gemma3-4B)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: 'MMLU-Pro (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'ضعیف', recordedResultEn: 'Weak', recordedStatus: 'weak' },
  { id: 'F3-04', group: 'F3', indexNumber: 4, titleFa: 'صحت داور — qa_multidoc (rasbt/Gemma3-4B)', titleEn: 'Sanity — qa_multidoc (rasbt/Gemma3-4B)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: 'HotpotQA (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'قوی: برتر 1.555 | تصادفی 0.473 | پایین 0.035', recordedResultEn: 'Strong: Top 1.555 | Rand 0.473 | Bot 0.035', recordedStatus: 'strong' },
  { id: 'F3-05', group: 'F3', indexNumber: 5, titleFa: 'صحت داور — multi_turn (rasbt/Gemma3-4B)', titleEn: 'Sanity — multi_turn (rasbt/Gemma3-4B)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: 'UltraChat (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'ضعیف', recordedResultEn: 'Weak', recordedStatus: 'weak' },
  { id: 'F3-06', group: 'F3', indexNumber: 6, titleFa: 'صحت داور — synth_niah (rasbt/Gemma3-4B)', titleEn: 'Sanity — synth_niah (rasbt/Gemma3-4B)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: 'Synthetic NIAH (36)', capTokens: 384, mHorizon: 24, seed: 7, recordedResultFa: 'قوی: برتر 0.621 | تصادفی 0.356 | پایین 0.035', recordedResultEn: 'Strong: Top 0.621 | Rand 0.356 | Bot 0.035', recordedStatus: 'strong' },
  { id: 'F3-07', group: 'F3', indexNumber: 7, titleFa: 'صحت داور — synth_kv (rasbt/Gemma3-4B)', titleEn: 'Sanity — synth_kv (rasbt/Gemma3-4B)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: 'Synthetic KV (36)', capTokens: 384, mHorizon: 24, seed: 7, recordedResultFa: 'بی‌اثر (برتر 1.558 در برابر تصادفی 1.709)', recordedResultEn: 'No-effect (Top 1.558 vs Rand 1.709)', recordedStatus: 'no_signal' },
  { id: 'F3-08', group: 'F3', indexNumber: 8, titleFa: 'صحت داور — qa_short (rasbt/Qwen3-chC)', titleEn: 'Sanity — qa_short (rasbt/Qwen3-chC)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: 'TriviaQA (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'قوی: برتر 1.363 | تصادفی 0.743 | پایین 0.029', recordedResultEn: 'Strong: Top 1.363 | Rand 0.743 | Bot 0.029', recordedStatus: 'strong' },
  { id: 'F3-09', group: 'F3', indexNumber: 9, titleFa: 'صحت داور — math_cot (rasbt/Qwen3-chD)', titleEn: 'Sanity — math_cot (rasbt/Qwen3-chD)', modelTarget: 'rasbt/Qwen3-4B-Thinking-chD', datasetSplit: 'GSM8K (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'قوی: برتر 1.123 | تصادفی 0.447 | پایین 0.056', recordedResultEn: 'Strong: Top 1.123 | Rand 0.447 | Bot 0.056', recordedStatus: 'strong' },
  { id: 'F3-10', group: 'F3', indexNumber: 10, titleFa: 'صحت داور — mcq (rasbt/Qwen3 • بازآزمون F3-v2)', titleEn: 'Sanity — mcq (rasbt/Qwen3 • F3-v2)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: 'MMLU-Pro (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'بازنگری به بی‌اثر (آزمون Holm تصادفی>پایین p=0.71)', recordedResultEn: 'Remediated to no_signal (Holm rand>bot p=0.71)', recordedStatus: 'remediated' },
  { id: 'F3-11', group: 'F3', indexNumber: 11, titleFa: 'صحت داور — qa_multidoc (rasbt/Qwen3-chC)', titleEn: 'Sanity — qa_multidoc (rasbt/Qwen3-chC)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: 'HotpotQA (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'قوی ۳۶/۳۶ نمونه: برتر 1.714 | تصادفی 0.453', recordedResultEn: 'Strong 36/36 wins: Top 1.714 | Rand 0.453', recordedStatus: 'strong' },
  { id: 'F3-12', group: 'F3', indexNumber: 12, titleFa: 'صحت داور — multi_turn (rasbt/Qwen3 • F3-v2)', titleEn: 'Sanity — multi_turn (rasbt/Qwen3 • F3-v2)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: 'UltraChat (36 short)', capTokens: 1024, mHorizon: 32, seed: 7, recordedResultFa: 'بازنگری به ضعیف (آزمون تصادفی > پایین p=0.11)', recordedResultEn: 'Remediated to weak (rand>bot p=0.11)', recordedStatus: 'remediated' },
  { id: 'F3-13', group: 'F3', indexNumber: 13, titleFa: 'صحت داور — synth_niah (rasbt/Qwen3 • F3-v2)', titleEn: 'Sanity — synth_niah (rasbt/Qwen3 • F3-v2)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: 'Synthetic NIAH (36)', capTokens: 384, mHorizon: 24, seed: 7, recordedResultFa: 'ارتقا به قوی (Holm p=0.0019 پس از گارد)', recordedResultEn: 'Upgraded to Strong (Holm p=0.0019)', recordedStatus: 'strong' },
  { id: 'F3-14', group: 'F3', indexNumber: 14, titleFa: 'صحت داور — synth_kv (rasbt/Qwen3-chC)', titleEn: 'Sanity — synth_kv (rasbt/Qwen3-chC)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: 'Synthetic KV (36)', capTokens: 384, mHorizon: 24, seed: 7, recordedResultFa: 'ضعیف', recordedResultEn: 'Weak', recordedStatus: 'weak' },

  // G3: 3 Wide 25-Method Benchmark Matrices across Rasbt Families
  { id: 'G3-15', group: 'G3', indexNumber: 15, titleFa: 'ماتریس ۲۵ روش بخش کوتاه — Gemma3-4B (ch05/12)', titleEn: '25-Method Short Matrix — Gemma3-4B (ch05/12)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: '48 Unified (43 valid)', capTokens: 384, mHorizon: 24, seed: 11, recordedResultFa: 'گارد v4.5: صفر روش وارونه؛ صدرنشین SparQ=0.335، LUKV=0.260', recordedResultEn: 'Guarded: 0/25 inverted; SparQ 0.335, LUKV 0.260', recordedStatus: 'remediated' },
  { id: 'G3-16', group: 'G3', indexNumber: 16, titleFa: 'ماتریس ۲۵ روش بخش کوتاه — Qwen3-chC/chD', titleEn: '25-Method Short Matrix — Qwen3 (chC/chD)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: '48 Unified', capTokens: 384, mHorizon: 24, seed: 11, recordedResultFa: 'گارد v4.5: LUKV=0.292، H2O=+0.215 (صفر واژگونی)', recordedResultEn: 'Guarded: LUKV 0.292, H2O +0.215 (0 inverted)', recordedStatus: 'remediated' },
  { id: 'G3-17', group: 'G3', indexNumber: 17, titleFa: 'ماتریس ۲۵ روش بخش کوتاه — OLMo3-7B (ch05/13)', titleEn: '25-Method Short Matrix — OLMo3-7B (ch05/13)', modelTarget: 'rasbt/OLMo3-7B-ch05_13', datasetSplit: '48 Unified', capTokens: 384, mHorizon: 24, seed: 11, recordedResultFa: 'گارد v4.5: LUKV=0.326، StreamingLLM افت از #1 به #9 (0.147)', recordedResultEn: 'Guarded: LUKV 0.326, StreamingLLM #9 (0.147)', recordedStatus: 'remediated' },

  // A3: 4 Deep Sanity Checks (long split)
  { id: 'A3-18', group: 'A3', indexNumber: 18, titleFa: 'صحت بلند (A3) — Gemma3-4B (ch05/12)', titleEn: 'Long Sanity (A3) — Gemma3-4B (ch05/12)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: '38 Long Items', capTokens: 1024, mHorizon: 64, seed: 42, recordedResultFa: 'بی‌اثر به‌سبب اشباع آسیب در سقف/افق', recordedResultEn: 'No-signal (horizon saturation)', recordedStatus: 'no_signal' },
  { id: 'A3-19', group: 'A3', indexNumber: 19, titleFa: 'صحت بلند (A3) — Gemma4-E4B (ch05/17)', titleEn: 'Long Sanity (A3) — Gemma4-E4B (ch05/17)', modelTarget: 'rasbt/Gemma4-E4B-ch05_17', datasetSplit: '38 Long Items', capTokens: 1024, mHorizon: 64, seed: 42, recordedResultFa: 'X3 تعمیم اشتراک کش KV در متن بلند بررسی شد', recordedResultEn: 'KV-Sharing long-context probe (X3)', recordedStatus: 'no_signal' },
  { id: 'A3-20', group: 'A3', indexNumber: 20, titleFa: 'صحت بلند (A3) — Qwen3-4B Thinking (chD)', titleEn: 'Long Sanity (A3) — Qwen3-4B Thinking (chD)', modelTarget: 'rasbt/Qwen3-4B-Thinking-chD', datasetSplit: '38 Long Items', capTokens: 1024, mHorizon: 64, seed: 42, recordedResultFa: 'ضعیف (برتر 1.228 > تصادفی 1.030 > پایین 0.196)', recordedResultEn: 'Weak (1.228 > 1.030 > 0.196)', recordedStatus: 'weak' },
  { id: 'A3-21', group: 'A3', indexNumber: 21, titleFa: 'صحت بلند (A3) — Qwen3.5 Hybrid DeltaNet (ch05/16)', titleEn: 'Long Sanity (A3) — Qwen3.5 Hybrid DeltaNet', modelTarget: 'rasbt/Qwen3.5-9B-ch05_16', datasetSplit: '38 Long Items', capTokens: 768, mHorizon: 48, seed: 42, recordedResultFa: 'ضعیف (اثر حافظه خطی ثابت در لایه‌های میانی)', recordedResultEn: 'Weak (DeltaNet recurrent decay smoothing)', recordedStatus: 'weak' },

  // B3: 3 Deep 25-Method Benchmark Matrices
  { id: 'B3-22', group: 'B3', indexNumber: 22, titleFa: 'ماتریس ۲۵ روش بخش بلند — Gemma3-4B (ch05/12)', titleEn: 'Long 25-Method Matrix — Gemma3-4B (ch05/12)', modelTarget: 'rasbt/Gemma3-4B-ch05_12', datasetSplit: '12 Long (9 valid)', capTokens: 1024, mHorizon: 64, seed: 11, recordedResultFa: 'دمدمی‌مزاجی روش‌های مبتنی بر توجه روی متن بلند', recordedResultEn: 'Long-context attention heuristic instability', recordedStatus: 'verified' },
  { id: 'B3-23', group: 'B3', indexNumber: 23, titleFa: 'ماتریس ۲۵ روش بخش بلند — Qwen3-4B (chD)', titleEn: 'Long 25-Method Matrix — Qwen3-4B (chD)', modelTarget: 'rasbt/Qwen3-4B-Thinking-chD', datasetSplit: '8 Long', capTokens: 1024, mHorizon: 64, seed: 11, recordedResultFa: 'برتری روش‌های Future/Retrieval نسبت به H2O', recordedResultEn: 'Retrieval/Future methods outperform cumulative H2O', recordedStatus: 'verified' },
  { id: 'B3-24', group: 'B3', indexNumber: 24, titleFa: 'ماتریس ۲۵ روش بخش بلند — DeepSeek MLA+DSA (ch04/05+09)', titleEn: 'Long 25-Method Matrix — DeepSeek MLA+DSA', modelTarget: 'rasbt/DeepSeek-DSA-ch04_09', datasetSplit: '8 Long', capTokens: 1024, mHorizon: 48, seed: 11, recordedResultFa: 'تأیید فاصله بالای روش‌ها با آستانه ρ ≥ 0.70 در متن بلند', recordedResultEn: 'All heuristics well below ρ ≥ 0.70 on long prompts', recordedStatus: 'verified' },

  // C3: 2 Intervention Comparison Schemes (remove vs evict vs zero)
  { id: 'C3-25', group: 'C3', indexNumber: 25, titleFa: 'مقایسه مداخله remove ↔ evict — Qwen3-chC', titleEn: 'Intervention Scheme remove ↔ evict — Qwen3-chC', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: 'OpenBookQA row 7 (frac=0.2)', capTokens: 512, mHorizon: 32, seed: 7, recordedResultFa: 'پس از گارد attention_mask همبستگی به ρ=0.882 و بین ۲۲ روش به 0.980 جهش کرد', recordedResultEn: 'Guarded convergence: ρ=0.882 (22-method 0.980)', recordedStatus: 'remediated' },
  { id: 'C3-26', group: 'C3', indexNumber: 26, titleFa: 'مقایسه مداخله remove ↔ evict — OLMo3-7B (ch05/13)', titleEn: 'Intervention Scheme remove ↔ evict — OLMo3-7B', modelTarget: 'rasbt/OLMo3-7B-ch05_13', datasetSplit: 'OpenBookQA row 7 (frac=0.2)', capTokens: 512, mHorizon: 32, seed: 7, recordedResultFa: 'هم‌جهتی کامل ۲۴/۲۴ آزمون جفتی با صفر تغییر علامت', recordedResultEn: '24/24 paired comparisons preserved, 0/22 sign flips', recordedStatus: 'remediated' },

  // D3: 2 Stability & Cross-Model Checks
  { id: 'D3-27', group: 'D3', indexNumber: 27, titleFa: 'پایداری ادامه مرجع و parity کش — Qwen3-chC/chD', titleEn: 'Reference Continuation Stability & use_cache Parity (D3)', modelTarget: 'rasbt/Qwen3-0.6B-chC', datasetSplit: '6 Texts (up to 9.2k tok)', capTokens: 9500, mHorizon: 64, seed: 7, recordedResultFa: 'همبستگی با ادامه انسانی ρ=0.934 (جاکارد 0.906) + max|Δ|<1e-5', recordedResultEn: 'Human cont ρ=0.934 (Jaccard 0.906) + cache parity', recordedStatus: 'verified' },
  { id: 'D3-28', group: 'D3', indexNumber: 28, titleFa: 'سازگاری بین معماری‌ها (Gemma3 ↔ Gemma4 KV-Sharing)', titleEn: 'Cross-Variant Consistency (D3) — Gemma3 vs Gemma4', modelTarget: 'rasbt/Gemma3-4B & Gemma4-E4B', datasetSplit: '6 Texts (1k–9.2k tok)', capTokens: 9500, mHorizon: 64, seed: 7, recordedResultFa: 'میانگین همبستگی بین چک‌پوینت ρ=0.894 (در گارد X9 متعادل به 0.657)', recordedResultEn: 'Checkpoint mean ρ=0.894 (X9 guarded 0.657)', recordedStatus: 'verified' },

  // E3: 2 Needle Repetition & X2/Surrogate Factor Attribution Checks
  { id: 'E3-29', group: 'E3', indexNumber: 29, titleFa: 'آزمون سوزن تکراری و Shapley گروهی (E3) — GPT-KVCache', titleEn: '12x Repeated Needle & Group Shapley (E3)', modelTarget: 'rasbt/GPT-KVCache-Optimized-ch04_03', datasetSplit: '99-tok 12x Repeated Needle', capTokens: 512, mHorizon: 32, seed: 7, recordedResultFa: 'بزرگ‌نمایی ~10× حذف تکی (V(rec)/Σimp=0.098)؛ همبستگی با Shapley = 0.643', recordedResultEn: '~10x single-LOO exaggeration; Monte Carlo Shapley ρ=0.643', recordedStatus: 'verified' },
  { id: 'E3-30', group: 'E3', indexNumber: 30, titleFa: 'تفکیک جایگاه X2 و تقریب‌گر ۱۶بعدی (کل معماری‌های Rasbt)', titleEn: 'X2 Disentanglement & 16-Dim Surrogate Audit (Rasbt Suite)', modelTarget: 'All 16 Rasbt Models', datasetSplit: 'OpenBookQA + 56 Prompts', capTokens: 512, mHorizon: 32, seed: 7, recordedResultFa: 'گارد X2: r2_pos=0.090 در برابر r2_both=0.487؛ در تقریب‌گر تازگی (0.955) > BiGRU (0.946)', recordedResultEn: 'X2 r2_pos=0.090 vs r2_both=0.487; Surrogate Recency 0.955 > BiGRU 0.946', recordedStatus: 'analytical' },
];

/**
 * Executes a single experiment live on Raschka's OptimizedMultiHeadKVCache engine,
 * enforcing Rules 1..7 (SINK=4, m_eff cutoff >= 4, deterministic greedy, frac=0.2, explicit mask).
 */
export function runSingleExperimentOnOptimizedCache(
  spec: BatteryExperimentSpec,
  activeModel: HFModelConfig,
  customPrompt?: PromptSample
): LiveExperimentExecution {
  const t0 = performance.now();

  // Select matching representative prompt sample for the group
  const samplePool = BENCHMARK_DATASETS;
  const matchedPrompt: PromptSample =
    customPrompt ||
    (spec.group === 'E3' || spec.id.includes('niah')
      ? samplePool.find((p) => p.category === 'synth_niah') || samplePool[0]
      : spec.id.includes('math')
      ? samplePool.find((p) => p.category === 'math_hard_think') || samplePool[0]
      : spec.group === 'C3' || spec.group === 'D3'
      ? samplePool[Math.min(1, samplePool.length - 1)]
      : samplePool[spec.indexNumber % samplePool.length]);

  const SINK = 4; // Rule 1
  const FRAC = 0.2; // Rule 7
  const effectiveHorizon = Math.min(spec.mHorizon, 64);

  const guardedEvict = runUnifiedOptimizedKvSimulation(
    matchedPrompt,
    'evict',
    'kl',
    'max',
    effectiveHorizon,
    FRAC * 100,
    SINK,
    activeModel,
    1.0,
    { unguardedBoundaryBug: false }
  );

  let liveVerdict: SanityVerdictLabel | 'verified' = 'verified';
  let liveMetricLabel = 'Verdict / Signal';
  let liveMetricValue = 'OK';

  if (spec.group === 'F3' || spec.group === 'A3') {
    const scores = guardedEvict.scoresByMethod['idea6_oracle_evict'];
    const verdict = computeSanityVerdictFromScores(scores, SINK, FRAC, spec.seed, 0.05, 3);
    const pTopHolm = verdict.pTopGtRandomHolm ?? verdict.pTopGtRandom;
    const pRandHolm = verdict.pRandomGtBottomHolm ?? verdict.pRandomGtBottom;
    liveVerdict = verdict.label;
    liveMetricLabel = 'Wilcoxon Holm p / Top vs Rand';
    liveMetricValue = `p_tr=${pTopHolm.toFixed(4)} p_rb=${pRandHolm.toFixed(4)} | ${(verdict.meanTop ?? 0).toFixed(3)} vs ${(verdict.meanRandom ?? 0).toFixed(3)}`;
  } else if (spec.group === 'G3' || spec.group === 'B3') {
    const evals = guardedEvict.liveMethodEvaluations.filter(
      (e) => e.methodId !== 'full_kv' && !e.methodId.startsWith('idea6') && e.hasScores !== false
    );
    const best = [...evals].sort((a, b) => b.spearmanRho - a.spearmanRho)[0];
    const invertedCount = evals.filter((e) => e.spearmanRho < -0.15).length;
    liveVerdict = invertedCount === 0 ? 'verified' : 'inverted';
    liveMetricLabel = 'Top Guarded ρ / Inverted (scored)';
    liveMetricValue = `${best?.methodId ?? 'lukv'} (ρ=${best?.spearmanRho.toFixed(3) ?? '0.000'}) | ${invertedCount}/${evals.length} inv`;
  } else if (spec.group === 'C3') {
    const guardedRemove = runUnifiedOptimizedKvSimulation(
      matchedPrompt,
      'remove',
      'kl',
      'max',
      effectiveHorizon,
      FRAC * 100,
      SINK,
      activeModel,
      1.0,
      { unguardedBoundaryBug: false }
    );
    const evScores = guardedEvict.scoresByMethod['idea6_oracle_evict'].slice(SINK);
    const rmScores = guardedRemove.scoresByMethod['idea6_oracle_remove'].slice(SINK);
    const rho = computeSpearmanRankCorrelation(evScores, rmScores);
    const tau = computeKendallTau(evScores, rmScores);
    liveVerdict = rho > 0.7 ? 'strong' : 'weak';
    liveMetricLabel = 'evict↔remove ρ / τ';
    liveMetricValue = `ρ=${rho.toFixed(3)}, τ=${tau.toFixed(3)}`;
  } else if (spec.group === 'D3') {
    const altPrompt: PromptSample = {
      ...matchedPrompt,
      fixedContinuation: `${matchedPrompt.fixedContinuation} Therefore verified under alternate continuation decoding.`,
    };
    const altRun = runUnifiedOptimizedKvSimulation(
      altPrompt,
      'evict',
      'kl',
      'max',
      effectiveHorizon,
      FRAC * 100,
      SINK,
      activeModel,
      1.0
    );
    const rhoStab = computeSpearmanRankCorrelation(
      guardedEvict.scoresByMethod['idea6_oracle_evict'].slice(SINK),
      altRun.scoresByMethod['idea6_oracle_evict'].slice(SINK)
    );
    liveVerdict = rhoStab > 0.85 ? 'strong' : 'weak';
    liveMetricLabel = 'Continuation ρ / Telemetry';
    liveMetricValue = `ρ=${rhoStab.toFixed(3)} | ptr_cur=${guardedEvict.simulation.cacheTelemetry?.decodeEndPtrPos ?? '-'}`;
  } else if (spec.group === 'E3') {
    const x2 = computeX2Disentanglement(guardedEvict.simulation.tokens);
    const evScores = guardedEvict.scoresByMethod['idea6_oracle_evict'].slice(SINK);
    const recScores = guardedEvict.scoresByMethod['last_k'].slice(SINK);
    const shapleyProxy = computeSpearmanRankCorrelation(evScores, recScores);
    liveVerdict = x2.contentMattersOnPrompt ? 'strong' : 'weak';
    liveMetricLabel = 'X2 R²_pos vs R²_joint';
    liveMetricValue = `r2_pos=${x2.r2PosOnly.toFixed(3)} vs both=${x2.r2Joint.toFixed(3)} | rec=${Math.abs(shapleyProxy).toFixed(3)}`;
  }

  return {
    spec,
    liveVerdict,
    liveMetricLabel,
    liveMetricValue,
    rulesCompliant: guardedEvict.simulation.m_eff >= 4,
    runtimeMs: Math.max(1, Math.round(performance.now() - t0)),
  };
}

/**
 * Batch-runs all 30 experiments cleanly over Raschka's OptimizedMultiHeadKVCache.
 */
export function runAllThirtyExperimentsLive(
  activeModel: HFModelConfig,
  customPrompt?: PromptSample
): LiveExperimentExecution[] {
  return THIRTY_EXPERIMENTS_REGISTRY.map((spec) =>
    runSingleExperimentOnOptimizedCache(spec, activeModel, customPrompt)
  );
}
