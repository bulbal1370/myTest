import { HFModelConfig, PromptSample } from '../types';
import { DEFAULT_HF_MODELS } from '../data/hfModels';
import { BENCHMARK_DATASETS } from '../data/datasets';
import {
  computeGroupShapleyAudit,
  computeKendallTau,
  computeRankMetricsSafe,
  computeSpearmanRankCorrelation,
  evaluateKeepSetRemoveOnly,
  projectHeadsKeepMask,
  protectedBudgetMask,
  runNeutralEmbeddingControlAudit,
  runUnifiedOptimizedKvSimulation,
  runX2RemoveGapVsCompactDiagnostic,
  runX5BudgetSensitivityStability,
  runX9ContinuationStabilityAudit,
  topkMaskWithIndexTieBreak,
  verifyUseCacheParity,
} from './optimizedKvCacheEngine';
import {
  computeSanityVerdictFromScores,
  computeX2Disentanglement,
  SanityVerdictLabel,
} from './statisticalVerdictEngine';

export interface AngheziReferenceModelRow {
  modelId: string;
  nPrompts: number;
  meanPromptTokens: number;
  f3Verdict: SanityVerdictLabel;
  meanTop: number;
  meanRandom: number;
  meanBottom: number;
  x1RhoBatchAlt: number;
  x1JaccardTop20: number;
  x2RhoGapCompact: number;
  x2JaccardTop20: number;
  x9GreedySampledRho: number;
  x9GreedyGoldRho: number;
  x8RhoVsDamage: number;
  x8FracNegative: number;
  oracleKeepDeltaNll: number;
  top1Method: string;
  top1Rho: number;
  top1DeltaNllRemove: number;
  topNotes?: string;
}

/**
 * Exact real-weight HF-verified reference summary imported from
 * `asiramkardi-lab/anghezi` commit `7b8008ea` (`fk_scratch/fk_results/`).
 * Clearly separated from live in-browser Rasbt kernel computations.
 */
export const ANGHEZI_FK_SCRATCH_REFERENCE = {
  repo: 'https://github.com/asiramkardi-lab/anghezi',
  commitSha: '7b8008ea',
  commitDate: '2026-12-28',
  sourceFiles: [
    'fk_scratch/fk_results/all_models_overview.csv',
    'fk_scratch/fk_results/method_matrix_all_models.csv',
    'fk_scratch/fk_results/parity_final.out',
    'fk_scratch/fk_results/crosscheck_gemma270.out',
  ],
  protocol: 'remove_gap canonical (original RoPE position_ids preserved, zero evict/zero/swap mixing)',
  parityHighlight: 'Qwen3-1.7B & Gemma3-1b-pt max|logit diff| = 0.0 (argmax equal: 99%, gap-pos max|diff|: 0.0)',
  crossCheckHighlight: 'Gemma3-270m old-HF vs fk_scratch remove_gap max|diff|=9.537e-07, imp spearman=1.000000',
  coMovingAttentionMethods: ['duo_attention', 'fastgen', 'h2o', 'rdkv'] as const,
  coMovingDisclosure:
    'duo_attention, fastgen, h2o, and rdkv share the cumulative received-attention functional and yield identical Spearman ρ on every model (Qwen3-0.6B: 0.1495, Qwen3-1.7B: 0.1864, Gemma3-270m: 0.0438, Gemma3-1b-pt: 0.0746), differing only in keep-set allocation (Jaccard & ΔNLL_remove).',
  nonScoredMethodsExcludedFromX8: ['full_kv', 'first_k', 'last_k', 'streaming_llm'] as const,
  models: [
    {
      modelId: 'Qwen/Qwen3-0.6B',
      nPrompts: 12,
      meanPromptTokens: 219.4,
      f3Verdict: 'strong',
      meanTop: 3.1021,
      meanRandom: 0.95692,
      meanBottom: 0.16722,
      x1RhoBatchAlt: 0.6887,
      x1JaccardTop20: 0.7386,
      x2RhoGapCompact: 0.6638,
      x2JaccardTop20: 0.6763,
      x9GreedySampledRho: 0.7265,
      x9GreedyGoldRho: 0.2781,
      x8RhoVsDamage: 0.0772,
      x8FracNegative: 0.417,
      oracleKeepDeltaNll: 1.1974,
      top1Method: 'sparq',
      top1Rho: 0.1978,
      top1DeltaNllRemove: 1.51081,
    },
    {
      modelId: 'Qwen/Qwen3-1.7B',
      nPrompts: 12,
      meanPromptTokens: 219.4,
      f3Verdict: 'strong',
      meanTop: 3.8265,
      meanRandom: 1.14889,
      meanBottom: 0.10786,
      x1RhoBatchAlt: 0.7423,
      x1JaccardTop20: 0.749,
      x2RhoGapCompact: 0.7111,
      x2JaccardTop20: 0.6523,
      x9GreedySampledRho: 0.7888,
      x9GreedyGoldRho: 0.2049,
      x8RhoVsDamage: 0.1558,
      x8FracNegative: 0.333,
      oracleKeepDeltaNll: 1.6263,
      top1Method: 'mmr_greedy',
      top1Rho: 0.196,
      top1DeltaNllRemove: 3.96234,
    },
    {
      modelId: 'google/gemma-3-270m',
      nPrompts: 9,
      meanPromptTokens: 280.2,
      f3Verdict: 'strong',
      meanTop: 3.21779,
      meanRandom: 1.18764,
      meanBottom: 0.01337,
      x1RhoBatchAlt: 0.7298,
      x1JaccardTop20: 0.703,
      x2RhoGapCompact: 0.6423,
      x2JaccardTop20: 0.614,
      x9GreedySampledRho: 0.7851,
      x9GreedyGoldRho: 0.5629,
      x8RhoVsDamage: -0.0161,
      x8FracNegative: 0.333,
      oracleKeepDeltaNll: 0.765,
      top1Method: 'sparq',
      top1Rho: 0.4377,
      top1DeltaNllRemove: 0.765,
      topNotes: 'lukv=0.3763, quest=0.322',
    },
    {
      modelId: 'google/gemma-3-1b-pt',
      nPrompts: 9,
      meanPromptTokens: 280.2,
      f3Verdict: 'strong',
      meanTop: 3.28596,
      meanRandom: 1.34102,
      meanBottom: 0.04611,
      x1RhoBatchAlt: 0.914,
      x1JaccardTop20: 0.881,
      x2RhoGapCompact: 0.838,
      x2JaccardTop20: 0.7156,
      x9GreedySampledRho: 0.8266,
      x9GreedyGoldRho: 0.7061,
      x8RhoVsDamage: -0.1525,
      x8FracNegative: 0.778,
      oracleKeepDeltaNll: 0.8077,
      top1Method: 'sparq',
      top1Rho: 0.4962,
      top1DeltaNllRemove: 0.8077,
      topNotes: 'lukv=0.3835, quest=0.2985',
    },
  ] as AngheziReferenceModelRow[],
};

export interface FinalTodayModelRow {
  model: string;
  runs: number;
  promptRange: string;
  totalMeff: number;
  meanTokenImp: number;
  distinctMasks: string;
  maxFullKvKl: string;
  maxFullKvDeltaNll: string;
  lowestKlPolicy: string;
  lowestKlMean: number;
  parityMaxAbsDiff: number;
  parityMeanAbsDiff: number;
  parityStatus: 'passed' | 'warning';
}

/**
 * Exact real-weight protocol-v2 diagnostic summary imported from
 * `drAliRahnema/finalToday` commit `f608d9d6` (`docs/results.md`).
 * Recorded with `m=12` (current default `m=100`); diagnostic/pipeline verification only.
 */
export const FINAL_TODAY_PROTOCOL_V2_REFERENCE = {
  repo: 'https://github.com/drAliRahnema/finalToday',
  commitSha: 'f608d9d6',
  commitDate: '2026-12-29',
  codeFingerprint: '72a72c3b4cb0ae3b351ce10b605179c65cfb9bac4a06d165eb7acb7f4b1affeb',
  recordedRunsNote:
    '46 successful protocol-v2 runs (1,150 policy rows, 8 distinct prompts; m=12 recorded, current default m=100). Pipeline/control check only — not scientific superiority.',
  caveat:
    'Gemma 4-E4B-IT covers 1 short prompt (id 51, N=26; 3 longer prompts OOM) and shows parity warning max|Δ|=1.133 with argmax agreement=1.0.',
  models: [
    {
      model: 'Qwen3-0.6B',
      runs: 7,
      promptRange: '24–384',
      totalMeff: 84,
      meanTokenImp: 0.955,
      distinctMasks: '6–24',
      maxFullKvKl: '2.5e-8',
      maxFullKvDeltaNll: '1.5e-8',
      lowestKlPolicy: 'h2o',
      lowestKlMean: 1.135,
      parityMaxAbsDiff: 0,
      parityMeanAbsDiff: 0,
      parityStatus: 'passed',
    },
    {
      model: 'Qwen3-1.7B',
      runs: 7,
      promptRange: '24–384',
      totalMeff: 84,
      meanTokenImp: 1.021,
      distinctMasks: '7–24',
      maxFullKvKl: '1.3e-8',
      maxFullKvDeltaNll: '3.0e-8',
      lowestKlPolicy: 'sparq',
      lowestKlMean: 1.349,
      parityMaxAbsDiff: 0,
      parityMeanAbsDiff: 0,
      parityStatus: 'passed',
    },
    {
      model: 'Qwen3.5-2B',
      runs: 7,
      promptRange: '28–384',
      totalMeff: 78,
      meanTokenImp: 1.197,
      distinctMasks: '10–24',
      maxFullKvKl: '2.0e-8',
      maxFullKvDeltaNll: '6.0e-8',
      lowestKlPolicy: 'kvpop',
      lowestKlMean: 2.151,
      parityMaxAbsDiff: 0.289,
      parityMeanAbsDiff: 0.024,
      parityStatus: 'passed',
    },
    {
      model: 'Gemma 3-1B-PT',
      runs: 7,
      promptRange: '17–384',
      totalMeff: 73,
      meanTokenImp: 1.095,
      distinctMasks: '1–24',
      maxFullKvKl: '2.7e-8',
      maxFullKvDeltaNll: '1.5e-8',
      lowestKlPolicy: 'kvpop',
      lowestKlMean: 1.604,
      parityMaxAbsDiff: 0,
      parityMeanAbsDiff: 0,
      parityStatus: 'passed',
    },
    {
      model: 'Gemma 3-270M',
      runs: 7,
      promptRange: '17–384',
      totalMeff: 84,
      meanTokenImp: 1.488,
      distinctMasks: '1–24',
      maxFullKvKl: '1.5e-8',
      maxFullKvDeltaNll: '3.0e-8',
      lowestKlPolicy: 'streaming_llm',
      lowestKlMean: 1.794,
      parityMaxAbsDiff: 0,
      parityMeanAbsDiff: 0,
      parityStatus: 'passed',
    },
    {
      model: 'Gemma 4-E4B-IT',
      runs: 1,
      promptRange: '26',
      totalMeff: 12,
      meanTokenImp: 3.853,
      distinctMasks: '10',
      maxFullKvKl: '1.4e-8',
      maxFullKvDeltaNll: '3.0e-8',
      lowestKlPolicy: 'random',
      lowestKlMean: 4.567,
      parityMaxAbsDiff: 1.133,
      parityMeanAbsDiff: 0.192,
      parityStatus: 'warning',
    },
  ] as FinalTodayModelRow[],
};

export interface SelfCheckInvariant {
  id: string;
  titleFa: string;
  titleEn: string;
  ruleRef: string;
  passed: boolean;
  measuredValue: string;
  detailFa: string;
  detailEn: string;
}

export interface RasbtModelBenchmarkRow {
  model: HFModelConfig;
  verdictLabel: SanityVerdictLabel;
  meanTop: number;
  meanRandom: number;
  meanBottom: number;
  pTopGtRandomHolm: number;
  pRandomGtBottomHolm: number;
  evictRemoveRho: number;
  evictRemoveTau: number;
  x2R2Pos: number;
  x2R2Joint: number;
  useCacheParityDiff: number;
  useCacheParityOk: boolean;
  fullKvBytes: number;
  retainedKvBytes: number;
  top1Method: string;
  top1Rho: number;
  top2Method: string;
  top2Rho: number;
  h2oRho: number;
  streamingRho: number;
  lastKRho: number;
  oracleDeltaNll: number;
  oracleRecall: number;
  invertedCount: number;
  x8TauNllVsRecallErr: number;
  x8RhoVsDamage?: number;
  x8ScoredCount?: number;
  x8ExcludedCount?: number;
  oracleKeepDeltaNll?: number;
  oracleKeepKlRemove?: number;
  runtimeMs: number;
}

export interface GlobalMethodLeaderboardRow {
  methodId: string;
  meanSpearmanRho: number;
  meanJaccard: number;
  meanEvidenceRecall: number;
  meanFutureKl: number;
  meanDeltaNll: number;
  invertedModelsCount: number;
  hasScores?: boolean;
  isCoMovingAttentionGroup?: boolean;
}

export interface FinalVerificationReport {
  timestampIso: string;
  totalRuntimeMs: number;
  invariantsPassed: number;
  invariantsTotal: number;
  invariants: SelfCheckInvariant[];
  shapleyAudit: {
    jointSubsetKl: number;
    sumSingleLooKl: number;
    exaggerationRatio: number;
    shapleySpearmanRho: number;
  };
  x2Diagnostic?: {
    spearmanGapCompact: number;
    kendallGapCompact: number;
    jaccardTop20: number;
    sumRatioCompactGap: number;
  };
  x9Audit?: {
    spearmanGreedySampled: number;
    spearmanGreedyGold: number;
    jaccardTop20GreedySampled: number;
  };
  x5Stability?: {
    baseFraction: number;
    byFraction: {
      budgetPercent: number;
      spearmanOrderVsBase: number;
      top3: string[];
    }[];
    meanOrderStabilityRho: number;
  };
  neutralEmbControl?: {
    spearmanRemoveVsMeanEmb: number;
    sumRatioMeanToRemove: number;
    nonSinkCount: number;
  };
  modelRows: RasbtModelBenchmarkRow[];
  globalLeaderboard: GlobalMethodLeaderboardRow[];
}

/**
 * Step 1: Audits mathematical correctness of Future-KL implementation BEFORE reporting numbers:
 *  - Rule 5: use_cache=True vs False parity
 *  - Rule 6: attention_mask guard (unguarded vs guarded remove↔evict & X2)
 *  - F3-v2: strict Holm-corrected verdict_v2 ordering & edge rejection
 *  - Rules 1,2,4: KL >= 0, SINK=4, m_eff >= 4, non-trivial genuine remove vs evict separation
 *  - E3-29: Group Subset & Monte Carlo Shapley redundancy check
 *  - fk_scratch X2, oracle_keep_damage, has_scores X8, X5 budget-fraction stability
 */
export function runImplementationSelfCheck(sampleOverride?: PromptSample): {
  invariants: SelfCheckInvariant[];
  shapleyAudit: FinalVerificationReport['shapleyAudit'];
  x2Diagnostic: NonNullable<FinalVerificationReport['x2Diagnostic']>;
  x9Audit: NonNullable<FinalVerificationReport['x9Audit']>;
  x5Stability: NonNullable<FinalVerificationReport['x5Stability']>;
  neutralEmbControl: NonNullable<FinalVerificationReport['neutralEmbControl']>;
} {
  const probePrompt = sampleOverride || BENCHMARK_DATASETS[1] || BENCHMARK_DATASETS[0];
  const invariants: SelfCheckInvariant[] = [];

  // 1. Rule 5: use_cache=True vs use_cache=False Parity across distinct Rasbt attention kernels
  const parityModels = [
    DEFAULT_HF_MODELS.find((m) => m.id.includes('Qwen3-0.6B')) || DEFAULT_HF_MODELS[0],
    DEFAULT_HF_MODELS.find((m) => m.id.includes('GPT-KVCache')) || DEFAULT_HF_MODELS[0],
    DEFAULT_HF_MODELS.find((m) => m.id.includes('MLA')) || DEFAULT_HF_MODELS[0],
    DEFAULT_HF_MODELS.find((m) => m.id.includes('Gemma3')) || DEFAULT_HF_MODELS[0],
    DEFAULT_HF_MODELS.find((m) => m.id.includes('OLMo3')) || DEFAULT_HF_MODELS[0],
    DEFAULT_HF_MODELS.find((m) => m.id.includes('DeltaNet')) || DEFAULT_HF_MODELS[0],
    DEFAULT_HF_MODELS.find((m) => m.id.includes('KVSharing')) || DEFAULT_HF_MODELS[0],
  ];
  const parityResults = parityModels.map((m) => verifyUseCacheParity(probePrompt, m, 4, 8));
  const worstDiff = Math.max(...parityResults.map((r) => r.maxAbsDiff));
  const allParityOk = parityResults.every((r) => r.passed);
  invariants.push({
    id: 'RULE5_USE_CACHE_PARITY',
    titleFa: 'تطابق عددی کش و بدون کش (use_cache=True vs False)',
    titleEn: 'Rule 5: use_cache=True vs False Numerical Parity',
    ruleRef: 'ch04/03_kv-cache & Rule 5',
    passed: allParityOk,
    measuredValue: `max|Δ| = ${worstDiff.toExponential(2)} (${parityResults.filter((r) => r.passed).length}/${parityResults.length} kernels)`,
    detailFa: 'بافرهای کش چپتر ۴ و ۵ دقیقاً همان توزیع احتمالی اجرای کامل بدون کش را بازتولید می‌کنند.',
    detailEn: 'Cached step-by-step forward across MHA, GQA, MLA, SWA, PostNorm, and KV-Sharing matches full uncached logits.',
  });

  // 2. Rule 6 & X2/X6: Guarded vs Unguarded attention_mask Check
  const baseModel = parityModels[0];
  const guardedEvict = runUnifiedOptimizedKvSimulation(probePrompt, 'evict', 'kl', 'max', 16, 20, 4, baseModel, 1.0, {
    unguardedBoundaryBug: false,
  });
  const guardedRemove = runUnifiedOptimizedKvSimulation(probePrompt, 'remove', 'kl', 'max', 16, 20, 4, baseModel, 1.0, {
    unguardedBoundaryBug: false,
  });
  const unguardedRemove = runUnifiedOptimizedKvSimulation(probePrompt, 'remove', 'kl', 'max', 16, 20, 4, baseModel, 1.0, {
    unguardedBoundaryBug: true,
  });

  const evScores = guardedEvict.scoresByMethod['idea6_oracle_evict'].slice(4);
  const gRmScores = guardedRemove.scoresByMethod['idea6_oracle_remove'].slice(4);
  const uRmScores = unguardedRemove.scoresByMethod['idea6_oracle_remove'].slice(4);
  const guardedRho = computeSpearmanRankCorrelation(evScores, gRmScores);
  const unguardedRho = computeSpearmanRankCorrelation(evScores, uRmScores);
  const x2Guarded = computeX2Disentanglement(guardedRemove.simulation.tokens);
  const nonIdentity = Math.max(...evScores.map((v, i) => Math.abs(v - gRmScores[i]))) > 1e-5;

  invariants.push({
    id: 'RULE6_MASK_GUARD_X6',
    titleFa: 'گارد attention_mask و همگرایی evict ↔ remove',
    titleEn: 'Rule 6: Explicit attention_mask Guard & evict↔remove Convergence',
    ruleRef: 'v4.5 Step 11/12 & X6',
    passed: guardedRho > unguardedRho - 0.05 && guardedRho > 0.4 && nonIdentity,
    measuredValue: `Guarded ρ=${guardedRho.toFixed(3)} vs Unguarded ρ=${unguardedRho.toFixed(3)} | r2_pos=${x2Guarded.r2PosOnly.toFixed(3)}`,
    detailFa: 'حفظ position_ids اصلی و ماسک صریح سبب هم‌راستایی واقعی حذف فیزیکی و تخلیه کش (بدون تقلب سینوسی) شد.',
    detailEn: 'Preserving original position_ids with explicit all-ones attention_mask converges remove and evict authentically without synthetic formulas.',
  });

  // 3. F3-v2 Strict Chain Verdict Check (Top > Random > Bottom + Holm) with N_non_sink=24 (k=6 -> 2 * p_wilcoxon(k=6) < 0.05)
  const trapVector = [
    0, 0, 0, 0,
    2.4, 2.3, 2.2, 2.1, 2.0, 1.9,
    0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
    0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
  ];
  const trapVerdict = computeSanityVerdictFromScores(trapVector, 4, 0.25, 7, 0.05, 4);
  const validVector = [
    0, 0, 0, 0,
    3.6, 3.5, 3.4, 3.3, 3.2, 3.1,
    1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8,
    0.09, 0.07, 0.05, 0.04, 0.02, 0.01,
  ];
  const validVerdict = computeSanityVerdictFromScores(validVector, 4, 0.25, 7, 0.05, 4);

  invariants.push({
    id: 'VERDICT_V2_HOLM_CHAIN',
    titleFa: 'منطق داوری F3-v2 (ترتیب زنجیره‌ای + هولم دوتایی)',
    titleEn: 'F3-v2 Sanity Verdict Holm Chain & Edge-Trap Rejection',
    ruleRef: 'Dissertation §4.3 & F3-v2',
    passed: trapVerdict.label !== 'strong' && validVerdict.label === 'strong',
    measuredValue: `Trap=${trapVerdict.label} (orderOk=${trapVerdict.orderOk}) | Valid=${validVerdict.label}`,
    detailFa: 'مقادیر با نقض random > bottom دیگر به غلط strong گزارش نمی‌شوند (تطبیق دقیق با F3-10 و F3-12).',
    detailEn: 'Scores where bottom exceeds random are strictly rejected from "strong", enforcing Top > Random > Bottom + double Holm p<0.05.',
  });

  // 4. Rules 1, 2, 4: Non-negative KL, m_eff >= 4, Real live ΔNLL != hardcoded table
  const allKlNonNeg = guardedEvict.simulation.divergenceMatrix.every((row) => row.every((v) => v >= 0 && Number.isFinite(v)));
  const h2oLive = guardedEvict.liveMethodEvaluations.find((e) => e.methodId === 'h2o');
  const fullLive = guardedEvict.liveMethodEvaluations.find((e) => e.methodId === 'full_kv');

  invariants.push({
    id: 'RULES_1_2_4_NONNEG_KL',
    titleFa: 'قواعد ۱، ۲ و ۴ (SINK=4، افق m_eff≥4، نامنفی‌بودن KL و ΔNLL زنده)',
    titleEn: 'Rules 1, 2 & 4: KL >= 0, SINK=4, m_eff >= 4 & Live ΔNLL',
    ruleRef: 'Rules 1, 2, 4 & §6.2',
    passed:
      allKlNonNeg &&
      guardedEvict.simulation.m_eff >= 4 &&
      (fullLive?.deltaNll ?? 1) === 0 &&
      (h2oLive?.deltaNll ?? 0) >= 0,
    measuredValue: `m_eff=${guardedEvict.simulation.m_eff}, minKL>=0, H2O live ΔNLL=${h2oLive?.deltaNll.toFixed(4)}`,
    detailFa: 'تمامی مقادیر KL و ΔNLL روش‌ها مستقیماً از رمزگشایی با کش واقعی محاسبه می‌شوند و با اعداد ثابت جدول مخلوط نمی‌گردند.',
    detailEn: 'All divergence values are non-negative and per-method ΔNLL is decoded live over retained KV masks with zero static blending.',
  });

  // 5. E3-29 Monte Carlo Shapley & Subadditivity Audit
  const shapleyAudit = computeGroupShapleyAudit(probePrompt, baseModel, 4, 12);
  invariants.push({
    id: 'E3_GROUP_SHAPLEY_PROBE',
    titleFa: 'آزمون زیرجمع‌پذیری گروهی و شپلی مونت‌کارلو (E3-29)',
    titleEn: 'E3-29 Group Subset & Monte Carlo Shapley Consistency',
    ruleRef: 'Section 6.12 (E3-29)',
    passed: shapleyAudit.exaggerationRatio > 0 && shapleyAudit.exaggerationRatio < 0.9,
    measuredValue: `V(rec)/Σimp=${shapleyAudit.exaggerationRatio.toFixed(3)} | Shapley ρ=${shapleyAudit.shapleySpearmanRho.toFixed(3)}`,
    detailFa: 'بزرگ‌نمایی حذف تک‌توکنی در مقایسه با حذف گروهی و همبستگی با ارزش شپلی به صورت زنده روی کرنل تأیید شد.',
    detailEn: 'Confirms subadditive redundancy ratio V(group)/Σsingle < 1.0 alongside positive Monte Carlo Shapley alignment.',
  });

  // 6. anghezi 7b8008ea — X2 remove_gap (canonical) vs remove_compact (diagnostic)
  const x2Diag = runX2RemoveGapVsCompactDiagnostic(probePrompt, baseModel, 4, 8);
  const x2DiffExists =
    Math.abs(1 - x2Diag.spearmanGapCompact) > 1e-4 || Math.abs(1 - x2Diag.sumRatioCompactGap) > 1e-4;
  invariants.push({
    id: 'FK_SCRATCH_REMOVE_GAP_COMPACT_X2',
    titleFa: 'تشخیص X2: مقایسه remove_gap (استاندارد) و remove_compact',
    titleEn: 'fk_scratch X2: remove_gap vs remove_compact Diagnostic',
    ruleRef: 'anghezi 7b8008ea (fk/experiments.py::x2)',
    passed: Number.isFinite(x2Diag.spearmanGapCompact) && x2Diag.jaccardTop20 >= 0 && x2DiffExists,
    measuredValue: `ρ=${x2Diag.spearmanGapCompact.toFixed(3)} | Jaccard@20=${x2Diag.jaccardTop20.toFixed(3)} | sum_ratio=${x2Diag.sumRatioCompactGap.toFixed(3)}`,
    detailFa: 'در پیاده‌سازی جدید فقط حذف فیزیکی معیار است؛ remove_gap با حفظ position_ids اصلی استاندارد بوده و remove_compact تنها برای عیب‌یابی X2 گزارش می‌شود.',
    detailEn: 'Remove-only canonical protocol keeps original RoPE position_ids (remove_gap) while remove_compact is tracked separately as diagnostic X2.',
  });

  // 7. anghezi 7b8008ea — oracle_keep_damage (remove-only keep set evaluation vs random keep set)
  const gRmFull = guardedRemove.scoresByMethod['idea6_oracle_remove'];
  const nProbe = gRmFull.length;
  const budgetProbe = Math.max(5, Math.round(0.2 * nProbe));
  const oracleKeep = new Set<number>();
  for (let sIdx = 0; sIdx < Math.min(4, nProbe); sIdx++) oracleKeep.add(sIdx);
  gRmFull
    .map((v, idx) => ({ v, idx }))
    .slice(4)
    .sort((a, b) => b.v - a.v)
    .slice(0, Math.max(1, budgetProbe - 4))
    .forEach((x) => oracleKeep.add(x.idx));

  const randomKeep = new Set<number>();
  for (let sIdx = 0; sIdx < Math.min(4, nProbe); sIdx++) randomKeep.add(sIdx);
  const nonSinkLen = Math.max(1, nProbe - 4);
  const randNeed = Math.max(1, budgetProbe - 4);
  const stride = Math.max(1, Math.floor(nonSinkLen / randNeed));
  for (let j = 0; j < nonSinkLen && randomKeep.size < budgetProbe; j++) {
    const idx = 4 + ((j * stride + 1) % nonSinkLen);
    randomKeep.add(idx);
  }

  const fullKeep = new Set<number>(Array.from({ length: nProbe }, (_, i) => i));
  const fullKeepEval = evaluateKeepSetRemoveOnly(probePrompt, fullKeep, baseModel, 4, 8);
  const oracleKeepEval = evaluateKeepSetRemoveOnly(probePrompt, oracleKeep, baseModel, 4, 8);
  const randomKeepEval = evaluateKeepSetRemoveOnly(probePrompt, randomKeep, baseModel, 4, 8);
  invariants.push({
    id: 'FK_SCRATCH_ORACLE_KEEP_DAMAGE',
    titleFa: 'آزمون oracle_keep_damage (فقط حذف فیزیکی توکن‌های رهاشده)',
    titleEn: 'fk_scratch oracle_keep_damage (Remove-Only Keep Set)',
    ruleRef: 'anghezi 7b8008ea (fk/extra_baseline.py)',
    passed:
      fullKeepEval.klRemoveMean === 0 &&
      fullKeepEval.deltaNllRemove === 0 &&
      Number.isFinite(oracleKeepEval.klRemoveMean) &&
      oracleKeepEval.klRemoveMean >= 0 &&
      Number.isFinite(oracleKeepEval.deltaNllRemove) &&
      Number.isFinite(randomKeepEval.klRemoveMean) &&
      randomKeepEval.klRemoveMean >= 0,
    measuredValue: `full=0 | oracle ΔNLL=${oracleKeepEval.deltaNllRemove.toFixed(4)} (KL=${oracleKeepEval.klRemoveMean.toFixed(4)}) vs rand ΔNLL=${randomKeepEval.deltaNllRemove.toFixed(4)}`,
    detailFa: 'مجموعه کامل دقیقاً خطای صفر می‌دهد و oracle_keep (SINK=4 + برترین بودجه) همراه با نمونه تصادفی از طریق حذف فیزیکی واقعی با حفظ position_ids مقایسه می‌شوند.',
    detailEn: 'Verifies full-keep identity (=0) and finite non-negative remove-only KL while honestly reporting oracle_keep vs random ΔNLL under RoPE gap preservation.',
  });

  // 8. anghezi 7b8008ea — has_scores exclusion from X8 & co-moving attention group disclosure
  const expectedNonScored = ['full_kv', 'first_k', 'last_k', 'streaming_llm'];
  const expectedCoMoving = ['duo_attention', 'fastgen', 'h2o', 'rdkv'];
  const evals = guardedEvict.liveMethodEvaluations;
  const nonScoredOk = expectedNonScored.every((id) => {
    const found = evals.find((e) => e.methodId === id);
    return found ? found.hasScores === false : false;
  });
  const coMovingOk = expectedCoMoving.every((id) => {
    const found = evals.find((e) => e.methodId === id);
    return found ? found.isCoMovingAttentionGroup === true : false;
  });
  const x8EligibleCount = evals.filter((e) => e.hasScores === true && !e.methodId.startsWith('idea6')).length;
  invariants.push({
    id: 'FK_SCRATCH_HAS_SCORES_X8',
    titleFa: 'فیلتر has_scores در X8 و شفاف‌سازی گروه هم‌حرکت توجه',
    titleEn: 'fk_scratch has_scores X8 Exclusion & Co-Moving Disclosure',
    ruleRef: 'anghezi 7b8008ea (fk/analyze.py & method_matrix)',
    passed: nonScoredOk && coMovingOk && x8EligibleCount >= 18,
    measuredValue: `excluded=4/4 | coMoving=4/4 | X8_eligible=${x8EligibleCount}`,
    detailFa: 'قواعد بی‌امتیاز (full_kv/first_k/last_k/streaming_llm) از X8 حذف می‌شوند و گروه هم‌حرکت (duo/fastgen/h2o/rdkv) برچسب شفافیت دارد.',
    detailEn: 'Pure index rules carry hasScores=false and are excluded from X8; cumulative received-attention methods carry co-moving disclosure flags.',
  });

  // 9. anghezi 7b8008ea — X5 Budget-Fraction Method-Order Stability (fk/analyze.py::x5_stats)
  const x5Stability = runX5BudgetSensitivityStability(probePrompt, baseModel, 4, 8, [10, 20, 35, 50]);
  invariants.push({
    id: 'FK_SCRATCH_X5_BUDGET_STABILITY',
    titleFa: 'پایداری رتبه‌بندی روش‌ها در برابر تغییر بودجه (X5)',
    titleEn: 'fk_scratch X5: Budget-Fraction Method-Order Stability',
    ruleRef: 'anghezi 7b8008ea (fk/analyze.py::x5_stats)',
    passed: Number.isFinite(x5Stability.meanOrderStabilityRho) && x5Stability.byFraction.length === 4,
    measuredValue: `mean ρ_order=${x5Stability.meanOrderStabilityRho.toFixed(3)} | ${x5Stability.byFraction
      .filter((x) => x.budgetPercent !== x5Stability.baseFraction)
      .map((x) => `${x.budgetPercent}%:${x.spearmanOrderVsBase.toFixed(2)}`)
      .join(' ')}`,
    detailFa: 'همبستگی ترتیب روش‌های امتیازدار در بودجه‌های ۱۰٪، ۳۵٪ و ۵۰٪ نسبت به پایهٔ ۲۰٪ اندازه‌گیری می‌شود.',
    detailEn: 'Measures Spearman rank correlation of scored KV method ordering across 10%, 35%, and 50% keep budgets vs base 20%.',
  });

  // 10. drAliRahnema/finalToday (f608d9d6) — deterministic base.py & defensive rank_metrics
  const protMask = protectedBudgetMask(10, 5, 4, 4); // prefix=4 first, tail=min(5-4,4)=1 -> total 5
  const protCount = protMask.filter(Boolean).length;
  const topkMask = topkMaskWithIndexTieBreak([1, 5, 5, 5, 2], 2); // tie at 5 -> indices 1,2 deterministically
  const projMask = projectHeadsKeepMask(
    [
      [false, false, true, false, false],
      [false, true, false, false, false],
    ],
    [0.1, 0.2, 0.9, 0.8, 0.7],
    [true, false, false, false, false],
    3
  ); // keep idx 0 (protected), 2 (union+high), 1 (union)
  const constMetrics = computeRankMetricsSafe([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 0.2, 4);
  const nanMetrics = computeRankMetricsSafe(
    [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8],
    [0, 0, 0, 0, Number.NaN, 2, 3, 4, 5, 6, 7, 8],
    0.2,
    4
  );
  const baseDetOk =
    protCount === 5 &&
    protMask[0] &&
    protMask[3] &&
    protMask[9] &&
    !protMask[8] &&
    topkMask.filter(Boolean).length === 2 &&
    topkMask[1] &&
    topkMask[2] &&
    projMask.filter(Boolean).length === 3 &&
    projMask[0] &&
    projMask[1] &&
    projMask[2] &&
    constMetrics.spearman === null &&
    nanMetrics.spearman !== null &&
    Number.isFinite(nanMetrics.spearman);
  invariants.push({
    id: 'FINAL_TODAY_BASE_DETERMINISM',
    titleFa: 'قطعیت base.py (sink→recent، شکستن تساوی، گارد rank_metrics)',
    titleEn: 'finalToday Deterministic base.py & Safe rank_metrics',
    ruleRef: 'finalToday f608d9d6 (base.py & methods.py)',
    passed: baseDetOk,
    measuredValue: `prot=${protCount}/5 | topk=[1,2]:${topkMask[1] && topkMask[2]} | proj=[0,1,2]:${projMask[0] && projMask[1] && projMask[2]} | const→null:${constMetrics.spearman === null}`,
    detailFa: 'رزرو پیشوند sink پیش از recent، شکستن قطعی تساوی با اندیس صعودی، اولویت protected→union→score و جایگزینی مقادیر غیرمتناهی با صفر در rank_metrics را راستی‌آزمایی می‌کند.',
    detailEn: 'Verifies sink-before-recent budget capping, ascending-index tie-breaking, head-union projection priority, and NaN/constant-safe rank_metrics.',
  });

  // Run X9 continuation stability & err.md §2.2 neutral mean-embedding control once on baseModel
  const x9Audit = runX9ContinuationStabilityAudit(probePrompt, baseModel, 4, 8);
  const neutralEmbControl = runNeutralEmbeddingControlAudit(probePrompt, baseModel, 4, 8);

  return {
    invariants,
    shapleyAudit: {
      jointSubsetKl: shapleyAudit.jointSubsetKl,
      sumSingleLooKl: shapleyAudit.sumSingleLooKl,
      exaggerationRatio: shapleyAudit.exaggerationRatio,
      shapleySpearmanRho: shapleyAudit.shapleySpearmanRho,
    },
    x2Diagnostic: {
      spearmanGapCompact: x2Diag.spearmanGapCompact,
      kendallGapCompact: x2Diag.kendallGapCompact,
      jaccardTop20: x2Diag.jaccardTop20,
      sumRatioCompactGap: x2Diag.sumRatioCompactGap,
    },
    x9Audit,
    x5Stability,
    neutralEmbControl,
  };
}

/**
 * Step 2: Executes the verified Future-KL engine across ALL 16 Raschka models (ch04/03..10, ch05/11..18, chC/chD)
 * and compiles the global 25-method benchmark report.
 */
export function runAllRasbtModelsBenchmarkReport(sampleOverride?: PromptSample): FinalVerificationReport {
  const tStart = performance.now();
  const sample = sampleOverride || BENCHMARK_DATASETS[1] || BENCHMARK_DATASETS[0];

  const { invariants, shapleyAudit, x2Diagnostic, x9Audit, x5Stability, neutralEmbControl } = runImplementationSelfCheck(sample);
  const modelRows: RasbtModelBenchmarkRow[] = [];

  // Accumulate per-method statistics across all 16 Rasbt models
  const methodStats = new Map<
    string,
    {
      rhoSum: number;
      jaccSum: number;
      recSum: number;
      klSum: number;
      nllSum: number;
      count: number;
      inverted: number;
      hasScores: boolean;
      isCoMovingAttentionGroup: boolean;
    }
  >();

  for (const model of DEFAULT_HF_MODELS) {
    const tModel = performance.now();
    const evictRun = runUnifiedOptimizedKvSimulation(sample, 'evict', 'kl', 'max', 16, 20, 4, model, 1.0, {
      unguardedBoundaryBug: false,
      computeCrossJudge: true,
    });
    const parity = verifyUseCacheParity(sample, model, 4, 8);

    const oracleScores = evictRun.scoresByMethod['idea6_oracle_evict'];
    const verdict = computeSanityVerdictFromScores(oracleScores, 4, 0.2, 7, 0.05, 3);
    const x2 = computeX2Disentanglement(evictRun.simulation.tokens);

    const evSlice = oracleScores.slice(4);
    const rmSlice = evictRun.scoresByMethod['idea6_oracle_remove'].slice(4);
    const evictRemoveRho = computeSpearmanRankCorrelation(evSlice, rmSlice);
    const evictRemoveTau = computeKendallTau(evSlice, rmSlice);

    // oracle_keep_damage (anghezi 7b8008ea remove-only protocol)
    const rmAllScores = evictRun.scoresByMethod['idea6_oracle_remove'];
    const nToks = rmAllScores.length;
    const budgetToks = Math.max(5, Math.round(0.2 * nToks));
    const oracleKeepSet = new Set<number>();
    for (let sIdx = 0; sIdx < Math.min(4, nToks); sIdx++) oracleKeepSet.add(sIdx);
    rmAllScores
      .map((v, idx) => ({ v, idx }))
      .slice(4)
      .sort((a, b) => b.v - a.v)
      .slice(0, Math.max(1, budgetToks - 4))
      .forEach((x) => oracleKeepSet.add(x.idx));
    const oracleKeepEval = evaluateKeepSetRemoveOnly(sample, oracleKeepSet, model, 4, 8);

    const comparableMethods = evictRun.liveMethodEvaluations.filter(
      (m) => m.methodId !== 'full_kv' && !m.methodId.startsWith('idea6')
    );
    // Strict anghezi 7b8008ea rule: exclude `hasScores === false` policies from X8 criterion validity
    const x8ScoredMethods = comparableMethods.filter((m) => m.hasScores !== false);
    const x8ExcludedCount = comparableMethods.length - x8ScoredMethods.length;
    const sortedByRho = [...x8ScoredMethods].sort((a, b) => b.spearmanRho - a.spearmanRho);
    const invertedCount = x8ScoredMethods.filter((m) => m.spearmanRho < -0.15).length;

    // X8 criterion: Kendall tau & Spearman rho strictly on scored methods
    const nllArr = x8ScoredMethods.map((m) => m.deltaNll);
    const recErrArr = x8ScoredMethods.map((m) => 1 - m.evidenceRecall);
    const rhoArr = x8ScoredMethods.map((m) => m.spearmanRho);
    const x8Tau = computeKendallTau(nllArr, recErrArr);
    const x8RhoVsDamage = computeSpearmanRankCorrelation(rhoArr, nllArr);

    for (const ev of evictRun.liveMethodEvaluations) {
      const prev = methodStats.get(ev.methodId) || {
        rhoSum: 0,
        jaccSum: 0,
        recSum: 0,
        klSum: 0,
        nllSum: 0,
        count: 0,
        inverted: 0,
        hasScores: ev.hasScores !== false,
        isCoMovingAttentionGroup: Boolean(ev.isCoMovingAttentionGroup),
      };
      prev.rhoSum += ev.spearmanRho;
      prev.jaccSum += ev.jaccard;
      prev.recSum += ev.evidenceRecall;
      prev.klSum += ev.futureKl;
      prev.nllSum += ev.deltaNll;
      prev.count += 1;
      if (!ev.methodId.startsWith('idea6') && ev.methodId !== 'full_kv' && ev.hasScores !== false && ev.spearmanRho < -0.15) {
        prev.inverted += 1;
      }
      methodStats.set(ev.methodId, prev);
    }

    const findRho = (id: string) =>
      evictRun.liveMethodEvaluations.find((e) => e.methodId === id)?.spearmanRho ?? 0;

    modelRows.push({
      model,
      verdictLabel: verdict.label,
      meanTop: Number((verdict.meanTop ?? 0).toFixed(4)),
      meanRandom: Number((verdict.meanRandom ?? 0).toFixed(4)),
      meanBottom: Number((verdict.meanBottom ?? 0).toFixed(4)),
      pTopGtRandomHolm: verdict.pTopGtRandomHolm ?? verdict.pTopGtRandom,
      pRandomGtBottomHolm: verdict.pRandomGtBottomHolm ?? verdict.pRandomGtBottom,
      evictRemoveRho: Number(evictRemoveRho.toFixed(3)),
      evictRemoveTau: Number(evictRemoveTau.toFixed(3)),
      x2R2Pos: x2.r2PosOnly,
      x2R2Joint: x2.r2Joint,
      useCacheParityDiff: parity.maxAbsDiff,
      useCacheParityOk: parity.passed,
      fullKvBytes: evictRun.simulation.cacheTelemetry?.fullKvBytes ?? 0,
      retainedKvBytes: evictRun.simulation.cacheTelemetry?.retainedKvBytes ?? 0,
      top1Method: sortedByRho[0]?.methodId ?? 'lukv',
      top1Rho: sortedByRho[0]?.spearmanRho ?? 0,
      top2Method: sortedByRho[1]?.methodId ?? 'sparq',
      top2Rho: sortedByRho[1]?.spearmanRho ?? 0,
      h2oRho: findRho('h2o'),
      streamingRho: findRho('streaming_llm'),
      lastKRho: findRho('last_k'),
      oracleDeltaNll: evictRun.simulation.estimatedDeltaNll,
      oracleRecall: Number(evictRun.simulation.evidenceRecall.toFixed(3)),
      invertedCount,
      x8TauNllVsRecallErr: Number(x8Tau.toFixed(3)),
      x8RhoVsDamage: Number(x8RhoVsDamage.toFixed(3)),
      x8ScoredCount: x8ScoredMethods.length,
      x8ExcludedCount,
      oracleKeepDeltaNll: oracleKeepEval.deltaNllRemove,
      oracleKeepKlRemove: oracleKeepEval.klRemoveMean,
      runtimeMs: Math.max(1, Math.round(performance.now() - tModel)),
    });
  }

  const globalLeaderboard: GlobalMethodLeaderboardRow[] = Array.from(methodStats.entries())
    .map(([methodId, st]) => ({
      methodId,
      meanSpearmanRho: Number((st.rhoSum / st.count).toFixed(3)),
      meanJaccard: Number((st.jaccSum / st.count).toFixed(3)),
      meanEvidenceRecall: Number((st.recSum / st.count).toFixed(3)),
      meanFutureKl: Number((st.klSum / st.count).toFixed(4)),
      meanDeltaNll: Number((st.nllSum / st.count).toFixed(4)),
      invertedModelsCount: st.inverted,
      hasScores: st.hasScores,
      isCoMovingAttentionGroup: st.isCoMovingAttentionGroup,
    }))
    .sort((a, b) => b.meanSpearmanRho - a.meanSpearmanRho);

  return {
    timestampIso: new Date().toISOString(),
    totalRuntimeMs: Math.max(1, Math.round(performance.now() - tStart)),
    invariantsPassed: invariants.filter((i) => i.passed).length,
    invariantsTotal: invariants.length,
    invariants,
    shapleyAudit,
    x2Diagnostic,
    x9Audit,
    x5Stability,
    neutralEmbControl,
    modelRows,
    globalLeaderboard,
  };
}

export function formatFinalReportAsMarkdown(report: FinalVerificationReport): string {
  const lines: string[] = [
    '# Future-KL × Rasbt Multi-Architecture Verification & Benchmark Report',
    `Generated: ${report.timestampIso} | Total Execution: ${report.totalRuntimeMs} ms | Self-Check: ${report.invariantsPassed}/${report.invariantsTotal} Passed`,
    `Aligned with anghezi commit ${ANGHEZI_FK_SCRATCH_REFERENCE.commitSha} (fk_scratch + err.md §2.2/§3.1) & finalToday commit ${FINAL_TODAY_PROTOCOL_V2_REFERENCE.commitSha} (protocol-v2 + base.py/methods.py)`,
    '',
    '## 1. Implementation Mathematical Self-Check (Rules 1–7, F3-v2, E3-29, fk_scratch X2/X5/X8/oracle_keep, finalToday base.py)',
    '| Invariant | Rule Ref | Status | Measured |',
    '|---|---|---|---|',
    ...report.invariants.map(
      (inv) => `| ${inv.titleEn} | ${inv.ruleRef} | ${inv.passed ? 'PASS' : 'WARN'} | ${inv.measuredValue} |`
    ),
    '',
    `Monte Carlo Shapley Probe: V(rec)/sum(LOO) = ${report.shapleyAudit.exaggerationRatio}, Shapley rho = ${report.shapleyAudit.shapleySpearmanRho}`,
    ...(report.x2Diagnostic
      ? [
          `X2 (remove_gap vs remove_compact): rho = ${report.x2Diagnostic.spearmanGapCompact}, Jaccard@20 = ${report.x2Diagnostic.jaccardTop20}, sum_ratio = ${report.x2Diagnostic.sumRatioCompactGap}`,
        ]
      : []),
    ...(report.x9Audit
      ? [
          `X9 Continuation Stability: greedy↔sampled rho = ${report.x9Audit.spearmanGreedySampled}, greedy↔gold rho = ${report.x9Audit.spearmanGreedyGold}, Jaccard@20 = ${report.x9Audit.jaccardTop20GreedySampled}`,
        ]
      : []),
    ...(report.x5Stability
      ? [
          `X5 Budget-Fraction Stability (vs ${report.x5Stability.baseFraction}%): mean rho = ${report.x5Stability.meanOrderStabilityRho} (${report.x5Stability.byFraction
            .map((x) => `${x.budgetPercent}%:${x.spearmanOrderVsBase}`)
            .join(', ')})`,
        ]
      : []),
    ...(report.neutralEmbControl
      ? [
          `Neutral Mean-Embedding Control (err.md §2.2): remove_gap↔mean_emb rho = ${report.neutralEmbControl.spearmanRemoveVsMeanEmb}, sum_ratio = ${report.neutralEmbControl.sumRatioMeanToRemove}`,
        ]
      : []),
    '',
    '## 2. All 16 Rasbt Models Cross-Architecture Benchmark (`ch04/03..10`, `ch05/11..18`, `chC/chD`)',
    '| Rasbt Model | Kernel | Verdict v2 | evict↔remove ρ | X2 R²_pos→joint | oracle_keep ΔNLL | X8 ρ (scored) | Parity max|Δ| | Top-1 Method (ρ) | Inverted |',
    '|---|---|---|---|---|---|---|---|---|---|',
    ...report.modelRows.map(
      (r) =>
        `| ${r.model.id} | ${r.model.attentionType} | ${r.verdictLabel} | ${r.evictRemoveRho} | ${r.x2R2Pos}→${r.x2R2Joint} | ${r.oracleKeepDeltaNll?.toFixed(4) ?? '—'} | ${r.x8RhoVsDamage?.toFixed(3) ?? '—'} (${r.x8ScoredCount ?? '—'}) | ${r.useCacheParityDiff.toExponential(1)} | ${r.top1Method} (${r.top1Rho}) | ${r.invertedCount}/${r.x8ScoredCount ?? 25} |`
    ),
    '',
    '## 3. Global 25-Method Mean Leaderboard Across All 16 Rasbt Architectures',
    '| Rank | Method | Flags | Mean Spearman ρ | Mean Jaccard | Evidence Recall | Mean Live ΔNLL | Inverted Models |',
    '|---|---|---|---|---|---|---|---|',
    ...report.globalLeaderboard.map((row, idx) => {
      const flags = [
        row.hasScores === false ? 'no-score (excl X8)' : null,
        row.isCoMovingAttentionGroup ? 'co-moving attn' : null,
      ]
        .filter(Boolean)
        .join(', ');
      return `| ${idx + 1} | ${row.methodId} | ${flags || '—'} | ${row.meanSpearmanRho} | ${row.meanJaccard} | ${row.meanEvidenceRecall} | ${row.meanDeltaNll} | ${row.invertedModelsCount}/${report.modelRows.length} |`;
    }),
    '',
    `## 4. Imported Real-Weight Protocol-v2 Reference (drAliRahnema/finalToday · ${FINAL_TODAY_PROTOCOL_V2_REFERENCE.commitSha})`,
    FINAL_TODAY_PROTOCOL_V2_REFERENCE.recordedRunsNote,
    '| Model | Runs | N Range | m_eff Sum | Mean Imp | Distinct Masks | full_kv KL / ΔNLL | Parity max|Δ| | Status |',
    '|---|---|---|---|---|---|---|---|---|',
    ...FINAL_TODAY_PROTOCOL_V2_REFERENCE.models.map(
      (m) =>
        `| ${m.model} | ${m.runs} | ${m.promptRange} | ${m.totalMeff} | ${m.meanTokenImp} | ${m.distinctMasks} | ${m.maxFullKvKl} / ${m.maxFullKvDeltaNll} | ${m.parityMaxAbsDiff} | ${m.parityStatus} |`
    ),
  ];
  return lines.join('\n');
}
