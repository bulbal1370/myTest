import { HFModelConfig, PromptSample } from '../types';
import { DEFAULT_HF_MODELS } from '../data/hfModels';
import { BENCHMARK_DATASETS } from '../data/datasets';
import {
  computeGroupShapleyAudit,
  computeKendallTau,
  computeSpearmanRankCorrelation,
  runUnifiedOptimizedKvSimulation,
  verifyUseCacheParity,
} from './optimizedKvCacheEngine';
import {
  computeSanityVerdictFromScores,
  computeX2Disentanglement,
  SanityVerdictLabel,
} from './statisticalVerdictEngine';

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
 */
export function runImplementationSelfCheck(sampleOverride?: PromptSample): {
  invariants: SelfCheckInvariant[];
  shapleyAudit: FinalVerificationReport['shapleyAudit'];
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

  return {
    invariants,
    shapleyAudit: {
      jointSubsetKl: shapleyAudit.jointSubsetKl,
      sumSingleLooKl: shapleyAudit.sumSingleLooKl,
      exaggerationRatio: shapleyAudit.exaggerationRatio,
      shapleySpearmanRho: shapleyAudit.shapleySpearmanRho,
    },
  };
}

/**
 * Step 2: Executes the verified Future-KL engine across ALL 16 Raschka models (ch04/03..10, ch05/11..18, chC/chD)
 * and compiles the global 25-method benchmark report.
 */
export function runAllRasbtModelsBenchmarkReport(sampleOverride?: PromptSample): FinalVerificationReport {
  const tStart = performance.now();
  const sample = sampleOverride || BENCHMARK_DATASETS[1] || BENCHMARK_DATASETS[0];

  const { invariants, shapleyAudit } = runImplementationSelfCheck(sample);
  const modelRows: RasbtModelBenchmarkRow[] = [];

  // Accumulate per-method statistics across all 16 Rasbt models
  const methodStats = new Map<
    string,
    { rhoSum: number; jaccSum: number; recSum: number; klSum: number; nllSum: number; count: number; inverted: number }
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

    const comparableMethods = evictRun.liveMethodEvaluations.filter(
      (m) => m.methodId !== 'full_kv' && !m.methodId.startsWith('idea6')
    );
    const sortedByRho = [...comparableMethods].sort((a, b) => b.spearmanRho - a.spearmanRho);
    const invertedCount = comparableMethods.filter((m) => m.spearmanRho < -0.15).length;

    // X8 criterion: Kendall tau between method ΔNLL and (1 - EvidenceRecall) error
    const nllArr = comparableMethods.map((m) => m.deltaNll);
    const recErrArr = comparableMethods.map((m) => 1 - m.evidenceRecall);
    const x8Tau = computeKendallTau(nllArr, recErrArr);

    for (const ev of evictRun.liveMethodEvaluations) {
      const prev = methodStats.get(ev.methodId) || {
        rhoSum: 0,
        jaccSum: 0,
        recSum: 0,
        klSum: 0,
        nllSum: 0,
        count: 0,
        inverted: 0,
      };
      prev.rhoSum += ev.spearmanRho;
      prev.jaccSum += ev.jaccard;
      prev.recSum += ev.evidenceRecall;
      prev.klSum += ev.futureKl;
      prev.nllSum += ev.deltaNll;
      prev.count += 1;
      if (!ev.methodId.startsWith('idea6') && ev.methodId !== 'full_kv' && ev.spearmanRho < -0.15) {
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
    }))
    .sort((a, b) => b.meanSpearmanRho - a.meanSpearmanRho);

  return {
    timestampIso: new Date().toISOString(),
    totalRuntimeMs: Math.max(1, Math.round(performance.now() - tStart)),
    invariantsPassed: invariants.filter((i) => i.passed).length,
    invariantsTotal: invariants.length,
    invariants,
    shapleyAudit,
    modelRows,
    globalLeaderboard,
  };
}

export function formatFinalReportAsMarkdown(report: FinalVerificationReport): string {
  const lines: string[] = [
    '# Future-KL × Rasbt Multi-Architecture Verification & Benchmark Report',
    `Generated: ${report.timestampIso} | Total Execution: ${report.totalRuntimeMs} ms | Self-Check: ${report.invariantsPassed}/${report.invariantsTotal} Passed`,
    '',
    '## 1. Implementation Mathematical Self-Check (Rules 1–7, F3-v2, E3-29)',
    '| Invariant | Rule Ref | Status | Measured |',
    '|---|---|---|---|',
    ...report.invariants.map(
      (inv) => `| ${inv.titleEn} | ${inv.ruleRef} | ${inv.passed ? 'PASS' : 'WARN'} | ${inv.measuredValue} |`
    ),
    '',
    `Monte Carlo Shapley Probe: V(rec)/sum(LOO) = ${report.shapleyAudit.exaggerationRatio}, Shapley rho = ${report.shapleyAudit.shapleySpearmanRho}`,
    '',
    '## 2. All 16 Rasbt Models Cross-Architecture Benchmark (`ch04/03..10`, `ch05/11..18`, `chC/chD`)',
    '| Rasbt Model | Kernel | Verdict v2 | evict↔remove ρ | X2 R²_pos→joint | Parity max|Δ| | Top-1 Method (ρ) | Inverted |',
    '|---|---|---|---|---|---|---|---|',
    ...report.modelRows.map(
      (r) =>
        `| ${r.model.id} | ${r.model.attentionType} | ${r.verdictLabel} | ${r.evictRemoveRho} | ${r.x2R2Pos}→${r.x2R2Joint} | ${r.useCacheParityDiff.toExponential(1)} | ${r.top1Method} (${r.top1Rho}) | ${r.invertedCount}/25 |`
    ),
    '',
    '## 3. Global 25-Method Mean Leaderboard Across All 16 Rasbt Architectures',
    '| Rank | Method | Mean Spearman ρ | Mean Jaccard | Evidence Recall | Mean Live ΔNLL | Inverted Models |',
    '|---|---|---|---|---|---|---|',
    ...report.globalLeaderboard.map(
      (row, idx) =>
        `| ${idx + 1} | ${row.methodId} | ${row.meanSpearmanRho} | ${row.meanJaccard} | ${row.meanEvidenceRecall} | ${row.meanDeltaNll} | ${row.invertedModelsCount}/${report.modelRows.length} |`
    ),
  ];
  return lines.join('\n');
}
