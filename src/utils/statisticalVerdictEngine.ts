import { DivergenceMetric, HFModelConfig, InterventionScheme, TokenItem } from '../types';

/**
 * Pure TypeScript Statistical Verdict, Reproducibility, & Native Masking Engine
 * Adapted from engineering & statistical best practices in:
 *  - anghezi/sdd/extracted/backend/futurekl/domain/verdict.py
 *  - anghezi/sdd/extracted/backend/futurekl/domain/selection.py
 *  - anghezi/experiments/stats_core.py
 *  - anghezi/backend/app/native_mask.py
 *  - anghezi/sdd/extracted/futurekl-sdd/.specify/memory/constitution.md (Articles I, IV, VI)
 */

export type SanityVerdictLabel = 'strong' | 'weak' | 'no_signal' | 'inverted' | 'insufficient';

export interface SanityVerdictResult {
  n: number;
  kPerGroup: number;
  meanTop: number | null;
  meanRandom: number | null;
  meanBottom: number | null;
  pTopGtRandom: number;
  pRandomGtBottom: number;
  pTopGtRandomHolm?: number;
  pRandomGtBottomHolm?: number;
  pTopGtBottom: number;
  pRandomGtTop: number;
  alpha: number;
  label: SanityVerdictLabel;
  orderOk: boolean;
  groups: {
    top: number[];
    random: number[];
    bottom: number[];
  };
}

export interface X2DisentanglementReport {
  nNonSink: number;
  r2PosOnly: number;
  r2ContentOnly: number;
  r2Joint: number;
  deltaR2ContentOverPos: number;
  partialSpearmanAttnGivenPos: number;
  partialSpearmanValueGivenPos: number;
  contentMattersOnPrompt: boolean;
}

export interface BootstrapCIResult {
  mean: number;
  lo: number;
  hi: number;
  n: number;
}

export interface ConfigFingerprint {
  modelId: string;
  semantics: InterventionScheme;
  klDirection: DivergenceMetric;
  sink: number;
  m: number;
  mEff: number;
  budgetPercent: number;
  seed: number;
  dtype: string;
  engineVersion: string;
  compactString: string;
}

export interface NativeMaskAnalysis {
  layerIndex: number;
  headIndex: number;
  isSlidingLayer: boolean;
  effectiveWindow: number | null;
  layerKeepSet: Set<number>;
  layerBudgetPercent: number;
  diagonalSafeCount: number;
  slidingBandRescuedCells: number;
  continuationAlwaysVisible: boolean;
  consensusDivergenceCount: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Average-tie fractional ranks (matches scipy.stats.rankdata)
 */
export function fractionalRanks(values: number[]): number[] {
  const n = values.length;
  if (n === 0) return [];
  const indexed = values.map((v, i) => ({ v: Number.isFinite(v) ? v : 0, i }));
  indexed.sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && indexed[j + 1].v === indexed[i].v) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) {
      ranks[indexed[k].i] = avgRank;
    }
    i = j + 1;
  }
  return ranks;
}

function standardNormalCdf(z: number): number {
  // Abramowitz & Stegun approximation for Phi(z)
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-x * x);
  return 0.5 * (1 + sign * y);
}

/**
 * One-sided paired Wilcoxon signed-rank p-value (H1: x > y).
 * Mirrors anghezi/sdd/extracted/backend/futurekl/domain/verdict.py::wilcoxon_greater.
 */
export function pairedWilcoxonGreater(x: number[], y: number[]): number {
  const nPairs = Math.min(x.length, y.length);
  if (nPairs === 0) return 1.0;

  const diffs: number[] = [];
  for (let i = 0; i < nPairs; i++) {
    const d = x[i] - y[i];
    if (Number.isFinite(d) && Math.abs(d) > 1e-12) {
      diffs.push(d);
    }
  }
  const n = diffs.length;
  if (n === 0) return 1.0;

  const absDiffs = diffs.map((d) => Math.abs(d));
  const ranks = fractionalRanks(absDiffs);

  let wPlus = 0;
  for (let i = 0; i < n; i++) {
    if (diffs[i] > 0) wPlus += ranks[i];
  }

  // Tie correction factor for variance
  const sortedAbs = [...absDiffs].sort((a, b) => a - b);
  let tieCorrection = 0;
  let idx = 0;
  while (idx < n) {
    let end = idx;
    while (end + 1 < n && sortedAbs[end + 1] === sortedAbs[idx]) end++;
    const t = end - idx + 1;
    if (t > 1) tieCorrection += t * t * t - t;
    idx = end + 1;
  }

  const meanW = (n * (n + 1)) / 4;
  const varW = (n * (n + 1) * (2 * n + 1) - tieCorrection / 2) / 24;
  if (varW <= 1e-15) return 1.0;

  // Continuity-corrected one-sided z-score for H1: median(x - y) > 0
  const sdW = Math.sqrt(varW);
  const z = (wPlus - meanW - 0.5) / sdW;
  const p = 1 - standardNormalCdf(z);
  return Math.max(1e-6, Math.min(1.0, p));
}

/**
 * Top / Random / Bottom group selection with identical non-overlapping budget K.
 * Mirrors anghezi/sdd/extracted/backend/futurekl/domain/selection.py::select_groups.
 */
export function selectTokenGroups(
  scores: number[],
  sink: number,
  frac: number = 0.2,
  seed: number = 42
): { top: number[]; random: number[]; bottom: number[]; k: number } {
  const safeFrac = Math.max(0.05, Math.min(0.5, frac));
  const candidates: number[] = [];
  for (let i = sink; i < scores.length; i++) {
    if (Number.isFinite(scores[i])) candidates.push(i);
  }
  if (candidates.length < 2) {
    return { top: [], random: [], bottom: [], k: 0 };
  }

  const rawK = Math.max(1, Math.round(candidates.length * safeFrac));
  const k = Math.min(rawK, Math.floor(candidates.length / 2));

  // Best -> Worst descending order (stable)
  const ordered = [...candidates].sort((a, b) => scores[b] - scores[a] || a - b);

  // Seeded Fisher-Yates sample without replacement
  const pool = [...candidates];
  const rng = mulberry32(seed);
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
  }
  const randomSample = pool.slice(0, k).sort((a, b) => a - b);

  return {
    top: ordered.slice(0, k).sort((a, b) => a - b),
    random: randomSample,
    bottom: ordered.slice(-k).sort((a, b) => a - b),
    k,
  };
}

/**
 * Issues statistical sanity verdict exclusively via Article VI registered rule:
 * verifies whether Future-KL causal scores actually separate Top >> Random >> Bottom.
 */
export function computeSanityVerdictFromScores(
  scores: number[],
  sink: number,
  budgetRatio: number = 0.2,
  seed: number = 42,
  alpha: number = 0.05,
  minN: number = 4
): SanityVerdictResult {
  const frac = Math.max(0.05, Math.min(0.5, budgetRatio));
  const groups = selectTokenGroups(scores, sink, frac, seed);
  const k = groups.k;

  if (k === 0) {
    return {
      n: 0,
      kPerGroup: 0,
      meanTop: null,
      meanRandom: null,
      meanBottom: null,
      pTopGtRandom: 1.0,
      pRandomGtBottom: 1.0,
      pTopGtBottom: 1.0,
      pRandomGtTop: 1.0,
      alpha,
      label: 'insufficient',
      orderOk: false,
      groups: { top: [], random: [], bottom: [] },
    };
  }

  // Pair sorted order-matched perturbations within Top / Random / Bottom
  const topVals = groups.top.map((idx) => scores[idx]).sort((a, b) => b - a);
  const randVals = groups.random.map((idx) => scores[idx]).sort((a, b) => b - a);
  const bottomVals = groups.bottom.map((idx) => scores[idx]).sort((a, b) => b - a);

  const mean = (arr: number[]) => arr.reduce((s, v) => s + v, 0) / Math.max(1, arr.length);
  const meanTop = mean(topVals);
  const meanRandom = mean(randVals);
  const meanBottom = mean(bottomVals);

  const pTopGtRandom = pairedWilcoxonGreater(topVals, randVals);
  const pRandomGtBottom = pairedWilcoxonGreater(randVals, bottomVals);
  const pTopGtBottom = pairedWilcoxonGreater(topVals, bottomVals);
  const pRandomGtTop = pairedWilcoxonGreater(randVals, topVals);
  const pBottomGtTop = pairedWilcoxonGreater(bottomVals, topVals);

  // Exact dissertation F3-v2 rule: strict Top > Random > Bottom chain AND BOTH Holm-corrected p < alpha
  const holmAdj = holmBonferroni({
    top_gt_random: pTopGtRandom,
    random_gt_bottom: pRandomGtBottom,
  });
  const pTopGtRandomHolm = holmAdj.top_gt_random ?? pTopGtRandom;
  const pRandomGtBottomHolm = holmAdj.random_gt_bottom ?? pRandomGtBottom;
  const orderOk = meanTop > meanRandom && meanRandom > meanBottom;

  let label: SanityVerdictLabel;
  if (k < minN) {
    label = 'insufficient';
  } else if (orderOk && pTopGtRandomHolm < alpha && pRandomGtBottomHolm < alpha) {
    label = 'strong';
  } else if (orderOk) {
    label = 'weak';
  } else if (
    (meanBottom > meanTop && pBottomGtTop < alpha) ||
    (meanTop < meanRandom && pRandomGtTop < alpha)
  ) {
    label = 'inverted';
  } else {
    label = 'no_signal';
  }

  return {
    n: k,
    kPerGroup: k,
    meanTop,
    meanRandom,
    meanBottom,
    pTopGtRandom,
    pRandomGtBottom,
    pTopGtRandomHolm,
    pRandomGtBottomHolm,
    pTopGtBottom,
    pRandomGtTop,
    alpha,
    label,
    orderOk,
    groups: {
      top: groups.top,
      random: groups.random,
      bottom: groups.bottom,
    },
  };
}

/**
 * Solve small dense OLS system A * coef = b via Gaussian elimination with ridge regularization.
 */
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const m = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < m; i++) {
    M[i][i] += 1e-8;
  }

  for (let col = 0; col < m; col++) {
    let pivot = col;
    for (let r = col + 1; r < m; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = Math.abs(M[col][col]) < 1e-12 ? 1e-12 : M[col][col];
    for (let j = col; j <= m; j++) M[col][j] /= diag;
    for (let r = 0; r < m; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= m; j++) M[r][j] -= factor * M[col][j];
    }
  }

  return M.map((row) => row[m]);
}

function olsResiduals(y: number[], regressors: number[][]): number[] {
  const n = y.length;
  const p = regressors.length + 1; // +1 for intercept
  if (n === 0) return [];

  // Build X^T X and X^T y
  const XtX: number[][] = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  const Xty: number[] = new Array<number>(p).fill(0);

  for (let i = 0; i < n; i++) {
    const row = [1, ...regressors.map((col) => col[i])];
    for (let a = 0; a < p; a++) {
      Xty[a] += row[a] * y[i];
      for (let b = 0; b < p; b++) {
        XtX[a][b] += row[a] * row[b];
      }
    }
  }

  const coef = solveLinearSystem(XtX, Xty);
  const res = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let pred = coef[0];
    for (let j = 0; j < regressors.length; j++) {
      pred += coef[j + 1] * regressors[j][i];
    }
    res[i] = y[i] - pred;
  }
  return res;
}

/**
 * Share of variance of rank(y) explained by ranks of regressors.
 * Mirrors anghezi/experiments/stats_core.py::r2_rank.
 */
export function computeRankR2(y: number[], regressors: number[][]): number {
  if (y.length < 4 || regressors.length === 0) return 0;
  const ry = fractionalRanks(y);
  const rz = regressors.map((r) => fractionalRanks(r));
  const residuals = olsResiduals(ry, rz);
  const meanY = ry.reduce((s, v) => s + v, 0) / ry.length;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < ry.length; i++) {
    ssTot += (ry[i] - meanY) ** 2;
    ssRes += residuals[i] ** 2;
  }
  if (ssTot <= 1e-12) return 0;
  return Math.max(0, Math.min(1, 1 - ssRes / ssTot));
}

/**
 * Spearman correlation of y and x after linearly removing rank(controls).
 * Mirrors anghezi/experiments/stats_core.py::partial_spearman.
 */
export function computePartialSpearmanRank(
  y: number[],
  x: number[],
  controls: number[][]
): number {
  const n = y.length;
  if (n < 4 || controls.length === 0) return 0;
  const ry = fractionalRanks(y);
  const rx = fractionalRanks(x);
  const rz = controls.map((c) => fractionalRanks(c));

  const resY = olsResiduals(ry, rz);
  const resX = olsResiduals(rx, rz);

  const meanY = resY.reduce((s, v) => s + v, 0) / n;
  const meanX = resX.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let denY = 0;
  let denX = 0;
  for (let i = 0; i < n; i++) {
    const dy = resY[i] - meanY;
    const dx = resX[i] - meanX;
    num += dy * dx;
    denY += dy * dy;
    denX += dx * dx;
  }
  const denom = Math.sqrt(denY * denX);
  if (denom <= 1e-12) return 0;
  return Math.max(-1, Math.min(1, num / denom));
}

/**
 * Live X2 Position-vs-Content Disentanglement over non-sink tokens of the active prompt.
 */
export function computeX2Disentanglement(tokens: TokenItem[]): X2DisentanglementReport {
  const nonSink = tokens.filter((t) => !t.isSink && t.stateFeatures);
  const n = nonSink.length;
  if (n < 6) {
    return {
      nNonSink: n,
      r2PosOnly: 0,
      r2ContentOnly: 0,
      r2Joint: 0,
      deltaR2ContentOverPos: 0,
      partialSpearmanAttnGivenPos: 0,
      partialSpearmanValueGivenPos: 0,
      contentMattersOnPrompt: false,
    };
  }

  const y = nonSink.map((t) => t.divergenceSum);
  const pos = nonSink.map((t) => t.stateFeatures!.relPos);
  const alphaMean = nonSink.map((t) => t.stateFeatures!.alphaMean);
  const valNorm = nonSink.map((t) => t.stateFeatures!.valueNorm);
  const headVar = nonSink.map((t) => t.stateFeatures!.headVariance);
  const entropy = nonSink.map((t) => t.stateFeatures!.recentEntropy);

  const r2PosOnly = computeRankR2(y, [pos]);
  const r2ContentOnly = computeRankR2(y, [alphaMean, valNorm, headVar, entropy]);
  const r2Joint = computeRankR2(y, [pos, alphaMean, valNorm, headVar, entropy]);
  const deltaR2ContentOverPos = Math.max(0, r2Joint - r2PosOnly);

  const partialSpearmanAttnGivenPos = computePartialSpearmanRank(y, alphaMean, [pos]);
  const partialSpearmanValueGivenPos = computePartialSpearmanRank(y, valNorm, [pos]);

  return {
    nNonSink: n,
    r2PosOnly: Number(r2PosOnly.toFixed(3)),
    r2ContentOnly: Number(r2ContentOnly.toFixed(3)),
    r2Joint: Number(r2Joint.toFixed(3)),
    deltaR2ContentOverPos: Number(deltaR2ContentOverPos.toFixed(3)),
    partialSpearmanAttnGivenPos: Number(partialSpearmanAttnGivenPos.toFixed(3)),
    partialSpearmanValueGivenPos: Number(partialSpearmanValueGivenPos.toFixed(3)),
    contentMattersOnPrompt: deltaR2ContentOverPos >= 0.04,
  };
}

/**
 * Seeded percentile Bootstrap 95% Confidence Interval (stats_core.py::bootstrap_ci)
 */
export function computeBootstrapCI(
  values: number[],
  B: number = 1000,
  seed: number = 42,
  alpha: number = 0.05
): BootstrapCIResult {
  const clean = values.filter((v) => Number.isFinite(v));
  const n = clean.length;
  if (n === 0) return { mean: NaN, lo: NaN, hi: NaN, n: 0 };

  const rng = mulberry32(seed);
  const means = new Array<number>(B);
  for (let b = 0; b < B; b++) {
    let s = 0;
    for (let i = 0; i < n; i++) {
      s += clean[Math.floor(rng() * n)];
    }
    means[b] = s / n;
  }
  means.sort((a, b) => a - b);
  const loIdx = Math.max(0, Math.floor((alpha / 2) * (B - 1)));
  const hiIdx = Math.min(B - 1, Math.ceil((1 - alpha / 2) * (B - 1)));
  const rawMean = clean.reduce((s, v) => s + v, 0) / n;

  return {
    mean: Number(rawMean.toFixed(4)),
    lo: Number(means[loIdx].toFixed(4)),
    hi: Number(means[hiIdx].toFixed(4)),
    n,
  };
}

/**
 * Holm-Bonferroni adjusted p-values (stats_core.py::holm)
 */
export function holmBonferroni(pvals: Record<string, number>): Record<string, number> {
  const entries = Object.entries(pvals)
    .filter(([, p]) => Number.isFinite(p))
    .sort((a, b) => a[1] - b[1]);
  const m = entries.length;
  const out: Record<string, number> = {};
  let running = 0;
  entries.forEach(([k, p], idx) => {
    running = Math.max(running, Math.min(1.0, (m - idx) * p));
    out[k] = Number(running.toFixed(5));
  });
  return out;
}

/**
 * Article IV Reproducibility Config Fingerprint
 */
export function buildConfigFingerprint(params: {
  model: HFModelConfig;
  semantics: InterventionScheme;
  klDirection: DivergenceMetric;
  sink: number;
  m: number;
  mEff: number;
  budgetPercent: number;
  seed?: number;
}): ConfigFingerprint {
  const seed = params.seed ?? 7;
  const dtype = params.model.attentionType === 'Hybrid_DeltaNet' ? 'bf16' : 'fp16';
  const engineVersion = 'v4.6-rasbt-finalToday-f608d9d6';
  const shortModel = params.model.id.split('/').pop() || params.model.name;
  const compactString = `${shortModel} | ${params.semantics} | ${params.klDirection} | sink=${params.sink} | m=${params.m} (eff=${params.mEff}) | budget=${params.budgetPercent}% | ${dtype} | seed=${seed}`;
  return {
    modelId: params.model.id,
    semantics: params.semantics,
    klDirection: params.klDirection,
    sink: params.sink,
    m: params.m,
    mEff: params.mEff,
    budgetPercent: params.budgetPercent,
    seed,
    dtype,
    engineVersion,
    compactString,
  };
}

/**
 * Native Per-Layer 4D Mask Invariants (mirrors anghezi/backend/app/native_mask.py::build_native_4d_mask):
 * visible[i,j] = (j <= i) AND (keep_l[j] | sliding_band(i,j) | j >= N | j == i)
 */
export function analyzeNativePerLayerMask(params: {
  numTokens: number;
  layerIndex: number;
  headIndex: number;
  headImportanceScores: number[];
  rawAttentionMatrix: number[][];
  globalKeepSet: Set<number>;
  layerBudgetPercent: number;
  isSlidingLayer: boolean;
  effectiveWindow: number | null;
  sinkSize: number;
}): NativeMaskAnalysis {
  const N = params.numTokens;
  const keepCount = Math.max(1, Math.min(N, Math.round((params.layerBudgetPercent / 100) * N)));

  // Score prompt keys specifically for this layer/head from incoming query attention + sinks
  const keyScores = Array.from({ length: N }, (_, k) => {
    let attnSum = 0;
    const obsStart = Math.max(k, N - Math.max(4, Math.floor(N * 0.25)));
    for (let q = obsStart; q < N; q++) {
      attnSum += params.rawAttentionMatrix[q]?.[k] ?? 0;
    }
    const sinkBoost = k < params.sinkSize ? 10.0 : 0;
    return {
      k,
      score: sinkBoost + attnSum,
    };
  });
  keyScores.sort((a, b) => b.score - a.score);

  const layerKeepSet = new Set<number>(keyScores.slice(0, keepCount).map((x) => x.k));

  let consensusDivergenceCount = 0;
  for (let k = 0; k < N; k++) {
    if (layerKeepSet.has(k) !== params.globalKeepSet.has(k)) {
      consensusDivergenceCount++;
    }
  }

  let diagonalSafeCount = 0;
  let slidingBandRescuedCells = 0;
  const win = params.effectiveWindow ?? N;

  for (let i = 0; i < N; i++) {
    // Diagonal i == j is always visible so softmax row never collapses
    diagonalSafeCount++;
    for (let j = 0; j < i; j++) {
      const inSlidingBand = params.isSlidingLayer && i - j < win;
      if (!layerKeepSet.has(j) && inSlidingBand) {
        slidingBandRescuedCells++;
      }
    }
  }

  return {
    layerIndex: params.layerIndex,
    headIndex: params.headIndex,
    isSlidingLayer: params.isSlidingLayer,
    effectiveWindow: params.effectiveWindow,
    layerKeepSet,
    layerBudgetPercent: params.layerBudgetPercent,
    diagonalSafeCount,
    slidingBandRescuedCells,
    continuationAlwaysVisible: true,
    consensusDivergenceCount,
  };
}

/**
 * Paired comparison of policy damage vs random baseline across items,
 * mirroring drAliRahnema/finalToday/backend/summarize_results.py (kl_vs_random / nll_vs_random).
 * Positive diffMean indicates the policy has lower damage than random.
 */
export interface PolicyVsRandomResult {
  n: number;
  diffMean: number;
  ci: BootstrapCIResult;
  pValueOneSided: number;
}

export function comparePolicyVsRandom(
  policyDamages: number[],
  randomDamages: number[],
  seed: number = 42,
  bootstrapResamples: number = 1000
): PolicyVsRandomResult {
  const nPairs = Math.min(policyDamages.length, randomDamages.length);
  const diffs: number[] = [];
  for (let i = 0; i < nPairs; i++) {
    const p = policyDamages[i];
    const r = randomDamages[i];
    if (Number.isFinite(p) && Number.isFinite(r)) {
      diffs.push(r - p);
    }
  }
  if (diffs.length === 0) {
    return {
      n: 0,
      diffMean: 0,
      ci: { mean: 0, lo: 0, hi: 0, n: 0 },
      pValueOneSided: 1.0,
    };
  }
  const zeros = new Array<number>(diffs.length).fill(0);
  const diffMean = diffs.reduce((s, v) => s + v, 0) / diffs.length;
  return {
    n: diffs.length,
    diffMean: Number(diffMean.toFixed(6)),
    ci: computeBootstrapCI(diffs, bootstrapResamples, seed),
    pValueOneSided: pairedWilcoxonGreater(diffs, zeros),
  };
}

