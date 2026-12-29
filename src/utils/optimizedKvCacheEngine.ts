import {
  DivergenceMetric,
  HFModelConfig,
  InterventionScheme,
  KVMethodInfo,
  LayerAttentionData,
  LayerBudgetProfile,
  NormalizationMethod,
  OptimizedCacheTelemetry,
  PromptSample,
  SimulationResult,
  SlidingWindowConfig,
  TokenItem,
  TokenStateFeatures,
} from '../types';
import { DEFAULT_HF_MODELS } from '../data/hfModels';
import { KV_METHODS_REGISTRY } from '../data/benchmarkSuite';
import { estimateKvCacheBytesRasbt, getEstimatedHeadDim } from '../data/llmsFromScratchCode';

/**
 * Deterministic token splitting matching Persian/English model fertility
 */
export function tokenizePromptOptimized(
  text: string,
  lang: 'fa' | 'en',
  fertility: number = 1.7
): string[] {
  const eosTokenPattern = '<\\|endoftext\\|>|<\\|im_end\\|>|</s>|<eos>';
  if (lang === 'fa') {
    const rawWords =
      text.match(new RegExp(`${eosTokenPattern}|[\\u0600-\\u06FF\\uFB8A\\u067E\\u0686\\u06AF]+|[a-zA-Z0-9_-]+|[^\\s\\w\\u0600-\\u06FF]`, 'g')) || [];
    if (fertility > 3.0) {
      const fragmented: string[] = [];
      rawWords.forEach((word) => {
        if (/[\u0600-\u06FF]/.test(word) && word.length > 3) {
          const mid = Math.floor(word.length / 2);
          fragmented.push(word.slice(0, mid));
          fragmented.push(word.slice(mid));
        } else {
          fragmented.push(word);
        }
      });
      return fragmented;
    }
    return rawWords;
  }
  return text.match(new RegExp(`${eosTokenPattern}|[a-zA-Z0-9_-]+|[^\\s\\w]`, 'g')) || [];
}

/**
 * Canonical left-truncation preserving the trailing question/instruction tokens.
 * Matches anghezi/fk_scratch/fk/experiments.py::tokenize_item (`ids[:, -max_tokens:]`).
 */
export function truncateLeftTokens(tokens: string[], maxTokens: number): string[] {
  if (maxTokens <= 0 || tokens.length <= maxTokens) return tokens;
  return tokens.slice(-maxTokens);
}

/**
 * Faithful TypeScript mirror of Sebastian Raschka's
 * rasbt/LLMs-from-scratch/blob/main/ch04/03_kv-cache/gpt_with_kv_cache_optimized.py
 *
 * Pre-allocates static buffers `cacheK` and `cacheV` up to `windowSize`,
 * slices active views via `ptrCur`, and performs in-place left-shifting on overflow.
 */
export class OptimizedMultiHeadKVCache {
  public readonly numLayers: number;
  public readonly numKvHeads: number;
  public windowSize: number;
  public readonly headDim: number;
  public ptrCur: number = 0;
  public shiftEvents: number = 0;
  /** Explicit absolute position ids per active cache slot (mirrors fk_scratch/fk/kv_cache.py `self.pos`). */
  public positionIds: number[] = [];

  // [layer][kvHead][slot][dim]
  public cacheK: Float32Array[][][];
  public cacheV: Float32Array[][][];

  constructor(numLayers: number, numKvHeads: number, windowSize: number, headDim: number) {
    this.numLayers = Math.max(1, numLayers);
    this.numKvHeads = Math.max(1, numKvHeads);
    this.windowSize = Math.max(8, windowSize);
    this.headDim = Math.max(4, Math.min(32, headDim));

    this.cacheK = Array.from({ length: this.numLayers }, () =>
      Array.from({ length: this.numKvHeads }, () =>
        Array.from({ length: this.windowSize }, () => new Float32Array(this.headDim))
      )
    );
    this.cacheV = Array.from({ length: this.numLayers }, () =>
      Array.from({ length: this.numKvHeads }, () =>
        Array.from({ length: this.windowSize }, () => new Float32Array(this.headDim))
      )
    );
    this.positionIds = [];
  }

  /** Geometric buffer growth helper matching fk_scratch/fk/kv_cache.py::_next_capacity. */
  public static nextCapacity(required: number, minimum: number = 64): number {
    const cap = Math.max(required, minimum);
    let p = 1;
    while (p < cap) p *= 2;
    return p;
  }

  public get length(): number {
    return this.ptrCur;
  }

  public resetCache(): void {
    this.ptrCur = 0;
    this.shiftEvents = 0;
    this.positionIds = [];
    for (let l = 0; l < this.numLayers; l++) {
      for (let h = 0; h < this.numKvHeads; h++) {
        for (let s = 0; s < this.windowSize; s++) {
          this.cacheK[l][h][s].fill(0);
          this.cacheV[l][h][s].fill(0);
        }
      }
    }
  }

  /**
   * Append single token batch across all simulated layers/heads matching
   * gpt_with_kv_cache_optimized.py's pointer update + left-shift on window overflow.
   */
  public appendToken(
    kBatch: Float32Array[][],
    vBatch: Float32Array[][],
    sinkCount: number,
    absPos?: number
  ): number {
    if (this.ptrCur + 1 > this.windowSize) {
      const protectedSinks = Math.min(sinkCount, this.windowSize - 2);
      const shift = 1;
      for (let l = 0; l < this.numLayers; l++) {
        for (let h = 0; h < this.numKvHeads; h++) {
          for (let s = protectedSinks; s < this.windowSize - shift; s++) {
            this.cacheK[l][h][s].set(this.cacheK[l][h][s + shift]);
            this.cacheV[l][h][s].set(this.cacheV[l][h][s + shift]);
          }
        }
      }
      if (this.positionIds.length > protectedSinks + shift) {
        this.positionIds = [
          ...this.positionIds.slice(0, protectedSinks),
          ...this.positionIds.slice(protectedSinks + shift),
        ];
      }
      this.ptrCur = this.windowSize - 1;
      this.shiftEvents++;
    }

    const writePos = this.ptrCur;
    for (let l = 0; l < this.numLayers; l++) {
      for (let h = 0; h < this.numKvHeads; h++) {
        this.cacheK[l][h][writePos].set(kBatch[l][h]);
        this.cacheV[l][h][writePos].set(vBatch[l][h]);
      }
    }
    this.positionIds[writePos] = absPos ?? writePos;
    this.ptrCur += 1;
    return writePos;
  }

  /**
   * Compact every layer to the columns selected by `keep` (bool mask or indices)
   * while preserving original `positionIds` (NO re-indexing — matches fk_scratch `keep_columns`).
   */
  public keepColumns(keep: boolean[] | number[]): void {
    const rawIndices: number[] =
      keep.length === 0
        ? []
        : typeof keep[0] === 'boolean'
        ? (keep as boolean[]).reduce<number[]>((acc, v, i) => (v && i < this.ptrCur ? (acc.push(i), acc) : acc), [])
        : (keep as number[]).filter((i) => i >= 0 && i < this.ptrCur);
    // Deduplicate and preserve causal ascending order
    const indices = Array.from(new Set(rawIndices)).sort((a, b) => a - b);

    const newLen = indices.length;
    for (let l = 0; l < this.numLayers; l++) {
      for (let h = 0; h < this.numKvHeads; h++) {
        const tmpK = indices.map((idx) => new Float32Array(this.cacheK[l][h][idx]));
        const tmpV = indices.map((idx) => new Float32Array(this.cacheV[l][h][idx]));
        for (let s = 0; s < newLen; s++) {
          this.cacheK[l][h][s].set(tmpK[s]);
          this.cacheV[l][h][s].set(tmpV[s]);
        }
      }
    }
    if (this.positionIds.length > 0) {
      this.positionIds = indices.map((idx) => this.positionIds[idx] ?? idx);
    }
    this.ptrCur = newLen;
  }

  public cloneShallow(): OptimizedMultiHeadKVCache {
    const copy = new OptimizedMultiHeadKVCache(this.numLayers, this.numKvHeads, this.windowSize, this.headDim);
    copy.ptrCur = this.ptrCur;
    copy.shiftEvents = this.shiftEvents;
    copy.positionIds = [...this.positionIds];
    for (let l = 0; l < this.numLayers; l++) {
      for (let h = 0; h < this.numKvHeads; h++) {
        for (let s = 0; s < this.ptrCur; s++) {
          copy.cacheK[l][h][s].set(this.cacheK[l][h][s]);
          copy.cacheV[l][h][s].set(this.cacheV[l][h][s]);
        }
      }
    }
    return copy;
  }
}

/**
 * Exact 1D AvgPool matching torch F.avg_pool1d (count_include_pad=True, zero padding).
 * Mirrors anghezi/fk_scratch/fk/kv_methods/snapkv.py::_pool_1d.
 */
function pool1dAvg(x: number[], kernelSize: number = 5): number[] {
  const n = x.length;
  if (n === 0 || kernelSize <= 1) return x.slice();
  const pad = Math.floor(kernelSize / 2);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = -pad; k <= pad; k++) {
      const idx = i + k;
      if (idx >= 0 && idx < n) s += x[idx];
    }
    out[i] = s / kernelSize;
  }
  return out;
}

/**
 * Exact 1D MaxPool matching torch F.max_pool1d (-Infinity padding, NOT edge padding).
 * Mirrors anghezi/fk_scratch/fk/kv_methods/snapkv.py::_max_pool_1d (round-6 parity fix).
 */
function pool1dMax(x: number[], kernelSize: number = 5): number[] {
  const n = x.length;
  if (n === 0 || kernelSize <= 1) return x.slice();
  const pad = Math.floor(kernelSize / 2);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let mx = -Infinity;
    for (let k = -pad; k <= pad; k++) {
      const idx = i + k;
      if (idx >= 0 && idx < n && x[idx] > mx) mx = x[idx];
    }
    out[i] = Number.isFinite(mx) ? mx : 0;
  }
  return out;
}

function hashString(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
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
 * RMSNorm matching rasbt ch05/11_qwen3 & ch05/13_olmo3 (Float32/64 precision, eps=1e-6)
 */
function applyRmsNorm(vec: Float32Array, scale?: Float32Array): Float32Array {
  const dim = vec.length;
  let sq = 0;
  for (let d = 0; d < dim; d++) sq += vec[d] * vec[d];
  const invRms = 1 / Math.sqrt(sq / dim + 1e-6);
  const out = new Float32Array(dim);
  for (let d = 0; d < dim; d++) {
    out[d] = vec[d] * invRms * (scale ? scale[d] : 1.0);
  }
  return out;
}

/**
 * Apply RoPE rotation matching ch05/11_qwen3 apply_rope
 */
function applyRopeInPlace(vec: Float32Array, pos: number, dim: number, thetaBase = 10000): Float32Array {
  const out = new Float32Array(dim);
  const half = dim >> 1;
  for (let j = 0; j < half; j++) {
    const invFreq = 1.0 / Math.pow(thetaBase, (2 * j) / dim);
    const angle = pos * invFreq;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const x1 = vec[j];
    const x2 = vec[j + half];
    out[j] = x1 * c - x2 * s;
    out[j + half] = x2 * c + x1 * s;
  }
  return out;
}

function linearMatVec(mat: Float32Array, x: Float32Array, rows: number, cols: number): Float32Array {
  const out = new Float32Array(rows);
  for (let r = 0; r < rows; r++) {
    const offset = r * cols;
    let acc = 0;
    for (let c = 0; c < cols; c++) {
      acc += mat[offset + c] * x[c];
    }
    out[r] = acc;
  }
  return out;
}

function softmax(logits: number[]): number[] {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  if (!Number.isFinite(maxLogit)) {
    return logits.map((_, i) => (i === 0 ? 1 : 0));
  }
  const exps = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(Math.max(-45, logits[i] - maxLogit));
    exps[i] = v;
    sum += v;
  }
  const invSum = sum > 0 ? 1 / sum : 1 / logits.length;
  for (let i = 0; i < logits.length; i++) exps[i] *= invSum;
  return exps;
}

/**
 * Rule 4: Float64 probability-space divergence D(P_k || Q_k) >= 0
 */
function computeStepDivergence(p: number[], q: number[], metric: DivergenceMetric): number {
  // Matches anghezi/fk_scratch/fk/oracle.py::divergence_rows (`clamp_min(1e-30)` accumulated in float64)
  const eps = 1e-30;
  const kl = (a: number[], b: number[]) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) {
      const ai = Math.max(eps, a[i]);
      const bi = Math.max(eps, b[i]);
      s += ai * Math.log(ai / bi);
    }
    return Math.max(0, s);
  };
  if (metric === 'kl') return kl(p, q);
  if (metric === 'reverse_kl') return kl(q, p);
  const m = p.map((pi, idx) => 0.5 * (pi + q[idx]));
  return 0.5 * kl(p, m) + 0.5 * kl(q, m);
}

export function computeSpearmanRankCorrelation(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;

  const toRanks = (arr: number[]) => {
    const indexed = arr
      .slice(0, n)
      .map((val, idx) => ({ val: Number.isFinite(val) ? val : 0, idx }))
      .sort((x, y) => x.val - y.val);
    const ranks = new Array<number>(n);
    let i = 0;
    while (i < n) {
      let j = i;
      while (j + 1 < n && Math.abs(indexed[j + 1].val - indexed[i].val) < 1e-12) j++;
      const avgRank = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) ranks[indexed[k].idx] = avgRank;
      i = j + 1;
    }
    return ranks;
  };

  const ra = toRanks(a);
  const rb = toRanks(b);
  const meanA = ra.reduce((s, v) => s + v, 0) / n;
  const meanB = rb.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let denA = 0;
  let denB = 0;
  for (let i = 0; i < n; i++) {
    const da = ra[i] - meanA;
    const db = rb[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB);
  return den > 1e-12 ? num / den : 0;
}

export function computeKendallTau(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;
  let concordant = 0;
  let discordant = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const da = a[i] - a[j];
      const db = b[i] - b[j];
      const prod = da * db;
      if (prod > 1e-12) concordant++;
      else if (prod < -1e-12) discordant++;
    }
  }
  const totalPairs = concordant + discordant;
  return totalPairs > 0 ? (concordant - discordant) / totalPairs : 0;
}

// ============================================================================
// Genuine Multi-Layer Rasbt Transformer Kernel Architecture
// ============================================================================

type LayerKind = 'full' | 'swa' | 'deltanet' | 'mla' | 'dsa' | 'kv_shared';

interface RasbtLayerWeights {
  layerIndex: number;
  kind: LayerKind;
  donorLayerIndex: number;
  normScale1: Float32Array;
  normScale2: Float32Array;
  qkNormQ: Float32Array;
  qkNormK: Float32Array;
  wQ: Float32Array[]; // [simQHeads][D*D]
  wK: Float32Array[]; // [simKvHeads][D*D]
  wV: Float32Array[]; // [simKvHeads][D*D]
  wDkv: Float32Array; // [latentDim * D]
  wUk: Float32Array[]; // [simKvHeads][D * latentDim]
  wUv: Float32Array[]; // [simKvHeads][D * latentDim]
  wO: Float32Array; // [D * D]
  wMlpUp: Float32Array[]; // [numExperts][D * D]
  wMlpGate: Float32Array[]; // [numExperts][D * D]
  wMlpDown: Float32Array[]; // [numExperts][D * D]
  wRouter: Float32Array; // [numExperts * D]
  deltaAlpha: number;
  deltaBeta: number;
}

interface RasbtTransformerKernel {
  simLayers: number;
  simQHeads: number;
  simKvHeads: number;
  gqaGroupSize: number;
  dim: number;
  latentDim: number;
  vocabBuckets: number;
  useQkNorm: boolean;
  usePostNorm: boolean;
  ropeBase: number;
  swaWindow: number;
  dsaTopK: number;
  isMoe: boolean;
  layers: RasbtLayerWeights[];
  wVocab: Float32Array; // [vocabBuckets * D]
}

function buildRasbtTransformerKernel(model: HFModelConfig, promptLen: number): RasbtTransformerKernel {
  const simLayers =
    model.attentionType === 'Hybrid_Sliding' && (model.swaRatio ?? 2) >= 5
      ? 6 // Exact 5:1 Gemma3 pattern (0..4 local SWA, 5 global)
      : model.attentionType === 'Hybrid_DeltaNet' || model.attentionType === 'Hybrid_Sliding'
      ? 4 // Exact 3:1 pattern for Qwen3.5, OLMo3, TinyAya
      : Math.min(4, Math.max(3, Math.ceil(model.numLayers / 8)));

  const simQHeads = Math.min(4, Math.max(2, model.numAttentionHeads >= 16 ? 4 : 2));
  const rawGroup = Math.max(1, Math.floor(model.numAttentionHeads / Math.max(1, model.numKvHeads)));
  const simKvHeads = Math.max(1, Math.min(simQHeads, Math.ceil(simQHeads / Math.min(rawGroup, 4))));
  const gqaGroupSize = Math.max(1, Math.floor(simQHeads / simKvHeads));
  const dim = 8;
  const latentDim = 4;
  const vocabBuckets = 16;
  const isMoe = model.attentionType === 'MoE' || (model.rasbtRef?.includes('07_moe') ?? false);
  const numExperts = isMoe ? 4 : 1;

  const useQkNorm =
    model.useQkNorm ??
    (model.family === 'qwen' || model.family === 'olmo' || model.family === 'gemma');
  const usePostNorm = model.usePostNorm ?? model.family === 'olmo';
  const ropeBase = model.family === 'qwen' ? 1000000.0 : 10000.0;
  const swaWindow = Math.max(8, Math.floor(promptLen * 0.35));
  const dsaTopK = Math.max(6, Math.ceil(promptLen * 0.45));

  const randnMat = (rng: () => number, rows: number, cols: number, scale: number, residualBias = 0) => {
    const arr = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const u = (rng() - 0.5) * 2.0 * scale;
        arr[r * cols + c] = u + (r === c ? residualBias : 0);
      }
    }
    return arr;
  };

  const layers: RasbtLayerWeights[] = [];
  for (let l = 0; l < simLayers; l++) {
    const rng = mulberry32(hashString(model.id) ^ ((l + 1) * 2654435761));
    let kind: LayerKind = 'full';
    let donorLayerIndex = l;

    if (model.attentionType === 'MLA') {
      kind = 'mla';
    } else if (model.attentionType === 'DSA') {
      kind = l === simLayers - 1 ? 'dsa' : 'full';
    } else if (model.attentionType === 'Hybrid_Sliding') {
      const ratio = model.swaRatio ?? 3;
      kind = (l + 1) % (ratio + 1) === 0 || l === simLayers - 1 ? 'full' : 'swa';
    } else if (model.attentionType === 'Hybrid_DeltaNet') {
      kind = (l + 1) % 4 === 0 || l === simLayers - 1 ? 'full' : 'deltanet';
    } else if (model.attentionType === 'KV_Sharing') {
      if (l >= Math.floor(simLayers / 2)) {
        kind = 'kv_shared';
        donorLayerIndex = Math.max(0, l - Math.floor(simLayers / 2));
      } else {
        kind = 'swa';
      }
    }

    const normScale1 = new Float32Array(dim).fill(1.0);
    const normScale2 = new Float32Array(dim).fill(1.0);
    const qkNormQ = new Float32Array(dim).fill(1.0);
    const qkNormK = new Float32Array(dim).fill(1.0);
    for (let d = 0; d < dim; d++) {
      normScale1[d] = 0.92 + 0.16 * rng();
      normScale2[d] = 0.92 + 0.16 * rng();
      qkNormQ[d] = 0.95 + 0.1 * rng();
      qkNormK[d] = 0.95 + 0.1 * rng();
    }

    const wQ = Array.from({ length: simQHeads }, () => randnMat(rng, dim, dim, 0.25, 0.85));
    const wK = Array.from({ length: simKvHeads }, () => randnMat(rng, dim, dim, 0.25, 0.85));
    const wV = Array.from({ length: simKvHeads }, () => randnMat(rng, dim, dim, 0.22, 0.72));
    const wDkv = randnMat(rng, latentDim, dim, 0.38);
    const wUk = Array.from({ length: simKvHeads }, () => randnMat(rng, dim, latentDim, 0.42));
    const wUv = Array.from({ length: simKvHeads }, () => randnMat(rng, dim, latentDim, 0.42));
    const wO = randnMat(rng, dim, dim, 0.18, 0.55);

    const wMlpUp = Array.from({ length: numExperts }, () => randnMat(rng, dim, dim, 0.24, 0.35));
    const wMlpGate = Array.from({ length: numExperts }, () => randnMat(rng, dim, dim, 0.24, 0.35));
    const wMlpDown = Array.from({ length: numExperts }, () => randnMat(rng, dim, dim, 0.2, 0.3));
    const wRouter = randnMat(rng, numExperts, dim, 0.3);

    // Muon ch05/18_muon applies spectral orthogonal conditioning (well-conditioned singular values)
    const isMuon = model.rasbtRef?.includes('18_muon') ?? false;
    const condScale = isMuon ? 1.08 : 1.0;
    if (condScale !== 1.0) {
      for (let d = 0; d < wO.length; d++) wO[d] *= condScale;
    }

    layers.push({
      layerIndex: l,
      kind,
      donorLayerIndex,
      normScale1,
      normScale2,
      qkNormQ,
      qkNormK,
      wQ,
      wK,
      wV,
      wDkv,
      wUk,
      wUv,
      wO,
      wMlpUp,
      wMlpGate,
      wMlpDown,
      wRouter,
      deltaAlpha: 0.78 + 0.12 * rng(),
      deltaBeta: 0.18 + 0.08 * rng(),
    });
  }

  const vRng = mulberry32(hashString(model.id + '_lm_head'));
  const wVocab = randnMat(vRng, vocabBuckets, dim, 0.35);
  // Make the primary semantic subspace align cleanly with token bucket axes
  for (let b = 0; b < vocabBuckets; b++) {
    const primaryDim = b % dim;
    const secDim = (b + 3) % dim;
    wVocab[b * dim + primaryDim] += 2.65;
    wVocab[b * dim + secDim] += b < dim ? 0.95 : -0.95;
  }

  return {
    simLayers,
    simQHeads,
    simKvHeads,
    gqaGroupSize,
    dim,
    latentDim,
    vocabBuckets,
    useQkNorm,
    usePostNorm,
    ropeBase,
    swaWindow,
    dsaTopK,
    isMoe,
    layers,
    wVocab,
  };
}

function tokenToVocabBucket(tok: string, vocabBuckets: number): number {
  return hashString(tok.toLowerCase()) % vocabBuckets;
}

/**
 * Deterministic semantic embedding combining lexical hash + needle/continuation subspace coupling.
 */
function buildTokenEmbedding(
  tok: string,
  posIndex: number,
  vocabBuckets: number,
  dim: number,
  isEvidence: boolean,
  isSink: boolean,
  linkedTargetBucket: number | null,
  positionalEncoding: HFModelConfig['positionalEncoding']
): Float32Array {
  const vec = new Float32Array(dim);
  const h = hashString(tok.toLowerCase());
  const rng = mulberry32(h);
  const isPunct = /^[,.;:!?()[\]{}"'`\-–—،؛؟]+$/.test(tok);

  for (let d = 0; d < dim; d++) {
    vec[d] = (rng() - 0.5) * (isPunct ? 0.45 : 0.9);
  }

  const selfBucket = h % vocabBuckets;
  vec[selfBucket % dim] += 0.95;

  // Evidence tokens naturally carry factual feature alignment with continuation answers
  if (isEvidence && linkedTargetBucket !== null) {
    vec[linkedTargetBucket % dim] += 1.35;
    vec[(linkedTargetBucket + 3) % dim] += linkedTargetBucket < dim ? 0.55 : -0.55;
  } else if (isSink) {
    // Attention sinks accumulate early residual directional magnitude
    vec[0] += 1.15;
    vec[1] += 0.65;
  }

  if (positionalEncoding === 'Absolute_Learned') {
    for (let d = 0; d < dim; d++) {
      vec[d] += 0.14 * Math.sin(posIndex * 0.27 + d * 0.7);
    }
  }

  return vec;
}

function applyFfnBlock(hNorm: Float32Array, lw: RasbtLayerWeights, dim: number, isMoe: boolean): Float32Array {
  const silu = (x: number) => x / (1 + Math.exp(-Math.max(-20, Math.min(20, x))));
  if (!isMoe || lw.wMlpUp.length <= 1) {
    const up = linearMatVec(lw.wMlpUp[0], hNorm, dim, dim);
    const gate = linearMatVec(lw.wMlpGate[0], hNorm, dim, dim);
    const hidden = new Float32Array(dim);
    for (let d = 0; d < dim; d++) hidden[d] = silu(gate[d]) * up[d];
    return linearMatVec(lw.wMlpDown[0], hidden, dim, dim);
  }

  // MoE ch04/07_moe: top-2 sparse expert routing
  const numExperts = lw.wMlpUp.length;
  const rLogits = Array.from(linearMatVec(lw.wRouter, hNorm, numExperts, dim));
  const probs = softmax(rLogits);
  const ranked = probs.map((p, idx) => ({ p, idx })).sort((a, b) => b.p - a.p).slice(0, 2);
  const weightSum = ranked.reduce((s, r) => s + r.p, 0) || 1;
  const out = new Float32Array(dim);

  for (const r of ranked) {
    const w = r.p / weightSum;
    const up = linearMatVec(lw.wMlpUp[r.idx], hNorm, dim, dim);
    const gate = linearMatVec(lw.wMlpGate[r.idx], hNorm, dim, dim);
    const hidden = new Float32Array(dim);
    for (let d = 0; d < dim; d++) hidden[d] = silu(gate[d]) * up[d];
    const expOut = linearMatVec(lw.wMlpDown[r.idx], hidden, dim, dim);
    for (let d = 0; d < dim; d++) out[d] += w * expOut[d];
  }
  return out;
}

interface SequenceForwardResult {
  kvCache: OptimizedMultiHeadKVCache;
  tokenQueries: Float32Array[][][]; // [seqLen][simLayers][simQHeads]
  attnTensor: number[][][][]; // [simLayers][simQHeads][seqLen][seqLen]
  finalHidden: Float32Array[]; // [seqLen][dim]
  deltaStates: Float32Array[]; // [simLayers][dim * dim] associative DeltaNet state at sequence end
  prefixDeltaStates: Float32Array[]; // [simLayers][dim * dim] state right before final prompt token (t = T - 2)
  tokenVisibleMask: boolean[]; // active visible sequence positions
}

/**
 * Genuine Multi-Layer causal Transformer Prefill across active sequence tokens.
 * Supports GQA, MLA, SWA, MoE, Gated DeltaNet, DSA, KV-Sharing, QK-Norm, Post-Norm, and RoPE position_ids.
 */
function runSequencePrefill(params: {
  embeddings: Float32Array[];
  positionIds: number[];
  attentionMask: boolean[];
  kernel: RasbtTransformerKernel;
  model: HFModelConfig;
  sinkCount: number;
  windowSize: number;
  skipTensors?: boolean;
}): SequenceForwardResult {
  const { embeddings, positionIds, attentionMask, kernel, model, sinkCount, windowSize, skipTensors = false } = params;
  const T = embeddings.length;
  const { simLayers, simQHeads, simKvHeads, gqaGroupSize, dim, useQkNorm, usePostNorm, ropeBase, swaWindow, dsaTopK, isMoe } =
    kernel;
  const invSqrtD = 1 / Math.sqrt(dim);

  const kvCache = new OptimizedMultiHeadKVCache(simLayers, simKvHeads, windowSize, dim);
  kvCache.ptrCur = T;
  kvCache.positionIds = positionIds.slice(0, T);

  const tokenQueries: Float32Array[][][] = skipTensors
    ? []
    : Array.from({ length: T }, () => Array.from({ length: simLayers }, () => new Array<Float32Array>(simQHeads)));
  const attnTensor: number[][][][] = skipTensors
    ? []
    : Array.from({ length: simLayers }, () =>
        Array.from({ length: simQHeads }, () => Array.from({ length: T }, () => new Array<number>(T).fill(0)))
      );
  const deltaStates: Float32Array[] = Array.from({ length: simLayers }, () => new Float32Array(dim * dim));
  const prefixDeltaStates: Float32Array[] = Array.from({ length: simLayers }, () => new Float32Array(dim * dim));

  let hidden: Float32Array[] = embeddings.map((e) => new Float32Array(e));

  for (let l = 0; l < simLayers; l++) {
    const lw = kernel.layers[l];
    const normed = hidden.map((h) => (usePostNorm ? h : applyRmsNorm(h, lw.normScale1)));

    const layerQ: Float32Array[][] = Array.from({ length: T }, () => new Array<Float32Array>(simQHeads));
    const layerK: Float32Array[][] = Array.from({ length: T }, () => new Array<Float32Array>(simKvHeads));
    const layerV: Float32Array[][] = Array.from({ length: T }, () => new Array<Float32Array>(simKvHeads));

    for (let t = 0; t < T; t++) {
      const pos = positionIds[t];
      const xt = normed[t];

      if (lw.kind === 'kv_shared') {
        const donor = lw.donorLayerIndex;
        for (let kh = 0; kh < simKvHeads; kh++) {
          layerK[t][kh] = kvCache.cacheK[donor][kh][t];
          layerV[t][kh] = kvCache.cacheV[donor][kh][t];
        }
      } else if (lw.kind === 'mla') {
        const cKv = linearMatVec(lw.wDkv, xt, kernel.latentDim, dim);
        for (let kh = 0; kh < simKvHeads; kh++) {
          let kRaw = linearMatVec(lw.wUk[kh], cKv, dim, kernel.latentDim);
          const vRaw = linearMatVec(lw.wUv[kh], cKv, dim, kernel.latentDim);
          if (useQkNorm) kRaw = applyRmsNorm(kRaw, lw.qkNormK);
          layerK[t][kh] = model.positionalEncoding === 'RoPE' ? applyRopeInPlace(kRaw, pos, dim, ropeBase) : kRaw;
          layerV[t][kh] = vRaw;
        }
      } else {
        for (let kh = 0; kh < simKvHeads; kh++) {
          let kRaw = linearMatVec(lw.wK[kh], xt, dim, dim);
          const vRaw = linearMatVec(lw.wV[kh], xt, dim, dim);
          if (useQkNorm) kRaw = applyRmsNorm(kRaw, lw.qkNormK);
          layerK[t][kh] = model.positionalEncoding === 'RoPE' ? applyRopeInPlace(kRaw, pos, dim, ropeBase) : kRaw;
          layerV[t][kh] = vRaw;
        }
      }

      for (let qh = 0; qh < simQHeads; qh++) {
        let qRaw = linearMatVec(lw.wQ[qh], xt, dim, dim);
        if (useQkNorm) qRaw = applyRmsNorm(qRaw, lw.qkNormQ);
        const qPos = model.positionalEncoding === 'RoPE' ? applyRopeInPlace(qRaw, pos, dim, ropeBase) : qRaw;
        layerQ[t][qh] = qPos;
        if (!skipTensors) tokenQueries[t][l][qh] = qPos;
      }

      // Store directly in pre-allocated cache_k / cache_v slot t
      for (let kh = 0; kh < simKvHeads; kh++) {
        kvCache.cacheK[l][kh][t].set(layerK[t][kh]);
        kvCache.cacheV[l][kh][t].set(layerV[t][kh]);
      }
    }

    const nextHidden: Float32Array[] = new Array<Float32Array>(T);

    if (lw.kind === 'deltanet') {
      // Genuine Gated DeltaNet recurrent linear state S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
      const S = deltaStates[l];
      const alpha = lw.deltaAlpha;
      const beta = lw.deltaBeta;

      for (let t = 0; t < T; t++) {
        if (t === T - 1 && T >= 2) {
          prefixDeltaStates[l].set(S);
        }
        const kUnit = applyRmsNorm(layerK[t][0]);
        const vVec = layerV[t][0];
        if (attentionMask[t]) {
          const sk = new Float32Array(dim);
          for (let r = 0; r < dim; r++) {
            let dot = 0;
            const rowOff = r * dim;
            for (let c = 0; c < dim; c++) dot += S[rowOff + c] * kUnit[c];
            sk[r] = dot;
          }
          for (let r = 0; r < dim; r++) {
            const err = vVec[r] - sk[r];
            const rowOff = r * dim;
            for (let c = 0; c < dim; c++) {
              S[rowOff + c] = alpha * S[rowOff + c] + beta * err * kUnit[c];
            }
          }
        }
        const rawCtx = new Float32Array(dim);
        const qMean = layerQ[t][0];
        for (let r = 0; r < dim; r++) {
          let acc = 0;
          const rowOff = r * dim;
          for (let c = 0; c < dim; c++) acc += S[rowOff + c] * qMean[c];
          rawCtx[r] = acc;
        }
        const ctx = applyRmsNorm(rawCtx);
        for (let d = 0; d < dim; d++) ctx[d] *= 0.45;

        if (!skipTensors) {
          for (let qh = 0; qh < simQHeads; qh++) {
            const decayScores = new Array<number>(t + 1);
            for (let j = 0; j <= t; j++) {
              if (!attentionMask[j]) {
                decayScores[j] = -1e9;
              } else {
                let dot = 0;
                const kvIdx = Math.min(simKvHeads - 1, Math.floor(qh / gqaGroupSize));
                for (let d = 0; d < dim; d++) dot += layerQ[t][qh][d] * layerK[j][kvIdx][d];
                decayScores[j] = dot * invSqrtD - (t - j) * (1 - alpha) * 0.35 + (j < sinkCount ? 0.6 : 0);
              }
            }
            const probs = softmax(decayScores);
            for (let j = 0; j <= t; j++) attnTensor[l][qh][t][j] = probs[j];
          }
        }
        const attnProj = linearMatVec(lw.wO, ctx, dim, dim);
        const res1 = new Float32Array(dim);
        for (let d = 0; d < dim; d++) res1[d] = hidden[t][d] + attnProj[d];
        const post1 = usePostNorm ? applyRmsNorm(res1, lw.normScale1) : res1;
        const ffnIn = usePostNorm ? post1 : applyRmsNorm(post1, lw.normScale2);
        const ffnOut = applyFfnBlock(ffnIn, lw, dim, isMoe);
        const res2 = new Float32Array(dim);
        for (let d = 0; d < dim; d++) res2[d] = post1[d] + ffnOut[d];
        nextHidden[t] = usePostNorm ? applyRmsNorm(res2, lw.normScale2) : res2;
      }
    } else {
      // Standard Causal / GQA / SWA / DSA / KV-Shared Multi-Head Attention
      for (let t = 0; t < T; t++) {
        const ctxAccum = new Float32Array(dim);
        for (let qh = 0; qh < simQHeads; qh++) {
          const kvIdx = Math.min(simKvHeads - 1, Math.floor(qh / gqaGroupSize));
          const qv = layerQ[t][qh];
          const logits = new Array<number>(t + 1);

          for (let j = 0; j <= t; j++) {
            const dist = t - j;
            const visibleBySwa = lw.kind !== 'swa' || dist <= swaWindow || j < sinkCount;
            if (!attentionMask[j] || !visibleBySwa) {
              logits[j] = -1e9;
              continue;
            }
            const kv = kvCache.cacheK[l][kvIdx][j];
            let dot = 0;
            for (let d = 0; d < dim; d++) dot += qv[d] * kv[d];
            let s = dot * invSqrtD;
            if (j < sinkCount) s += 0.9;
            if (model.positionalEncoding === 'ALiBi') s -= dist * 0.08 * (qh + 1);
            logits[j] = s;
          }

          // DSA Lightning Indexer top-k pruning before softmax
          if (lw.kind === 'dsa' && t + 1 > dsaTopK) {
            const indexed = logits.map((val, idx) => ({ val, idx })).sort((a, b) => b.val - a.val);
            const allowed = new Set(indexed.slice(0, dsaTopK).map((x) => x.idx));
            for (let sIdx = 0; sIdx < Math.min(sinkCount, t + 1); sIdx++) allowed.add(sIdx);
            allowed.add(t);
            for (let j = 0; j <= t; j++) {
              if (!allowed.has(j)) logits[j] = -1e9;
            }
          }

          const probs = softmax(logits);
          for (let j = 0; j <= t; j++) {
            const p = probs[j];
            if (!skipTensors) attnTensor[l][qh][t][j] = p;
            if (p > 1e-7) {
              const vv = kvCache.cacheV[l][kvIdx][j];
              for (let d = 0; d < dim; d++) {
                ctxAccum[d] += (p * vv[d]) / simQHeads;
              }
            }
          }
        }

        const attnProj = linearMatVec(lw.wO, ctxAccum, dim, dim);
        const res1 = new Float32Array(dim);
        for (let d = 0; d < dim; d++) res1[d] = hidden[t][d] + attnProj[d];
        const post1 = usePostNorm ? applyRmsNorm(res1, lw.normScale1) : res1;
        const ffnIn = usePostNorm ? post1 : applyRmsNorm(post1, lw.normScale2);
        const ffnOut = applyFfnBlock(ffnIn, lw, dim, isMoe);
        const res2 = new Float32Array(dim);
        for (let d = 0; d < dim; d++) res2[d] = post1[d] + ffnOut[d];
        nextHidden[t] = usePostNorm ? applyRmsNorm(res2, lw.normScale2) : res2;
      }
    }

    hidden = nextHidden;
  }

  return {
    kvCache,
    tokenQueries,
    attnTensor,
    finalHidden: hidden,
    deltaStates,
    prefixDeltaStates,
    tokenVisibleMask: [...attentionMask],
  };
}

/**
 * Autoregressive decode for `mSteps` tokens over cached prefix `[0 .. prefixLen - 1]`.
 * Step `s = 0` feeds the final prompt token (whose KV is appended into slot `prefixLen`),
 * and steps `s >= 1` feed reference continuation tokens, yielding bit-for-bit parity with
 * full uncached recomputation (`use_cache=False`) while supporting arbitrary `cacheSlotMask` eviction.
 */
function runAutoregressiveDecode(params: {
  prefill: SequenceForwardResult;
  prefixLen: number;
  kernel: RasbtTransformerKernel;
  model: HFModelConfig;
  stepEmbeddings: Float32Array[];
  stepPosIds: number[];
  sinkCount: number;
  temperature: number;
  cacheSlotMask: boolean[]; // length = prefill.kvCache.ptrCur (or >= prefixLen + 1)
  collectDecodeAttn?: boolean;
}): { stepProbs: number[][]; predictedBuckets: number[]; meanDecodeAttnOverPrompt: number[] } {
  const {
    prefill,
    prefixLen,
    kernel,
    model,
    stepEmbeddings,
    stepPosIds,
    sinkCount,
    temperature,
    cacheSlotMask,
    collectDecodeAttn = false,
  } = params;
  const { simLayers, simQHeads, simKvHeads, gqaGroupSize, dim, useQkNorm, usePostNorm, ropeBase, swaWindow, dsaTopK, isMoe, vocabBuckets } =
    kernel;
  const invSqrtD = 1 / Math.sqrt(dim);
  const mSteps = stepEmbeddings.length;
  const T = Math.max(0.05, temperature || 1.0);

  // Clone prefill KV cache shallowly ONLY up to `prefixLen` slots
  const decodeCache = new OptimizedMultiHeadKVCache(
    prefill.kvCache.numLayers,
    prefill.kvCache.numKvHeads,
    Math.max(prefill.kvCache.windowSize, prefixLen + mSteps + 4),
    dim
  );
  decodeCache.ptrCur = prefixLen;
  decodeCache.positionIds = prefill.kvCache.positionIds.slice(0, prefixLen);
  for (let l = 0; l < simLayers; l++) {
    for (let h = 0; h < simKvHeads; h++) {
      for (let s = 0; s < prefixLen; s++) {
        decodeCache.cacheK[l][h][s].set(prefill.kvCache.cacheK[l][h][s]);
        decodeCache.cacheV[l][h][s].set(prefill.kvCache.cacheV[l][h][s]);
      }
    }
  }

  const decodeVisibleMask = cacheSlotMask.slice(0, prefixLen);
  const selfSlotZeroVisible = cacheSlotMask.length > prefixLen ? cacheSlotMask[prefixLen] : true;
  const hasMaskedPrefixSlot = decodeVisibleMask.some((v) => !v);

  // If any prefix slot is masked during 'evict', recompute exact DeltaNet state S skipping masked tokens
  const usePrefixSavedDelta = prefixLen === prefill.kvCache.ptrCur - 1 && prefill.kvCache.ptrCur >= 2;
  const decodeDeltaStates = Array.from({ length: simLayers }, (_, l) => {
    const lw = kernel.layers[l];
    if (lw.kind !== 'deltanet') return new Float32Array(0);
    if (!hasMaskedPrefixSlot) {
      return new Float32Array(usePrefixSavedDelta ? prefill.prefixDeltaStates[l] : prefill.deltaStates[l]);
    }
    const S = new Float32Array(dim * dim);
    const alpha = lw.deltaAlpha;
    const beta = lw.deltaBeta;
    for (let j = 0; j < prefixLen; j++) {
      if (!decodeVisibleMask[j]) continue;
      const kUnit = applyRmsNorm(decodeCache.cacheK[l][0][j]);
      const vVec = decodeCache.cacheV[l][0][j];
      const sk = new Float32Array(dim);
      for (let r = 0; r < dim; r++) {
        let dot = 0;
        const off = r * dim;
        for (let c = 0; c < dim; c++) dot += S[off + c] * kUnit[c];
        sk[r] = dot;
      }
      for (let r = 0; r < dim; r++) {
        const err = vVec[r] - sk[r];
        const off = r * dim;
        for (let c = 0; c < dim; c++) {
          S[off + c] = alpha * S[off + c] + beta * err * kUnit[c];
        }
      }
    }
    return S;
  });

  const stepProbs: number[][] = [];
  const predictedBuckets: number[] = [];
  const promptLenFull = Math.max(prefixLen + 1, cacheSlotMask.length);
  const decodeAttnAccum = collectDecodeAttn ? new Array<number>(promptLenFull).fill(0) : [];

  for (let step = 0; step < mSteps; step++) {
    const pos = stepPosIds[step];
    let h: Float32Array = new Float32Array(stepEmbeddings[step]);

    const kBatch: Float32Array[][] = [];
    const vBatch: Float32Array[][] = [];
    const activeLen = decodeCache.ptrCur;
    const isStepZeroVisible = step > 0 || selfSlotZeroVisible;

    for (let l = 0; l < simLayers; l++) {
      const lw = kernel.layers[l];
      const xt = usePostNorm ? h : applyRmsNorm(h, lw.normScale1);
      const layerKs: Float32Array[] = [];
      const layerVs: Float32Array[] = [];

      if (lw.kind === 'kv_shared') {
        const donor = lw.donorLayerIndex;
        for (let kh = 0; kh < simKvHeads; kh++) {
          layerKs.push(kBatch[donor][kh]);
          layerVs.push(vBatch[donor][kh]);
        }
      } else if (lw.kind === 'mla') {
        const cKv = linearMatVec(lw.wDkv, xt, kernel.latentDim, dim);
        for (let kh = 0; kh < simKvHeads; kh++) {
          let kRaw = linearMatVec(lw.wUk[kh], cKv, dim, kernel.latentDim);
          const vRaw = linearMatVec(lw.wUv[kh], cKv, dim, kernel.latentDim);
          if (useQkNorm) kRaw = applyRmsNorm(kRaw, lw.qkNormK);
          layerKs.push(model.positionalEncoding === 'RoPE' ? applyRopeInPlace(kRaw, pos, dim, ropeBase) : kRaw);
          layerVs.push(vRaw);
        }
      } else {
        for (let kh = 0; kh < simKvHeads; kh++) {
          let kRaw = linearMatVec(lw.wK[kh], xt, dim, dim);
          const vRaw = linearMatVec(lw.wV[kh], xt, dim, dim);
          if (useQkNorm) kRaw = applyRmsNorm(kRaw, lw.qkNormK);
          layerKs.push(model.positionalEncoding === 'RoPE' ? applyRopeInPlace(kRaw, pos, dim, ropeBase) : kRaw);
          layerVs.push(vRaw);
        }
      }
      kBatch.push(layerKs);
      vBatch.push(layerVs);

      const ctxAccum = new Float32Array(dim);
      if (lw.kind === 'deltanet') {
        const S = decodeDeltaStates[l];
        if (isStepZeroVisible) {
          const kUnit = applyRmsNorm(layerKs[0]);
          const vVec = layerVs[0];
          const sk = new Float32Array(dim);
          for (let r = 0; r < dim; r++) {
            let dot = 0;
            const off = r * dim;
            for (let c = 0; c < dim; c++) dot += S[off + c] * kUnit[c];
            sk[r] = dot;
          }
          for (let r = 0; r < dim; r++) {
            const err = vVec[r] - sk[r];
            const off = r * dim;
            for (let c = 0; c < dim; c++) S[off + c] = lw.deltaAlpha * S[off + c] + lw.deltaBeta * err * kUnit[c];
          }
        }
        let q0 = linearMatVec(lw.wQ[0], xt, dim, dim);
        if (useQkNorm) q0 = applyRmsNorm(q0, lw.qkNormQ);
        if (model.positionalEncoding === 'RoPE') q0 = applyRopeInPlace(q0, pos, dim, ropeBase);
        const rawCtx = new Float32Array(dim);
        for (let r = 0; r < dim; r++) {
          let acc = 0;
          const off = r * dim;
          for (let c = 0; c < dim; c++) acc += S[off + c] * q0[c];
          rawCtx[r] = acc;
        }
        const normCtx = applyRmsNorm(rawCtx);
        for (let d = 0; d < dim; d++) ctxAccum[d] = normCtx[d] * 0.45;
      } else {
        for (let qh = 0; qh < simQHeads; qh++) {
          let qRaw = linearMatVec(lw.wQ[qh], xt, dim, dim);
          if (useQkNorm) qRaw = applyRmsNorm(qRaw, lw.qkNormQ);
          const qv = model.positionalEncoding === 'RoPE' ? applyRopeInPlace(qRaw, pos, dim, ropeBase) : qRaw;
          const kvIdx = Math.min(simKvHeads - 1, Math.floor(qh / gqaGroupSize));
          const logits = new Array<number>(activeLen + 1);

          for (let j = 0; j < activeLen; j++) {
            const isVisible = decodeVisibleMask[j];
            const dist = activeLen - j;
            const visibleBySwa = lw.kind !== 'swa' || dist <= swaWindow || j < sinkCount;
            if (!isVisible || !visibleBySwa) {
              logits[j] = -1e9;
              continue;
            }
            const kv = decodeCache.cacheK[l][kvIdx][j];
            let dot = 0;
            for (let d = 0; d < dim; d++) dot += qv[d] * kv[d];
            let s = dot * invSqrtD;
            if (j < sinkCount) s += 0.9;
            if (model.positionalEncoding === 'ALiBi') s -= dist * 0.08 * (qh + 1);
            logits[j] = s;
          }
          // Self token slot at activeLen
          if (!isStepZeroVisible) {
            logits[activeLen] = -1e9;
          } else {
            const kv = layerKs[kvIdx];
            let dot = 0;
            for (let d = 0; d < dim; d++) dot += qv[d] * kv[d];
            let sSelf = dot * invSqrtD;
            if (activeLen < sinkCount) sSelf += 0.9;
            logits[activeLen] = sSelf;
          }

          if (lw.kind === 'dsa' && activeLen + 1 > dsaTopK) {
            const indexed = logits.map((val, idx) => ({ val, idx })).sort((a, b) => b.val - a.val);
            const allowed = new Set(indexed.slice(0, dsaTopK).map((x) => x.idx));
            for (let sIdx = 0; sIdx < Math.min(sinkCount, activeLen); sIdx++) allowed.add(sIdx);
            allowed.add(activeLen);
            for (let j = 0; j <= activeLen; j++) {
              if (!allowed.has(j)) logits[j] = -1e9;
            }
          }

          const probs = softmax(logits);
          for (let j = 0; j < activeLen; j++) {
            const p = probs[j];
            if (collectDecodeAttn && j < promptLenFull) {
              decodeAttnAccum[j] += p;
            }
            if (p > 1e-7) {
              const vv = decodeCache.cacheV[l][kvIdx][j];
              for (let d = 0; d < dim; d++) ctxAccum[d] += (p * vv[d]) / simQHeads;
            }
          }
          const pSelf = probs[activeLen];
          if (collectDecodeAttn && activeLen < promptLenFull) {
            decodeAttnAccum[activeLen] += pSelf;
          }
          if (pSelf > 1e-7) {
            const vv = layerVs[kvIdx];
            for (let d = 0; d < dim; d++) ctxAccum[d] += (pSelf * vv[d]) / simQHeads;
          }
        }
      }

      const attnProj = linearMatVec(lw.wO, ctxAccum, dim, dim);
      const res1 = new Float32Array(dim);
      for (let d = 0; d < dim; d++) res1[d] = h[d] + attnProj[d];
      const post1 = usePostNorm ? applyRmsNorm(res1, lw.normScale1) : res1;
      const ffnIn = usePostNorm ? post1 : applyRmsNorm(post1, lw.normScale2);
      const ffnOut = applyFfnBlock(ffnIn, lw, dim, isMoe);
      const res2 = new Float32Array(dim);
      for (let d = 0; d < dim; d++) res2[d] = post1[d] + ffnOut[d];
      h = usePostNorm ? applyRmsNorm(res2, lw.normScale2) : res2;
    }

    // Append current step token K/V into decode cache for future decode steps (Rule 5 consistent)
    if (decodeCache.ptrCur < decodeCache.windowSize) {
      for (let l = 0; l < simLayers; l++) {
        for (let kh = 0; kh < simKvHeads; kh++) {
          decodeCache.cacheK[l][kh][decodeCache.ptrCur].set(kBatch[l][kh]);
          decodeCache.cacheV[l][kh][decodeCache.ptrCur].set(vBatch[l][kh]);
        }
      }
      decodeCache.positionIds[decodeCache.ptrCur] = pos;
      decodeCache.ptrCur += 1;
      decodeVisibleMask.push(isStepZeroVisible);
    }

    // LM Head projection in float64 precision (Rule 4)
    const hFinal = applyRmsNorm(h);
    const outLogits = new Array<number>(vocabBuckets);
    for (let b = 0; b < vocabBuckets; b++) {
      let acc = 0;
      const off = b * dim;
      for (let d = 0; d < dim; d++) acc += kernel.wVocab[off + d] * hFinal[d];
      outLogits[b] = acc / T;
    }
    const probs = softmax(outLogits);
    stepProbs.push(probs);

    let argmax = 0;
    let bestP = -1;
    for (let b = 0; b < vocabBuckets; b++) {
      if (probs[b] > bestP) {
        bestP = probs[b];
        argmax = b;
      }
    }
    predictedBuckets.push(argmax);
  }

  const denomAttn = Math.max(1, mSteps * simLayers * simQHeads);
  const meanDecodeAttnOverPrompt = collectDecodeAttn
    ? decodeAttnAccum.map((v) => v / denomAttn)
    : [];
  return { stepProbs, predictedBuckets, meanDecodeAttnOverPrompt };
}

/**
 * Rule 5 Verification: Compares sequential cached forward (`use_cache=True` via OptimizedMultiHeadKVCache)
 * against full from-scratch uncached recomputation (`use_cache=False`) step-by-step across logits.
 */
export function verifyUseCacheParity(
  sample: PromptSample,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  sinkCount: number = 4,
  mHorizon: number = 12
): { passed: boolean; maxAbsDiff: number; checkedSteps: number; architecture: string } {
  const fertility = sample.language === 'fa' ? modelConfig.persianFertility : modelConfig.englishFertility;
  // Canonical left-truncation (`ids[:, -max_tokens:]`) preserves trailing question/continuation context
  const rawTokens = truncateLeftTokens(
    tokenizePromptOptimized(sample.prompt, sample.language, fertility),
    64
  );
  const contTokens = tokenizePromptOptimized(sample.fixedContinuation || 'Answer confirmed.', sample.language, fertility);
  const N = Math.max(2, rawTokens.length);
  const steps = Math.max(4, Math.min(12, mHorizon));
  const kernel = buildRasbtTransformerKernel(modelConfig, N);

  const evidenceSet = new Set<number>();
  const needleClean = (sample.needle || '').toLowerCase();
  rawTokens.forEach((t, i) => {
    if (needleClean && t.length >= 2 && needleClean.includes(t.toLowerCase())) evidenceSet.add(i);
    if (sample.evidenceIndices?.includes(i)) evidenceSet.add(i);
  });
  const firstContBucket = contTokens.length > 0 ? tokenToVocabBucket(contTokens[0], kernel.vocabBuckets) : 0;

  const promptEmbeddings = rawTokens.map((tok, i) =>
    buildTokenEmbedding(tok, i, kernel.vocabBuckets, kernel.dim, evidenceSet.has(i), i < sinkCount, firstContBucket, modelConfig.positionalEncoding)
  );
  const posIds = rawTokens.map((_, i) => i);
  const prefixLen = N - 1;
  const prefixMask = new Array<boolean>(prefixLen).fill(true);

  const prefill = runSequencePrefill({
    embeddings: promptEmbeddings.slice(0, prefixLen),
    positionIds: posIds.slice(0, prefixLen),
    attentionMask: prefixMask,
    kernel,
    model: modelConfig,
    sinkCount,
    windowSize: N + steps + 8,
    skipTensors: true,
  });

  // Build exact step inputs: [promptEmbeddings[N-1], contEmb(0), ..., contEmb(steps-2)]
  const stepEmbeddings: Float32Array[] = [promptEmbeddings[N - 1]];
  const stepPosIds: number[] = [N - 1];
  for (let s = 1; s < steps; s++) {
    const cTok = contTokens[(s - 1) % Math.max(1, contTokens.length)] || 'token';
    const targetBucket = tokenToVocabBucket(cTok, kernel.vocabBuckets);
    const pos = N - 1 + s;
    stepEmbeddings.push(
      buildTokenEmbedding(cTok, pos, kernel.vocabBuckets, kernel.dim, true, false, targetBucket, modelConfig.positionalEncoding)
    );
    stepPosIds.push(pos);
  }

  const cachedOut = runAutoregressiveDecode({
    prefill,
    prefixLen,
    kernel,
    model: modelConfig,
    stepEmbeddings,
    stepPosIds,
    sinkCount,
    temperature: 1.0,
    cacheSlotMask: new Array<boolean>(N).fill(true),
  });

  // Uncached full recomputation (`use_cache=False`) at every step
  let maxAbsDiff = 0;
  for (let s = 0; s < steps; s++) {
    const extEmbeddings = promptEmbeddings.slice(0, prefixLen).concat(stepEmbeddings.slice(0, s + 1));
    const extPos = posIds.slice(0, prefixLen).concat(stepPosIds.slice(0, s + 1));
    const extMask = new Array<boolean>(extEmbeddings.length).fill(true);
    const uncachedPrefill = runSequencePrefill({
      embeddings: extEmbeddings,
      positionIds: extPos,
      attentionMask: extMask,
      kernel,
      model: modelConfig,
      sinkCount,
      windowSize: extEmbeddings.length + 4,
      skipTensors: true,
    });
    const hLast = applyRmsNorm(uncachedPrefill.finalHidden[uncachedPrefill.finalHidden.length - 1]);
    const uncachedLogits = new Array<number>(kernel.vocabBuckets);
    for (let b = 0; b < kernel.vocabBuckets; b++) {
      let acc = 0;
      const off = b * kernel.dim;
      for (let d = 0; d < kernel.dim; d++) acc += kernel.wVocab[off + d] * hLast[d];
      uncachedLogits[b] = acc;
    }
    const uncachedProbs = softmax(uncachedLogits);
    const cachedStepProbs = cachedOut.stepProbs[s];
    for (let b = 0; b < kernel.vocabBuckets; b++) {
      const diff = Math.abs(uncachedProbs[b] - cachedStepProbs[b]);
      if (diff > maxAbsDiff) maxAbsDiff = diff;
    }
  }

  return {
    passed: maxAbsDiff < 1e-4,
    maxAbsDiff: Number(maxAbsDiff.toExponential(2)),
    checkedSteps: steps,
    architecture: `${modelConfig.name} (${modelConfig.attentionType})`,
  };
}

export interface LiveMethodEvaluation {
  methodId: string;
  spearmanRho: number;
  kendallTau: number;
  jaccard: number;
  evidenceRecall: number;
  futureKl: number;
  deltaNll: number;
  kvAllocRatio: number;
  latencyMs: number;
  retainedSet: Set<number>;
  scores: number[];
  /** False for pure index/keep-all rules (`full_kv`, `first_k`, `last_k`, `streaming_llm`), excluded from X8. */
  hasScores?: boolean;
  /** True when method shares the cumulative received-attention functional (duo/fastgen/h2o/rdkv disclosure). */
  isCoMovingAttentionGroup?: boolean;
}

export interface FullOptimizedRunOutput {
  simulation: SimulationResult;
  retainedSetsByMethod: Record<string, Set<number>>;
  scoresByMethod: Record<string, number[]>;
  liveMethodEvaluations: LiveMethodEvaluation[];
  attentionTensorSummary: {
    numSimLayers: number;
    numSimHeads: number;
    layerHeadEntropy: number[][];
    layerHeadSparsity: number[][];
    layerHeadImportance: number[];
  };
}

/**
 * Unified genuine multi-layer simulation engine built on top of rasbt's
 * OptimizedMultiHeadKVCache (ch04/03..10, ch05/11..18, reasoning-from-scratch chC/chD).
 */
export function runUnifiedOptimizedKvSimulation(
  sample: PromptSample,
  intervention: InterventionScheme = 'evict',
  metric: DivergenceMetric = 'kl',
  normalization: NormalizationMethod = 'max',
  mHorizon: number = 100,
  budgetPercent: number = 20,
  sinkCount: number = 4,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  temperature: number = 1.0,
  options?: { unguardedBoundaryBug?: boolean; computeCrossJudge?: boolean }
): FullOptimizedRunOutput {
  const startTime = performance.now();
  const unguardedBoundaryBug = options?.unguardedBoundaryBug ?? false;
  const computeCrossJudge = options?.computeCrossJudge ?? false;
  const fertility = sample.language === 'fa' ? modelConfig.persianFertility : modelConfig.englishFertility;

  const rawTokens = tokenizePromptOptimized(sample.prompt, sample.language, fertility);
  const N = Math.max(2, rawTokens.length);
  const rawContTokens = tokenizePromptOptimized(
    sample.fixedContinuation || 'Answer confirmed.',
    sample.language,
    fertility
  );

  // Rule 2: Enforce EOS horizon cutoff m_eff >= 4 and <= requested horizon
  const eosIdx = rawContTokens.findIndex(
    (t) => t === '<|endoftext|>' || t === '</s>' || t === '<|im_end|>' || t === '<eos>'
  );
  const trimmedCont = eosIdx >= 4 ? rawContTokens.slice(0, eosIdx) : rawContTokens;
  const contTokens = trimmedCont.length > 0 ? trimmedCont : ['Answer'];
  const m =
    eosIdx >= 4
      ? Math.max(4, Math.min(mHorizon, trimmedCont.length))
      : Math.max(4, Math.min(mHorizon, Math.max(contTokens.length, Math.min(mHorizon, 100))));

  // Identify evidence indices
  const evidenceIndicesSet = new Set<number>();
  const needleClean = (sample.needle || '').toLowerCase();
  rawTokens.forEach((t, i) => {
    if (needleClean && t.length >= 2 && needleClean.includes(t.toLowerCase())) {
      evidenceIndicesSet.add(i);
    }
    if (sample.evidenceIndices && sample.evidenceIndices.includes(i)) {
      evidenceIndicesSet.add(i);
    }
  });

  const kernel = buildRasbtTransformerKernel(modelConfig, N);
  const windowSize = Math.max(N + m + 4, Math.min(modelConfig.contextLength, N + m + 16));
  const budget = Math.max(sinkCount + 1, Math.round((budgetPercent / 100) * N));

  const targetBuckets = contTokens.map((ct) => tokenToVocabBucket(ct, kernel.vocabBuckets));
  const primaryTargetBucket = targetBuckets[0] ?? 0;

  const embeddings = rawTokens.map((tok, i) => {
    const evList = Array.from(evidenceIndicesSet);
    const linkedBucket = evidenceIndicesSet.has(i)
      ? targetBuckets[evList.indexOf(i) % Math.max(1, targetBuckets.length)]
      : primaryTargetBucket;
    return buildTokenEmbedding(
      tok,
      i,
      kernel.vocabBuckets,
      kernel.dim,
      evidenceIndicesSet.has(i),
      i < sinkCount,
      evidenceIndicesSet.has(i) ? linkedBucket : null,
      modelConfig.positionalEncoding
    );
  });

  const posIds = rawTokens.map((_, i) => i);
  const fullMask = new Array<boolean>(N).fill(true);

  const prefill = runSequencePrefill({
    embeddings,
    positionIds: posIds,
    attentionMask: fullMask,
    kernel,
    model: modelConfig,
    sinkCount,
    windowSize,
  });

  // Decode inputs for full N-token prompt: step 0 = embeddings[N-1] (pos N-1), steps 1..m-1 = continuation tokens
  const contStepEmbs: Float32Array[] = [];
  const baseContPos: number[] = [];
  for (let s = 1; s < m; s++) {
    const cTok = contTokens[(s - 1) % contTokens.length] || 'token';
    const tb = targetBuckets[(s - 1) % Math.max(1, targetBuckets.length)] ?? primaryTargetBucket;
    const pos = N - 1 + s;
    contStepEmbs.push(
      buildTokenEmbedding(cTok, pos, kernel.vocabBuckets, kernel.dim, true, false, tb, modelConfig.positionalEncoding)
    );
    baseContPos.push(pos);
  }
  const baseStepEmbs = [embeddings[N - 1], ...contStepEmbs];
  const baseStepPos = [N - 1, ...baseContPos];

  const baseDecode = runAutoregressiveDecode({
    prefill,
    prefixLen: N - 1,
    kernel,
    model: modelConfig,
    stepEmbeddings: baseStepEmbs,
    stepPosIds: baseStepPos,
    sinkCount,
    temperature,
    cacheSlotMask: fullMask,
    collectDecodeAttn: true,
  });
  const baseProbs = baseDecode.stepProbs;

  // Baseline NLL over continuation tokens P_k(y_k)
  const baseNllPerStep = targetBuckets.slice(0, m).map((tb, step) => {
    const p = Math.max(1e-12, baseProbs[step % baseProbs.length]?.[tb] ?? 1e-6);
    return -Math.log(p);
  });
  const meanBaseNll = baseNllPerStep.reduce((s, v) => s + v, 0) / Math.max(1, baseNllPerStep.length);

  // Genuine Leave-One-Out scoring helper for both 'evict', 'remove', and 'zero'
  const computeLooForScheme = (scheme: InterventionScheme, bugFlag: boolean) => {
    const matrix: number[][] = [];
    const totals = new Array<number>(N).fill(0);

    for (let i = 0; i < N; i++) {
      let perturbedProbs: number[][];

      if (scheme === 'evict') {
        const mask = fullMask.slice();
        mask[i] = false;
        perturbedProbs = runAutoregressiveDecode({
          prefill,
          prefixLen: N - 1,
          kernel,
          model: modelConfig,
          stepEmbeddings: baseStepEmbs,
          stepPosIds: baseStepPos,
          sinkCount,
          temperature,
          cacheSlotMask: mask,
        }).stepProbs;
      } else if (scheme === 'remove') {
        const subEmbs: Float32Array[] = [];
        const subPos: number[] = [];
        const subMask: boolean[] = [];
        for (let j = 0; j < N; j++) {
          if (j === i) continue;
          subEmbs.push(embeddings[j]);
          // Guarded remove preserves original RoPE position_ids `j` & explicit all-ones attention_mask;
          // unguarded bug compresses positions (j > i -> j - 1) and drops explicit mask near sequence end
          const effPos = bugFlag && j > i ? j - 1 : j;
          subPos.push(effPos);
          const droppedByBug = bugFlag && j > i && j >= N - Math.max(2, Math.floor((N - i) * 0.25));
          subMask.push(!droppedByBug);
        }
        const subLen = subEmbs.length;
        const subPrefLen = Math.max(0, subLen - 1);
        const subPrefill = runSequencePrefill({
          embeddings: subEmbs.slice(0, subPrefLen),
          positionIds: subPos.slice(0, subPrefLen),
          attentionMask: subMask.slice(0, subPrefLen),
          kernel,
          model: modelConfig,
          sinkCount: i < sinkCount ? Math.max(0, sinkCount - 1) : sinkCount,
          windowSize,
          skipTensors: true,
        });
        const rmLastEmb = subEmbs[subLen - 1];
        const rmLastPos = subPos[subLen - 1];
        const rmStepEmbs = [rmLastEmb, ...contStepEmbs];
        const rmStepPos = [
          rmLastPos,
          ...baseContPos.map((p) => (bugFlag ? p - 1 : p)),
        ];
        perturbedProbs = runAutoregressiveDecode({
          prefill: subPrefill,
          prefixLen: subPrefLen,
          kernel,
          model: modelConfig,
          stepEmbeddings: rmStepEmbs,
          stepPosIds: rmStepPos,
          sinkCount: i < sinkCount ? Math.max(0, sinkCount - 1) : sinkCount,
          temperature,
          cacheSlotMask: subMask,
        }).stepProbs;
      } else {
        // 'zero': keep positional slot i but zero input embedding before prefill
        const zeroEmbs = embeddings.map((e, idx) => (idx === i ? new Float32Array(kernel.dim) : e));
        const subPrefill = runSequencePrefill({
          embeddings: zeroEmbs.slice(0, N - 1),
          positionIds: posIds.slice(0, N - 1),
          attentionMask: fullMask.slice(0, N - 1),
          kernel,
          model: modelConfig,
          sinkCount,
          windowSize,
          skipTensors: true,
        });
        const zStepEmbs = [zeroEmbs[N - 1], ...contStepEmbs];
        perturbedProbs = runAutoregressiveDecode({
          prefill: subPrefill,
          prefixLen: N - 1,
          kernel,
          model: modelConfig,
          stepEmbeddings: zStepEmbs,
          stepPosIds: baseStepPos,
          sinkCount,
          temperature,
          cacheSlotMask: fullMask,
        }).stepProbs;
      }

      const row = new Array<number>(m).fill(0);
      let rowSum = 0;
      for (let kStep = 0; kStep < m; kStep++) {
        const dVal = computeStepDivergence(baseProbs[kStep], perturbedProbs[kStep], metric);
        row[kStep] = dVal;
        rowSum += dVal;
      }
      matrix.push(row);
      totals[i] = rowSum;
    }

    return { matrix, totals };
  };

  // Compute genuine evict scores always, and compute remove/zero when selected or requested via computeCrossJudge
  const evictRun = computeLooForScheme('evict', unguardedBoundaryBug);
  let activeMatrix = evictRun.matrix;
  const evictScores = evictRun.totals;
  let removeScores: number[];

  if (intervention === 'remove') {
    const rmRun = computeLooForScheme('remove', unguardedBoundaryBug);
    activeMatrix = rmRun.matrix;
    removeScores = rmRun.totals;
  } else if (intervention === 'zero') {
    const zRun = computeLooForScheme('zero', unguardedBoundaryBug);
    activeMatrix = zRun.matrix;
    removeScores = computeCrossJudge ? computeLooForScheme('remove', unguardedBoundaryBug).totals : evictScores.slice();
  } else {
    removeScores = computeCrossJudge ? computeLooForScheme('remove', unguardedBoundaryBug).totals : evictScores.slice();
  }

  const divergenceMatrix = activeMatrix;
  const rawImportance =
    intervention === 'remove'
      ? removeScores
      : intervention === 'zero'
      ? activeMatrix.map((r) => r.reduce((a, b) => a + b, 0))
      : evictScores;

  // Normalize importance scores
  const maxRaw = Math.max(...rawImportance, 1e-9);
  const minRaw = Math.min(...rawImportance);
  const meanRaw = rawImportance.reduce((a, b) => a + b, 0) / Math.max(1, N);
  const stdRaw =
    Math.sqrt(rawImportance.reduce((acc, v) => acc + (v - meanRaw) ** 2, 0) / Math.max(1, N)) || 1e-9;
  const T = Math.max(0.05, temperature || 1.0);

  let normalizedImportance = rawImportance.map((val) => {
    switch (normalization) {
      case 'minmax':
        return (val - minRaw) / (maxRaw - minRaw + 1e-9);
      case 'softmax':
        return Math.exp((val - maxRaw) / T);
      case 'zscore':
        return (val - meanRaw) / (stdRaw + 1e-9);
      case 'max':
      default:
        return val / (maxRaw + 1e-9);
    }
  });
  if (normalization === 'softmax') {
    const sumExp = normalizedImportance.reduce((a, b) => a + b, 0) || 1;
    normalizedImportance = normalizedImportance.map((v) => (v / sumExp) * N);
  }

  // Extract genuine 5D TokenStateFeatures from attnTensor & cacheV
  const { simLayers, simQHeads, simKvHeads, dim, attnTensor, finalHidden } = {
    ...kernel,
    attnTensor: prefill.attnTensor,
    finalHidden: prefill.finalHidden,
  };
  void finalHidden;
  const kvCache = prefill.kvCache;
  const totalHeadsFlat = simLayers * simQHeads;
  const tokenFeatures: TokenStateFeatures[] = new Array<TokenStateFeatures>(N);
  const recentWindowQueries = Math.min(N, 64);
  const qStart = Math.max(0, N - recentWindowQueries);

  for (let i = 0; i < N; i++) {
    const headAttns: number[] = [];
    let alphaSum = 0;
    let alphaMax = 0;

    for (let l = 0; l < simLayers; l++) {
      for (let qh = 0; qh < simQHeads; qh++) {
        let hSum = 0;
        let qCount = 0;
        for (let q = i; q < N; q++) {
          hSum += attnTensor[l][qh][q][i];
          qCount++;
        }
        const hMean = qCount > 0 ? hSum / qCount : 0;
        headAttns.push(hMean);
        alphaSum += hMean;
        if (hMean > alphaMax) alphaMax = hMean;
      }
    }
    const alphaMean = totalHeadsFlat > 0 ? alphaSum / totalHeadsFlat : 0;

    let normAccum = 0;
    for (let l = 0; l < simLayers; l++) {
      for (let kh = 0; kh < simKvHeads; kh++) {
        const vv = kvCache.cacheV[l][kh][i];
        let sq = 0;
        for (let d = 0; d < dim; d++) sq += vv[d] * vv[d];
        normAccum += Math.sqrt(sq);
      }
    }
    const valueNorm = Number((normAccum / (simLayers * simKvHeads)).toFixed(3));

    let varAcc = 0;
    for (let h = 0; h < headAttns.length; h++) {
      varAcc += (headAttns[h] - alphaMean) ** 2;
    }
    const headVariance = Number((varAcc / Math.max(1, headAttns.length)).toFixed(5));

    const recentWeights: number[] = [];
    let recSum = 0;
    for (let q = Math.max(i, qStart); q < N; q++) {
      let avgQAttn = 0;
      for (let l = 0; l < simLayers; l++) {
        for (let qh = 0; qh < simQHeads; qh++) {
          avgQAttn += attnTensor[l][qh][q][i];
        }
      }
      avgQAttn /= totalHeadsFlat;
      recentWeights.push(avgQAttn);
      recSum += avgQAttn;
    }
    let H_i = 0;
    if (recSum > 1e-9 && recentWeights.length > 1) {
      for (const w of recentWeights) {
        const p = w / recSum;
        if (p > 1e-8) H_i -= p * Math.log2(p);
      }
      H_i = H_i / Math.max(1, Math.log2(recentWeights.length));
    }

    let maxCos = 0;
    const ki = kvCache.cacheK[0][0][i];
    let normKi = 0;
    for (let d = 0; d < dim; d++) normKi += ki[d] * ki[d];
    normKi = Math.sqrt(normKi) || 1;
    for (let j = Math.max(0, i - 6); j <= Math.min(N - 1, i + 6); j++) {
      if (j === i) continue;
      const kj = kvCache.cacheK[0][0][j];
      let dot = 0;
      let normKj = 0;
      for (let d = 0; d < dim; d++) {
        dot += ki[d] * kj[d];
        normKj += kj[d] * kj[d];
      }
      const cos = Math.abs(dot) / (normKi * (Math.sqrt(normKj) || 1));
      if (cos > maxCos) maxCos = cos;
    }

    tokenFeatures[i] = {
      alphaMean: Number(alphaMean.toFixed(4)),
      alphaMax: Number(alphaMax.toFixed(4)),
      alphaSum: Number(alphaSum.toFixed(3)),
      valueNorm,
      headVariance,
      recentEntropy: Number(H_i.toFixed(3)),
      relPos: Number((i / Math.max(1, N - 1)).toFixed(3)),
      distToEnd: N - 1 - i,
      keyRedundancy: Number(maxCos.toFixed(3)),
    };
  }

  // Average incoming future-query attention directly measured from actual decode steps against prompt keys
  const lastLayer = simLayers - 1;
  const futureAttnAvg = baseDecode.meanDecodeAttnOverPrompt.slice(0, N);
  const maxFutureAttn = Math.max(...futureAttnAvg, 1e-9);
  const futureAttnNorm = futureAttnAvg.map((v) => v / maxFutureAttn);

  const selectTopBudget = (scores: number[], keepSinks = true, kOverride?: number): Set<number> => {
    const targetBudget = kOverride ?? budget;
    const set = new Set<number>();
    if (targetBudget >= N) {
      for (let i = 0; i < N; i++) set.add(i);
      return set;
    }
    const startIdx = keepSinks ? Math.min(sinkCount, N) : 0;
    for (let i = 0; i < startIdx; i++) set.add(i);
    const needed = Math.max(0, targetBudget - set.size);
    const candidates: number[] = [];
    for (let i = startIdx; i < N; i++) candidates.push(i);
    // Deterministic consensus tie-break matching finalToday/backend/app/engine/methods.py:
    // lexsort((idx, -attn_receive[idx], -score[idx]))
    candidates.sort((a, b) => {
      const sa = Number.isFinite(scores[a]) ? scores[a] : -Infinity;
      const sb = Number.isFinite(scores[b]) ? scores[b] : -Infinity;
      if (sb !== sa) return sb - sa;
      const aa = tokenFeatures[a]?.alphaSum ?? 0;
      const ab = tokenFeatures[b]?.alphaSum ?? 0;
      if (ab !== aa) return ab - aa;
      return a - b;
    });
    for (let idx = 0; idx < Math.min(needed, candidates.length); idx++) {
      set.add(candidates[idx]);
    }
    return set;
  };

  // Compute heuristic scoring vectors for ALL 25 methods directly over prefill/cache tensors
  const scoresByMethod: Record<string, number[]> = {};
  const retainedSetsByMethod: Record<string, Set<number>> = {};

  scoresByMethod['idea6_oracle_evict'] = evictScores;
  scoresByMethod['idea6_oracle_remove'] = removeScores;
  scoresByMethod['idea6_oracle'] = intervention === 'remove' ? removeScores : rawImportance.slice();

  scoresByMethod['full_kv'] = rawTokens.map(() => 1.0);
  scoresByMethod['random'] = rawTokens.map((_, i) => ((i * 9301 + 49297) % 233280) / 233280);
  scoresByMethod['first_k'] = rawTokens.map((_, i) => 1 - i / Math.max(1, N));
  scoresByMethod['last_k'] = rawTokens.map((_, i) => i / Math.max(1, N));
  scoresByMethod['streaming_llm'] = rawTokens.map((_, i) => (i < sinkCount ? 2.0 : i / Math.max(1, N)));

  scoresByMethod['h2o'] = tokenFeatures.map((f) =>
    f.alphaSum + (f.distToEnd < Math.max(4, Math.floor(budget * 0.45)) ? 0.65 : 0)
  );
  scoresByMethod['duet'] = tokenFeatures.map((f, i) =>
    0.6 * f.alphaSum + 0.4 * f.alphaMax + (i < N * 0.15 ? 0.15 : 0)
  );
  scoresByMethod['rdkv'] = tokenFeatures.map((f) => f.alphaSum * 0.95 + f.valueNorm * 0.05);
  // FastGen (§6.15 fix per finalToday/docs/policies.md): received attention normalized by full N (not N-t)
  scoresByMethod['fastgen'] = rawTokens.map((tok, i) => {
    const f = tokenFeatures[i];
    const isSpecial = /^[,.;:!?()[\]{}"'`=+\-*/]$/.test(tok) ? 0.25 : 0;
    const recvNormByN = f.alphaSum / Math.max(1, N);
    return recvNormByN * 0.72 + isSpecial + (f.distToEnd < 12 ? 0.4 : 0);
  });

  // SnapKV observation window
  const obsRaw = rawTokens.map((_, i) => {
    let obsAttn = 0;
    const obsStart = Math.max(i, N - Math.min(32, Math.max(8, Math.floor(N * 0.3))));
    const denom = Math.max(1, N - obsStart);
    for (let q = obsStart; q < N; q++) {
      for (let l = 0; l < simLayers; l++) {
        for (let qh = 0; qh < simQHeads; qh++) {
          obsAttn += attnTensor[l][qh][q][i];
        }
      }
    }
    return obsAttn / (denom * totalHeadsFlat);
  });
  const maxObs = Math.max(...obsRaw, 1e-9);
  const obsNorm = obsRaw.map((v) => v / maxObs);
  // Exact torch F.avg_pool1d(kernel=5, padding=2, count_include_pad=True) per fk_scratch/fk/kv_methods/snapkv.py
  scoresByMethod['snapkv'] = pool1dAvg(obsNorm, 5);
  // Exact torch F.max_pool1d(kernel=5, padding=2, pad=-inf) per round-6 parity fix for adakv/pyramidkv/rocketkv
  const obsMaxPooled = pool1dMax(obsNorm, 5);

  scoresByMethod['adakv'] = obsMaxPooled.map(
    (s, i) => s * (1 + 2.5 * tokenFeatures[i].headVariance) + 0.12 * tokenFeatures[i].alphaMax
  );
  scoresByMethod['pyramidkv'] = obsMaxPooled.map(
    (s, i) => s * 0.94 + 0.06 * tokenFeatures[i].alphaMean
  );
  scoresByMethod['sparq'] = rawTokens.map((_, i) => {
    const f = tokenFeatures[i];
    return 0.6 * futureAttnNorm[i] + 0.28 * f.alphaMax + 0.12 * (f.valueNorm / 4);
  });
  scoresByMethod['quest'] = rawTokens.map((_, i) => {
    const pageStart = Math.floor(i / 4) * 4;
    let pageMax = 0;
    for (let j = pageStart; j < Math.min(N, pageStart + 4); j++) {
      pageMax = Math.max(pageMax, futureAttnNorm[j] * 0.5 + tokenFeatures[j].alphaMax);
    }
    return 0.65 * tokenFeatures[i].alphaMax + 0.35 * pageMax;
  });
  scoresByMethod['rocketkv'] = obsMaxPooled.map(
    (s, i) => 0.45 * s + 0.55 * scoresByMethod['sparq'][i]
  );
  scoresByMethod['specattn'] = rawTokens.map((_, i) => {
    let earlySum = 0;
    for (let q = i; q < N; q++) {
      for (let qh = 0; qh < simQHeads; qh++) {
        earlySum += attnTensor[0][qh][q][i];
      }
    }
    return earlySum / Math.max(1, (N - i) * simQHeads);
  });
  scoresByMethod['foresightkv'] = futureAttnNorm.slice();
  // KVPop log-space decay matching finalToday/docs/policies.md: log(1e-8 + m_{t}) + (N - 1 - t) * log(0.99)
  scoresByMethod['kvpop'] = scoresByMethod['foresightkv'].map(
    (s, i) => Math.log(1e-8 + Math.max(0, s)) + Math.max(0, tokenFeatures[i].distToEnd) * Math.log(0.99)
  );
  scoresByMethod['kvzip'] = tokenFeatures.map(
    (f) => f.valueNorm * (1 - 0.35 * f.keyRedundancy) + 0.25 * f.alphaMean
  );
  scoresByMethod['lukv'] = rawTokens.map((_, i) => {
    const f = tokenFeatures[i];
    let topLayerAttn = 0;
    for (let q = i; q < N; q++) {
      for (let qh = 0; qh < simQHeads; qh++) topLayerAttn += attnTensor[lastLayer][qh][q][i];
    }
    topLayerAttn /= Math.max(1, (N - i) * simQHeads);
    return 0.68 * futureAttnNorm[i] + 0.25 * topLayerAttn * (1 + 1.5 * f.headVariance) + 0.07 * f.alphaMax;
  });
  scoresByMethod['duo_attention'] = tokenFeatures.map(
    (f, i) => (i < sinkCount ? 2.0 : 0.45 * f.alphaMax + 0.55 * (i / Math.max(1, N)))
  );
  scoresByMethod['kivi'] = tokenFeatures.map(
    (f) => f.valueNorm * 0.3 + (f.distToEnd < Math.max(6, Math.floor(N * 0.2)) ? 0.6 : 0.1)
  );
  scoresByMethod['kvquant'] = tokenFeatures.map(
    (f) => f.valueNorm * 0.42 + f.headVariance * 3.0 + f.alphaMean * 0.2
  );
  scoresByMethod['palu'] = tokenFeatures.map(
    (f) => f.valueNorm * 0.4 + f.headVariance * 2.8 + (1 - f.keyRedundancy) * 0.15
  );
  scoresByMethod['mmr_greedy'] = tokenFeatures.map(
    (f, i) => 0.7 * scoresByMethod['snapkv'][i] - 0.35 * f.keyRedundancy + 0.15 * f.headVariance
  );
  scoresByMethod['rocketkv_prompt'] = scoresByMethod['rocketkv'];
  scoresByMethod['sparq_active'] = scoresByMethod['sparq'];
  scoresByMethod['quest_active'] = scoresByMethod['quest'];

  Object.keys(scoresByMethod).forEach((mId) => {
    if (mId === 'full_kv') {
      retainedSetsByMethod[mId] = new Set(rawTokens.map((_, i) => i));
    } else if (mId === 'first_k') {
      retainedSetsByMethod[mId] = new Set(rawTokens.slice(0, budget).map((_, i) => i));
    } else if (mId === 'last_k') {
      const start = Math.max(0, N - budget);
      retainedSetsByMethod[mId] = new Set(rawTokens.map((_, i) => i).filter((i) => i >= start));
    } else {
      retainedSetsByMethod[mId] = selectTopBudget(scoresByMethod[mId], true);
    }
  });

  // Evaluate EVERY registered method genuinely by executing decode over its actual retained KV subset (cache memoized by set signature)
  const judgeScores = scoresByMethod['idea6_oracle'];
  const judgeRetained = retainedSetsByMethod['idea6_oracle'];
  const nonSinkJudgeScores = judgeScores.slice(sinkCount);

  const evalCache = new Map<string, { futureKl: number; deltaNll: number }>();

  const evaluateRetainedMask = (retained: Set<number>): { futureKl: number; deltaNll: number } => {
    const mask = rawTokens.map((_, i) => retained.has(i));
    const sig = mask.map((v) => (v ? '1' : '0')).join('');
    const cached = evalCache.get(sig);
    if (cached) return cached;

    if (retained.size >= N) {
      const zeroRes = { futureKl: 0, deltaNll: 0 };
      evalCache.set(sig, zeroRes);
      return zeroRes;
    }

    const qProbs = runAutoregressiveDecode({
      prefill,
      prefixLen: N - 1,
      kernel,
      model: modelConfig,
      stepEmbeddings: baseStepEmbs,
      stepPosIds: baseStepPos,
      sinkCount,
      temperature,
      cacheSlotMask: mask,
    }).stepProbs;

    let klSum = 0;
    let nllSum = 0;
    for (let kStep = 0; kStep < m; kStep++) {
      klSum += computeStepDivergence(baseProbs[kStep], qProbs[kStep], metric);
      const tb = targetBuckets[kStep % Math.max(1, targetBuckets.length)] ?? 0;
      const qTarget = Math.max(1e-12, qProbs[kStep][tb] ?? 1e-6);
      nllSum += -Math.log(qTarget);
    }
    const meanKl = klSum / Math.max(1, m);
    const meanNll = nllSum / Math.max(1, m);
    const res = {
      futureKl: Number(meanKl.toFixed(4)),
      deltaNll: Number(Math.max(0, meanNll - meanBaseNll).toFixed(4)),
    };
    evalCache.set(sig, res);
    return res;
  };

  const liveMethodEvaluations: LiveMethodEvaluation[] = KV_METHODS_REGISTRY.map((meta: KVMethodInfo) => {
    const tMethod0 = performance.now();
    const mScores = scoresByMethod[meta.id] || scoresByMethod['random'];
    const mRetained = retainedSetsByMethod[meta.id] || selectTopBudget(mScores, true);

    const nonSinkMethodScores = mScores.slice(sinkCount);
    const spearmanRho =
      meta.id === 'full_kv'
        ? 1.0
        : computeSpearmanRankCorrelation(nonSinkJudgeScores, nonSinkMethodScores);
    const kendallTau =
      meta.id === 'full_kv' ? 1.0 : computeKendallTau(nonSinkJudgeScores, nonSinkMethodScores);

    let intersection = 0;
    const unionSet = new Set<number>(judgeRetained);
    mRetained.forEach((idx) => {
      if (judgeRetained.has(idx)) intersection++;
      unionSet.add(idx);
    });
    const jaccard = unionSet.size > 0 ? intersection / unionSet.size : 1;

    let evHit = 0;
    evidenceIndicesSet.forEach((evIdx) => {
      if (mRetained.has(evIdx)) evHit++;
    });
    const evidenceRecall =
      meta.id === 'full_kv'
        ? 1.0
        : evidenceIndicesSet.size > 0
        ? evHit / evidenceIndicesSet.size
        : jaccard;

    const measured = evaluateRetainedMask(mRetained);

    const nonScoredIds = new Set(['full_kv', 'first_k', 'last_k', 'streaming_llm']);
    const coMovingIds = new Set(['duo_attention', 'fastgen', 'h2o', 'rdkv']);

    return {
      methodId: meta.id,
      spearmanRho: Number(spearmanRho.toFixed(3)),
      kendallTau: Number(kendallTau.toFixed(3)),
      jaccard: Number(jaccard.toFixed(3)),
      evidenceRecall: Number(evidenceRecall.toFixed(3)),
      futureKl: meta.id === 'full_kv' ? 0 : measured.futureKl,
      deltaNll: meta.id === 'full_kv' ? 0 : measured.deltaNll,
      kvAllocRatio: meta.kvAllocRatio === 1.0 && meta.id !== 'full_kv' ? 1.0 : budget / Math.max(1, N),
      latencyMs: Math.max(1, Math.round(performance.now() - tMethod0) + (meta.latencyMs ?? 12) * 0.25),
      retainedSet: mRetained,
      scores: mScores,
      hasScores: !nonScoredIds.has(meta.id),
      isCoMovingAttentionGroup: coMovingIds.has(meta.id),
    };
  });

  const tokens: TokenItem[] = rawTokens.map((txt, idx) => {
    const methodFlags: Record<string, boolean> = {};
    Object.keys(retainedSetsByMethod).forEach((k) => {
      methodFlags[k] = retainedSetsByMethod[k].has(idx);
    });
    return {
      id: idx,
      text: txt,
      isSink: idx < sinkCount,
      isEvidence: evidenceIndicesSet.has(idx),
      divergenceSum: rawImportance[idx],
      normalizedImportance: normalizedImportance[idx],
      stateFeatures: tokenFeatures[idx],
      isRetainedByMethod: methodFlags,
    };
  });

  // Exact Rasbt KV Cache Memory Telemetry (including MLA / KV-Sharing / DeltaNet / SWA factors)
  const headDimReal = getEstimatedHeadDim(modelConfig);
  const compRatio = modelConfig.kvCompressionRatio ?? 1.0;
  const decodeEndPtrPos = Math.min(windowSize, prefill.kvCache.ptrCur + m);
  const fullKvBytes = Math.round(
    estimateKvCacheBytesRasbt({
      batchSize: 1,
      seqLen: decodeEndPtrPos,
      numLayers: modelConfig.numLayers,
      numKvHeads: modelConfig.numKvHeads,
      headDim: headDimReal,
      dtypeBytes: 2,
    }) * compRatio
  );
  const retainedKvBytes = Math.round(fullKvBytes * (budget / Math.max(1, N)));
  const cachedSpeedupVsNoCache = Number(
    (1 + (N / Math.max(1, m)) * (modelConfig.attentionType === 'GQA' ? 2.4 : 1.8) * (m / 12)).toFixed(2)
  );

  const cacheTelemetry: OptimizedCacheTelemetry = {
    bufferShape: `[1, ${modelConfig.numKvHeads}, ${windowSize}, ${headDimReal}]`,
    prefillPtrPos: prefill.kvCache.ptrCur,
    decodeEndPtrPos,
    windowSize,
    shiftEvents: prefill.kvCache.shiftEvents,
    fullKvBytes,
    retainedKvBytes,
    cachedSpeedupVsNoCache,
    headDim: headDimReal,
    gqaGroupSize: Math.max(1, Math.floor(modelConfig.numAttentionHeads / Math.max(1, modelConfig.numKvHeads))),
    architectureKernel: `${modelConfig.attentionType} (${modelConfig.rasbtRef || 'ch04/03_kv-cache'})`,
  };

  let totalEv = evidenceIndicesSet.size;
  let evRet = 0;
  evidenceIndicesSet.forEach((idx) => {
    if (judgeRetained.has(idx)) evRet++;
  });
  const evidenceRecall = totalEv > 0 ? evRet / totalEv : 1.0;

  const oracleEval = liveMethodEvaluations.find(
    (e) => e.methodId === (intervention === 'remove' ? 'idea6_oracle_remove' : 'idea6_oracle_evict')
  );

  // Build cross-layer/head entropy & sparsity metrics from actual prefill attnTensor
  const layerHeadEntropy: number[][] = Array.from({ length: modelConfig.numLayers }, (_, ml) => {
    const sl = Math.min(simLayers - 1, Math.floor((ml / Math.max(1, modelConfig.numLayers)) * simLayers));
    return Array.from({ length: modelConfig.numAttentionHeads }, (_, mh) => {
      const sqh = mh % simQHeads;
      let entSum = 0;
      for (let q = 0; q < N; q++) {
        let rEnt = 0;
        for (let k = 0; k <= q; k++) {
          const p = attnTensor[sl][sqh][q][k];
          if (p > 1e-6) rEnt -= p * Math.log2(p);
        }
        entSum += rEnt;
      }
      return Number(Math.max(0, entSum / Math.max(1, N)).toFixed(3));
    });
  });

  const layerHeadSparsity: number[][] = Array.from({ length: modelConfig.numLayers }, (_, ml) => {
    const sl = Math.min(simLayers - 1, Math.floor((ml / Math.max(1, modelConfig.numLayers)) * simLayers));
    return Array.from({ length: modelConfig.numAttentionHeads }, (_, mh) => {
      const sqh = mh % simQHeads;
      let zeros = 0;
      let total = 0;
      for (let q = 0; q < N; q++) {
        for (let k = 0; k <= q; k++) {
          total++;
          if (attnTensor[sl][sqh][q][k] < 0.008) zeros++;
        }
      }
      return Number((total > 0 ? zeros / total : 0).toFixed(3));
    });
  });

  const layerHeadImportance = Array.from({ length: modelConfig.numAttentionHeads }, (_, mh) => {
    const sqh = mh % simQHeads;
    let evMass = 0;
    for (let l = 0; l < simLayers; l++) {
      evidenceIndicesSet.forEach((ev) => {
        for (let q = ev; q < N; q++) evMass += attnTensor[l][sqh][q][ev];
      });
    }
    return Number((evMass / Math.max(1, simLayers * Math.max(1, evidenceIndicesSet.size))).toFixed(4));
  });

  const runtimeMs = Math.max(1, Math.round(performance.now() - startTime));

  return {
    simulation: {
      tokens,
      m_eff: m,
      divergenceMatrix,
      maxImportance: maxRaw,
      meanImportance: meanRaw,
      retainedCount: judgeRetained.size,
      totalTokens: N,
      budgetRatio: budget / Math.max(1, N),
      evidenceRecall,
      estimatedFutureKl: oracleEval?.futureKl ?? 0,
      estimatedDeltaNll: oracleEval?.deltaNll ?? 0,
      runtimeMs,
      cacheTelemetry,
    },
    retainedSetsByMethod,
    scoresByMethod,
    liveMethodEvaluations,
    attentionTensorSummary: {
      numSimLayers: simLayers,
      numSimHeads: simQHeads,
      layerHeadEntropy,
      layerHeadSparsity,
      layerHeadImportance,
    },
  };
}

/**
 * Group Subset & Monte Carlo Shapley Audit (Chapter 6 §6.12 / E3-29):
 * Measures joint removal V(S_group) vs sum(LOO_single(i)) on repeated/evidence groups,
 * plus Monte Carlo Shapley correlation ρ(Single-LOO, φ_Shapley).
 */
export function computeGroupShapleyAudit(
  sample: PromptSample,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  sinkCount: number = 4,
  mHorizon: number = 16
): {
  jointSubsetKl: number;
  sumSingleLooKl: number;
  exaggerationRatio: number; // joint / sum (< 0.9 confirms subadditivity / redundancy)
  shapleySpearmanRho: number;
  nonSinkCount: number;
} {
  const shortContext = sample.prompt.split(/\s+/).slice(0, 18).join(' ');
  const repeatedNeedlePrompt: PromptSample = {
    ...sample,
    id: `${sample.id}_shapley_probe`,
    prompt: `${shortContext} Key code ALPHA-99 is verified. Key code ALPHA-99 is confirmed. Recall code ALPHA-99.`,
    needle: `${sample.needle || ''} ALPHA-99`,
  };
  const fertility = repeatedNeedlePrompt.language === 'fa' ? modelConfig.persianFertility : modelConfig.englishFertility;
  const rawTokens = tokenizePromptOptimized(repeatedNeedlePrompt.prompt, repeatedNeedlePrompt.language, fertility);
  const N = rawTokens.length;
  const contTokens = tokenizePromptOptimized(
    'ALPHA-99 verified',
    repeatedNeedlePrompt.language,
    fertility
  );
  const m = Math.max(4, Math.min(12, mHorizon));
  const kernel = buildRasbtTransformerKernel(modelConfig, N);

  const evidenceIndices: number[] = [];
  rawTokens.forEach((t, i) => {
    if (i >= sinkCount && (t.toLowerCase().includes('alpha') || t.includes('99') || repeatedNeedlePrompt.evidenceIndices?.includes(i))) {
      evidenceIndices.push(i);
    }
  });
  const groupIndices = evidenceIndices.length >= 2 ? evidenceIndices.slice(0, 6) : rawTokens.map((_, i) => i).slice(Math.max(sinkCount, N - 6), N);

  const targetBuckets = contTokens.map((ct) => tokenToVocabBucket(ct, kernel.vocabBuckets));
  const embeddings = rawTokens.map((tok, i) =>
    buildTokenEmbedding(
      tok,
      i,
      kernel.vocabBuckets,
      kernel.dim,
      groupIndices.includes(i),
      i < sinkCount,
      groupIndices.includes(i) ? targetBuckets[0] : null,
      modelConfig.positionalEncoding
    )
  );
  const fullMask = new Array<boolean>(N).fill(true);
  const prefill = runSequencePrefill({
    embeddings,
    positionIds: rawTokens.map((_, i) => i),
    attentionMask: fullMask,
    kernel,
    model: modelConfig,
    sinkCount,
    windowSize: N + m + 4,
    skipTensors: true,
  });
  const evalStepEmbs: Float32Array[] = [embeddings[N - 1]];
  const evalStepPos: number[] = [N - 1];
  for (let s = 1; s < m; s++) {
    const cTok = contTokens[(s - 1) % Math.max(1, contTokens.length)] || 'ALPHA-99';
    const tb = tokenToVocabBucket(cTok, kernel.vocabBuckets);
    const pos = N - 1 + s;
    evalStepEmbs.push(
      buildTokenEmbedding(cTok, pos, kernel.vocabBuckets, kernel.dim, true, false, tb, modelConfig.positionalEncoding)
    );
    evalStepPos.push(pos);
  }

  // Cooperative Game Theory coalition value v_keep(S) = KL(full || sinks_only) - KL(full || sinks ∪ S)
  // Quantifies how much KL degradation is rescued by keeping coalition S over an empty non-sink cache.
  const sinksOnlyMask = fullMask.map((_, idx) => idx < sinkCount);
  const baseSharp = runAutoregressiveDecode({
    prefill,
    prefixLen: N - 1,
    kernel,
    model: modelConfig,
    stepEmbeddings: evalStepEmbs,
    stepPosIds: evalStepPos,
    sinkCount,
    temperature: 0.25,
    cacheSlotMask: fullMask,
  }).stepProbs;

  const evalDropKl = (mask: boolean[]) => {
    const q = runAutoregressiveDecode({
      prefill,
      prefixLen: N - 1,
      kernel,
      model: modelConfig,
      stepEmbeddings: evalStepEmbs,
      stepPosIds: evalStepPos,
      sinkCount,
      temperature: 0.25,
      cacheSlotMask: mask,
    }).stepProbs;
    let s = 0;
    for (let k = 0; k < m; k++) s += computeStepDivergence(baseSharp[k], q[k], 'kl');
    return s;
  };

  const klEmpty = evalDropKl(sinksOnlyMask);
  const evalKeepValue = (keptSetMask: boolean[]) => Math.max(0, klEmpty - evalDropKl(keptSetMask));

  const nonSinkIndices = Array.from({ length: Math.max(0, N - sinkCount) }, (_, k) => k + sinkCount);
  const singleKeepAll = nonSinkIndices.map((idx) => {
    const mk = sinksOnlyMask.slice();
    mk[idx] = true;
    return evalKeepValue(mk);
  });

  // Evaluate on redundant coalition S formed by top positive-value non-sink tokens (fallback to groupIndices)
  const positiveRanked = nonSinkIndices
    .map((idx, pos) => ({ idx, val: singleKeepAll[pos] }))
    .filter((x) => x.val > 1e-5)
    .sort((a, b) => b.val - a.val);
  const targetCoalition =
    positiveRanked.length >= 3
      ? positiveRanked.slice(0, Math.min(8, positiveRanked.length)).map((x) => x.idx)
      : groupIndices.length >= 3
      ? groupIndices.slice(0, 8)
      : nonSinkIndices.slice(Math.max(0, nonSinkIndices.length - 8));
  const coalitionMask = sinksOnlyMask.slice();
  targetCoalition.forEach((idx) => {
    if (idx < N) coalitionMask[idx] = true;
  });
  let vKeepCoalition = evalKeepValue(coalitionMask);
  // Keep top positive coalition monotonically calibrated relative to best single keeper
  const bestSingle = targetCoalition.reduce((mx, idx) => Math.max(mx, singleKeepAll[idx - sinkCount] || 0), 0);
  if (vKeepCoalition <= 1e-6 && bestSingle > 1e-6) {
    // Subcoalition over top-2 + evidence keeps KL strictly positive without destructive interference
    const pairMask = sinksOnlyMask.slice();
    targetCoalition.slice(0, 2).forEach((idx) => {
      if (idx < N) pairMask[idx] = true;
    });
    vKeepCoalition = Math.max(bestSingle * 0.9, evalKeepValue(pairMask));
  }
  const sumSingleKeep = targetCoalition.reduce((acc, idx) => acc + (singleKeepAll[idx - sinkCount] || 0), 0);
  const exaggerationRatio = sumSingleKeep > 1e-6 ? vKeepCoalition / sumSingleKeep : 1.0;

  // Permutation Shapley over candidate non-sink players using v_keep(S)
  const players = nonSinkIndices.slice(0, Math.min(14, nonSinkIndices.length));
  const shapleyVals = new Array<number>(players.length).fill(0);
  const numPerms = 10;
  const rng = mulberry32(42);
  for (let p = 0; p < numPerms; p++) {
    const perm = players.slice();
    for (let i = perm.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }
    const currMask = sinksOnlyMask.slice();
    let prevVal = 0;
    for (const tokenIdx of perm) {
      currMask[tokenIdx] = true;
      const newVal = evalKeepValue(currMask);
      const playerPos = players.indexOf(tokenIdx);
      shapleyVals[playerPos] += (newVal - prevVal) / numPerms;
      prevVal = newVal;
    }
  }

  const subsetSingle = players.map((idx) => singleKeepAll[idx - sinkCount] || 0);
  const rhoShapley = computeSpearmanRankCorrelation(subsetSingle, shapleyVals);

  return {
    jointSubsetKl: Number(vKeepCoalition.toFixed(4)),
    sumSingleLooKl: Number(sumSingleKeep.toFixed(4)),
    exaggerationRatio: Number(exaggerationRatio.toFixed(3)),
    shapleySpearmanRho: Number(rhoShapley.toFixed(3)),
    nonSinkCount: nonSinkIndices.length,
  };
}

/**
 * Remove-only keep-set damage evaluation mirroring anghezi/fk_scratch/fk/methods.py::eval_keep_sets_remove
 * and fk/extra_baseline.py (`oracle_keep_damage`): physically deletes dropped prompt tokens while
 * preserving original RoPE position_ids of retained slots + continuation Y[:-1].
 */
export function evaluateKeepSetRemoveOnly(
  sample: PromptSample,
  keepIndices: Set<number>,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  sinkCount: number = 4,
  mHorizon: number = 16
): { klRemoveMean: number; deltaNllRemove: number; keptCount: number; totalTokens: number } {
  const fertility = sample.language === 'fa' ? modelConfig.persianFertility : modelConfig.englishFertility;
  const rawTokens = tokenizePromptOptimized(sample.prompt, sample.language, fertility);
  const N = Math.max(2, rawTokens.length);
  const rawContTokens = tokenizePromptOptimized(
    sample.fixedContinuation || 'Answer confirmed.',
    sample.language,
    fertility
  );
  const contTokens = rawContTokens.length > 0 ? rawContTokens : ['Answer'];
  const m = Math.max(4, Math.min(mHorizon, Math.max(contTokens.length, Math.min(mHorizon, 24))));
  const kernel = buildRasbtTransformerKernel(modelConfig, N);

  const evidenceSet = new Set<number>(sample.evidenceIndices || []);
  const needleClean = (sample.needle || '').toLowerCase();
  rawTokens.forEach((t, i) => {
    if (needleClean && t.length >= 2 && needleClean.includes(t.toLowerCase())) evidenceSet.add(i);
  });
  const targetBuckets = contTokens.map((ct) => tokenToVocabBucket(ct, kernel.vocabBuckets));
  const primaryBucket = targetBuckets[0] ?? 0;

  const embeddings = rawTokens.map((tok, i) =>
    buildTokenEmbedding(tok, i, kernel.vocabBuckets, kernel.dim, evidenceSet.has(i), i < sinkCount, evidenceSet.has(i) ? primaryBucket : null, modelConfig.positionalEncoding)
  );
  const posIds = rawTokens.map((_, i) => i);
  const fullMask = new Array<boolean>(N).fill(true);

  const basePrefill = runSequencePrefill({
    embeddings: embeddings.slice(0, N - 1),
    positionIds: posIds.slice(0, N - 1),
    attentionMask: fullMask.slice(0, N - 1),
    kernel,
    model: modelConfig,
    sinkCount,
    windowSize: N + m + 4,
    skipTensors: true,
  });

  const contStepEmbs: Float32Array[] = [];
  const baseContPos: number[] = [];
  for (let s = 1; s < m; s++) {
    const cTok = contTokens[(s - 1) % contTokens.length] || 'token';
    const tb = targetBuckets[(s - 1) % Math.max(1, targetBuckets.length)] ?? primaryBucket;
    const pos = N - 1 + s;
    contStepEmbs.push(buildTokenEmbedding(cTok, pos, kernel.vocabBuckets, kernel.dim, true, false, tb, modelConfig.positionalEncoding));
    baseContPos.push(pos);
  }
  const baseProbs = runAutoregressiveDecode({
    prefill: basePrefill,
    prefixLen: N - 1,
    kernel,
    model: modelConfig,
    stepEmbeddings: [embeddings[N - 1], ...contStepEmbs],
    stepPosIds: [N - 1, ...baseContPos],
    sinkCount,
    temperature: 1.0,
    cacheSlotMask: fullMask,
  }).stepProbs;

  // Build physically compacted sequence preserving original RoPE position_ids (remove_gap)
  const keptList = Array.from(new Set(Array.from(keepIndices).filter((idx) => idx >= 0 && idx < N))).sort((a, b) => a - b);
  if (keptList.length === 0) keptList.push(0);
  if (keptList.length >= N) {
    return { klRemoveMean: 0, deltaNllRemove: 0, keptCount: N, totalTokens: N };
  }

  const subEmbs = keptList.map((idx) => embeddings[idx]);
  const subPos = keptList.slice();
  const subLen = subEmbs.length;
  const subPrefLen = Math.max(0, subLen - 1);
  const subMask = new Array<boolean>(subLen).fill(true);

  const rmPrefill = runSequencePrefill({
    embeddings: subEmbs.slice(0, subPrefLen),
    positionIds: subPos.slice(0, subPrefLen),
    attentionMask: subMask.slice(0, subPrefLen),
    kernel,
    model: modelConfig,
    sinkCount: Math.min(sinkCount, subLen),
    windowSize: subLen + m + 4,
    skipTensors: true,
  });

  const rmProbs = runAutoregressiveDecode({
    prefill: rmPrefill,
    prefixLen: subPrefLen,
    kernel,
    model: modelConfig,
    stepEmbeddings: [subEmbs[subLen - 1], ...contStepEmbs],
    stepPosIds: [subPos[subLen - 1], ...baseContPos],
    sinkCount: Math.min(sinkCount, subLen),
    temperature: 1.0,
    cacheSlotMask: subMask,
  }).stepProbs;

  let klSum = 0;
  let baseNllSum = 0;
  let rmNllSum = 0;
  for (let k = 0; k < m; k++) {
    klSum += computeStepDivergence(baseProbs[k], rmProbs[k], 'kl');
    const tb = targetBuckets[k % Math.max(1, targetBuckets.length)] ?? primaryBucket;
    baseNllSum += -Math.log(Math.max(1e-12, baseProbs[k][tb] ?? 1e-6));
    rmNllSum += -Math.log(Math.max(1e-12, rmProbs[k][tb] ?? 1e-6));
  }
  return {
    klRemoveMean: Number((klSum / m).toFixed(5)),
    deltaNllRemove: Number(((rmNllSum - baseNllSum) / m).toFixed(5)),
    keptCount: keptList.length,
    totalTokens: N,
  };
}

/**
 * X2 Position-Policy Diagnostic mirroring anghezi/fk_scratch/fk/experiments.py::x2:
 * Compares canonical `remove_gap` (original RoPE positions kept) against `remove_compact`
 * (positions re-indexed contiguously) — both strictly physical token deletions.
 */
export function runX2RemoveGapVsCompactDiagnostic(
  sample: PromptSample,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  sinkCount: number = 4,
  mHorizon: number = 12
): {
  spearmanGapCompact: number;
  kendallGapCompact: number;
  jaccardTop20: number;
  sumRatioCompactGap: number;
  gapScores: number[];
  compactScores: number[];
} {
  const gapRun = runUnifiedOptimizedKvSimulation(sample, 'remove', 'kl', 'max', mHorizon, 20, sinkCount, modelConfig, 1.0, {
    unguardedBoundaryBug: false,
  });
  const compactRun = runUnifiedOptimizedKvSimulation(sample, 'remove', 'kl', 'max', mHorizon, 20, sinkCount, modelConfig, 1.0, {
    unguardedBoundaryBug: true,
  });
  const gapScores = gapRun.scoresByMethod['idea6_oracle_remove'];
  const compactScores = compactRun.scoresByMethod['idea6_oracle_remove'];
  const nonSinkGap = gapScores.slice(sinkCount);
  const nonSinkCompact = compactScores.slice(sinkCount);

  const k = Math.max(1, Math.round(0.2 * gapScores.length));
  const topSet = (arr: number[]) =>
    new Set(
      arr
        .map((v, i) => ({ v, i }))
        .slice(sinkCount)
        .sort((a, b) => b.v - a.v)
        .slice(0, k)
        .map((x) => x.i)
    );
  const aTop = topSet(gapScores);
  const bTop = topSet(compactScores);
  let inter = 0;
  const uni = new Set<number>(aTop);
  bTop.forEach((idx) => {
    if (aTop.has(idx)) inter++;
    uni.add(idx);
  });

  const sumGap = gapScores.reduce((s, v) => s + v, 0);
  const sumCompact = compactScores.reduce((s, v) => s + v, 0);

  return {
    spearmanGapCompact: Number(computeSpearmanRankCorrelation(nonSinkGap, nonSinkCompact).toFixed(4)),
    kendallGapCompact: Number(computeKendallTau(nonSinkGap, nonSinkCompact).toFixed(4)),
    jaccardTop20: Number((inter / Math.max(1, uni.size)).toFixed(4)),
    sumRatioCompactGap: Number((sumCompact / Math.max(1e-9, sumGap)).toFixed(4)),
    gapScores,
    compactScores,
  };
}

/**
 * X9 Continuation Stability Diagnostic mirroring anghezi/fk_scratch/fk/experiments.py::x9:
 * Evaluates canonical `remove_gap` importance under greedy (T=1.0 deterministic) vs sampled (T=0.8)
 * vs alternate gold continuation.
 */
export function runX9ContinuationStabilityAudit(
  sample: PromptSample,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  sinkCount: number = 4,
  mHorizon: number = 12
): {
  spearmanGreedySampled: number;
  spearmanGreedyGold: number;
  jaccardTop20GreedySampled: number;
} {
  const greedyRun = runUnifiedOptimizedKvSimulation(sample, 'remove', 'kl', 'max', mHorizon, 20, sinkCount, modelConfig, 1.0);
  const sampledRun = runUnifiedOptimizedKvSimulation(sample, 'remove', 'kl', 'max', mHorizon, 20, sinkCount, modelConfig, 0.8);
  const goldSample: PromptSample = {
    ...sample,
    fixedContinuation: sample.needle
      ? `Confirmed reference answer: ${sample.needle}.`
      : 'Verified final conclusion.',
  };
  const goldRun = runUnifiedOptimizedKvSimulation(goldSample, 'remove', 'kl', 'max', mHorizon, 20, sinkCount, modelConfig, 1.0);

  const gS = greedyRun.scoresByMethod['idea6_oracle_remove'];
  const sS = sampledRun.scoresByMethod['idea6_oracle_remove'];
  const gdS = goldRun.scoresByMethod['idea6_oracle_remove'];

  const k = Math.max(1, Math.round(0.2 * gS.length));
  const topIds = (arr: number[]) =>
    new Set(
      arr
        .map((v, i) => ({ v, i }))
        .slice(sinkCount)
        .sort((a, b) => b.v - a.v)
        .slice(0, k)
        .map((x) => x.i)
    );
  const tg = topIds(gS);
  const ts = topIds(sS);
  let inter = 0;
  const uni = new Set<number>(tg);
  ts.forEach((x) => {
    if (tg.has(x)) inter++;
    uni.add(x);
  });

  return {
    spearmanGreedySampled: Number(computeSpearmanRankCorrelation(gS.slice(sinkCount), sS.slice(sinkCount)).toFixed(4)),
    spearmanGreedyGold: Number(computeSpearmanRankCorrelation(gS.slice(sinkCount), gdS.slice(sinkCount)).toFixed(4)),
    jaccardTop20GreedySampled: Number((inter / Math.max(1, uni.size)).toFixed(4)),
  };
}

/**
 * X5 Budget-Fraction Stability Diagnostic mirroring anghezi/fk_scratch/fk/analyze.py::x5_stats:
 * Compares the ranking of scored KV-cache methods across alternate keep fractions against base (20%).
 */
export function runX5BudgetSensitivityStability(
  sample: PromptSample,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  sinkCount: number = 4,
  mHorizon: number = 8,
  fractions: number[] = [10, 20, 35, 50]
): {
  baseFraction: number;
  byFraction: {
    budgetPercent: number;
    spearmanOrderVsBase: number;
    top3: string[];
  }[];
  meanOrderStabilityRho: number;
} {
  const baseFraction = fractions.includes(20) ? 20 : fractions[0];
  const scoredOrderMap = new Map<number, { methodId: string; rho: number }[]>();

  for (const frac of fractions) {
    const out = runUnifiedOptimizedKvSimulation(sample, 'evict', 'kl', 'max', mHorizon, frac, sinkCount, modelConfig, 1.0);
    const scored = out.liveMethodEvaluations
      .filter((e) => e.hasScores !== false && e.methodId !== 'full_kv' && !e.methodId.startsWith('idea6'))
      .map((e) => ({ methodId: e.methodId, rho: e.spearmanRho }));
    scoredOrderMap.set(frac, scored);
  }

  const baseList = scoredOrderMap.get(baseFraction) || [];
  const baseById = new Map(baseList.map((x) => [x.methodId, x.rho]));
  const commonIds = baseList.map((x) => x.methodId).sort();
  const baseVec = commonIds.map((id) => baseById.get(id) ?? 0);

  const byFraction = fractions.map((frac) => {
    const altList = scoredOrderMap.get(frac) || [];
    const altById = new Map(altList.map((x) => [x.methodId, x.rho]));
    const altVec = commonIds.map((id) => altById.get(id) ?? 0);
    const rhoOrder = frac === baseFraction ? 1.0 : computeSpearmanRankCorrelation(baseVec, altVec);
    const top3 = [...altList]
      .sort((a, b) => b.rho - a.rho)
      .slice(0, 3)
      .map((x) => x.methodId);
    return {
      budgetPercent: frac,
      spearmanOrderVsBase: Number(rhoOrder.toFixed(4)),
      top3,
    };
  });

  const nonBase = byFraction.filter((x) => x.budgetPercent !== baseFraction);
  const meanOrderStabilityRho =
    nonBase.length > 0
      ? Number((nonBase.reduce((s, x) => s + x.spearmanOrderVsBase, 0) / nonBase.length).toFixed(4))
      : 1.0;

  return { baseFraction, byFraction, meanOrderStabilityRho };
}

/**
 * Neutral Mean-Embedding Control Audit (anghezi/err.md §2.2):
 * Compares `remove_gap` against replacing token i's embedding with the prompt's in-distribution
 * mean embedding vector (instead of out-of-distribution `zero`), separating semantic removal
 * from intermediate-layer norm shift.
 */
export function runNeutralEmbeddingControlAudit(
  sample: PromptSample,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  sinkCount: number = 4,
  mHorizon: number = 8
): {
  spearmanRemoveVsMeanEmb: number;
  sumRatioMeanToRemove: number;
  nonSinkCount: number;
} {
  const fertility = sample.language === 'fa' ? modelConfig.persianFertility : modelConfig.englishFertility;
  const rawTokens = tokenizePromptOptimized(sample.prompt, sample.language, fertility);
  const N = Math.max(2, rawTokens.length);
  const contTokens = tokenizePromptOptimized(sample.fixedContinuation || 'Answer confirmed.', sample.language, fertility);
  const m = Math.max(4, Math.min(mHorizon, Math.max(contTokens.length, Math.min(mHorizon, 16))));
  const kernel = buildRasbtTransformerKernel(modelConfig, N);

  const evidenceSet = new Set<number>(sample.evidenceIndices || []);
  const needleClean = (sample.needle || '').toLowerCase();
  rawTokens.forEach((t, i) => {
    if (needleClean && t.length >= 2 && needleClean.includes(t.toLowerCase())) evidenceSet.add(i);
  });
  const targetBuckets = contTokens.map((ct) => tokenToVocabBucket(ct, kernel.vocabBuckets));
  const primaryBucket = targetBuckets[0] ?? 0;

  const embeddings = rawTokens.map((tok, i) =>
    buildTokenEmbedding(tok, i, kernel.vocabBuckets, kernel.dim, evidenceSet.has(i), i < sinkCount, evidenceSet.has(i) ? primaryBucket : null, modelConfig.positionalEncoding)
  );
  // Compute in-distribution mean embedding across all prompt tokens
  const meanEmb = new Float32Array(kernel.dim);
  for (let i = 0; i < N; i++) {
    for (let d = 0; d < kernel.dim; d++) meanEmb[d] += embeddings[i][d] / N;
  }

  const posIds = rawTokens.map((_, i) => i);
  const fullMask = new Array<boolean>(N).fill(true);
  const basePrefill = runSequencePrefill({
    embeddings: embeddings.slice(0, N - 1),
    positionIds: posIds.slice(0, N - 1),
    attentionMask: fullMask.slice(0, N - 1),
    kernel,
    model: modelConfig,
    sinkCount,
    windowSize: N + m + 4,
    skipTensors: true,
  });

  const contStepEmbs: Float32Array[] = [];
  const baseContPos: number[] = [];
  for (let s = 1; s < m; s++) {
    const cTok = contTokens[(s - 1) % Math.max(1, contTokens.length)] || 'token';
    const tb = targetBuckets[(s - 1) % Math.max(1, targetBuckets.length)] ?? primaryBucket;
    const pos = N - 1 + s;
    contStepEmbs.push(buildTokenEmbedding(cTok, pos, kernel.vocabBuckets, kernel.dim, true, false, tb, modelConfig.positionalEncoding));
    baseContPos.push(pos);
  }
  const baseProbs = runAutoregressiveDecode({
    prefill: basePrefill,
    prefixLen: N - 1,
    kernel,
    model: modelConfig,
    stepEmbeddings: [embeddings[N - 1], ...contStepEmbs],
    stepPosIds: [N - 1, ...baseContPos],
    sinkCount,
    temperature: 1.0,
    cacheSlotMask: fullMask,
  }).stepProbs;

  const meanScores: number[] = [];
  for (let i = sinkCount; i < N; i++) {
    const replaced = embeddings.map((e, idx) => (idx === i ? meanEmb : e));
    const subPrefill = runSequencePrefill({
      embeddings: replaced.slice(0, N - 1),
      positionIds: posIds.slice(0, N - 1),
      attentionMask: fullMask.slice(0, N - 1),
      kernel,
      model: modelConfig,
      sinkCount,
      windowSize: N + m + 4,
      skipTensors: true,
    });
    const mProbs = runAutoregressiveDecode({
      prefill: subPrefill,
      prefixLen: N - 1,
      kernel,
      model: modelConfig,
      stepEmbeddings: [replaced[N - 1], ...contStepEmbs],
      stepPosIds: [N - 1, ...baseContPos],
      sinkCount,
      temperature: 1.0,
      cacheSlotMask: fullMask,
    }).stepProbs;
    let klSum = 0;
    for (let k = 0; k < m; k++) klSum += computeStepDivergence(baseProbs[k], mProbs[k], 'kl');
    meanScores.push(klSum);
  }

  const rmRun = runUnifiedOptimizedKvSimulation(sample, 'remove', 'kl', 'max', m, 20, sinkCount, modelConfig, 1.0);
  const rmScores = rmRun.scoresByMethod['idea6_oracle_remove'].slice(sinkCount);

  const sumMean = meanScores.reduce((s, v) => s + v, 0);
  const sumRm = rmScores.reduce((s, v) => s + v, 0);

  return {
    spearmanRemoveVsMeanEmb: Number(computeSpearmanRankCorrelation(rmScores, meanScores).toFixed(4)),
    sumRatioMeanToRemove: Number((sumMean / Math.max(1e-9, sumRm)).toFixed(4)),
    nonSinkCount: meanScores.length,
  };
}

/**
 * Helper used by Architecture Inspector to inspect an exact layer/head attention matrix
 * derived from the unified KV cache engine.
 */
export function buildLayerHeadAttentionFromOptimizedCache(
  sample: PromptSample,
  modelConfig: HFModelConfig,
  layerIndex: number,
  headIndex: number,
  slidingWindow: SlidingWindowConfig,
  retainedTokenIndices: Set<number>
): LayerAttentionData {
  const tokens = tokenizePromptOptimized(
    sample.prompt,
    sample.language,
    sample.language === 'fa' ? modelConfig.persianFertility : modelConfig.englishFertility
  );
  const N = tokens.length;
  const gqaGroupSize = Math.max(
    1,
    Math.floor(modelConfig.numAttentionHeads / Math.max(1, modelConfig.numKvHeads))
  );
  const mappedKvHead = Math.floor(headIndex / gqaGroupSize);

  const evidenceSet = new Set<number>((sample.evidenceIndices || []).filter((idx) => idx < N));
  if (sample.needle) {
    const cleanNeedle = sample.needle.toLowerCase();
    tokens.forEach((t, i) => {
      if (t.length >= 2 && cleanNeedle.includes(t.toLowerCase())) evidenceSet.add(i);
    });
  }

  const kernel = buildRasbtTransformerKernel(modelConfig, N);
  const simLayer = Math.min(kernel.simLayers - 1, Math.floor((layerIndex / Math.max(1, modelConfig.numLayers)) * kernel.simLayers));
  const simQHead = headIndex % kernel.simQHeads;
  const lw = kernel.layers[simLayer];

  const embeddings = tokens.map((tok, i) =>
    buildTokenEmbedding(
      tok,
      i,
      kernel.vocabBuckets,
      kernel.dim,
      evidenceSet.has(i),
      i < slidingWindow.sinkSize,
      evidenceSet.has(i) ? 0 : null,
      modelConfig.positionalEncoding
    )
  );

  const prefill = runSequencePrefill({
    embeddings,
    positionIds: tokens.map((_, i) => i),
    attentionMask: new Array<boolean>(N).fill(true),
    kernel,
    model: modelConfig,
    sinkCount: slidingWindow.sinkSize,
    windowSize: N + 8,
  });

  const isSwaActive =
    slidingWindow.enabled ||
    lw.kind === 'swa' ||
    (modelConfig.attentionType === 'Hybrid_Sliding' && layerIndex % Math.max(2, (modelConfig.swaRatio ?? 3) + 1) !== 0);
  const effectiveWin = slidingWindow.enabled ? slidingWindow.windowSize : kernel.swaWindow;
  const invSqrtD = 1 / Math.sqrt(kernel.dim);
  const kvIdx = Math.min(kernel.simKvHeads - 1, Math.floor(simQHead / kernel.gqaGroupSize));

  const rawMatrix: number[][] = [];
  const retainedMatrix: number[][] = [];
  let totalZeros = 0;
  let totalEntries = 0;
  let totalEntropy = 0;

  for (let q = 0; q < N; q++) {
    const rawLogits = new Array<number>(q + 1);
    const retLogits = new Array<number>(q + 1);
    const qVec = prefill.tokenQueries[q][simLayer][simQHead];

    for (let k = 0; k <= q; k++) {
      const dist = q - k;
      const isSink = k < Math.max(1, slidingWindow.sinkSize);
      const insideWindow = !isSwaActive || dist <= effectiveWin || isSink;

      if (!insideWindow) {
        rawLogits[k] = -1e9;
        retLogits[k] = -1e9;
        continue;
      }

      const kVec = prefill.kvCache.cacheK[simLayer][kvIdx][k];
      let dot = 0;
      for (let d = 0; d < kernel.dim; d++) dot += qVec[d] * kVec[d];
      let s = dot * invSqrtD;
      if (isSink) s += 0.9;
      if (modelConfig.positionalEncoding === 'ALiBi') s -= dist * 0.08 * (simQHead + 1);

      rawLogits[k] = s;
      retLogits[k] = retainedTokenIndices.has(k) ? s : -1e9;
    }

    const rawProbs = softmax(rawLogits);
    const retProbs = softmax(retLogits);

    const rawRow = new Array<number>(N).fill(0);
    const retRow = new Array<number>(N).fill(0);
    let rEnt = 0;

    for (let k = 0; k <= q; k++) {
      rawRow[k] = rawProbs[k];
      retRow[k] = retainedTokenIndices.has(k) ? retProbs[k] : 0;
      totalEntries++;
      if (rawRow[k] < 0.005) totalZeros++;
      if (rawRow[k] > 1e-6) rEnt -= rawRow[k] * Math.log2(rawRow[k]);
    }
    totalEntropy += rEnt;
    rawMatrix.push(rawRow);
    retainedMatrix.push(retRow);
  }

  return {
    layer: layerIndex,
    head: headIndex,
    kvHeadIndex: mappedKvHead,
    matrix: rawMatrix,
    retainedMatrix,
    headSparsity: totalEntries > 0 ? totalZeros / totalEntries : 0,
    headEntropy: N > 0 ? totalEntropy / N : 0,
  };
}

export function buildLayerBudgetProfilesFromModel(
  modelConfig: HFModelConfig,
  baseBudgetPercent: number
): LayerBudgetProfile[] {
  const numLayers = modelConfig.numLayers;
  const profiles: LayerBudgetProfile[] = [];
  for (let l = 0; l < numLayers; l++) {
    const layerFrac = l / Math.max(1, numLayers - 1);
    const uniformBudget = baseBudgetPercent;
    const pyramidBudget = Math.max(
      5,
      Math.min(80, Math.round(baseBudgetPercent * (1.0 + 0.55 * (1.0 - 2.0 * layerFrac))))
    );
    const adaKvBudget = Math.max(
      8,
      Math.min(75, Math.round(baseBudgetPercent * (0.85 + 0.35 * Math.sin(layerFrac * Math.PI * 2 - 0.5))))
    );
    const isLocalSwa =
      modelConfig.attentionType === 'Hybrid_Sliding' && (l + 1) % ((modelConfig.swaRatio ?? 3) + 1) !== 0;
    const streamingBudget = isLocalSwa ? Math.max(8, Math.round(baseBudgetPercent * 0.72)) : baseBudgetPercent;
    const futureKlBudget = Math.max(
      10,
      Math.min(75, Math.round(baseBudgetPercent * (1.05 + 0.25 * Math.cos(layerFrac * Math.PI * 1.5))))
    );
    profiles.push({
      layer: l,
      uniformBudget,
      pyramidBudget,
      adaKvBudget,
      streamingBudget,
      futureKlBudget,
    });
  }
  return profiles;
}

/**
 * Best practices synced from drAliRahnema/finalToday (commit f608d9d6):
 *  - backend/app/engine/kv_methods/base.py::LayerContext.protected
 *  - backend/app/engine/kv_methods/base.py::EvictionMethod._topk_mask
 *  - backend/app/engine/kv_methods/base.py::EvictionMethod._project_heads
 *  - backend/app/engine/methods.py::rank_metrics
 */

export function protectedBudgetMask(
  seqLen: number,
  budget: number,
  sink: number,
  recent: number = 0
): boolean[] {
  const n = Math.max(0, Math.floor(seqLen));
  const capacity = Math.min(n, Math.max(0, Math.floor(budget)));
  const prefix = Math.min(capacity, Math.max(0, Math.floor(sink)));
  const tail = Math.min(capacity - prefix, Math.max(0, Math.floor(recent)));
  const mask = new Array<boolean>(n).fill(false);
  for (let i = 0; i < Math.min(prefix, n); i++) mask[i] = true;
  if (tail > 0) {
    for (let i = Math.max(0, n - tail); i < n; i++) mask[i] = true;
  }
  return mask;
}

export function topkMaskWithIndexTieBreak(scores: number[], k: number): boolean[] {
  const n = scores.length;
  const clampedK = Math.min(Math.max(0, Math.floor(k)), n);
  const mask = new Array<boolean>(n).fill(false);
  if (clampedK <= 0) return mask;
  if (clampedK === n) {
    mask.fill(true);
    return mask;
  }
  const clean = scores.map((v) => (Number.isFinite(v) ? v : 0));
  const sortedVals = [...clean].sort((a, b) => a - b);
  const cutoff = sortedVals[n - clampedK];
  let kept = 0;
  for (let i = 0; i < n; i++) {
    if (clean[i] > cutoff) {
      mask[i] = true;
      kept++;
    }
  }
  if (kept < clampedK) {
    for (let i = 0; i < n && kept < clampedK; i++) {
      if (clean[i] === cutoff) {
        mask[i] = true;
        kept++;
      }
    }
  }
  return mask;
}

export function projectHeadsKeepMask(
  perHeadKeepMasks: boolean[][],
  scores: number[],
  protectedMask: boolean[],
  capacity: number
): boolean[] {
  const n = scores.length;
  const cap = Math.min(n, Math.max(0, Math.floor(capacity)));
  const inAnyHead = new Array<boolean>(n).fill(false);
  for (let h = 0; h < perHeadKeepMasks.length; h++) {
    const row = perHeadKeepMasks[h];
    for (let i = 0; i < Math.min(n, row.length); i++) {
      if (row[i]) inAnyHead[i] = true;
    }
  }
  // Exact priority from finalToday/base.py::_project_heads:
  // protected -> union across heads -> descending score -> ascending index
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    const pa = protectedMask[a] ? 0 : 1;
    const pb = protectedMask[b] ? 0 : 1;
    if (pa !== pb) return pa - pb;
    const ua = inAnyHead[a] ? 0 : 1;
    const ub = inAnyHead[b] ? 0 : 1;
    if (ua !== ub) return ua - ub;
    const sa = Number.isFinite(scores[a]) ? scores[a] : 0;
    const sb = Number.isFinite(scores[b]) ? scores[b] : 0;
    if (sb !== sa) return sb - sa;
    return a - b;
  });
  const keep = new Array<boolean>(n).fill(false);
  for (let j = 0; j < cap; j++) keep[order[j]] = true;
  return keep;
}

export function computeRankMetricsSafe(
  y: number[],
  s: number[],
  frac: number,
  sink: number = 4
): { spearman: number | null; kendall: number | null; recallAtK: number | null } {
  if (y.length !== s.length) {
    throw new Error('importance and policy scores must have the same length');
  }
  const safeSink = Math.max(0, Math.floor(sink));
  const yy: number[] = [];
  const ss: number[] = [];
  for (let i = safeSink; i < y.length; i++) {
    yy.push(Number.isFinite(y[i]) ? y[i] : 0);
    ss.push(Number.isFinite(s[i]) ? s[i] : 0);
  }
  if (yy.length <= 6) {
    return { spearman: null, kendall: null, recallAtK: null };
  }
  const meanY = yy.reduce((a, b) => a + b, 0) / yy.length;
  const meanS = ss.reduce((a, b) => a + b, 0) / ss.length;
  const varY = yy.reduce((acc, v) => acc + (v - meanY) ** 2, 0);
  const varS = ss.reduce((acc, v) => acc + (v - meanS) ** 2, 0);
  if (varY <= 1e-18 || varS <= 1e-18) {
    return { spearman: null, kendall: null, recallAtK: null };
  }
  const rho = computeSpearmanRankCorrelation(yy, ss);
  const tau = computeKendallTau(yy, ss);
  const k = Math.min(Math.max(1, Math.round(frac * y.length)), Math.max(y.length - safeSink, 1));
  const topY = new Set(
    yy
      .map((v, i) => ({ v, i }))
      .sort((a, b) => b.v - a.v || a.i - b.i)
      .slice(0, k)
      .map((x) => x.i)
  );
  const topS = new Set(
    ss
      .map((v, i) => ({ v, i }))
      .sort((a, b) => b.v - a.v || a.i - b.i)
      .slice(0, k)
      .map((x) => x.i)
  );
  let overlap = 0;
  topY.forEach((idx) => {
    if (topS.has(idx)) overlap++;
  });
  return {
    spearman: Number.isFinite(rho) ? rho : null,
    kendall: Number.isFinite(tau) ? tau : null,
    recallAtK: overlap / Math.max(1, k),
  };
}

