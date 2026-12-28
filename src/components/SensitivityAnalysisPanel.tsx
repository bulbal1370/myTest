import React, { useState, useMemo } from 'react';
import {
  Grid3X3,
  Sliders,
  Sparkles,
  ExternalLink,
  Code2,
  Copy,
  Check,
  Target,
  TrendingUp,
  Cpu,
  AlertCircle,
  ChevronDown,
  ChevronUp
} from 'lucide-react';
import {
  AccessibilitySettings,
  DivergenceMetric,
  HFModelConfig,
  InterventionScheme,
  NormalizationMethod,
  PromptSample
} from '../types';
import { runFullOptimizedKvSimulation } from '../utils/futureKlEngine';
import {
  RASBT_LLMS_FROM_SCRATCH_REFS,
  estimateKvCacheBytesRasbt,
  getEstimatedHeadDim,
  generateMethodOnOptimizedKvCache
} from '../data/llmsFromScratchCode';
import { KV_METHODS_REGISTRY } from '../data/benchmarkSuite';
import { ConceptTooltip } from './ConceptTooltip';

interface SensitivityAnalysisPanelProps {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
  activeModel: HFModelConfig;
  activePrompt: PromptSample;
  intervention: InterventionScheme;
  metric: DivergenceMetric;
  normalization: NormalizationMethod;
  temperature: number;
  sinkCount: number;
  mHorizon: number;
  setMHorizon: (m: number) => void;
  budgetPercent: number;
  setBudgetPercent: (b: number) => void;
}

type SweepMetric = 'recall' | 'futureKl' | 'deltaNll';
type SweepMethod = string;
type GridResolution = 'compact' | 'standard' | 'dense';

interface HeatmapCell {
  m: number;
  budget: number;
  recall: number; // 0..1
  futureKl: number;
  deltaNll: number;
  retainedCount: number;
  totalTokens: number;
  kvMemoryKb: number;
  paretoScore: number;
}

const GRID_CONFIGS: Record<GridResolution, { mValues: number[]; budgetValues: number[] }> = {
  compact: {
    mValues: [10, 30, 60, 128, 300],
    budgetValues: [10, 20, 35, 50, 70]
  },
  standard: {
    mValues: [5, 15, 30, 50, 100, 200, 500],
    budgetValues: [5, 10, 15, 20, 30, 45, 65]
  },
  dense: {
    mValues: [5, 15, 25, 50, 80, 128, 200, 350, 500],
    budgetValues: [5, 10, 15, 20, 25, 35, 45, 60, 80]
  }
};

function getCellBackground(
  value: number,
  metric: SweepMetric,
  mode: AccessibilitySettings['mode'],
  minVal: number,
  maxVal: number
): { bg: string; textClass: string } {
  const span = Math.max(1e-9, maxVal - minVal);
  // Normalize so 1.0 is always "better"
  const rawNorm = (value - minVal) / span;
  const goodness = metric === 'recall' ? rawNorm : 1 - rawNorm;
  const clamped = Math.max(0, Math.min(1, goodness));

  if (mode === 'high_contrast') {
    if (clamped >= 0.75) return { bg: `rgba(250, 204, 21, ${0.4 + clamped * 0.5})`, textClass: 'text-slate-950 font-black' };
    if (clamped >= 0.4) return { bg: `rgba(56, 189, 248, ${0.25 + clamped * 0.35})`, textClass: 'text-white font-bold' };
    return { bg: 'rgba(15, 23, 42, 0.95)', textClass: 'text-slate-200 font-semibold' };
  }

  if (mode === 'deuteranopia') {
    // Blue (good) <-> Amber/Slate (poor)
    const r = Math.round(217 * (1 - clamped) + 37 * clamped);
    const g = Math.round(119 * (1 - clamped) + 99 * clamped);
    const b = Math.round(6 * (1 - clamped) + 235 * clamped);
    return {
      bg: `rgba(${r}, ${g}, ${b}, ${0.25 + clamped * 0.6})`,
      textClass: clamped > 0.55 ? 'text-white font-bold' : 'text-slate-100 font-semibold'
    };
  }

  if (mode === 'tritanopia') {
    // Teal (good) <-> Rose (poor)
    const r = Math.round(225 * (1 - clamped) + 13 * clamped);
    const g = Math.round(29 * (1 - clamped) + 148 * clamped);
    const b = Math.round(72 * (1 - clamped) + 136 * clamped);
    return {
      bg: `rgba(${r}, ${g}, ${b}, ${0.22 + clamped * 0.58})`,
      textClass: clamped > 0.55 ? 'text-white font-bold' : 'text-slate-100 font-semibold'
    };
  }

  // Standard WCAG-friendly Slate -> Indigo/Cyan -> Emerald scale
  if (clamped >= 0.7) {
    const t = (clamped - 0.7) / 0.3;
    return {
      bg: `rgba(${Math.round(6 + 10 * (1 - t))}, ${Math.round(148 + 37 * t)}, ${Math.round(136 - 7 * t)}, ${0.42 + t * 0.42})`,
      textClass: 'text-white font-bold'
    };
  }
  if (clamped >= 0.35) {
    const t = (clamped - 0.35) / 0.35;
    return {
      bg: `rgba(${Math.round(71 - 65 * t)}, ${Math.round(85 + 63 * t)}, ${Math.round(105 + 31 * t)}, ${0.35 + t * 0.2})`,
      textClass: 'text-slate-100 font-semibold'
    };
  }
  return {
    bg: `rgba(${Math.round(190 - 80 * clamped)}, ${Math.round(18 + 60 * clamped)}, ${Math.round(60 + 40 * clamped)}, ${0.28 + (0.35 - clamped) * 0.35})`,
    textClass: 'text-rose-100 font-semibold'
  };
}

export const SensitivityAnalysisPanel: React.FC<SensitivityAnalysisPanelProps> = ({
  lang,
  accessibility,
  activeModel,
  activePrompt,
  intervention,
  metric,
  normalization,
  temperature,
  sinkCount,
  mHorizon,
  setMHorizon,
  budgetPercent,
  setBudgetPercent
}) => {
  const isFa = lang === 'fa';

  const [resolution, setResolution] = useState<GridResolution>('standard');
  const [displayMetric, setDisplayMetric] = useState<SweepMetric>('recall');
  const [targetMethod, setTargetMethod] = useState<SweepMethod>('idea6_oracle');
  const [hoveredCell, setHoveredCell] = useState<HeatmapCell | null>(null);
  const [showRasbtDrawer, setShowRasbtDrawer] = useState<boolean>(true);
  const [selectedRasbtId, setSelectedRasbtId] = useState<string>('kv_cache_optimized');
  const [selectedMethodCodeId, setSelectedMethodCodeId] = useState<string>('idea6_oracle_evict');
  const [codeDrawerMode, setCodeDrawerMode] = useState<'rasbt_arch' | '25_methods'>('rasbt_arch');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const { mValues, budgetValues } = GRID_CONFIGS[resolution];
  const headDim = useMemo(() => getEstimatedHeadDim(activeModel), [activeModel]);

  // Execute automated 2D sweep across (mHorizon × budgetPercent)
  const sweepData = useMemo(() => {
    const startMs = performance.now();
    const matrix: HeatmapCell[][] = [];
    let minMetricVal = Infinity;
    let maxMetricVal = -Infinity;
    let bestPareto: HeatmapCell | null = null;
    let minBudgetFor90: HeatmapCell | null = null;

    for (let bi = 0; bi < budgetValues.length; bi++) {
      const budget = budgetValues[bi];
      const row: HeatmapCell[] = [];

      for (let mi = 0; mi < mValues.length; mi++) {
        const m = mValues[mi];
        const fullOut = runFullOptimizedKvSimulation(
          activePrompt,
          intervention,
          metric,
          normalization,
          m,
          budget,
          sinkCount,
          activeModel,
          temperature
        );
        const sim = fullOut.simulation;
        const resolvedMethodId =
          targetMethod === 'idea6_oracle'
            ? intervention === 'remove'
              ? 'idea6_oracle_remove'
              : 'idea6_oracle_evict'
            : targetMethod;

        const targetEval =
          fullOut.liveMethodEvaluations.find(e => e.methodId === resolvedMethodId) ||
          fullOut.liveMethodEvaluations.find(e => e.methodId === 'idea6_oracle_evict');

        const retainedSet =
          fullOut.retainedSetsByMethod[resolvedMethodId] ||
          targetEval?.retainedSet ||
          fullOut.retainedSetsByMethod.idea6_oracle_evict;

        // Calculate exact evidence recall for selected method
        const evidenceTokens = sim.tokens.filter(t => t.isEvidence);
        const totalEv = evidenceTokens.length;
        let keptEv = 0;
        let methodRetained = 0;
        sim.tokens.forEach(t => {
          const kept = retainedSet ? retainedSet.has(t.id) : Boolean(t.isRetainedByMethod[resolvedMethodId]);
          if (kept) methodRetained++;
          if (t.isEvidence && kept) keptEv++;
        });
        const recall = targetEval ? targetEval.evidenceRecall : totalEv > 0 ? keptEv / totalEv : 1.0;

        const estKl = targetEval ? targetEval.futureKl : sim.estimatedFutureKl;
        const estNll = targetEval ? targetEval.deltaNll : sim.estimatedDeltaNll;

        // Exact KV-cache footprint using rasbt/LLMs-from-scratch memory estimator formula (+ MLA/KV-sharing factor)
        const compRatio = activeModel.kvCompressionRatio ?? 1.0;
        const kvBytes =
          estimateKvCacheBytesRasbt({
            batchSize: 1,
            seqLen: methodRetained,
            numLayers: activeModel.numLayers,
            numKvHeads: activeModel.numKvHeads,
            headDim,
            dtypeBytes: 2
          }) * compRatio;

        // Pareto knee score: balance high recall against low KV budget & low horizon cost
        const paretoScore = recall * 100 - budget * 0.55 - (m / 500) * 6;

        const cell: HeatmapCell = {
          m,
          budget,
          recall,
          futureKl: estKl,
          deltaNll: estNll,
          retainedCount: methodRetained,
          totalTokens: sim.totalTokens,
          kvMemoryKb: kvBytes / 1024,
          paretoScore
        };

        const trackedVal =
          displayMetric === 'recall'
            ? cell.recall
            : displayMetric === 'futureKl'
            ? cell.futureKl
            : cell.deltaNll;

        if (trackedVal < minMetricVal) minMetricVal = trackedVal;
        if (trackedVal > maxMetricVal) maxMetricVal = trackedVal;

        if (!bestPareto || cell.paretoScore > bestPareto.paretoScore) {
          bestPareto = cell;
        }
        if (
          cell.recall >= 0.9 &&
          (!minBudgetFor90 ||
            cell.budget < minBudgetFor90.budget ||
            (cell.budget === minBudgetFor90.budget && cell.m < minBudgetFor90.m))
        ) {
          minBudgetFor90 = cell;
        }

        row.push(cell);
      }
      matrix.push(row);
    }

    // Marginal sensitivity estimates (average range across rows vs columns)
    let budgetSensitivitySum = 0;
    for (let mi = 0; mi < mValues.length; mi++) {
      const low = matrix[0][mi].recall;
      const high = matrix[budgetValues.length - 1][mi].recall;
      budgetSensitivitySum += high - low;
    }
    const avgBudgetGain = budgetSensitivitySum / Math.max(1, mValues.length);

    let horizonSensitivitySum = 0;
    for (let bi = 0; bi < budgetValues.length; bi++) {
      const vals = matrix[bi].map(c => c.recall);
      horizonSensitivitySum += Math.max(...vals) - Math.min(...vals);
    }
    const avgHorizonSwing = horizonSensitivitySum / Math.max(1, budgetValues.length);

    const totalRuns = mValues.length * budgetValues.length;
    const elapsedMs = Math.max(1, Math.round(performance.now() - startMs));

    return {
      matrix,
      minMetricVal,
      maxMetricVal,
      bestPareto,
      minBudgetFor90,
      avgBudgetGain,
      avgHorizonSwing,
      totalRuns,
      elapsedMs
    };
  }, [
    mValues,
    budgetValues,
    activePrompt,
    intervention,
    metric,
    normalization,
    sinkCount,
    activeModel,
    temperature,
    targetMethod,
    displayMetric,
    headDim
  ]);

  const activeRasbtRef = useMemo(
    () => RASBT_LLMS_FROM_SCRATCH_REFS.find(r => r.id === selectedRasbtId) || RASBT_LLMS_FROM_SCRATCH_REFS[0],
    [selectedRasbtId]
  );

  const generatedCode = useMemo(
    () =>
      codeDrawerMode === 'rasbt_arch'
        ? activeRasbtRef.code({ model: activeModel, mHorizon, budgetPercent, sinkCount })
        : generateMethodOnOptimizedKvCache(selectedMethodCodeId, {
            model: activeModel,
            mHorizon,
            budgetPercent,
            sinkCount,
          }),
    [codeDrawerMode, activeRasbtRef, selectedMethodCodeId, activeModel, mHorizon, budgetPercent, sinkCount]
  );

  const handleCopyCode = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1800);
  };

  const formatCellVal = (cell: HeatmapCell): string => {
    if (displayMetric === 'recall') return `${(cell.recall * 100).toFixed(0)}%`;
    if (displayMetric === 'futureKl') return cell.futureKl.toFixed(3);
    return `+${cell.deltaNll.toFixed(2)}`;
  };

  const fullKvBytes = useMemo(
    () =>
      estimateKvCacheBytesRasbt({
        batchSize: 1,
        seqLen: sweepData.matrix[0]?.[0]?.totalTokens || activePrompt.approxTokenCount,
        numLayers: activeModel.numLayers,
        numKvHeads: activeModel.numKvHeads,
        headDim,
        dtypeBytes: 2
      }),
    [sweepData.matrix, activePrompt.approxTokenCount, activeModel.numLayers, activeModel.numKvHeads, headDim]
  );

  return (
    <div className="space-y-6">
      {/* Automated Sensitivity Analysis Heatmap Module */}
      <div className="bg-slate-900/95 border border-cyan-500/35 rounded-2xl p-5 sm:p-6 shadow-2xl space-y-5">
        {/* Header */}
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-cyan-500/15 text-cyan-300 border border-cyan-500/30">
                <Grid3X3 className="w-3.5 h-3.5" />
                {isFa ? 'تحلیل حساسیت خودکار دوبعدی' : 'Automated 2D Sensitivity Analysis'}
              </span>
              <span className="text-[11px] font-mono text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
                {sweepData.totalRuns} {isFa ? 'اجرای خودکار' : 'grid runs'} • {sweepData.elapsedMs}ms
              </span>
              <a
                href="https://github.com/rasbt/LLMs-from-scratch"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-[11px] font-mono text-indigo-300 hover:text-indigo-200 bg-indigo-950/50 px-2 py-0.5 rounded border border-indigo-500/30 transition"
              >
                <Code2 className="w-3 h-3" />
                <span>rasbt/LLMs-from-scratch KV</span>
                <ExternalLink className="w-2.5 h-2.5" />
              </a>
            </div>
            <h2 className="text-base sm:text-lg font-extrabold text-white tracking-tight">
              {isFa
                ? 'اثر تدریجی افق آینده (mHorizon) و بودجه کش (budgetPercent) بر نرخ بازخوانی توکن‌ها'
                : 'Sweeping Future Horizon (mHorizon) × KV Budget (budgetPercent) on Token Retention Recall'}
            </h2>
            <p className="text-xs text-slate-400 max-w-4xl leading-relaxed">
              {isFa
                ? 'این ماژول به‌صورت خودکار شبکه دوبعدی ترکیب‌های (m, α) را روی داده و مدل فعال اجرا می‌کند تا نرخ بازخوانی شواهد، واگرایی Future-KL و افت ΔNLL را محاسبه نماید. با کلیک روی هر سلول، آن جفت پارامتر بلافاصله در شبیه‌ساز اعمال می‌شود.'
                : 'Automatically sweeps a 2D grid of (m, α) configurations over the active dataset and model to measure evidence recall, Future-KL divergence, and ΔNLL. Click any heatmap cell to apply its parameters immediately.'}
            </p>
          </div>

          {/* Control Bar */}
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <select
              value={targetMethod}
              onChange={(e) => setTargetMethod(e.target.value as SweepMethod)}
              className="bg-slate-950 border border-slate-700 rounded-xl px-2.5 py-1.5 text-xs text-slate-200 font-semibold focus:outline-none focus:border-cyan-500 cursor-pointer max-w-xs"
              aria-label={isFa ? 'روش ارزیابی' : 'Evaluation method'}
            >
              <option value="idea6_oracle">{isFa ? 'داور Future-KL (ایده ۶)' : 'Future-KL Judge (Idea 6)'}</option>
              {KV_METHODS_REGISTRY.filter(m => !m.id.includes('idea6')).map(m => (
                <option key={m.id} value={m.id}>{m.name}</option>
              ))}
            </select>

            <div className="flex items-center bg-slate-950 border border-slate-800 rounded-xl p-0.5 text-[11px] font-mono">
              {([
                { id: 'recall', label: isFa ? 'بازخوانی' : 'Recall' },
                { id: 'futureKl', label: 'KL' },
                { id: 'deltaNll', label: 'ΔNLL' }
              ] as { id: SweepMetric; label: string }[]).map(opt => (
                <button
                  key={opt.id}
                  onClick={() => setDisplayMetric(opt.id)}
                  className={`px-2.5 py-1 rounded-lg transition cursor-pointer ${
                    displayMetric === opt.id
                      ? 'bg-cyan-600 text-white font-bold shadow-sm'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="flex items-center bg-slate-950 border border-slate-800 rounded-xl p-0.5 text-[11px] font-mono">
              {([
                { id: 'compact', label: '5×5' },
                { id: 'standard', label: '7×7' },
                { id: 'dense', label: '9×9' }
              ] as { id: GridResolution; label: string }[]).map(res => (
                <button
                  key={res.id}
                  onClick={() => setResolution(res.id)}
                  className={`px-2 py-1 rounded-lg transition cursor-pointer ${
                    resolution === res.id
                      ? 'bg-indigo-600 text-white font-bold'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {res.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Quantitative Sensitivity KPI Strip */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-3 space-y-1">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span>{isFa ? 'نقطه بهینه پارتو' : 'Pareto Knee Point'}</span>
              <Target className="w-3.5 h-3.5 text-emerald-400" />
            </div>
            <div className="font-mono text-sm font-black text-emerald-400">
              {sweepData.bestPareto
                ? `m=${sweepData.bestPareto.m}, α=${sweepData.bestPareto.budget}%`
                : '—'}
            </div>
            <div className="text-[10px] font-mono text-slate-500">
              {sweepData.bestPareto
                ? `${isFa ? 'بازخوانی:' : 'Recall:'} ${(sweepData.bestPareto.recall * 100).toFixed(1)}%`
                : ''}
            </div>
          </div>

          <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-3 space-y-1">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span>{isFa ? 'حداقل بودجه برای ≥۹۰٪ بازخوانی' : 'Min Budget for ≥90% Recall'}</span>
              <Sliders className="w-3.5 h-3.5 text-cyan-400" />
            </div>
            <div className="font-mono text-sm font-black text-cyan-300">
              {sweepData.minBudgetFor90
                ? `α=${sweepData.minBudgetFor90.budget}% (m=${sweepData.minBudgetFor90.m})`
                : isFa
                ? 'نیاز به بودجه بیشتر'
                : 'Not reached'}
            </div>
            <div className="text-[10px] font-mono text-slate-500">
              {sweepData.minBudgetFor90
                ? `${isFa ? 'حافظه:' : 'KV:'} ${sweepData.minBudgetFor90.kvMemoryKb.toFixed(0)} KB`
                : isFa
                ? 'در بازه فعلی'
                : 'In current grid'}
            </div>
          </div>

          <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-3 space-y-1">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <span>{isFa ? 'حساسیت نسبت به بودجه (∂R/∂α)' : 'Budget Sensitivity (ΔR)'}</span>
              <TrendingUp className="w-3.5 h-3.5 text-indigo-400" />
            </div>
            <div className="font-mono text-sm font-black text-indigo-300">
              +{(sweepData.avgBudgetGain * 100).toFixed(1)}%
            </div>
            <div className="text-[10px] font-mono text-slate-500">
              {isFa
                ? `رشد میانگین از α=${budgetValues[0]}% تا ${budgetValues[budgetValues.length - 1]}%`
                : `Avg gain α=${budgetValues[0]}% → ${budgetValues[budgetValues.length - 1]}%`}
            </div>
          </div>

          <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-3 space-y-1">
            <div className="flex items-center justify-between text-[11px] text-slate-400">
              <ConceptTooltip term="kv_cache">
                <span>{isFa ? 'حساسیت نسبت به افق m (ΔR)' : 'Horizon Sensitivity (ΔR)'}</span>
              </ConceptTooltip>
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
            </div>
            <div className="font-mono text-sm font-black text-amber-300">
              {(sweepData.avgHorizonSwing * 100).toFixed(1)}%
            </div>
            <div className="text-[10px] font-mono text-slate-500">
              {isFa
                ? `برآورد کل کش FP16: ${(fullKvBytes / 1024).toFixed(0)} KB`
                : `Full FP16 KV: ${(fullKvBytes / 1024).toFixed(0)} KB`}
            </div>
          </div>
        </div>

        {/* 2D Interactive Heatmap */}
        <div className="overflow-x-auto">
          <div className="min-w-[600px] bg-slate-950/90 border border-slate-800 rounded-2xl p-4 space-y-2">
            {/* X-Axis Header (mHorizon) */}
            <div className="flex items-center gap-1.5 text-[11px] font-mono text-slate-400 pb-2 border-b border-slate-800">
              <div className="w-28 shrink-0 text-slate-300 font-bold flex flex-col leading-tight">
                <span>{isFa ? 'بودجه α ↓ / افق m →' : 'Budget α ↓ / m →'}</span>
                <span className="text-[9px] text-slate-500 font-normal">
                  {isFa ? 'کلیک برای اعمال' : 'Click cell to apply'}
                </span>
              </div>
              {mValues.map(m => (
                <div
                  key={m}
                  className={`flex-1 text-center py-1 rounded-md ${
                    m === mHorizon
                      ? 'bg-indigo-500/20 text-indigo-300 font-bold border border-indigo-500/40'
                      : 'text-slate-400'
                  }`}
                >
                  m={m}
                </div>
              ))}
            </div>

            {/* Matrix Rows (budgetPercent) */}
            <div className="space-y-1.5">
              {sweepData.matrix.map((row, bi) => {
                const rowBudget = budgetValues[bi];
                const isRowActive = rowBudget === budgetPercent;
                return (
                  <div key={rowBudget} className="flex items-center gap-1.5">
                    <div
                      className={`w-28 shrink-0 font-mono text-[11px] px-2 py-2 rounded-lg text-center border ${
                        isRowActive
                          ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40 font-bold'
                          : 'bg-slate-900/70 text-slate-300 border-slate-800'
                      }`}
                    >
                      α = {rowBudget}%
                    </div>

                    {row.map(cell => {
                      const val =
                        displayMetric === 'recall'
                          ? cell.recall
                          : displayMetric === 'futureKl'
                          ? cell.futureKl
                          : cell.deltaNll;
                      const style = getCellBackground(
                        val,
                        displayMetric,
                        accessibility.mode,
                        sweepData.minMetricVal,
                        sweepData.maxMetricVal
                      );
                      const isActiveCell = cell.m === mHorizon && cell.budget === budgetPercent;
                      const isParetoCell =
                        sweepData.bestPareto &&
                        cell.m === sweepData.bestPareto.m &&
                        cell.budget === sweepData.bestPareto.budget;

                      return (
                        <button
                          key={`${cell.budget}-${cell.m}`}
                          type="button"
                          onMouseEnter={() => setHoveredCell(cell)}
                          onMouseLeave={() => setHoveredCell(null)}
                          onClick={() => {
                            setMHorizon(cell.m);
                            setBudgetPercent(cell.budget);
                          }}
                          style={{ backgroundColor: style.bg }}
                          className={`flex-1 h-11 rounded-lg font-mono text-xs flex flex-col items-center justify-center transition-all cursor-pointer relative ${style.textClass} ${
                            isActiveCell
                              ? 'ring-2 ring-white shadow-lg scale-[1.03] z-10'
                              : isParetoCell
                              ? 'ring-2 ring-amber-400/90'
                              : 'hover:ring-1 hover:ring-cyan-300/80 border border-slate-800/60'
                          }`}
                          title={`m=${cell.m}, α=${cell.budget}% | Recall=${(cell.recall * 100).toFixed(1)}% | Future-KL=${cell.futureKl.toFixed(4)} | ΔNLL=+${cell.deltaNll.toFixed(3)} | KV=${cell.kvMemoryKb.toFixed(0)} KB`}
                        >
                          <span className="leading-none">{formatCellVal(cell)}</span>
                          <span className="text-[9px] opacity-80 mt-0.5 leading-none">
                            {isParetoCell ? '★' : ''}
                            {cell.retainedCount}/{cell.totalTokens}t
                          </span>
                        </button>
                      );
                    })}
                  </div>
                );
              })}
            </div>

            {/* Footer Legend & Live Inspector */}
            <div className="pt-3 mt-2 border-t border-slate-800 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-[11px] font-mono">
              <div className="flex flex-wrap items-center gap-3 text-slate-400">
                <span className="flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded ring-2 ring-white bg-slate-800 inline-block"></span>
                  <span>{isFa ? 'تنظیم فعال کنونی' : 'Active (m, α)'}</span>
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded ring-2 ring-amber-400 bg-slate-800 inline-block"></span>
                  <span>{isFa ? '★ نقطه بهینه پارتو' : '★ Pareto Knee'}</span>
                </span>
                <span className="text-slate-500">
                  {displayMetric === 'recall'
                    ? isFa
                      ? 'دامنه: کمترین → بیشترین بازخوانی'
                      : 'Scale: Low → High Recall'
                    : isFa
                    ? 'دامنه: بیشترین خطا → کمترین خطا'
                    : 'Scale: Higher → Lower Error'}
                </span>
              </div>

              {hoveredCell ? (
                <div className="text-cyan-300 bg-slate-900 border border-cyan-500/30 px-2.5 py-1 rounded-lg">
                  m={hoveredCell.m}, α={hoveredCell.budget}% • R={(hoveredCell.recall * 100).toFixed(1)}% • KL=
                  {hoveredCell.futureKl.toFixed(4)} • ΔNLL=+{hoveredCell.deltaNll.toFixed(3)} • KV=
                  {hoveredCell.kvMemoryKb.toFixed(0)} KB
                </div>
              ) : (
                <div className="text-slate-500 flex items-center gap-1">
                  <AlertCircle className="w-3.5 h-3.5" />
                  <span>
                    {isFa
                      ? 'نشانگر را روی هر خانه ببرید یا برای اعمال کلیک کنید.'
                      : 'Hover or click any cell to inspect and apply.'}
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* rasbt/LLMs-from-scratch Reference Implementation Bridge */}
      <div className="bg-slate-900/90 border border-indigo-500/30 rounded-2xl overflow-hidden shadow-xl">
        <button
          type="button"
          onClick={() => setShowRasbtDrawer(!showRasbtDrawer)}
          className="w-full p-4 sm:p-5 flex items-center justify-between text-start hover:bg-slate-800/40 transition cursor-pointer"
        >
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-indigo-500/15 border border-indigo-500/40 flex items-center justify-center shrink-0">
              <Cpu className="w-4 h-4 text-indigo-300" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white flex items-center gap-2 flex-wrap">
                <span>
                  {isFa
                    ? 'پیاده‌سازی مرجع PyTorch بر اساس مخزن LLMs-from-scratch'
                    : 'PyTorch Reference Implementations (rasbt/LLMs-from-scratch)'}
                </span>
                <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-indigo-950 text-indigo-300 border border-indigo-700/60">
                  Live-Synced: m={mHorizon}, α={budgetPercent}%, sinks={sinkCount}
                </span>
              </h3>
              <p className="text-[11px] text-slate-400 mt-0.5">
                {isFa
                  ? 'کدهای واقعی بافر cache_k/cache_v، اشاره‌گر ptr_cur، برآوردگر حافظه GQA، توابع RoPE/RMSNorm و بسط Future-KL بر بستر کدهای رسمی مخزن Sebastian Raschka.'
                  : 'Authentic cache_k/cache_v buffers, ptr_cur pre-allocation, GQA memory estimator, RoPE/RMSNorm, and Future-KL masking built directly on Sebastian Raschka’s LLMs-from-scratch.'}
              </p>
            </div>
          </div>
          {showRasbtDrawer ? (
            <ChevronUp className="w-4 h-4 text-slate-400 shrink-0" />
          ) : (
            <ChevronDown className="w-4 h-4 text-slate-400 shrink-0" />
          )}
        </button>

        {showRasbtDrawer && (
          <div className="px-4 sm:px-5 pb-5 space-y-4 border-t border-slate-800 pt-4">
            {/* Switch between Rasbt Modules vs 25 Methods on gpt_with_kv_cache_optimized.py */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex bg-slate-950 border border-slate-800 rounded-xl p-1 text-xs">
                <button
                  type="button"
                  onClick={() => setCodeDrawerMode('rasbt_arch')}
                  className={`px-3 py-1 rounded-lg font-semibold cursor-pointer transition ${
                    codeDrawerMode === 'rasbt_arch' ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {isFa ? 'ماژول‌های ch04/ch05/chC-D' : 'ch04 / ch05 / chC-D Modules'}
                </button>
                <button
                  type="button"
                  onClick={() => setCodeDrawerMode('25_methods')}
                  className={`px-3 py-1 rounded-lg font-semibold cursor-pointer transition ${
                    codeDrawerMode === '25_methods' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {isFa ? 'کد ۲۵ روش روی gpt_with_kv_cache_optimized' : '25 Methods on gpt_with_kv_cache_optimized'}
                </button>
              </div>
            </div>

            {codeDrawerMode === 'rasbt_arch' ? (
              <div className="flex flex-wrap items-center gap-1.5">
                {RASBT_LLMS_FROM_SCRATCH_REFS.map(ref => (
                  <button
                    key={ref.id}
                    type="button"
                    onClick={() => setSelectedRasbtId(ref.id)}
                    className={`px-2.5 py-1.5 rounded-lg text-[11px] font-mono transition cursor-pointer border ${
                      selectedRasbtId === ref.id
                        ? 'bg-indigo-600 text-white border-indigo-400 font-bold shadow'
                        : 'bg-slate-950 text-slate-400 border-slate-800 hover:text-white hover:border-slate-700'
                    }`}
                  >
                    {isFa ? ref.titleFa : ref.titleEn}
                  </button>
                ))}
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-1.5">
                {KV_METHODS_REGISTRY.map(m => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setSelectedMethodCodeId(m.id)}
                    className={`px-2 py-1 rounded-lg text-[10px] font-mono transition cursor-pointer border ${
                      selectedMethodCodeId === m.id
                        ? 'bg-emerald-600 text-white border-emerald-400 font-bold shadow'
                        : 'bg-slate-950 text-slate-400 border-slate-800 hover:text-white hover:border-slate-700'
                    }`}
                  >
                    {m.id}
                  </button>
                ))}
              </div>
            )}

            {/* Metadata + Code Block */}
            <div className="space-y-3">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 font-mono text-[10px] text-cyan-300">
                    {activeRasbtRef.chapter}
                  </span>
                  <a
                    href={activeRasbtRef.githubUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 font-mono text-[11px] text-indigo-300 hover:text-indigo-200 underline"
                  >
                    <span>github.com/rasbt/LLMs-from-scratch/{activeRasbtRef.repoPath}</span>
                    <ExternalLink className="w-3 h-3" />
                  </a>
                </div>

                <button
                  type="button"
                  onClick={() => handleCopyCode(activeRasbtRef.id, generatedCode)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-[11px] font-mono transition cursor-pointer self-start sm:self-auto"
                >
                  {copiedId === activeRasbtRef.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-400" />
                      <span className="text-emerald-300">{isFa ? 'کپی شد' : 'Copied'}</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      <span>{isFa ? 'کپی کد' : 'Copy Code'}</span>
                    </>
                  )}
                </button>
              </div>

              <p className="text-xs text-slate-300 bg-slate-950/70 border border-slate-800/80 rounded-xl p-3 leading-relaxed">
                {isFa ? activeRasbtRef.summaryFa : activeRasbtRef.summaryEn}
              </p>

              <pre
                dir="ltr"
                className="p-4 bg-slate-950 rounded-xl border border-slate-800 text-[11px] font-mono text-slate-200 overflow-x-auto leading-relaxed custom-scrollbar max-h-80 text-left"
              >
                <code>{generatedCode}</code>
              </pre>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
