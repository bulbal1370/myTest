import React, { useState, useMemo } from 'react';
import {
  Grid3X3,
  Sliders,
  Sparkles,
  ExternalLink,
  Copy,
  Check,
  Target,
  TrendingUp,
  Cpu,
  AlertCircle,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import {
  AccessibilitySettings,
  DivergenceMetric,
  HFModelConfig,
  InterventionScheme,
  NormalizationMethod,
  PromptSample,
} from '../types';
import { runFullOptimizedKvSimulation } from '../utils/futureKlEngine';
import {
  RASBT_LLMS_FROM_SCRATCH_REFS,
  estimateKvCacheBytesRasbt,
  getEstimatedHeadDim,
  generateMethodOnOptimizedKvCache,
} from '../data/llmsFromScratchCode';
import { KV_METHODS_REGISTRY } from '../data/benchmarkSuite';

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
  recall: number;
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
    budgetValues: [10, 20, 35, 50, 70],
  },
  standard: {
    mValues: [5, 15, 30, 50, 100, 200, 500],
    budgetValues: [5, 10, 15, 20, 30, 45, 65],
  },
  dense: {
    mValues: [5, 15, 25, 50, 80, 128, 200, 350, 500],
    budgetValues: [5, 10, 15, 20, 25, 35, 45, 60, 80],
  },
};

function getCellBackground(
  value: number,
  metric: SweepMetric,
  mode: AccessibilitySettings['mode'],
  minVal: number,
  maxVal: number
): { bg: string; textClass: string } {
  const span = Math.max(1e-9, maxVal - minVal);
  const rawNorm = (value - minVal) / span;
  const goodness = metric === 'recall' ? rawNorm : 1 - rawNorm;
  const clamped = Math.max(0, Math.min(1, goodness));

  if (mode === 'high_contrast') {
    if (clamped >= 0.75) return { bg: `rgba(250, 204, 21, ${0.4 + clamped * 0.5})`, textClass: 'text-slate-950 font-bold' };
    if (clamped >= 0.4) return { bg: `rgba(56, 189, 248, ${0.25 + clamped * 0.35})`, textClass: 'text-white font-semibold' };
    return { bg: 'rgba(15, 23, 42, 0.95)', textClass: 'text-slate-200' };
  }

  if (mode === 'deuteranopia') {
    const r = Math.round(217 * (1 - clamped) + 37 * clamped);
    const g = Math.round(119 * (1 - clamped) + 99 * clamped);
    const b = Math.round(6 * (1 - clamped) + 235 * clamped);
    return {
      bg: `rgba(${r}, ${g}, ${b}, ${0.25 + clamped * 0.6})`,
      textClass: 'text-white font-semibold',
    };
  }

  if (mode === 'tritanopia') {
    const r = Math.round(225 * (1 - clamped) + 13 * clamped);
    const g = Math.round(29 * (1 - clamped) + 148 * clamped);
    const b = Math.round(72 * (1 - clamped) + 136 * clamped);
    return {
      bg: `rgba(${r}, ${g}, ${b}, ${0.22 + clamped * 0.58})`,
      textClass: 'text-white font-semibold',
    };
  }

  if (clamped >= 0.7) {
    const t = (clamped - 0.7) / 0.3;
    return {
      bg: `rgba(${Math.round(16 - 6 * t)}, ${Math.round(148 + 37 * t)}, ${Math.round(136 - 7 * t)}, ${0.4 + t * 0.4})`,
      textClass: 'text-white font-semibold',
    };
  }
  if (clamped >= 0.35) {
    const t = (clamped - 0.35) / 0.35;
    return {
      bg: `rgba(${Math.round(65 - 40 * t)}, ${Math.round(80 + 50 * t)}, ${Math.round(105 + 30 * t)}, ${0.32 + t * 0.2})`,
      textClass: 'text-slate-100',
    };
  }
  return {
    bg: `rgba(${Math.round(180 - 70 * clamped)}, ${Math.round(25 + 50 * clamped)}, ${Math.round(60 + 35 * clamped)}, ${0.28 + (0.35 - clamped) * 0.3})`,
    textClass: 'text-rose-100',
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
  setBudgetPercent,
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
          fullOut.liveMethodEvaluations.find((e) => e.methodId === resolvedMethodId) ||
          fullOut.liveMethodEvaluations.find((e) => e.methodId === 'idea6_oracle_evict');

        const retainedSet =
          fullOut.retainedSetsByMethod[resolvedMethodId] ||
          targetEval?.retainedSet ||
          fullOut.retainedSetsByMethod.idea6_oracle_evict;

        const evidenceTokens = sim.tokens.filter((t) => t.isEvidence);
        const totalEv = evidenceTokens.length;
        let keptEv = 0;
        let methodRetained = 0;
        sim.tokens.forEach((t) => {
          const kept = retainedSet ? retainedSet.has(t.id) : Boolean(t.isRetainedByMethod[resolvedMethodId]);
          if (kept) methodRetained++;
          if (t.isEvidence && kept) keptEv++;
        });
        const recall = targetEval ? targetEval.evidenceRecall : totalEv > 0 ? keptEv / totalEv : 1.0;
        const estKl = targetEval ? targetEval.futureKl : sim.estimatedFutureKl;
        const estNll = targetEval ? targetEval.deltaNll : sim.estimatedDeltaNll;

        const compRatio = activeModel.kvCompressionRatio ?? 1.0;
        const kvBytes =
          estimateKvCacheBytesRasbt({
            batchSize: 1,
            seqLen: methodRetained,
            numLayers: activeModel.numLayers,
            numKvHeads: activeModel.numKvHeads,
            headDim,
            dtypeBytes: 2,
          }) * compRatio;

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
          paretoScore,
        };

        const trackedVal =
          displayMetric === 'recall' ? cell.recall : displayMetric === 'futureKl' ? cell.futureKl : cell.deltaNll;

        if (trackedVal < minMetricVal) minMetricVal = trackedVal;
        if (trackedVal > maxMetricVal) maxMetricVal = trackedVal;
        if (!bestPareto || cell.paretoScore > bestPareto.paretoScore) bestPareto = cell;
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

    let budgetSensitivitySum = 0;
    for (let mi = 0; mi < mValues.length; mi++) {
      budgetSensitivitySum += matrix[budgetValues.length - 1][mi].recall - matrix[0][mi].recall;
    }
    const avgBudgetGain = budgetSensitivitySum / Math.max(1, mValues.length);

    let horizonSensitivitySum = 0;
    for (let bi = 0; bi < budgetValues.length; bi++) {
      const vals = matrix[bi].map((c) => c.recall);
      horizonSensitivitySum += Math.max(...vals) - Math.min(...vals);
    }
    const avgHorizonSwing = horizonSensitivitySum / Math.max(1, budgetValues.length);

    return {
      matrix,
      minMetricVal,
      maxMetricVal,
      bestPareto,
      minBudgetFor90,
      avgBudgetGain,
      avgHorizonSwing,
      totalRuns: mValues.length * budgetValues.length,
      elapsedMs: Math.max(1, Math.round(performance.now() - startMs)),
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
    headDim,
  ]);

  const activeRasbtRef = useMemo(
    () => RASBT_LLMS_FROM_SCRATCH_REFS.find((r) => r.id === selectedRasbtId) || RASBT_LLMS_FROM_SCRATCH_REFS[0],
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
        dtypeBytes: 2,
      }),
    [sweepData.matrix, activePrompt.approxTokenCount, activeModel.numLayers, activeModel.numKvHeads, headDim]
  );

  return (
    <div className="space-y-5">
      {/* 2D Sensitivity Analysis Card */}
      <div className="console-panel p-5 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-white/[0.07]">
          <div>
            <div className="flex items-center gap-2">
              <Grid3X3 className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm sm:text-base font-semibold text-white">
                {isFa ? 'تحلیل حساسیت خودکار (Sensitivity Heatmap: m × Budget)' : 'Automated 2D Sensitivity Heatmap (m × Budget)'}
              </h2>
              <span className="text-xs font-mono text-slate-400 tabular-nums">
                · {sweepData.totalRuns} runs ({sweepData.elapsedMs}ms)
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              {isFa
                ? 'تاثیر تغییر هم‌زمان Horizon (m) و Budget (%) روی Recall، Future-KL و ΔNLL. روی هر خانه کلیک کنید تا همان تنظیم اعمال شود.'
                : 'Sweeps (m, Budget %) grid live. Click any cell to apply its parameters.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <select
              value={targetMethod}
              onChange={(e) => setTargetMethod(e.target.value as SweepMethod)}
              className="bg-[#0B0F15] border border-white/[0.1] rounded-lg px-2.5 py-1.5 text-xs text-slate-200 cursor-pointer max-w-xs"
            >
              <option value="idea6_oracle">Future-KL Judge (Oracle)</option>
              {KV_METHODS_REGISTRY.filter((m) => !m.id.includes('idea6')).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>

            <div className="flex items-center bg-[#0B0F15] border border-white/[0.08] rounded-lg p-0.5 text-xs font-mono">
              {(
                [
                  { id: 'recall', label: 'Recall' },
                  { id: 'futureKl', label: 'KL' },
                  { id: 'deltaNll', label: 'ΔNLL' },
                ] as { id: SweepMetric; label: string }[]
              ).map((opt) => (
                <button
                  key={opt.id}
                  onClick={() => setDisplayMetric(opt.id)}
                  className={`px-2.5 py-1 rounded-md transition cursor-pointer ${
                    displayMetric === opt.id ? 'bg-indigo-600 text-white font-semibold' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="flex items-center bg-[#0B0F15] border border-white/[0.08] rounded-lg p-0.5 text-xs font-mono">
              {(
                [
                  { id: 'compact', label: '5×5' },
                  { id: 'standard', label: '7×7' },
                  { id: 'dense', label: '9×9' },
                ] as { id: GridResolution; label: string }[]
              ).map((res) => (
                <button
                  key={res.id}
                  onClick={() => setResolution(res.id)}
                  className={`px-2 py-1 rounded-md transition cursor-pointer ${
                    resolution === res.id ? 'bg-white/[0.12] text-white font-semibold' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {res.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* 4 Sensitivity KPIs */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="console-subpanel p-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>{isFa ? 'نقطه بهینه (Pareto)' : 'Pareto Knee'}</span>
              <Target className="w-3.5 h-3.5 text-emerald-400" />
            </div>
            <div className="font-mono text-sm font-bold text-emerald-400 mt-1 tabular-nums">
              {sweepData.bestPareto ? `m=${sweepData.bestPareto.m}, α=${sweepData.bestPareto.budget}%` : '—'}
            </div>
            <div className="text-[11px] font-mono text-slate-500 mt-0.5 tabular-nums">
              {sweepData.bestPareto ? `Recall ${(sweepData.bestPareto.recall * 100).toFixed(1)}%` : ''}
            </div>
          </div>

          <div className="console-subpanel p-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>{isFa ? 'حداقل Budget برای ≥۹۰٪' : 'Min Budget ≥90%'}</span>
              <Sliders className="w-3.5 h-3.5 text-cyan-400" />
            </div>
            <div className="font-mono text-sm font-bold text-cyan-300 mt-1 tabular-nums">
              {sweepData.minBudgetFor90 ? `${sweepData.minBudgetFor90.budget}% (m=${sweepData.minBudgetFor90.m})` : '—'}
            </div>
            <div className="text-[11px] font-mono text-slate-500 mt-0.5 tabular-nums">
              {sweepData.minBudgetFor90 ? `${sweepData.minBudgetFor90.kvMemoryKb.toFixed(0)} KB` : isFa ? 'در این بازه ندارد' : 'Out of grid'}
            </div>
          </div>

          <div className="console-subpanel p-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>{isFa ? 'اثر Budget (∂R/∂α)' : 'Budget Gain (ΔR)'}</span>
              <TrendingUp className="w-3.5 h-3.5 text-indigo-400" />
            </div>
            <div className="font-mono text-sm font-bold text-indigo-300 mt-1 tabular-nums">
              +{(sweepData.avgBudgetGain * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] font-mono text-slate-500 mt-0.5 tabular-nums">
              {budgetValues[0]}% → {budgetValues[budgetValues.length - 1]}%
            </div>
          </div>

          <div className="console-subpanel p-3">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>{isFa ? 'حساسیت به m (ΔR)' : 'Horizon Swing (ΔR)'}</span>
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
            </div>
            <div className="font-mono text-sm font-bold text-amber-300 mt-1 tabular-nums">
              {(sweepData.avgHorizonSwing * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] font-mono text-slate-500 mt-0.5 tabular-nums">
              Full FP16: {(fullKvBytes / 1024).toFixed(0)} KB
            </div>
          </div>
        </div>

        {/* 2D Matrix */}
        <div className="overflow-x-auto">
          <div className="min-w-[580px] console-subpanel p-4 space-y-2">
            <div className="flex items-center gap-1.5 text-xs font-mono text-slate-400 pb-2 border-b border-white/[0.06]">
              <div className="w-24 shrink-0 text-slate-300 font-semibold">Budget ↓ / m →</div>
              {mValues.map((m) => (
                <div
                  key={m}
                  className={`flex-1 text-center py-1 rounded ${
                    m === mHorizon ? 'bg-indigo-500/20 text-indigo-300 font-bold' : ''
                  }`}
                >
                  m={m}
                </div>
              ))}
            </div>

            <div className="space-y-1.5">
              {sweepData.matrix.map((row, bi) => {
                const rowBudget = budgetValues[bi];
                const isRowActive = rowBudget === budgetPercent;
                return (
                  <div key={rowBudget} className="flex items-center gap-1.5">
                    <div
                      className={`w-24 shrink-0 font-mono text-xs px-2 py-2 rounded text-center border ${
                        isRowActive
                          ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40 font-semibold'
                          : 'bg-[#11161F] text-slate-300 border-white/[0.06]'
                      }`}
                    >
                      {rowBudget}%
                    </div>

                    {row.map((cell) => {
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
                          className={`flex-1 h-11 rounded-md font-mono text-xs flex flex-col items-center justify-center transition cursor-pointer tabular-nums ${
                            style.textClass
                          } ${
                            isActiveCell
                              ? 'ring-2 ring-white z-10'
                              : isParetoCell
                              ? 'ring-2 ring-amber-400'
                              : 'hover:ring-1 hover:ring-cyan-300'
                          }`}
                        >
                          <span className="leading-none">{formatCellVal(cell)}</span>
                          <span className="text-[10px] opacity-80 mt-0.5 leading-none">
                            {isParetoCell ? '★ ' : ''}
                            {cell.retainedCount}/{cell.totalTokens}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                );
              })}
            </div>

            <div className="pt-3 mt-2 border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-slate-400">
              <div className="flex items-center gap-4">
                <span>⬜ {isFa ? 'تنظیم فعال' : 'Active'}</span>
                <span className="text-amber-300">★ Pareto</span>
              </div>
              {hoveredCell ? (
                <div className="text-cyan-300 tabular-nums">
                  m={hoveredCell.m}, Budget={hoveredCell.budget}% · Recall={(hoveredCell.recall * 100).toFixed(1)}% ·
                  KL={hoveredCell.futureKl.toFixed(4)} · ΔNLL=+{hoveredCell.deltaNll.toFixed(3)} · KV=
                  {hoveredCell.kvMemoryKb.toFixed(0)} KB
                </div>
              ) : (
                <div className="flex items-center gap-1.5 text-slate-500">
                  <AlertCircle className="w-3.5 h-3.5" />
                  <span>{isFa ? 'روی هر سلول کلیک کنید تا اعمال شود.' : 'Click any cell to apply.'}</span>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* PyTorch Reference Code Drawer */}
      <div className="console-panel overflow-hidden">
        <button
          type="button"
          onClick={() => setShowRasbtDrawer(!showRasbtDrawer)}
          className="w-full p-4 flex items-center justify-between text-start hover:bg-white/[0.02] transition cursor-pointer"
        >
          <div className="flex items-center gap-3">
            <Cpu className="w-4 h-4 text-indigo-400 shrink-0" />
            <div>
              <h3 className="text-sm font-semibold text-white">
                {isFa ? 'کد مرجع PyTorch (rasbt/LLMs-from-scratch & ۲۵ روش)' : 'PyTorch Reference Implementations (rasbt & 25 Methods)'}
              </h3>
              <p className="text-xs text-slate-400 mt-0.5 font-mono">
                Synced: m={mHorizon}, budget={budgetPercent}%, sinks={sinkCount}
              </p>
            </div>
          </div>
          {showRasbtDrawer ? <ChevronUp className="w-4 h-4 text-slate-400" /> : <ChevronDown className="w-4 h-4 text-slate-400" />}
        </button>

        {showRasbtDrawer && (
          <div className="px-4 pb-4 pt-3 border-t border-white/[0.07] space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex bg-[#0B0F15] border border-white/[0.08] rounded-lg p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setCodeDrawerMode('rasbt_arch')}
                  className={`px-3 py-1 rounded-md font-medium cursor-pointer transition ${
                    codeDrawerMode === 'rasbt_arch' ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  rasbt (ch04 / ch05 / chC-D)
                </button>
                <button
                  type="button"
                  onClick={() => setCodeDrawerMode('25_methods')}
                  className={`px-3 py-1 rounded-md font-medium cursor-pointer transition ${
                    codeDrawerMode === '25_methods' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  25 KV Methods
                </button>
              </div>

              <button
                type="button"
                onClick={() => handleCopyCode(activeRasbtRef.id, generatedCode)}
                className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-[#0B0F15] border border-white/[0.1] hover:text-white text-slate-300 text-xs font-mono cursor-pointer"
              >
                {copiedId === activeRasbtRef.id ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" />
                    <span className="text-emerald-300">{isFa ? 'کپی شد' : 'Copied'}</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    <span>{isFa ? 'کپی کد' : 'Copy'}</span>
                  </>
                )}
              </button>
            </div>

            {codeDrawerMode === 'rasbt_arch' ? (
              <div className="flex flex-wrap gap-1.5">
                {RASBT_LLMS_FROM_SCRATCH_REFS.map((ref) => (
                  <button
                    key={ref.id}
                    type="button"
                    onClick={() => setSelectedRasbtId(ref.id)}
                    className={`px-2.5 py-1 rounded-md text-xs font-mono cursor-pointer border transition ${
                      selectedRasbtId === ref.id
                        ? 'bg-indigo-600 text-white border-indigo-500'
                        : 'bg-[#0B0F15] text-slate-400 border-white/[0.07] hover:text-white'
                    }`}
                  >
                    {isFa ? ref.titleFa : ref.titleEn}
                  </button>
                ))}
              </div>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {KV_METHODS_REGISTRY.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setSelectedMethodCodeId(m.id)}
                    className={`px-2.5 py-1 rounded-md text-xs font-mono cursor-pointer border transition ${
                      selectedMethodCodeId === m.id
                        ? 'bg-emerald-600 text-white border-emerald-500'
                        : 'bg-[#0B0F15] text-slate-400 border-white/[0.07] hover:text-white'
                    }`}
                  >
                    {m.id}
                  </button>
                ))}
              </div>
            )}

            <div className="flex items-center justify-between text-xs text-slate-400 font-mono">
              <span>{activeRasbtRef.chapter}</span>
              <a
                href={activeRasbtRef.githubUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-indigo-400 hover:underline"
              >
                <span>rasbt/{activeRasbtRef.repoPath}</span>
                <ExternalLink className="w-3 h-3" />
              </a>
            </div>

            <pre
              dir="ltr"
              className="p-4 console-subpanel text-xs font-mono text-slate-200 overflow-x-auto leading-relaxed max-h-80 text-left"
            >
              <code>{generatedCode}</code>
            </pre>
          </div>
        )}
      </div>
    </div>
  );
};
