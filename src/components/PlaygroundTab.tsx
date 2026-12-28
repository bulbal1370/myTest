import React, { useState, useMemo } from 'react';
import {
  Sliders,
  Sparkles,
  Target,
  Brain,
  Wrench,
  Flame,
  ArrowRight,
  Database,
  BarChart2,
  Cpu,
  CheckCircle2,
  AlertTriangle,
  Info,
  Grid3X3,
  Layers,
} from 'lucide-react';
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts';
import { BENCHMARK_DATASETS } from '../data/datasets';
import { KV_METHODS_REGISTRY } from '../data/benchmarkSuite';
import { runFullOptimizedKvSimulation } from '../utils/futureKlEngine';
import {
  buildConfigFingerprint,
  computeSanityVerdictFromScores,
  computeX2Disentanglement,
} from '../utils/statisticalVerdictEngine';
import {
  InterventionScheme,
  DivergenceMetric,
  NormalizationMethod,
  TokenItem,
  AccessibilitySettings,
  HFModelConfig,
  PromptSample,
} from '../types';
import { getAccessibleTokenStyle, getChartPalette } from '../utils/accessibility';
import { ConceptTooltip } from './ConceptTooltip';
import { SensitivityAnalysisPanel } from './SensitivityAnalysisPanel';

interface PlaygroundTabProps {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
  activeModel: HFModelConfig;
  onOpenModelManager: () => void;
  selectedDatasetId: string;
  setSelectedDatasetId: (id: string) => void;
  isCustom: boolean;
  setIsCustom: (v: boolean) => void;
  customPromptText: string;
  setCustomPromptText: (t: string) => void;
  customReferenceY: string;
  setCustomReferenceY: (t: string) => void;
  customHasThinking: boolean;
  setCustomHasThinking: (v: boolean) => void;
  customHasTools: boolean;
  setCustomHasTools: (v: boolean) => void;
  mHorizon: number;
  setMHorizon: (m: number) => void;
  budgetPercent: number;
  setBudgetPercent: (b: number) => void;
  intervention: InterventionScheme;
  setIntervention: (i: InterventionScheme) => void;
  metric: DivergenceMetric;
  setMetric: (m: DivergenceMetric) => void;
  normalization: NormalizationMethod;
  setNormalization: (n: NormalizationMethod) => void;
  temperature: number;
  setTemperature: (t: number) => void;
  sinkCount: number;
  setSinkCount: (s: number) => void;
  onGoToComparativeBenchmark: () => void;
  onGoToArchitecture: () => void;
  onGoToGeneration?: () => void;
  datasetList?: PromptSample[];
  onOpenDatasetManager?: () => void;
}

type StageView = 'tokens' | 'curves' | 'sensitivity' | 'all';

export const PlaygroundTab: React.FC<PlaygroundTabProps> = ({
  lang,
  accessibility,
  activeModel,
  onOpenModelManager,
  selectedDatasetId,
  setSelectedDatasetId,
  isCustom,
  setIsCustom,
  customPromptText,
  setCustomPromptText,
  customReferenceY,
  setCustomReferenceY,
  customHasThinking,
  setCustomHasThinking,
  customHasTools,
  setCustomHasTools,
  mHorizon,
  setMHorizon,
  budgetPercent,
  setBudgetPercent,
  intervention,
  setIntervention,
  metric,
  setMetric,
  normalization,
  setNormalization,
  temperature,
  setTemperature,
  sinkCount,
  setSinkCount,
  onGoToComparativeBenchmark,
  onGoToArchitecture,
  onGoToGeneration,
  datasetList,
  onOpenDatasetManager,
}) => {
  const isFa = lang === 'fa';

  const [taskFilter, setTaskFilter] = useState<string>('all');
  const [lengthFilter, setLengthFilter] = useState<string>('all');
  const [langFilter, setLangFilter] = useState<string>('all');
  const [selectedToken, setSelectedToken] = useState<TokenItem | null>(null);
  const [focusMethodId, setFocusMethodId] = useState<string>('idea6_oracle');
  const [showAllMethodBars, setShowAllMethodBars] = useState<boolean>(false);
  const [stageView, setStageView] = useState<StageView>('tokens');

  const availableDatasets = datasetList || BENCHMARK_DATASETS;

  const filteredDatasets = useMemo(() => {
    return availableDatasets.filter((d) => {
      if (taskFilter === 'math_think' && !(d.category === 'math_hard_think' && d.hasThinking)) return false;
      if (taskFilter === 'math_direct' && !(d.category === 'math_hard_think' && !d.hasThinking)) return false;
      if (taskFilter === 'tool_call' && d.category !== 'tool_call') return false;
      if (taskFilter === 'persian_fertility' && d.category !== 'persian_fertility') return false;
      if (taskFilter === 'synth_niah' && d.category !== 'synth_niah') return false;
      if (taskFilter === 'qa_short' && d.category !== 'qa_short') return false;
      if (taskFilter === 'chat_multiturn' && d.category !== 'chat_multiturn') return false;
      if (taskFilter === 'code' && d.category !== 'code') return false;

      if (lengthFilter !== 'all' && d.lengthType !== lengthFilter) return false;
      if (langFilter !== 'all' && d.language !== langFilter) return false;
      return true;
    });
  }, [availableDatasets, taskFilter, lengthFilter, langFilter]);

  const activePrompt: PromptSample = useMemo(() => {
    if (isCustom && customPromptText.trim()) {
      const isPersian = /[\u0600-\u06FF]/.test(customPromptText);
      return {
        id: 'custom_input',
        title: 'Custom Prompt',
        titleFa: 'Prompt سفارشی شما',
        category: 'custom',
        language: isPersian ? 'fa' : 'en',
        lengthType: customPromptText.length > 500 ? 'long' : customPromptText.length > 150 ? 'medium' : 'short',
        approxTokenCount: Math.round(customPromptText.split(/\s+/).length * (isPersian ? 1.8 : 1.2)),
        prompt: customPromptText,
        fixedContinuation:
          customReferenceY.trim() ||
          (isFa
            ? 'پاسخ مرجع برای محاسبه Future-KL.'
            : 'Reference continuation for Future-KL computation.'),
        evidenceIndices: [0, 1, 2],
        needle: isFa ? 'مهم' : 'key',
        hasThinking: customHasThinking,
        hasTools: customHasTools,
        description: isFa
          ? 'ورودی سفارشی برای تست Future-KL روی متن دلخواه.'
          : 'Custom prompt input for interactive Future-KL evaluation.',
      };
    }
    return availableDatasets.find((p) => p.id === selectedDatasetId) || availableDatasets[0];
  }, [
    availableDatasets,
    selectedDatasetId,
    isCustom,
    customPromptText,
    customReferenceY,
    customHasThinking,
    customHasTools,
    isFa,
  ]);

  const optimizedOutput = useMemo(() => {
    return runFullOptimizedKvSimulation(
      activePrompt,
      intervention,
      metric,
      normalization,
      mHorizon,
      budgetPercent,
      sinkCount,
      activeModel,
      temperature
    );
  }, [
    activePrompt,
    intervention,
    metric,
    normalization,
    mHorizon,
    budgetPercent,
    sinkCount,
    activeModel,
    temperature,
  ]);

  const simulationResult = optimizedOutput.simulation;

  const configFingerprint = useMemo(() => {
    return buildConfigFingerprint({
      model: activeModel,
      semantics: intervention,
      klDirection: metric,
      sink: sinkCount,
      m: mHorizon,
      mEff: simulationResult.m_eff,
      budgetPercent,
      seed: 7,
    });
  }, [activeModel, intervention, metric, sinkCount, mHorizon, simulationResult.m_eff, budgetPercent]);

  const sanityVerdict = useMemo(() => {
    const rawScores = simulationResult.tokens.map((t) => t.divergenceSum);
    return computeSanityVerdictFromScores(rawScores, sinkCount, budgetPercent / 100, 7, 0.05, 4);
  }, [simulationResult.tokens, sinkCount, budgetPercent]);

  const x2Disentanglement = useMemo(() => {
    return computeX2Disentanglement(simulationResult.tokens);
  }, [simulationResult.tokens]);

  const focusMethodScoresNorm = useMemo(() => {
    const key = focusMethodId === 'idea6_oracle' ? 'idea6_oracle' : focusMethodId;
    const rawArr = optimizedOutput.scoresByMethod[key] || optimizedOutput.scoresByMethod['idea6_oracle'] || [];
    let minV = Infinity;
    let maxV = -Infinity;
    for (const v of rawArr) {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const rng = maxV - minV || 1;
    return rawArr.map((v) => Math.max(0, Math.min(1, (v - minV) / rng)));
  }, [focusMethodId, optimizedOutput.scoresByMethod]);

  const selectedTokenMethodRows = useMemo(() => {
    if (!selectedToken) return [];
    const idx = selectedToken.id;
    return KV_METHODS_REGISTRY.filter((m) => m.id !== 'full_kv')
      .map((meta) => {
        const arr = optimizedOutput.scoresByMethod[meta.id] || [];
        let minV = Infinity;
        let maxV = -Infinity;
        for (const v of arr) {
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
        const rng = maxV - minV || 1;
        const normImp = arr[idx] !== undefined ? Math.max(0, Math.min(1, (arr[idx] - minV) / rng)) : 0;
        const liveEval = optimizedOutput.liveMethodEvaluations.find((e) => e.methodId === meta.id);
        const kept = optimizedOutput.retainedSetsByMethod[meta.id]?.has(idx) ?? false;
        return {
          id: meta.id,
          name: meta.name,
          category: meta.category,
          normImp,
          deltaNll: liveEval?.deltaNll ?? meta.deltaNll,
          kept,
        };
      })
      .sort((a, b) => b.normImp - a.normImp);
  }, [selectedToken, optimizedOutput]);

  const empiricalLimitations = useMemo(() => {
    const warnings: string[] = [];
    if (intervention === 'remove') {
      warnings.push(
        isFa
          ? 'در حالت Remove، توکن از Prompt حذف می‌شود؛ در نسخه Guarded v4.5 همراه با attention_mask تمام‌یک اجرا می‌شود تا خطای مرز توالی رخ ندهد.'
          : 'Remove mode deletes prompt tokens; requires explicit all-ones attention_mask to prevent sequence-boundary truncation.'
      );
    }
    if (sanityVerdict.label === 'insufficient' || sanityVerdict.label === 'no_signal') {
      warnings.push(
        isFa
          ? `تعداد Token های غیر-Sink در این بودجه (${sanityVerdict.n}) کم است؛ برای آزمون Wilcoxon دقیق‌تر، Prompt بلندتری انتخاب کنید.`
          : `Low non-sink sample count (n=${sanityVerdict.n}); select a longer prompt for stronger Wilcoxon power.`
      );
    }
    const items = [
      {
        key: 'offline_judge',
        text: isFa
          ? 'Future-KL یک ابزار اندازه‌گیری و داور مرجع آفلاین است؛ جایگزین مستقیم الگوریتم‌های آنلاین کش نیست.'
          : 'Future-KL is an offline measurement judge, not an online cache eviction algorithm.',
      },
      {
        key: 'loo_magnitude',
        text: isFa
          ? 'حذف تکی (Leave-One-Out) مقدار عددی ΔNLL را نسبت به حذف گروهی بزرگ‌تر نشان می‌دهد؛ پس ترتیب رتبه‌ای (Spearman) قابل اعتمادتر از عدد خام است.'
          : 'Leave-one-out magnitude exaggerates simultaneous multi-token eviction; rank ordering is more invariant than scalar values.',
      },
      {
        key: 'budget_collapse',
        text: isFa
          ? 'در ارزیابی سراسری تک‌برداری، روش‌های لایه‌محور (مثل PyramidKV ≡ SnapKV [◐]) تا حد زیادی روی یک رتبه هم‌گرا می‌شوند.'
          : 'Under global token voting, per-layer budgeters partially collapse toward shared baselines [◐].',
      },
    ];
    return { warnings, items };
  }, [intervention, sanityVerdict.label, sanityVerdict.n, isFa]);

  const chartData = useMemo(() => {
    const data = [];
    const stepInterval = Math.max(1, Math.floor(simulationResult.m_eff / 24));
    for (let k = 0; k < simulationResult.m_eff; k += stepInterval) {
      let evidenceDiv = 0;
      let evidenceCount = 0;
      let sinkDiv = 0;
      let sinkCountActual = 0;
      let backgroundDiv = 0;
      let backgroundCount = 0;

      simulationResult.tokens.forEach((token, idx) => {
        const val = simulationResult.divergenceMatrix[idx]?.[k] || 0;
        if (token.isEvidence) {
          evidenceDiv += val;
          evidenceCount++;
        } else if (token.isSink) {
          sinkDiv += val;
          sinkCountActual++;
        } else {
          backgroundDiv += val;
          backgroundCount++;
        }
      });

      data.push({
        step: `k=${k + 1}`,
        evidence: evidenceCount ? Number((evidenceDiv / evidenceCount).toFixed(4)) : 0,
        sink: sinkCountActual ? Number((sinkDiv / sinkCountActual).toFixed(4)) : 0,
        background: backgroundCount ? Number((backgroundDiv / backgroundCount).toFixed(4)) : 0,
      });
    }
    return data;
  }, [simulationResult]);

  const chartPalette = getChartPalette(accessibility.mode);

  const showTokensSection = stageView === 'tokens' || stageView === 'all';
  const showCurvesSection = stageView === 'curves' || stageView === 'all';
  const showSensitivitySection = stageView === 'sensitivity' || stageView === 'all';

  return (
    <div className="space-y-6">
      {/* Clean Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa ? 'Future-KL Playground' : 'Future-KL Playground'}
          </h1>
          <p className="text-sm text-slate-400 mt-1 max-w-3xl">
            {isFa
              ? 'اثر حذف هر Token را روی خروجی آینده مدل (Horizon m) ببینید، پارامترهای Budget و Sink را تغییر دهید و رفتار ۲۵ روش را با هم مقایسه کنید.'
              : 'Evaluate token-level Future-KL importance across future horizon m, KV budget, and intervention modes.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {onGoToGeneration && (
            <button
              onClick={onGoToGeneration}
              className="px-3.5 py-2 rounded-lg bg-[#11161F] hover:bg-[#18202D] text-slate-200 text-xs font-medium border border-white/[0.08] flex items-center gap-1.5 cursor-pointer transition whitespace-nowrap"
            >
              <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
              <span>{isFa ? 'تست Text Generation' : 'Text Generation'}</span>
            </button>
          )}
          <button
            onClick={onGoToArchitecture}
            className="px-3.5 py-2 rounded-lg bg-[#11161F] hover:bg-[#18202D] text-slate-200 text-xs font-medium border border-white/[0.08] flex items-center gap-1.5 cursor-pointer transition whitespace-nowrap"
          >
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <span>{isFa ? 'بررسی KV & Attention' : 'KV & Attention'}</span>
          </button>
          <button
            onClick={onGoToComparativeBenchmark}
            className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer transition whitespace-nowrap"
          >
            <span>{isFa ? 'مقایسه ۲۵ روش (Benchmark)' : 'Compare 25 Methods'}</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Asymmetric Split Console: Left Controls (4 cols) + Right Visualization Stage (8 cols) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* LEFT COLUMN: Prompt & Hyperparameters */}
        <div className="xl:col-span-4 space-y-5">
          {/* Active Model Summary */}
          <div className="console-panel p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                <Cpu className="w-4 h-4 text-indigo-400" />
                <span>{isFa ? 'مدل انتخاب‌شده' : 'Active Model'}</span>
              </div>
              <button
                onClick={onOpenModelManager}
                className="text-xs text-indigo-400 hover:text-indigo-300 font-medium cursor-pointer"
              >
                {isFa ? 'تغییر مدل' : 'Change'}
              </button>
            </div>
            <div className="console-subpanel p-3 flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-xs font-mono font-semibold text-white truncate">{activeModel.name}</div>
                <div className="text-[11px] text-slate-400 mt-0.5 font-mono">
                  {activeModel.paramSize} · {activeModel.attentionType} ({activeModel.numKvHeads} KV heads)
                </div>
              </div>
              <span className="text-xs font-mono text-emerald-400 shrink-0 tabular-nums">
                {activeModel.persianFertility} tok/w
              </span>
            </div>
          </div>

          {/* Prompt & Dataset Picker */}
          <div className="console-panel p-4 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                <Database className="w-4 h-4 text-cyan-400" />
                <span>{isFa ? 'انتخاب Prompt و تسک' : 'Prompt & Dataset'}</span>
              </div>
              <div className="flex items-center gap-1.5">
                {onOpenDatasetManager && (
                  <button
                    onClick={onOpenDatasetManager}
                    className="px-2 py-1 text-[11px] rounded-md bg-[#0B0F15] hover:bg-white/[0.06] text-cyan-300 border border-white/[0.08] transition cursor-pointer"
                  >
                    + HF Dataset
                  </button>
                )}
                <div className="flex items-center bg-[#0B0F15] p-0.5 rounded-lg border border-white/[0.08] text-[11px]">
                  <button
                    onClick={() => setIsCustom(false)}
                    className={`px-2.5 py-1 rounded-md transition cursor-pointer ${
                      !isCustom ? 'bg-indigo-600 text-white font-semibold' : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    {isFa ? 'آماده' : 'Presets'}
                  </button>
                  <button
                    onClick={() => setIsCustom(true)}
                    className={`px-2.5 py-1 rounded-md transition cursor-pointer ${
                      isCustom ? 'bg-indigo-600 text-white font-semibold' : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    {isFa ? 'دلخواه' : 'Custom'}
                  </button>
                </div>
              </div>
            </div>

            {/* Thinking / Tool Toggles */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => setCustomHasThinking(!customHasThinking)}
                className={`px-3 py-2 rounded-lg border text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer transition ${
                  customHasThinking
                    ? 'bg-indigo-500/15 border-indigo-500/40 text-indigo-200'
                    : 'bg-[#0B0F15] border-white/[0.07] text-slate-400 hover:text-slate-200'
                }`}
              >
                <Brain className="w-3.5 h-3.5 text-indigo-400" />
                <span>Thinking Mode</span>
              </button>
              <button
                type="button"
                onClick={() => setCustomHasTools(!customHasTools)}
                className={`px-3 py-2 rounded-lg border text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer transition ${
                  customHasTools
                    ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-200'
                    : 'bg-[#0B0F15] border-white/[0.07] text-slate-400 hover:text-slate-200'
                }`}
              >
                <Wrench className="w-3.5 h-3.5 text-cyan-400" />
                <span>Tool Calling</span>
              </button>
            </div>

            {!isCustom ? (
              <div className="space-y-3">
                {/* Clean Filter Bar */}
                <div className="flex flex-wrap gap-1">
                  {[
                    { id: 'all', label: isFa ? 'همه' : 'All' },
                    { id: 'math_think', label: 'Math CoT' },
                    { id: 'math_direct', label: 'Math Direct' },
                    { id: 'tool_call', label: 'Tool JSON' },
                    { id: 'persian_fertility', label: 'Persian' },
                    { id: 'synth_niah', label: 'Long NIAH' },
                  ].map((f) => (
                    <button
                      key={f.id}
                      onClick={() => setTaskFilter(f.id)}
                      className={`px-2 py-1 rounded-md text-[11px] cursor-pointer transition ${
                        taskFilter === f.id
                          ? 'bg-indigo-600 text-white font-semibold'
                          : 'bg-[#0B0F15] text-slate-400 hover:text-slate-200 border border-white/[0.06]'
                      }`}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <div className="flex items-center gap-1">
                    <span>{isFa ? 'طول:' : 'Len:'}</span>
                    {['all', 'short', 'medium', 'long'].map((l) => (
                      <button
                        key={l}
                        onClick={() => setLengthFilter(l)}
                        className={`px-1.5 py-0.5 rounded cursor-pointer ${
                          lengthFilter === l ? 'bg-white/[0.1] text-white font-medium' : 'hover:text-slate-200'
                        }`}
                      >
                        {l}
                      </button>
                    ))}
                  </div>
                  <div className="flex items-center gap-1">
                    <span>{isFa ? 'زبان:' : 'Lang:'}</span>
                    {['all', 'fa', 'en'].map((lg) => (
                      <button
                        key={lg}
                        onClick={() => setLangFilter(lg)}
                        className={`px-1.5 py-0.5 rounded cursor-pointer ${
                          langFilter === lg ? 'bg-white/[0.1] text-white font-medium' : 'hover:text-slate-200'
                        }`}
                      >
                        {lg.toUpperCase()}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Preset List */}
                <div className="max-h-56 overflow-y-auto space-y-2 pr-1">
                  {filteredDatasets.map((dataset) => {
                    const active = selectedDatasetId === dataset.id;
                    return (
                      <button
                        key={dataset.id}
                        type="button"
                        onClick={() => setSelectedDatasetId(dataset.id)}
                        className={`w-full text-start p-3 rounded-lg border transition cursor-pointer ${
                          active
                            ? 'bg-indigo-500/15 border-indigo-500/50 text-white'
                            : 'bg-[#0B0F15] border-white/[0.06] text-slate-300 hover:border-white/[0.15]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold truncate">
                            {isFa ? dataset.titleFa : dataset.title}
                          </span>
                          <span className="text-[11px] font-mono text-slate-400 shrink-0 tabular-nums">
                            {dataset.language.toUpperCase()} · ~{dataset.approxTokenCount}t
                          </span>
                        </div>
                        <p className="text-[11px] text-slate-400 line-clamp-1 mt-1">{dataset.description}</p>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <label className="text-xs text-slate-300 font-medium">
                      {isFa ? 'متن Prompt ورودی:' : 'Prompt Text:'}
                    </label>
                    <div className="flex items-center gap-2 text-[11px]">
                      <button
                        type="button"
                        onClick={() => {
                          setCustomPromptText(
                            'اگر سرعت اولیه v0 = 30 متر بر ثانیه و شتاب منفی a = -4 باشد، سرعت بعد از 5 ثانیه چیست؟'
                          );
                          setCustomReferenceY(
                            '<thinking>v = v0 + at = 30 + (-4)*5 = 10.</thinking> سرعت برابر ۱۰ متر بر ثانیه است.'
                          );
                          setCustomHasThinking(true);
                          setCustomHasTools(false);
                        }}
                        className="text-indigo-400 hover:underline cursor-pointer"
                      >
                        {isFa ? 'نمونه Math' : 'Math'}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setCustomPromptText(
                            'اجرای تابع transfer_money با مبلغ 5000000 ریال و شماره شبا IR1234567890 به نام علی رضایی.'
                          );
                          setCustomReferenceY(
                            '{"tool": "transfer_money", "parameters": {"amount": 5000000, "iban": "IR1234567890"}}'
                          );
                          setCustomHasThinking(false);
                          setCustomHasTools(true);
                        }}
                        className="text-indigo-400 hover:underline cursor-pointer"
                      >
                        {isFa ? 'نمونه Tool' : 'Tool'}
                      </button>
                    </div>
                  </div>
                  <textarea
                    rows={3}
                    value={customPromptText}
                    onChange={(e) => setCustomPromptText(e.target.value)}
                    placeholder={isFa ? 'Prompt خود را اینجا وارد کنید...' : 'Enter custom prompt...'}
                    className="w-full bg-[#0B0F15] border border-white/[0.1] rounded-lg p-2.5 text-xs text-white placeholder-slate-500 font-mono"
                  />
                </div>
                <div>
                  <label className="block text-xs text-slate-300 font-medium mb-1">
                    {isFa ? 'پاسخ مرجع (Reference Continuation Y):' : 'Reference Continuation Y:'}
                  </label>
                  <input
                    type="text"
                    value={customReferenceY}
                    onChange={(e) => setCustomReferenceY(e.target.value)}
                    placeholder={isFa ? 'خروجی مرجع مدل...' : 'Reference output tokens...'}
                    className="w-full bg-[#0B0F15] border border-white/[0.1] rounded-lg px-3 py-2 text-xs text-white placeholder-slate-500 font-mono"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Hyperparameters Panel */}
          <div className="console-panel p-4 space-y-4">
            <div className="flex items-center gap-2 pb-2 border-b border-white/[0.07]">
              <Sliders className="w-4 h-4 text-emerald-400" />
              <h3 className="text-xs font-semibold text-white">
                <ConceptTooltip term="future_kl">
                  <span>{isFa ? 'تنظیمات Future-KL و KV Cache' : 'Future-KL & KV Cache Settings'}</span>
                </ConceptTooltip>
              </h3>
            </div>

            {/* Horizon m */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-xs font-medium text-slate-200">
                  {isFa ? 'تعداد گام آینده (Horizon m)' : 'Future Horizon (m)'}
                </label>
                <div className="flex items-center gap-1.5">
                  <input
                    type="number"
                    min={5}
                    max={500}
                    value={mHorizon}
                    onChange={(e) => setMHorizon(Math.max(5, Math.min(parseInt(e.target.value) || 5, 500)))}
                    className="w-16 bg-[#0B0F15] border border-white/[0.12] rounded-md px-2 py-1 text-center font-mono text-xs text-white tabular-nums"
                  />
                  <span className="text-[11px] text-slate-500 font-mono">tok</span>
                </div>
              </div>
              <input
                type="range"
                min={5}
                max={500}
                step={5}
                value={mHorizon}
                onChange={(e) => setMHorizon(Number(e.target.value))}
                className="w-full accent-indigo-500 cursor-pointer"
              />
              <div className="flex flex-wrap gap-1">
                {[15, 50, 100, 128, 256, 500].map((mVal) => (
                  <button
                    key={mVal}
                    type="button"
                    onClick={() => setMHorizon(mVal)}
                    className={`px-2 py-0.5 rounded text-[11px] font-mono cursor-pointer transition ${
                      mHorizon === mVal
                        ? 'bg-indigo-600 text-white font-semibold'
                        : 'bg-[#0B0F15] text-slate-400 hover:text-white border border-white/[0.06]'
                    }`}
                  >
                    m={mVal}
                  </button>
                ))}
              </div>
            </div>

            {/* Budget % */}
            <div className="space-y-1.5 pt-2 border-t border-white/[0.06]">
              <div className="flex items-center justify-between text-xs">
                <label className="text-slate-200 font-medium">
                  <ConceptTooltip term="kv_cache">
                    <span>{isFa ? 'بودجه کش (Budget %)' : 'KV Budget (%)'}</span>
                  </ConceptTooltip>
                </label>
                <div className="flex items-center gap-1">
                  <input
                    type="number"
                    min={5}
                    max={80}
                    value={budgetPercent}
                    onChange={(e) =>
                      setBudgetPercent(Math.max(5, Math.min(parseInt(e.target.value) || 5, 80)))
                    }
                    className="w-12 bg-[#0B0F15] border border-white/[0.12] rounded px-1.5 py-0.5 text-center font-mono text-xs text-white tabular-nums"
                  />
                  <span className="font-mono text-emerald-400 font-semibold">%</span>
                </div>
              </div>
              <input
                type="range"
                min={5}
                max={80}
                step={5}
                value={budgetPercent}
                onChange={(e) => setBudgetPercent(Number(e.target.value))}
                className="w-full accent-emerald-500 cursor-pointer"
              />
            </div>

            {/* Temperature & Sinks & Normalization */}
            <div className="grid grid-cols-2 gap-3 pt-2 border-t border-white/[0.06]">
              <div>
                <label className="block text-xs text-slate-300 font-medium mb-1.5">
                  <ConceptTooltip term="attention_sink">
                    <span>Sink Tokens</span>
                  </ConceptTooltip>
                </label>
                <div className="flex items-center gap-1">
                  {[0, 1, 2, 4, 8].map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setSinkCount(s)}
                      className={`flex-1 py-1 text-xs rounded font-mono transition cursor-pointer ${
                        sinkCount === s
                          ? 'bg-indigo-600 text-white font-semibold'
                          : 'bg-[#0B0F15] text-slate-400 hover:text-white border border-white/[0.07]'
                      }`}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs text-slate-300 font-medium mb-1.5">Normalization</label>
                <select
                  value={normalization}
                  onChange={(e) => setNormalization(e.target.value as NormalizationMethod)}
                  className="w-full bg-[#0B0F15] border border-white/[0.1] rounded-lg px-2 py-1 text-xs text-white"
                >
                  <option value="max">Max Div</option>
                  <option value="minmax">MinMax (0-1)</option>
                  <option value="softmax">Softmax(τ)</option>
                  <option value="zscore">Z-Score</option>
                </select>
              </div>
            </div>

            {/* Temperature */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">Temperature (τ)</span>
                <span className="font-mono text-slate-200 tabular-nums">{temperature.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={2.0}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(parseFloat(e.target.value))}
                className="w-full accent-indigo-500 cursor-pointer"
              />
            </div>

            {/* Intervention & Divergence Metric */}
            <div className="pt-2 border-t border-white/[0.06] space-y-3">
              <div>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="font-medium text-slate-200">
                    {isFa ? 'نوع مداخله (Intervention)' : 'Intervention Mode'}
                  </span>
                  <span className="text-[11px] font-mono text-slate-400">
                    {intervention === 'evict' ? 'KV Mask (v4.5)' : 'Token Remove'}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <button
                    type="button"
                    onClick={() => setIntervention('evict')}
                    className={`p-2.5 rounded-lg border text-start cursor-pointer transition ${
                      intervention === 'evict'
                        ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-200'
                        : 'bg-[#0B0F15] border-white/[0.07] text-slate-400 hover:text-white'
                    }`}
                  >
                    <div className="font-semibold">Evict (KV Mask)</div>
                    <div className="text-[11px] text-slate-400 mt-0.5">
                      {isFa ? 'حذف از کش KV با حفظ موقعیت' : 'Zero-mask KV cache slot'}
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => setIntervention('remove')}
                    className={`p-2.5 rounded-lg border text-start cursor-pointer transition ${
                      intervention === 'remove'
                        ? 'bg-amber-500/15 border-amber-500/50 text-amber-200'
                        : 'bg-[#0B0F15] border-white/[0.07] text-slate-400 hover:text-white'
                    }`}
                  >
                    <div className="font-semibold">Remove (Prompt)</div>
                    <div className="text-[11px] text-slate-400 mt-0.5">
                      {isFa ? 'حذف فیزیکی توکن (ρ=0.882)' : 'Delete prompt token (ρ=0.882)'}
                    </div>
                  </button>
                </div>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">Divergence Metric</span>
                <div className="flex items-center gap-1 font-mono">
                  {(['kl', 'reverse_kl', 'jsd'] as DivergenceMetric[]).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setMetric(m)}
                      className={`px-2 py-1 rounded text-[11px] cursor-pointer ${
                        metric === m
                          ? 'bg-indigo-600 text-white font-semibold'
                          : 'bg-[#0B0F15] text-slate-400 hover:text-white border border-white/[0.06]'
                      }`}
                    >
                      {m === 'kl' ? 'KL(P‖Q)' : m === 'reverse_kl' ? 'Rev-KL' : 'JSD'}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* RIGHT STAGE: KPIs + View Switcher + Focused Visualization */}
        <div className="xl:col-span-8 space-y-5">
          {/* 4 KPI Strip */}
          <div className="console-panel p-4 space-y-3">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="console-subpanel p-3.5">
                <div className="text-xs text-slate-400">Evidence Recall</div>
                <div className="text-2xl font-bold font-mono text-emerald-400 mt-1 tabular-nums">
                  {(simulationResult.evidenceRecall * 100).toFixed(1)}%
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  {isFa ? 'توکن‌های کلیدی حفظ‌شده' : 'Critical tokens kept'}
                </div>
              </div>

              <div className="console-subpanel p-3.5">
                <div className="text-xs text-slate-400">Future-KL</div>
                <div className="text-2xl font-bold font-mono text-indigo-300 mt-1 tabular-nums">
                  {simulationResult.estimatedFutureKl.toFixed(4)}
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  {isFa ? 'کمتر = نزدیک‌تر به Full KV' : 'Lower = closer to Full KV'}
                </div>
              </div>

              <div className="console-subpanel p-3.5">
                <div className="text-xs text-slate-400">ΔNLL Loss</div>
                <div className="text-2xl font-bold font-mono text-amber-400 mt-1 tabular-nums">
                  +{simulationResult.estimatedDeltaNll.toFixed(3)}
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  {isFa ? 'افت احتمال پاسخ مرجع' : 'Reference NLL drift'}
                </div>
              </div>

              <div className="console-subpanel p-3.5">
                <div className="text-xs text-slate-400">VRAM Saved</div>
                <div className="text-2xl font-bold font-mono text-cyan-400 mt-1 tabular-nums">
                  {((1 - simulationResult.budgetRatio) * 100).toFixed(0)}%
                </div>
                <div className="text-[11px] text-slate-500 font-mono mt-0.5 tabular-nums">
                  {simulationResult.retainedCount}/{simulationResult.totalTokens} tokens
                </div>
              </div>
            </div>

            {/* Quiet Reproducibility & Cache Telemetry Line */}
            <div className="pt-2 border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-400">
              <span className="truncate">{configFingerprint.compactString}</span>
              {simulationResult.cacheTelemetry && (
                <span className="text-slate-300 tabular-nums">
                  KV {(simulationResult.cacheTelemetry.retainedKvBytes / 1024).toFixed(1)} /{' '}
                  {(simulationResult.cacheTelemetry.fullKvBytes / 1024).toFixed(1)} KB ·{' '}
                  {simulationResult.cacheTelemetry.cachedSpeedupVsNoCache}× speedup
                </span>
              )}
            </div>
          </div>

          {/* Stage View Switcher */}
          <div className="flex flex-wrap items-center justify-between gap-2 bg-[#11161F] p-1.5 rounded-xl border border-white/[0.08]">
            <div className="flex flex-wrap items-center gap-1">
              {[
                { id: 'tokens' as StageView, icon: Flame, label: isFa ? 'Token Map و Sanity Verdict' : 'Token Map & Verdict' },
                { id: 'curves' as StageView, icon: BarChart2, label: isFa ? 'نمودارهای D[i, k] و افق' : 'Divergence Curves' },
                { id: 'sensitivity' as StageView, icon: Grid3X3, label: isFa ? 'Sensitivity Heatmap و کدها' : 'Sensitivity & Code' },
                { id: 'all' as StageView, icon: Layers, label: isFa ? 'نمایش همه' : 'All Panels' },
              ].map((tab) => {
                const Icon = tab.icon;
                const active = stageView === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setStageView(tab.id)}
                    className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer transition whitespace-nowrap ${
                      active ? 'bg-indigo-600 text-white' : 'text-slate-400 hover:text-white hover:bg-white/[0.04]'
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </div>
            <span className="text-[11px] font-mono text-slate-500 px-2 tabular-nums">
              {simulationResult.runtimeMs}ms
            </span>
          </div>

          {/* VIEW 1: TOKEN MAP, 25-METHOD INSPECTOR & SANITY VERDICT */}
          {showTokensSection && (
            <div className="space-y-5">
              {/* Token Importance Heatmap */}
              <div className="console-panel p-5 space-y-4">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.07]">
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      {isFa ? 'نقشه اهمیت Token ها (Token Importance Map)' : 'Token Importance Map'}
                    </h3>
                    <p className="text-xs text-slate-400 mt-0.5">
                      {isFa
                        ? 'روی هر Token کلیک کنید تا امتیاز همه ۲۵ روش و ویژگی‌های آن باز شود.'
                        : 'Click any token to inspect all 25 methods and 5D state features.'}
                    </p>
                  </div>

                  <select
                    value={focusMethodId}
                    onChange={(e) => setFocusMethodId(e.target.value)}
                    className="bg-[#0B0F15] border border-white/[0.12] rounded-lg px-2.5 py-1.5 text-xs text-slate-200 font-mono cursor-pointer max-w-xs"
                    aria-label="Focus method for token heatmap"
                  >
                    <option value="idea6_oracle">Future-KL Judge (Oracle)</option>
                    {KV_METHODS_REGISTRY.filter((m) => m.id !== 'full_kv' && !m.id.startsWith('idea6_oracle')).map(
                      (m) => (
                        <option key={m.id} value={m.id}>
                          {m.name}
                        </option>
                      )
                    )}
                  </select>
                </div>

                {/* Accessible Legend */}
                <div className="flex flex-wrap items-center gap-3 text-xs font-mono text-slate-400">
                  <span className="text-emerald-400">[✓] Retained</span>
                  <span className="text-slate-500">[✗] Evicted</span>
                  <span className="text-amber-400">[🎯] Evidence</span>
                  <span className="text-indigo-400">[★] Sink</span>
                </div>

                {/* Interactive Token Strip */}
                <div
                  className="console-subpanel p-4 min-h-[130px] max-h-72 overflow-y-auto flex flex-wrap gap-1.5 items-center leading-relaxed"
                  dir={activePrompt.language === 'fa' ? 'rtl' : 'ltr'}
                >
                  {simulationResult.tokens.map((token, tIdx) => {
                    const isRetained =
                      focusMethodId === 'idea6_oracle'
                        ? token.isRetainedByMethod.idea6_oracle
                        : optimizedOutput.retainedSetsByMethod[focusMethodId]?.has(token.id) ??
                          token.isRetainedByMethod.idea6_oracle;
                    const focusScore = focusMethodScoresNorm[tIdx] ?? token.normalizedImportance;
                    const isSelected = selectedToken?.id === token.id;
                    const tokenA11y = getAccessibleTokenStyle(
                      isRetained,
                      token.isEvidence,
                      token.isSink,
                      isSelected,
                      accessibility.mode,
                      accessibility.showSymbols
                    );

                    return (
                      <button
                        key={token.id}
                        onClick={() => setSelectedToken(token)}
                        className={`px-2 py-1 rounded-md text-xs font-mono transition cursor-pointer relative group flex items-center gap-1 ${tokenA11y.containerClass}`}
                      >
                        <span className="text-[10px] opacity-85 select-none">{tokenA11y.symbol}</span>
                        <span>{token.text}</span>

                        <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 hidden group-hover:block z-30 bg-[#161D28] text-white text-[11px] p-2 rounded-lg border border-white/[0.15] shadow-xl whitespace-nowrap pointer-events-none">
                          <div className="font-semibold">
                            #{token.id} "{token.text}"
                          </div>
                          <div className="text-slate-300">Oracle: {token.normalizedImportance.toFixed(4)}</div>
                          <div className="text-indigo-300">
                            {focusMethodId}: {(focusScore * 100).toFixed(0)}% ({isRetained ? 'Kept' : 'Evicted'})
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>

                {/* Clicked Token Detail & 25-Method Comparison */}
                {selectedToken && (
                  <div className="console-subpanel p-4 border-indigo-500/40 space-y-3 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-mono bg-indigo-500/20 text-indigo-200 px-2.5 py-1 rounded font-semibold">
                          Token #{selectedToken.id}: "{selectedToken.text}"
                        </span>
                        <span className="text-slate-400">
                          Sum KL: <strong className="text-white font-mono tabular-nums">{selectedToken.divergenceSum.toFixed(4)}</strong> ·
                          Score: <strong className="text-emerald-400 font-mono tabular-nums">{selectedToken.normalizedImportance.toFixed(4)}</strong>
                        </span>
                      </div>
                      <button
                        onClick={() => setSelectedToken(null)}
                        className="text-xs text-slate-400 hover:text-white underline cursor-pointer"
                      >
                        {isFa ? 'بستن' : 'Close'}
                      </button>
                    </div>

                    {selectedToken.stateFeatures && (
                      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 font-mono text-[11px]">
                        <div className="bg-[#11161F] p-2 rounded border border-white/[0.06]">
                          <span className="text-slate-400 block">Attn (α_i)</span>
                          <strong className="text-cyan-300 tabular-nums">{selectedToken.stateFeatures.alphaMean.toFixed(4)}</strong>
                        </div>
                        <div className="bg-[#11161F] p-2 rounded border border-white/[0.06]">
                          <span className="text-slate-400 block">||v_i||₂</span>
                          <strong className="text-emerald-300 tabular-nums">{selectedToken.stateFeatures.valueNorm.toFixed(2)}</strong>
                        </div>
                        <div className="bg-[#11161F] p-2 rounded border border-white/[0.06]">
                          <span className="text-slate-400 block">Head Var (σ²)</span>
                          <strong className="text-indigo-300 tabular-nums">{selectedToken.stateFeatures.headVariance.toFixed(5)}</strong>
                        </div>
                        <div className="bg-[#11161F] p-2 rounded border border-white/[0.06]">
                          <span className="text-slate-400 block">Entropy (H)</span>
                          <strong className="text-amber-300 tabular-nums">{selectedToken.stateFeatures.recentEntropy.toFixed(3)}</strong>
                        </div>
                        <div className="bg-[#11161F] p-2 rounded border border-white/[0.06]">
                          <span className="text-slate-400 block">Rel Pos</span>
                          <strong className="text-slate-200 tabular-nums">{selectedToken.stateFeatures.relPos.toFixed(3)}</strong>
                        </div>
                      </div>
                    )}

                    {/* All-25-Methods Per-Token Breakdown */}
                    <div className="pt-2 border-t border-white/[0.07] space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-slate-200">
                          {isFa
                            ? `مقایسه رأی ۲۵ روش برای Token #${selectedToken.id}`
                            : `All-25-Methods Rating for Token #${selectedToken.id}`}
                        </span>
                        <button
                          onClick={() => setShowAllMethodBars(!showAllMethodBars)}
                          className="text-xs text-indigo-400 hover:underline cursor-pointer"
                        >
                          {showAllMethodBars
                            ? isFa ? 'نمایش ۸ روش اول' : 'Show Top 8'
                            : isFa ? 'نمایش همه روش‌ها' : 'Show All'}
                        </button>
                      </div>

                      <div className="max-h-56 overflow-y-auto space-y-1.5 pr-1">
                        {(showAllMethodBars ? selectedTokenMethodRows : selectedTokenMethodRows.slice(0, 8)).map(
                          (row) => {
                            const nllColor =
                              row.deltaNll <= 0.05
                                ? 'text-emerald-400'
                                : row.deltaNll <= 0.3
                                ? 'text-amber-300'
                                : 'text-rose-400';
                            return (
                              <div
                                key={row.id}
                                onClick={() =>
                                  setFocusMethodId(row.id.startsWith('idea6_oracle') ? 'idea6_oracle' : row.id)
                                }
                                className="flex items-center gap-2 text-[11px] font-mono bg-[#11161F] px-2.5 py-1.5 rounded border border-white/[0.06] hover:border-indigo-500/40 cursor-pointer"
                              >
                                <span className="w-40 shrink-0 truncate text-slate-200" title={row.name}>
                                  {row.name}
                                </span>
                                <div className="flex-1 h-2 bg-[#090C10] rounded-full overflow-hidden">
                                  <div
                                    className={`h-full rounded-full ${
                                      row.category === 'oracle'
                                        ? 'bg-emerald-500'
                                        : row.kept
                                        ? 'bg-indigo-500'
                                        : 'bg-slate-600'
                                    }`}
                                    style={{ width: `${Math.max(2, Math.round(row.normImp * 100))}%` }}
                                  />
                                </div>
                                <span className="w-10 text-end tabular-nums text-slate-300">
                                  {Math.round(row.normImp * 100)}%
                                </span>
                                <span className={`w-16 text-end tabular-nums ${nllColor}`}>
                                  Δ{row.deltaNll.toFixed(3)}
                                </span>
                                <span className={`w-16 text-center font-sans font-semibold ${row.kept ? 'text-emerald-400' : 'text-rose-400'}`}>
                                  {row.kept ? '✓ Kept' : '✗ Evict'}
                                </span>
                              </div>
                            );
                          }
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Sanity Verdict & X2 Position-vs-Content */}
              <div className="console-panel p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-white/[0.07]">
                  <div>
                    <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      <span>{isFa ? 'Sanity Verdict و تفکیک Position از Content (X2)' : 'Sanity Verdict & X2 Position-vs-Content'}</span>
                    </h3>
                    <p className="text-xs text-slate-400 mt-0.5">
                      {isFa
                        ? 'مقایسه گروه‌های هم‌اندازه Top / Random / Bottom با آزمون Wilcoxon و سهم واقعی محتوا در برابر جایگاه.'
                        : 'Paired Wilcoxon test across Top / Random / Bottom non-sink groups + X2 rank R².'}
                    </p>
                  </div>
                  <div className="flex items-center gap-2 text-xs font-mono">
                    <span className="text-slate-400 tabular-nums">n={sanityVerdict.n}</span>
                    <span
                      className={`px-2.5 py-1 rounded font-semibold ${
                        sanityVerdict.label === 'strong'
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : sanityVerdict.label === 'weak'
                          ? 'bg-amber-500/15 text-amber-300'
                          : sanityVerdict.label === 'inverted'
                          ? 'bg-rose-500/15 text-rose-300'
                          : 'bg-white/[0.06] text-slate-300'
                      }`}
                    >
                      {sanityVerdict.label.toUpperCase()}
                    </span>
                  </div>
                </div>

                {sanityVerdict.meanTop !== null &&
                  sanityVerdict.meanRandom !== null &&
                  sanityVerdict.meanBottom !== null && (
                    <div className="space-y-2 text-xs">
                      {[
                        { label: 'Top K Causal', val: sanityVerdict.meanTop, color: 'bg-emerald-500', textCls: 'text-emerald-300' },
                        { label: 'Random K', val: sanityVerdict.meanRandom, color: 'bg-amber-500', textCls: 'text-amber-300' },
                        { label: 'Bottom K Tail', val: sanityVerdict.meanBottom, color: 'bg-slate-500', textCls: 'text-slate-300' },
                      ].map((bar) => {
                        const maxBar = Math.max(1e-6, sanityVerdict.meanTop || 1);
                        const pct = Math.max(4, Math.min(100, (bar.val / maxBar) * 100));
                        return (
                          <div key={bar.label} className="flex items-center gap-3">
                            <span className="w-28 shrink-0 text-slate-300 font-mono">{bar.label}</span>
                            <div className="flex-1 h-2 bg-[#0B0F15] rounded-full overflow-hidden">
                              <div className={`h-full rounded-full ${bar.color}`} style={{ width: `${pct}%` }} />
                            </div>
                            <span className={`w-16 text-end font-mono font-semibold tabular-nums ${bar.textCls}`}>
                              {bar.val.toFixed(4)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}

                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-2 border-t border-white/[0.07] text-xs font-mono">
                  <div className="console-subpanel p-2.5">
                    <span className="text-[11px] text-slate-400 block">p (Top &gt; Rand)</span>
                    <strong className={`tabular-nums ${sanityVerdict.pTopGtRandom < 0.05 ? 'text-emerald-300' : 'text-amber-300'}`}>
                      {sanityVerdict.pTopGtRandom.toFixed(4)}
                    </strong>
                  </div>
                  <div className="console-subpanel p-2.5">
                    <span className="text-[11px] text-slate-400 block">p (Rand &gt; Bot)</span>
                    <strong className="text-cyan-300 tabular-nums">{sanityVerdict.pRandomGtBottom.toFixed(4)}</strong>
                  </div>
                  <div className="console-subpanel p-2.5">
                    <span className="text-[11px] text-slate-400 block">Order OK</span>
                    <strong className={sanityVerdict.orderOk ? 'text-emerald-300' : 'text-rose-300'}>
                      {sanityVerdict.orderOk ? '✓ Top>Rnd>Bot' : '✗ Broken'}
                    </strong>
                  </div>
                  <div className="console-subpanel p-2.5">
                    <span className="text-[11px] text-slate-400 block">X2 R²(pos→joint)</span>
                    <strong className="text-indigo-300 tabular-nums">
                      {x2Disentanglement.r2PosOnly.toFixed(2)} → {x2Disentanglement.r2Joint.toFixed(2)}
                    </strong>
                  </div>
                  <div className="console-subpanel p-2.5">
                    <span className="text-[11px] text-slate-400 block">ρ_partial(α|pos)</span>
                    <strong className={`tabular-nums ${x2Disentanglement.contentMattersOnPrompt ? 'text-emerald-300' : 'text-amber-300'}`}>
                      {x2Disentanglement.partialSpearmanAttnGivenPos >= 0 ? '+' : ''}
                      {x2Disentanglement.partialSpearmanAttnGivenPos.toFixed(3)}
                    </strong>
                  </div>
                </div>

                {/* Limitations */}
                <div className="space-y-2 pt-2 border-t border-white/[0.07]">
                  {empiricalLimitations.warnings.map((w, idx) => (
                    <div
                      key={idx}
                      className="flex items-start gap-2 bg-amber-500/10 border border-amber-500/25 rounded-lg p-2.5 text-xs text-amber-200"
                    >
                      <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                      <span>{w}</span>
                    </div>
                  ))}
                  <div className="console-subpanel p-3 text-xs text-slate-400 space-y-1">
                    <div className="flex items-center gap-1.5 font-medium text-slate-200">
                      <Info className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                      <span>{isFa ? 'نکات کلیدی برای تفسیر درست نتایج' : 'Scope & Limitations'}</span>
                    </div>
                    <ul className="list-disc ps-5 space-y-0.5 leading-relaxed">
                      {empiricalLimitations.items.map((item) => (
                        <li key={item.key}>{item.text}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* VIEW 2: D[i, k] MATRIX & HORIZON CURVE */}
          {showCurvesSection && (
            <div className="space-y-5">
              {/* 2D Matrix D[i, k] */}
              <div className="console-panel p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-semibold text-white">
                      {isFa ? 'ماتریس واگرایی D[i, k] (Token × گام آینده)' : '2D Divergence Matrix D[i, k]'}
                    </h3>
                    <p className="text-xs text-slate-400 mt-0.5">
                      {isFa
                        ? 'نمایش اثر هر Token در طول گام‌های آینده k=1..m'
                        : 'Impact of each input token across future decoding steps k=1..m'}
                    </p>
                  </div>
                  <span className="text-xs font-mono text-slate-400 tabular-nums">
                    [{simulationResult.totalTokens} × {simulationResult.m_eff}]
                  </span>
                </div>

                <div className="overflow-x-auto">
                  <div className="min-w-[500px] console-subpanel p-3 space-y-1">
                    <div className="flex items-center text-[11px] font-mono text-slate-500 pb-1 border-b border-white/[0.06]">
                      <span className="w-24 shrink-0 text-slate-400">Token</span>
                      {Array.from({ length: 12 }).map((_, idx) => {
                        const stepK = Math.floor((idx / 11) * (simulationResult.m_eff - 1));
                        return (
                          <span key={idx} className="flex-1 text-center tabular-nums">
                            k={stepK + 1}
                          </span>
                        );
                      })}
                    </div>

                    {simulationResult.tokens.slice(0, 14).map((token) => (
                      <div key={token.id} className="flex items-center text-[11px] font-mono py-0.5">
                        <span className="w-24 shrink-0 truncate text-slate-300 pr-2">
                          #{token.id} {token.text}
                        </span>
                        <div className="flex-1 flex items-center gap-0.5">
                          {Array.from({ length: 12 }).map((_, idx) => {
                            const stepK = Math.floor((idx / 11) * (simulationResult.m_eff - 1));
                            const val = simulationResult.divergenceMatrix[token.id]?.[stepK] || 0;
                            const intensity = Math.min(1, val / 0.8);
                            return (
                              <div
                                key={idx}
                                title={`Token #${token.id} "${token.text}" | k=${stepK + 1} | D=${val.toFixed(4)}`}
                                className="flex-1 h-5 rounded-xs cursor-pointer hover:ring-1 hover:ring-white"
                                style={{
                                  backgroundColor:
                                    intensity > 0.05
                                      ? `rgba(99, 102, 241, ${Math.max(0.15, intensity)})`
                                      : 'rgba(255, 255, 255, 0.03)',
                                }}
                              />
                            );
                          })}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Horizon Divergence Curve */}
              <div className="console-panel p-5 space-y-4">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    {isFa ? 'نمودار افت زمانی D(k) در طول Horizon آینده' : 'Horizon Divergence Curve D(k)'}
                  </h3>
                  <p className="text-xs text-slate-400 mt-0.5">
                    {isFa
                      ? 'مقایسه Evidence Tokens در برابر Sink Tokens و Background در گام‌های k=1..m'
                      : 'Evidence tokens sustain causal utility across steps, while sinks peak early.'}
                  </p>
                </div>

                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                      <defs>
                        <linearGradient id="evidenceGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor={chartPalette.evidence} stopOpacity={0.65} />
                          <stop offset="95%" stopColor={chartPalette.evidence} stopOpacity={0} />
                        </linearGradient>
                        <linearGradient id="sinkGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor={chartPalette.sink} stopOpacity={0.55} />
                          <stop offset="95%" stopColor={chartPalette.sink} stopOpacity={0} />
                        </linearGradient>
                        <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#64748b" stopOpacity={0.3} />
                          <stop offset="95%" stopColor="#64748b" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                      <XAxis dataKey="step" stroke="#64748b" fontSize={11} tickLine={false} />
                      <YAxis stroke="#64748b" fontSize={11} tickLine={false} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#11161F',
                          borderColor: 'rgba(255,255,255,0.12)',
                          borderRadius: '0.5rem',
                          fontSize: '12px',
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
                      <Area
                        type="monotone"
                        dataKey="evidence"
                        name="Evidence Tokens"
                        stroke={chartPalette.evidence}
                        fillOpacity={1}
                        fill="url(#evidenceGrad)"
                      />
                      <Area
                        type="monotone"
                        dataKey="sink"
                        name="Attention Sinks"
                        stroke={chartPalette.sink}
                        fillOpacity={1}
                        fill="url(#sinkGrad)"
                      />
                      <Area
                        type="monotone"
                        dataKey="background"
                        name="Background"
                        stroke="#64748b"
                        fillOpacity={1}
                        fill="url(#bgGrad)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          )}

          {/* VIEW 3: SENSITIVITY HEATMAP & RASBT/25-METHOD CODE */}
          {showSensitivitySection && (
            <SensitivityAnalysisPanel
              lang={lang}
              accessibility={accessibility}
              activeModel={activeModel}
              activePrompt={activePrompt}
              intervention={intervention}
              metric={metric}
              normalization={normalization}
              temperature={temperature}
              sinkCount={sinkCount}
              mHorizon={mHorizon}
              setMHorizon={setMHorizon}
              budgetPercent={budgetPercent}
              setBudgetPercent={setBudgetPercent}
            />
          )}
        </div>
      </div>
    </div>
  );
};
