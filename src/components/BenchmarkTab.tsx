import React, { useState, useMemo } from 'react';
import {
  ArrowUpDown,
  Filter,
  Layers,
  Award,
  TrendingUp,
  Search,
  Cpu,
  Database,
  Check,
  X,
  Info,
  Scale,
  Code2,
  Copy
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell
} from 'recharts';
import { KV_METHODS_REGISTRY } from '../data/benchmarkSuite';
import { BENCHMARK_DATASETS } from '../data/datasets';
import { runFullOptimizedKvSimulation } from '../utils/futureKlEngine';
import { generateMethodOnOptimizedKvCache } from '../data/llmsFromScratchCode';
import {
  KVMethodInfo,
  AccessibilitySettings,
  HFModelConfig,
  PromptSample,
  InterventionScheme,
  DivergenceMetric,
  NormalizationMethod
} from '../types';
import { getChartPalette, getAccessibleTokenStyle } from '../utils/accessibility';
import { ConceptTooltip } from './ConceptTooltip';

interface BenchmarkTabProps {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
  activeModel: HFModelConfig;
  modelsList: HFModelConfig[];
  onOpenModelManager: () => void;
  selectedDatasetId: string;
  setSelectedDatasetId: (id: string) => void;
  isCustom: boolean;
  customPromptText: string;
  customReferenceY: string;
  customHasThinking: boolean;
  customHasTools: boolean;
  mHorizon: number;
  setMHorizon: (m: number) => void;
  budgetPercent: number;
  setBudgetPercent: (b: number) => void;
  intervention: InterventionScheme;
  metric: DivergenceMetric;
  normalization: NormalizationMethod;
  temperature: number;
  sinkCount: number;
  onGoToIdeaTab: () => void;
  onGoToArchitecture: () => void;
  datasetList?: PromptSample[];
  onOpenDatasetManager?: () => void;
}

export const BenchmarkTab: React.FC<BenchmarkTabProps> = ({
  lang,
  accessibility,
  activeModel,
  onOpenModelManager,
  selectedDatasetId,
  isCustom,
  customPromptText,
  customReferenceY,
  customHasThinking,
  customHasTools,
  mHorizon,
  budgetPercent,
  intervention,
  metric,
  normalization,
  temperature,
  sinkCount,
  onGoToIdeaTab,
  onGoToArchitecture,
  datasetList,
  onOpenDatasetManager
}) => {
  const isFa = lang === 'fa';

  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [sortField, setSortField] = useState<'futureKl' | 'deltaNll' | 'evidenceRecall'>('evidenceRecall');
  const [sortAsc, setSortAsc] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedMethod, setSelectedMethod] = useState<KVMethodInfo | null>(null);
  const [selectedTokenComparisonMethod, setSelectedTokenComparisonMethod] = useState<string>('h2o');
  const [compareMethodAId, setCompareMethodAId] = useState<string>('idea6_oracle_evict');
  const [compareMethodBId, setCompareMethodBId] = useState<string>('h2o');
  const [copiedMethodPy, setCopiedMethodPy] = useState<boolean>(false);

  const activePrompt: PromptSample = useMemo(() => {
    if (isCustom && customPromptText.trim()) {
      const isPersian = /[\u0600-\u06FF]/.test(customPromptText);
      return {
        id: 'custom_input',
        title: isFa ? 'متن دلخواه شما' : 'Your Custom Prompt',
        titleFa: 'متن دلخواه شما',
        category: 'custom',
        language: isPersian ? 'fa' : 'en',
        lengthType: customPromptText.length > 500 ? 'long' : customPromptText.length > 150 ? 'medium' : 'short',
        approxTokenCount: Math.round(customPromptText.split(/\s+/).length * (isPersian ? 1.8 : 1.2)),
        prompt: customPromptText,
        fixedContinuation: customReferenceY.trim() || (isFa ? 'پاسخ مرجع' : 'Reference continuation'),
        evidenceIndices: [0, 1, 2],
        needle: isFa ? 'مهم' : 'key',
        hasThinking: customHasThinking,
        hasTools: customHasTools,
        description: 'Custom interactive input'
      };
    }
    const availableDatasets = datasetList || BENCHMARK_DATASETS;
    return availableDatasets.find((p) => p.id === selectedDatasetId) || availableDatasets[0];
  }, [datasetList, selectedDatasetId, isCustom, customPromptText, customReferenceY, customHasThinking, customHasTools, isFa]);

  const unifiedRun = useMemo(() => {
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
  }, [activePrompt, intervention, metric, normalization, mHorizon, budgetPercent, sinkCount, activeModel, temperature]);

  const simulationResult = unifiedRun.simulation;

  const dynamicMethods = useMemo(() => {
    return KV_METHODS_REGISTRY.map((baseMethod) => {
      const live = unifiedRun.liveMethodEvaluations.find((e) => e.methodId === baseMethod.id);
      const recall = live ? live.evidenceRecall : baseMethod.evidenceRecall;
      const kl = live ? live.futureKl : baseMethod.futureKl;
      const nll = live ? live.deltaNll : baseMethod.deltaNll;
      const kvAllocRatio = live ? live.kvAllocRatio : baseMethod.kvAllocRatio;

      return {
        ...baseMethod,
        evidenceRecall: Math.max(0.01, Math.min(1.0, recall)),
        futureKl: Math.max(0.0001, kl),
        deltaNll: Math.max(0.001, nll),
        kvAllocRatio,
        spearmanRho: live ? live.spearmanRho : 0,
        kendallTau: live ? live.kendallTau : 0,
        jaccard: live ? live.jaccard : 0,
        dynamicScore: Number((recall * 100).toFixed(1))
      };
    });
  }, [unifiedRun]);

  const methodA = useMemo(() => {
    return dynamicMethods.find((m) => m.id === compareMethodAId) || dynamicMethods[0];
  }, [dynamicMethods, compareMethodAId]);

  const methodB = useMemo(() => {
    return dynamicMethods.find((m) => m.id === compareMethodBId) || dynamicMethods[1] || dynamicMethods[0];
  }, [dynamicMethods, compareMethodBId]);

  const filteredMethods = useMemo(() => {
    return dynamicMethods
      .filter((m) => {
        if (categoryFilter !== 'all' && m.category !== categoryFilter) return false;
        if (searchQuery) {
          const query = searchQuery.toLowerCase();
          return m.name.toLowerCase().includes(query) || m.citation.toLowerCase().includes(query);
        }
        return true;
      })
      .sort((a, b) => {
        const valA = a[sortField];
        const valB = b[sortField];
        return sortAsc ? valA - valB : valB - valA;
      });
  }, [dynamicMethods, categoryFilter, sortField, sortAsc, searchQuery]);

  const chartData = useMemo(() => {
    return filteredMethods.slice(0, 10).map((m) => ({
      name: m.name.split('(')[0].trim(),
      evidenceRecall: Number((m.evidenceRecall * 100).toFixed(1)),
      futureKl: Number(m.futureKl.toFixed(4)),
      deltaNll: Number(m.deltaNll.toFixed(3)),
      category: m.category,
      raw: m
    }));
  }, [filteredMethods]);

  const toggleSort = (field: 'futureKl' | 'deltaNll' | 'evidenceRecall') => {
    if (sortField === field) {
      setSortAsc(!sortAsc);
    } else {
      setSortField(field);
      setSortAsc(field !== 'evidenceRecall');
    }
  };

  const chartPalette = getChartPalette(accessibility.mode);

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa ? 'Benchmark ۲۵ روش KV Cache روی ورودی فعال' : 'Benchmark: 25 KV Cache Methods on Active Prompt'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl">
            {isFa
              ? 'مقایسه زنده همه ۲۵ روش ثبت‌شده و ۲ حالت Future-KL روی بافرهای PyTorch و داور Guarded v4.5.'
              : 'Live comparison of all 25 registered KV pruning methods and 2 Future-KL judge modes against Guarded v4.5.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {onOpenDatasetManager && (
            <button
              onClick={onOpenDatasetManager}
              className="px-3 py-1.5 rounded-lg bg-[#11161F] hover:bg-[#192231] border border-white/[0.09] text-xs text-[#E6EDF3] flex items-center gap-1.5 transition cursor-pointer"
            >
              <Database className="w-3.5 h-3.5 text-amber-400" />
              <span className="max-w-[140px] truncate">{isFa ? activePrompt.titleFa : activePrompt.title}</span>
            </button>
          )}
          <button
            onClick={onOpenModelManager}
            className="px-3 py-1.5 rounded-lg bg-[#11161F] hover:bg-[#192231] border border-white/[0.09] text-xs text-[#E6EDF3] flex items-center gap-1.5 transition cursor-pointer"
          >
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>{activeModel.name}</span>
          </button>
          <button
            onClick={onGoToArchitecture}
            className="px-3 py-1.5 rounded-lg bg-[#11161F] hover:bg-[#192231] border border-white/[0.09] text-xs text-cyan-300 transition cursor-pointer"
          >
            {isFa ? 'معماری KV Cache' : 'KV Architecture'}
          </button>
          <button
            onClick={onGoToIdeaTab}
            className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold text-white transition cursor-pointer"
          >
            {isFa ? 'برگشت به Playground' : 'Back to Playground'}
          </button>
        </div>
      </div>

      {/* Sync Context Strip */}
      <div className="console-subpanel px-3.5 py-2 flex flex-wrap items-center justify-between gap-3 text-xs font-mono text-[#8B949E]">
        <div className="flex flex-wrap items-center gap-3">
          <span>
            Prompt: <strong className="text-[#E6EDF3]">{activePrompt.language.toUpperCase()}</strong> (~{activePrompt.approxTokenCount} tok)
          </span>
          {activePrompt.hasThinking && <span className="text-violet-300">&lt;thinking&gt;</span>}
          {activePrompt.hasTools && <span className="text-sky-300">Tool-Calling</span>}
        </div>
        <div className="flex flex-wrap items-center gap-4 tabular-nums">
          <span>
            Horizon m: <strong className="text-indigo-300">{mHorizon}</strong>
          </span>
          <span>
            Budget: <strong className="text-emerald-300">{budgetPercent}%</strong>
          </span>
          <span>
            Sinks: <strong className="text-[#E6EDF3]">{sinkCount}</strong>
          </span>
        </div>
      </div>

      {/* Token Retention Face-off */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.07]">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Scale className="w-4 h-4 text-emerald-400" />
              <span>
                {isFa ? 'کدام Tokenها حفظ شدند؟ مقایسه Future-KL با یک روش رقیب' : 'Token Retention Face-off: Future-KL vs Baseline'}
              </span>
            </h2>
            <p className="text-xs text-[#8B949E] mt-0.5">
              {isFa
                ? 'Tokenهایی که Future-KL حفظ کرده ولی روش انتخابی اشتباهاً حذف کرده با کادر قرمز (MISSED) مشخص می‌شوند.'
                : 'Evidence tokens preserved by Future-KL but dropped by the chosen heuristic are highlighted in red.'}
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs shrink-0">
            <span className="text-[#8B949E]">{isFa ? 'روش مقایسه:' : 'Compare vs:'}</span>
            <select
              value={selectedTokenComparisonMethod}
              onChange={(e) => setSelectedTokenComparisonMethod(e.target.value)}
              className="bg-[#0B0F15] border border-white/[0.1] rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500 max-w-xs"
            >
              {KV_METHODS_REGISTRY.filter((m) => !m.id.includes('idea6')).map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Left: Future-KL */}
          <div className="console-subpanel p-3.5 space-y-2.5 border-indigo-500/30">
            <div className="flex items-center justify-between text-xs pb-2 border-b border-white/[0.06]">
              <span className="font-semibold text-indigo-300">
                {isFa ? 'Future-KL Oracle (مرجع پیشنهادی)' : 'Future-KL Oracle'}
              </span>
              <span className="text-emerald-400 font-mono font-semibold tabular-nums">
                Recall: {(simulationResult.evidenceRecall * 100).toFixed(1)}%
              </span>
            </div>

            <div
              className="min-h-[112px] max-h-52 overflow-y-auto flex flex-wrap gap-1.5 items-center leading-relaxed pt-1"
              dir={activePrompt.language === 'fa' ? 'rtl' : 'ltr'}
            >
              {simulationResult.tokens.map((token) => {
                const isRetained = token.isRetainedByMethod.idea6_oracle;
                const tokenA11y = getAccessibleTokenStyle(
                  isRetained,
                  token.isEvidence,
                  token.isSink,
                  false,
                  accessibility.mode,
                  accessibility.showSymbols
                );

                return (
                  <span
                    key={token.id}
                    className={`px-2 py-0.5 rounded text-[11px] font-mono flex items-center gap-1 ${tokenA11y.containerClass}`}
                  >
                    <span className="text-[9px] opacity-75">{tokenA11y.symbol}</span>
                    <span>{token.text}</span>
                  </span>
                );
              })}
            </div>
          </div>

          {/* Right: Competitor */}
          <div className="console-subpanel p-3.5 space-y-2.5">
            <div className="flex items-center justify-between text-xs pb-2 border-b border-white/[0.06]">
              <span className="font-semibold text-[#E6EDF3] font-mono">
                {selectedTokenComparisonMethod.toUpperCase()}
              </span>
              <span className="text-amber-400 font-mono text-[11px]">
                {isFa ? 'بر اساس Attention گذشته' : 'Past-Attention Heuristic'}
              </span>
            </div>

            <div
              className="min-h-[112px] max-h-52 overflow-y-auto flex flex-wrap gap-1.5 items-center leading-relaxed pt-1"
              dir={activePrompt.language === 'fa' ? 'rtl' : 'ltr'}
            >
              {simulationResult.tokens.map((token) => {
                const isRetained = token.isRetainedByMethod[selectedTokenComparisonMethod] ?? false;
                const isKeptByIdea = token.isRetainedByMethod.idea6_oracle;
                const droppedByHeuristic = !isRetained && isKeptByIdea && token.isEvidence;

                return (
                  <span
                    key={token.id}
                    className={`px-2 py-0.5 rounded text-[11px] font-mono flex items-center gap-1 border ${
                      droppedByHeuristic
                        ? 'bg-rose-950/70 text-rose-300 border-rose-500/70 font-semibold'
                        : isRetained
                        ? 'bg-[#161E2B] text-[#E6EDF3] border-white/[0.08]'
                        : 'bg-[#090C10] text-[#484F58] border-white/[0.04] opacity-60'
                    }`}
                  >
                    <span className="text-[9px]">{isRetained ? '✓' : '×'}</span>
                    <span>{token.text}</span>
                    {droppedByHeuristic && (
                      <span className="text-[9px] bg-rose-900/90 text-white px-1 rounded font-semibold">
                        MISSED
                      </span>
                    )}
                  </span>
                );
              })}
            </div>
          </div>
        </div>

        {/* Concise Diagnosis */}
        <div className="bg-amber-950/20 border border-amber-500/25 rounded-lg p-3 text-xs text-amber-200/90 flex items-start gap-2.5">
          <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <p className="leading-relaxed">
            {activePrompt.hasThinking
              ? isFa
                ? 'در متن‌های استدلالی (<thinking>)، فرمول‌ها و مراحل میانی در ابتدا Attention بالایی نمی‌گیرند؛ بنابراین روش‌هایی مثل H2O آن‌ها را زود حذف می‌کنند، اما Future-KL می‌بیند که پاسخ نهایی به آن‌ها وابسته است.'
                : 'In multi-step reasoning, intermediate formulas receive low initial attention; H2O evicts them prematurely while Future-KL preserves them for downstream answer accuracy.'
              : activePrompt.language === 'fa'
              ? isFa
                ? 'در فارسی هر کلمه به چند قطعه (Token Fertility بالا) می‌شکند و امتیاز Attention بین قطعات پخش می‌شود؛ در نتیجه H2O و SnapKV بخش‌هایی از کلیدواژه‌ها را از دست می‌دهند.'
                : 'High subtoken fertility in Persian splits words across pieces, diluting per-token attention scores below H2O/SnapKV thresholds.'
              : isFa
              ? 'روش‌های Sliding Window مثل StreamingLLM کل بخش‌های میانی را دور می‌ریزند، در حالی که Future-KL با نگاه به m قدم جلوتر Tokenهای حیاتی را نگه می‌دارد.'
              : 'Sliding window baselines drop middle evidence outside the recency buffer, whereas Future-KL tracks causal utility m steps ahead.'}
          </p>
        </div>
      </div>

      {/* Category Filter + Search Bar */}
      <div className="console-panel p-3.5 flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-[#8B949E] flex items-center gap-1 me-1">
            <Filter className="w-3.5 h-3.5" />
            <span>{isFa ? 'دسته:' : 'Filter:'}</span>
          </span>
          {[
            { id: 'all', label: isFa ? `همه (${dynamicMethods.length})` : `All (${dynamicMethods.length})` },
            { id: 'retained_kv', label: 'Retained KV' },
            { id: 'active_attention', label: 'Active Attention [C✱]' },
            { id: 'baseline', label: isFa ? 'روش‌های پایه' : 'Baselines' },
            { id: 'oracle', label: isFa ? 'Oracle و سقف' : 'Judges / Upper' }
          ].map((cat) => (
            <button
              key={cat.id}
              onClick={() => setCategoryFilter(cat.id)}
              className={`px-2.5 py-1 rounded-lg text-xs transition cursor-pointer ${
                categoryFilter === cat.id
                  ? 'bg-indigo-600 text-white font-semibold'
                  : 'bg-[#0B0F15] text-[#8B949E] hover:text-white border border-white/[0.06]'
              }`}
            >
              {cat.label}
            </button>
          ))}
        </div>

        <div className="relative">
          <Search className="w-3.5 h-3.5 text-[#6E7681] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            placeholder={isFa ? 'جستجوی روش یا مقاله...' : 'Search method or citation...'}
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="w-full sm:w-56 bg-[#0B0F15] border border-white/[0.1] rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-[#6E7681] focus:outline-none focus:border-indigo-500"
          />
        </div>
      </div>

      {/* Top-10 Evidence Recall Chart */}
      <div className="console-panel p-4 sm:p-5 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-emerald-400" />
              <span>{isFa ? 'نمودار Evidence Recall روی ورودی فعال (%)' : 'Evidence Recall Comparison on Active Task (%)'}</span>
            </h2>
            <p className="text-xs text-[#8B949E] mt-0.5">
              {isFa ? 'ستون بلندتر یعنی نگهداری بهتر Tokenهای کلیدی در همین Budget.' : 'Higher bar indicates stronger evidence retention under the same KV budget.'}
            </p>
          </div>
          <span className="text-[11px] font-mono text-emerald-400 tabular-nums">0–100%</span>
        </div>

        <div className="h-64 w-full" dir="ltr">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 10, left: -16, bottom: 28 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1E2530" />
              <XAxis
                dataKey="name"
                stroke="#6E7681"
                fontSize={10}
                interval={0}
                angle={-22}
                textAnchor="end"
              />
              <YAxis stroke="#6E7681" fontSize={10} domain={[0, 100]} />
              <Tooltip
                contentStyle={{ backgroundColor: '#11161F', borderColor: '#2A3342', borderRadius: '0.5rem', fontSize: '11px' }}
                formatter={(val) => [`${val ?? 0}%`, 'Evidence Recall']}
              />
              <Bar dataKey="evidenceRecall" radius={[4, 4, 0, 0]}>
                {chartData.map((entry, index) => {
                  const isFutureKl = entry.raw.id.includes('idea6');
                  return (
                    <Cell
                      key={`cell-${index}`}
                      fill={isFutureKl ? chartPalette.oracle : chartPalette.baseline}
                    />
                  );
                })}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Side-by-Side Comparison */}
      <div className="console-panel p-4 sm:p-5 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-3 border-b border-white/[0.07]">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Scale className="w-4 h-4 text-indigo-400" />
              <span>{isFa ? 'مقایسه مستقیم دو روش (Method A vs Method B)' : 'Side-by-Side Method Comparison'}</span>
            </h2>
            <p className="text-xs text-[#8B949E] mt-0.5">
              {isFa
                ? 'دو روش دلخواه را انتخاب کنید تا دقت، مصرف حافظه KV و تاخیرشان را کنار هم ببینید.'
                : 'Select any two methods to compare recall, KV memory allocation, and latency side-by-side.'}
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <div className="flex items-center gap-1.5 bg-[#0B0F15] px-2.5 py-1.5 rounded-lg border border-emerald-500/30">
              <span className="w-2 h-2 rounded-full bg-emerald-400" />
              <select
                value={compareMethodAId}
                onChange={(e) => setCompareMethodAId(e.target.value)}
                className="bg-transparent text-xs text-emerald-300 font-semibold focus:outline-none cursor-pointer"
              >
                {dynamicMethods.map((m) => (
                  <option key={m.id} value={m.id} className="bg-[#11161F] text-[#E6EDF3]">
                    {m.name}
                  </option>
                ))}
              </select>
            </div>

            <span className="text-[#6E7681] font-mono text-xs">vs</span>

            <div className="flex items-center gap-1.5 bg-[#0B0F15] px-2.5 py-1.5 rounded-lg border border-amber-500/30">
              <span className="w-2 h-2 rounded-full bg-amber-400" />
              <select
                value={compareMethodBId}
                onChange={(e) => setCompareMethodBId(e.target.value)}
                className="bg-transparent text-xs text-amber-300 font-semibold focus:outline-none cursor-pointer"
              >
                {dynamicMethods.map((m) => (
                  <option key={m.id} value={m.id} className="bg-[#11161F] text-[#E6EDF3]">
                    {m.name}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Method A Card */}
          <div className="console-subpanel p-4 space-y-3 border-emerald-500/25">
            <div className="flex items-start justify-between gap-2">
              <div>
                <span className="text-[11px] font-mono text-emerald-400">Method A</span>
                <h3 className="text-sm font-semibold text-white mt-0.5">{methodA.name}</h3>
                <p className="text-[11px] text-[#8B949E] font-mono">
                  {methodA.citation} ({methodA.conference})
                </p>
              </div>
              <div className="text-right font-mono tabular-nums">
                <span className="text-[11px] text-[#8B949E] block">Recall</span>
                <span className="text-lg font-bold text-emerald-400">{(methodA.evidenceRecall * 100).toFixed(1)}%</span>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 text-center text-xs font-mono tabular-nums">
              <div className="bg-[#11161F] p-2 rounded-lg border border-white/[0.06]">
                <span className="text-[10px] text-[#8B949E] block">Future-KL</span>
                <strong className="text-indigo-300">{methodA.futureKl.toFixed(3)}</strong>
              </div>
              <div className="bg-[#11161F] p-2 rounded-lg border border-white/[0.06]">
                <span className="text-[10px] text-[#8B949E] block">KV Alloc</span>
                <strong className="text-cyan-400">{(methodA.kvAllocRatio * 100).toFixed(0)}%</strong>
              </div>
              <div className="bg-[#11161F] p-2 rounded-lg border border-white/[0.06]">
                <span className="text-[10px] text-[#8B949E] block">Latency</span>
                <strong className="text-amber-400">{Math.round(45 * methodA.kvAllocRatio)} ms</strong>
              </div>
            </div>

            <p className="text-xs text-[#8B949E] leading-relaxed pt-2 border-t border-white/[0.06]">{methodA.mechanism}</p>
          </div>

          {/* Method B Card */}
          <div className="console-subpanel p-4 space-y-3 border-amber-500/25">
            <div className="flex items-start justify-between gap-2">
              <div>
                <span className="text-[11px] font-mono text-amber-400">Method B</span>
                <h3 className="text-sm font-semibold text-white mt-0.5">{methodB.name}</h3>
                <p className="text-[11px] text-[#8B949E] font-mono">
                  {methodB.citation} ({methodB.conference})
                </p>
              </div>
              <div className="text-right font-mono tabular-nums">
                <span className="text-[11px] text-[#8B949E] block">Recall</span>
                <span className="text-lg font-bold text-amber-400">{(methodB.evidenceRecall * 100).toFixed(1)}%</span>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 text-center text-xs font-mono tabular-nums">
              <div className="bg-[#11161F] p-2 rounded-lg border border-white/[0.06]">
                <span className="text-[10px] text-[#8B949E] block">Future-KL</span>
                <strong className="text-indigo-300">{methodB.futureKl.toFixed(3)}</strong>
              </div>
              <div className="bg-[#11161F] p-2 rounded-lg border border-white/[0.06]">
                <span className="text-[10px] text-[#8B949E] block">KV Alloc</span>
                <strong className="text-cyan-400">{(methodB.kvAllocRatio * 100).toFixed(0)}%</strong>
              </div>
              <div className="bg-[#11161F] p-2 rounded-lg border border-white/[0.06]">
                <span className="text-[10px] text-[#8B949E] block">Latency</span>
                <strong className="text-amber-400">{Math.round(45 * methodB.kvAllocRatio)} ms</strong>
              </div>
            </div>

            <p className="text-xs text-[#8B949E] leading-relaxed pt-2 border-t border-white/[0.06]">{methodB.mechanism}</p>
          </div>
        </div>

        <div className="h-52 w-full console-subpanel p-3" dir="ltr">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={[
                { metric: 'Evidence Recall', methodA: Math.round(methodA.evidenceRecall * 100), methodB: Math.round(methodB.evidenceRecall * 100) },
                { metric: 'KV Retention %', methodA: Math.round(methodA.kvAllocRatio * 100), methodB: Math.round(methodB.kvAllocRatio * 100) },
                { metric: 'Fluency (1 - ΔNLL)', methodA: Math.max(0, Math.round((1 - methodA.deltaNll) * 100)), methodB: Math.max(0, Math.round((1 - methodB.deltaNll) * 100)) },
                { metric: 'Speed Score', methodA: Math.round(100 - methodA.futureKl * 20), methodB: Math.round(100 - methodB.futureKl * 20) }
              ]}
              margin={{ top: 8, right: 12, left: -16, bottom: 0 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#1E2530" />
              <XAxis dataKey="metric" stroke="#6E7681" fontSize={11} />
              <YAxis stroke="#6E7681" fontSize={10} domain={[0, 100]} unit="%" />
              <Tooltip contentStyle={{ backgroundColor: '#11161F', borderColor: '#2A3342', borderRadius: '0.5rem', fontSize: '11px' }} />
              <Bar dataKey="methodA" name={methodA.name} fill="#10b981" radius={[4, 4, 0, 0]} />
              <Bar dataKey="methodB" name={methodB.name} fill="#f59e0b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Leaderboard Table */}
      <div className="console-panel overflow-hidden">
        <div className="px-4 py-3.5 border-b border-white/[0.07] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-white">
              {isFa ? 'جدول رتبه‌بندی کامل متدها' : 'Full Methods Leaderboard'}
            </h2>
          </div>
          <span className="text-xs text-[#8B949E] font-mono tabular-nums">
            {filteredMethods.length} {isFa ? 'روش' : 'methods'}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs text-[#E6EDF3]">
            <thead className="bg-[#0B0F15] text-[11px] font-mono text-[#8B949E] border-b border-white/[0.07]">
              <tr>
                <th className="py-2.5 px-4">{isFa ? 'نام روش و مرجع' : 'Method & Citation'}</th>
                <th className="py-2.5 px-3">{isFa ? 'دسته' : 'Category'}</th>
                <th onClick={() => toggleSort('evidenceRecall')} className="py-2.5 px-3 cursor-pointer hover:text-white transition">
                  <div className="flex items-center gap-1 text-emerald-400">
                    <ConceptTooltip term="causal_utility">
                      <span>Recall</span>
                    </ConceptTooltip>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th onClick={() => toggleSort('futureKl')} className="py-2.5 px-3 cursor-pointer hover:text-white transition">
                  <div className="flex items-center gap-1 text-indigo-300">
                    <ConceptTooltip term="future_kl">
                      <span>Future-KL</span>
                    </ConceptTooltip>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th onClick={() => toggleSort('deltaNll')} className="py-2.5 px-3 cursor-pointer hover:text-white transition">
                  <div className="flex items-center gap-1 text-amber-400">
                    <ConceptTooltip term="delta_nll">
                      <span>Delta NLL</span>
                    </ConceptTooltip>
                    <ArrowUpDown className="w-3 h-3" />
                  </div>
                </th>
                <th className="py-2.5 px-3">
                  <ConceptTooltip term="kv_cache">
                    <span>KV Budget</span>
                  </ConceptTooltip>
                </th>
                <th className="py-2.5 px-4 text-right">{isFa ? 'کد و جزئیات' : 'Inspect'}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {filteredMethods.map((m) => {
                const isIdea6 = m.id.includes('idea6');
                const isSelected = selectedMethod?.id === m.id;

                return (
                  <tr
                    key={m.id}
                    onClick={() => setSelectedMethod(m)}
                    className={`transition-colors cursor-pointer ${
                      isSelected
                        ? 'bg-indigo-500/15'
                        : isIdea6
                        ? 'bg-emerald-500/[0.06] hover:bg-emerald-500/10'
                        : 'hover:bg-white/[0.03]'
                    }`}
                  >
                    <td className="py-3 px-4">
                      <div className="flex items-center gap-2">
                        {isIdea6 && <Award className="w-3.5 h-3.5 text-emerald-400 shrink-0" />}
                        <div>
                          <p className="font-semibold text-white text-xs">{m.name}</p>
                          <p className="text-[11px] text-[#8B949E] font-mono">
                            {m.citation} ({m.conference})
                          </p>
                        </div>
                      </div>
                    </td>

                    <td className="py-3 px-3">
                      <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[#0B0F15] text-[#8B949E] border border-white/[0.07]">
                        {m.category === 'retained_kv'
                          ? 'Retained KV'
                          : m.category === 'active_attention'
                          ? 'Active Attn'
                          : m.category === 'oracle'
                          ? 'Oracle'
                          : 'Baseline'}
                      </span>
                    </td>

                    <td className="py-3 px-3 font-mono font-semibold text-emerald-400 tabular-nums">
                      {(m.evidenceRecall * 100).toFixed(1)}%
                    </td>

                    <td className="py-3 px-3 font-mono text-indigo-300 tabular-nums">
                      {m.futureKl.toFixed(4)}
                    </td>

                    <td className="py-3 px-3 font-mono text-amber-400 tabular-nums">
                      +{m.deltaNll.toFixed(3)}
                    </td>

                    <td className="py-3 px-3 font-mono tabular-nums text-[#8B949E]">
                      {(m.kvAllocRatio * 100).toFixed(0)}%
                    </td>

                    <td className="py-3 px-4 text-right">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedMethod(m);
                        }}
                        className="text-xs text-indigo-400 hover:text-indigo-300 cursor-pointer"
                      >
                        {isFa ? 'نمایش کد و توضیح' : 'Inspect'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Method Detail + PyTorch Panel */}
      {selectedMethod && (
        <div className="console-panel p-5 space-y-4 border-indigo-500/40">
          <div className="flex items-center justify-between pb-3 border-b border-white/[0.08]">
            <div className="flex items-center gap-2.5">
              <Award className="w-5 h-5 text-indigo-400" />
              <div>
                <h3 className="text-sm font-bold text-white">{selectedMethod.name}</h3>
                <p className="text-xs text-[#8B949E] font-mono">
                  {selectedMethod.citation} • {selectedMethod.conference} ({selectedMethod.year})
                </p>
              </div>
            </div>
            <button
              onClick={() => setSelectedMethod(null)}
              className="p-1.5 rounded-lg bg-[#0B0F15] text-[#8B949E] hover:text-white border border-white/[0.08] cursor-pointer"
              aria-label="Close"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="console-subpanel p-3.5 space-y-1">
              <span className="text-[11px] text-[#8B949E] font-semibold block">{isFa ? 'نحوه کار:' : 'Core Mechanism:'}</span>
              <p className="text-[#E6EDF3] leading-relaxed">{selectedMethod.mechanism}</p>
            </div>
            <div className="console-subpanel p-3.5 space-y-1">
              <span className="text-[11px] text-emerald-400 font-semibold block">{isFa ? 'نقطه قوت:' : 'Strengths:'}</span>
              <p className="text-[#E6EDF3] leading-relaxed">{selectedMethod.strengths}</p>
            </div>
            <div className="console-subpanel p-3.5 space-y-1">
              <span className="text-[11px] text-rose-400 font-semibold block">{isFa ? 'نقطه ضعف (Guarded v4.5):' : 'Weaknesses & Guarded Notes:'}</span>
              <p className="text-[#E6EDF3] leading-relaxed">{selectedMethod.weaknesses}</p>
            </div>
          </div>

          <div className="console-subpanel p-4 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-xs font-mono">
                <Code2 className="w-4 h-4 text-indigo-400" />
                <span className="text-indigo-300 font-semibold">PyTorch • gpt_with_kv_cache_optimized.py</span>
                {selectedMethod.rasbtMethodBasis && (
                  <span className="text-[11px] text-[#8B949E]">{selectedMethod.rasbtMethodBasis}</span>
                )}
              </div>
              <button
                type="button"
                onClick={() => {
                  const code = generateMethodOnOptimizedKvCache(selectedMethod.id, {
                    model: activeModel,
                    mHorizon,
                    budgetPercent,
                    sinkCount
                  });
                  navigator.clipboard.writeText(code);
                  setCopiedMethodPy(true);
                  setTimeout(() => setCopiedMethodPy(false), 1800);
                }}
                className="px-2.5 py-1 rounded-lg bg-[#161E2B] hover:bg-[#1E293B] border border-white/[0.08] text-[#E6EDF3] text-[11px] font-mono cursor-pointer flex items-center gap-1.5"
              >
                {copiedMethodPy ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                <span>{copiedMethodPy ? (isFa ? 'کپی شد' : 'Copied') : isFa ? 'کپی کد PyTorch' : 'Copy Code'}</span>
              </button>
            </div>
            <pre
              dir="ltr"
              className="p-3 bg-[#090C10] rounded-lg border border-white/[0.07] text-[11px] font-mono text-[#E6EDF3] overflow-x-auto max-h-64 text-left leading-relaxed"
            >
              <code>
                {generateMethodOnOptimizedKvCache(selectedMethod.id, {
                  model: activeModel,
                  mHorizon,
                  budgetPercent,
                  sinkCount
                })}
              </code>
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
