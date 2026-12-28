import React, { useState, useMemo } from 'react';
import {
  Cpu,
  Layers,
  Brain,
  Wrench,
  Sliders,
  Database,
  Info,
  Flame,
  Code2,
  Sparkles
} from 'lucide-react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';
import { HFModelConfig, PromptSample, AccessibilitySettings, SlidingWindowConfig } from '../types';
import {
  generateLayerHeadAttention,
  generateKVCacheBlocks,
  generateLayerBudgetProfiles,
  METHOD_GITHUB_SNIPPETS
} from '../utils/attentionEngine';
import { tokenizePrompt, runFullOptimizedKvSimulation } from '../utils/futureKlEngine';
import { analyzeNativePerLayerMask } from '../utils/statisticalVerdictEngine';
import { runAllAttachedPaperKernels, PaperFamily } from '../utils/paperKernelsEngine';
import { generateMethodOnOptimizedKvCache } from '../data/llmsFromScratchCode';
import { ConceptTooltip } from './ConceptTooltip';

interface KVCacheArchitectureInspectorProps {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
  activeModel: HFModelConfig;
  activePrompt: PromptSample;
  retainedTokenIndices: Set<number>;
  budgetPercent: number;
  onOpenModelManager: () => void;
  hasThinking: boolean;
  setHasThinking: (v: boolean) => void;
  hasTools: boolean;
  setHasTools: (v: boolean) => void;
}

export const KVCacheArchitectureInspector: React.FC<KVCacheArchitectureInspectorProps> = ({
  lang,
  activeModel,
  activePrompt,
  retainedTokenIndices,
  budgetPercent,
  onOpenModelManager,
  hasThinking,
  setHasThinking,
  hasTools,
  setHasTools
}) => {
  const isFa = lang === 'fa';

  const [selectedLayer, setSelectedLayer] = useState<number>(Math.floor(activeModel.numLayers / 2));
  const [selectedHead, setSelectedHead] = useState<number>(0);
  const [activeSnippetKey, setActiveSnippetKey] = useState<string>('future_kl');
  const [paperFamilyFilter, setPaperFamilyFilter] = useState<'all' | PaperFamily>('all');
  const [selectedPaperKernelId, setSelectedPaperKernelId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'both' | 'raw' | 'retained'>('both');
  const [maskProtocol, setMaskProtocol] = useState<'consensus' | 'native_4d'>('native_4d');
  const [inspectedCell, setInspectedCell] = useState<{ q: number; k: number; rawVal: number; retVal: number } | null>(null);

  const [slidingWindow, setSlidingWindow] = useState<SlidingWindowConfig>({
    enabled: false,
    windowSize: 64,
    sinkSize: 4
  });

  const gqaRatio = Math.max(1, Math.floor(activeModel.numAttentionHeads / Math.max(1, activeModel.numKvHeads)));
  const mappedKvHead = Math.floor(selectedHead / gqaRatio);

  const augmentedPrompt: PromptSample = useMemo(
    () => ({
      ...activePrompt,
      hasThinking,
      hasTools
    }),
    [activePrompt, hasThinking, hasTools]
  );

  const tokens = useMemo(() => {
    return tokenizePrompt(
      augmentedPrompt.prompt,
      augmentedPrompt.language,
      augmentedPrompt.language === 'fa' ? activeModel.persianFertility : activeModel.englishFertility
    );
  }, [augmentedPrompt, activeModel]);

  const evidenceSet = useMemo(() => {
    const s = new Set<number>();
    if (augmentedPrompt.evidenceIndices) {
      augmentedPrompt.evidenceIndices.forEach((idx) => {
        if (idx < tokens.length) s.add(idx);
      });
    }
    return s;
  }, [augmentedPrompt, tokens.length]);

  const attentionData = useMemo(() => {
    return generateLayerHeadAttention(
      augmentedPrompt,
      activeModel,
      selectedLayer,
      selectedHead,
      slidingWindow,
      retainedTokenIndices
    );
  }, [augmentedPrompt, activeModel, selectedLayer, selectedHead, slidingWindow, retainedTokenIndices]);

  const kvBlocksData = useMemo(() => {
    return generateKVCacheBlocks(
      tokens,
      evidenceSet,
      retainedTokenIndices,
      activeModel,
      selectedLayer,
      mappedKvHead,
      8
    );
  }, [tokens, evidenceSet, retainedTokenIndices, activeModel, selectedLayer, mappedKvHead]);

  const optimizedTensorOut = useMemo(() => {
    return runFullOptimizedKvSimulation(
      augmentedPrompt,
      'evict',
      'kl',
      'max',
      50,
      budgetPercent,
      slidingWindow.sinkSize,
      activeModel,
      1.0
    );
  }, [augmentedPrompt, budgetPercent, slidingWindow.sinkSize, activeModel]);

  const layerProfiles = useMemo(() => {
    return generateLayerBudgetProfiles(activeModel.numLayers, budgetPercent, activeModel);
  }, [activeModel, budgetPercent]);

  const paperKernelResults = useMemo(() => {
    return runAllAttachedPaperKernels(
      augmentedPrompt,
      activeModel,
      budgetPercent,
      slidingWindow.sinkSize,
      50
    );
  }, [augmentedPrompt, activeModel, budgetPercent, slidingWindow.sinkSize]);

  const filteredPaperKernels = useMemo(() => {
    if (paperFamilyFilter === 'all') return paperKernelResults;
    return paperKernelResults.filter((k) => k.family === paperFamilyFilter);
  }, [paperKernelResults, paperFamilyFilter]);

  const selectedPaperKernel = useMemo(
    () => paperKernelResults.find((k) => k.id === selectedPaperKernelId) ?? null,
    [paperKernelResults, selectedPaperKernelId]
  );

  const generatedPaperPytorch = useMemo(() => {
    if (!selectedPaperKernel) return null;
    return generateMethodOnOptimizedKvCache(selectedPaperKernel.id, {
      model: activeModel,
      mHorizon: 100,
      budgetPercent,
      sinkCount: slidingWindow.sinkSize
    });
  }, [selectedPaperKernel, activeModel, budgetPercent, slidingWindow.sinkSize]);

  const nativeMaskInfo = useMemo(() => {
    const isSwa =
      slidingWindow.enabled ||
      (activeModel.attentionType === 'Hybrid_Sliding' && selectedLayer % 2 === 0);
    const effWin = slidingWindow.enabled
      ? slidingWindow.windowSize
      : isSwa
      ? Math.max(16, Math.floor(tokens.length * 0.4))
      : null;
    const layerBudget = layerProfiles[selectedLayer]?.futureKlBudget ?? budgetPercent;
    return analyzeNativePerLayerMask({
      numTokens: tokens.length,
      layerIndex: selectedLayer,
      headIndex: selectedHead,
      headImportanceScores: optimizedTensorOut.attentionTensorSummary.layerHeadImportance,
      rawAttentionMatrix: attentionData.matrix,
      globalKeepSet: retainedTokenIndices,
      layerBudgetPercent: layerBudget,
      isSlidingLayer: isSwa,
      effectiveWindow: effWin,
      sinkSize: slidingWindow.sinkSize
    });
  }, [
    slidingWindow.enabled,
    slidingWindow.windowSize,
    slidingWindow.sinkSize,
    activeModel.attentionType,
    selectedLayer,
    selectedHead,
    tokens.length,
    layerProfiles,
    budgetPercent,
    optimizedTensorOut.attentionTensorSummary.layerHeadImportance,
    attentionData.matrix,
    retainedTokenIndices
  ]);

  const headImportanceRanking = useMemo(() => {
    const H = activeModel.numAttentionHeads;
    const heads = [];
    let sum = 0;
    let sumSq = 0;

    const safeLayer = Math.min(
      selectedLayer,
      Math.max(0, optimizedTensorOut.attentionTensorSummary.layerHeadEntropy.length - 1)
    );
    const layerEntropies = optimizedTensorOut.attentionTensorSummary.layerHeadEntropy[safeLayer] || [];
    const baseImp = optimizedTensorOut.attentionTensorSummary.layerHeadImportance;

    for (let h = 0; h < H; h++) {
      const ent = layerEntropies[h] ?? 1.5;
      const imp = baseImp[h] ?? 0.12;
      const focusedBonus = Math.max(0, (2.6 - ent) / 2.2);
      const score = Number(Math.min(0.98, Math.max(0.12, 0.35 * focusedBonus + imp * 2.4)).toFixed(3));
      const futureKlRetention = Number(Math.min(1.0, score * 1.15).toFixed(3));
      const baselineRetention = Number(Math.min(1.0, score * 0.72).toFixed(3));
      const impactDelta = Number((futureKlRetention - baselineRetention).toFixed(3));

      heads.push({
        headId: h,
        score,
        entropy: ent,
        futureKlRetention,
        baselineRetention,
        impactDelta,
        isSpecialized: score > 0.72 || ent < 1.35 || ent > 2.45
      });
      sum += score;
      sumSq += score * score;
    }

    const mean = sum / Math.max(1, H);
    const variance = sumSq / Math.max(1, H) - mean * mean;
    const stdDev = Math.sqrt(Math.max(0, variance));
    const cv = mean > 0 ? stdDev / mean : 0;

    heads.sort((a, b) => b.score - a.score);
    return { heads, mean, stdDev, cv };
  }, [selectedLayer, activeModel.numAttentionHeads, optimizedTensorOut]);

  const layerRole = useMemo(() => {
    const frac = selectedLayer / Math.max(1, activeModel.numLayers - 1);
    if (frac < 0.25) {
      return {
        label: isFa ? 'لایه‌های اولیه (گرامر و Sink)' : 'Early Layers (Syntax & Sinks)',
        tone: 'text-sky-300 border-sky-500/30 bg-sky-500/10'
      };
    }
    if (frac < 0.75) {
      return {
        label: isFa ? 'لایه‌های میانی (استدلال و Induction)' : 'Middle Layers (Reasoning & Induction)',
        tone: 'text-violet-300 border-violet-500/30 bg-violet-500/10'
      };
    }
    return {
      label: isFa ? 'لایه‌های آخر (خروجی و JSON)' : 'Late Layers (Extraction & Output)',
      tone: 'text-emerald-300 border-emerald-500/30 bg-emerald-500/10'
    };
  }, [selectedLayer, activeModel.numLayers, isFa]);

  return (
    <div className="space-y-5">
      {/* Clean Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa ? 'معماری KV Cache، ماتریس Attention و لایه‌ها' : 'KV Cache Architecture & Attention Matrices'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl">
            {isFa
              ? 'بررسی دقیق ماتریس Query × Key در هر Layer و Head، بلاک‌های حافظه PagedAttention، اثر GQA و Sliding Window.'
              : 'Inspect per-layer Query × Key matrices, PagedAttention physical KV blocks, GQA sharing, and Sliding Window behavior.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0 text-xs font-mono">
          <ConceptTooltip term="gqa" showIndicator={false}>
            <span className="px-2.5 py-1.5 rounded-lg bg-[#11161F] border border-white/[0.09] text-cyan-300">
              {activeModel.attentionType} ({gqaRatio}:1)
            </span>
          </ConceptTooltip>
          <button
            onClick={onOpenModelManager}
            className="px-3 py-1.5 rounded-lg bg-[#11161F] hover:bg-[#192231] text-white border border-white/[0.09] flex items-center gap-1.5 transition cursor-pointer"
          >
            <Cpu className="w-3.5 h-3.5 text-indigo-400" />
            <span>{activeModel.name}</span>
          </button>
        </div>
      </div>

      {/* Architecture Dynamic Toggles */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
        {/* 1. Thinking */}
        <label
          className={`console-panel p-3.5 cursor-pointer transition border ${
            hasThinking ? 'border-violet-500/50 bg-violet-500/[0.06]' : 'border-white/[0.08]'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-2 font-semibold text-white">
              <Brain className={`w-4 h-4 ${hasThinking ? 'text-violet-400' : 'text-[#6E7681]'}`} />
              <span>&lt;thinking&gt; Mode</span>
            </span>
            <input
              type="checkbox"
              checked={hasThinking}
              onChange={(e) => setHasThinking(e.target.checked)}
              className="w-4 h-4 accent-violet-500 cursor-pointer"
            />
          </div>
          <p className="text-[11px] text-[#8B949E] mt-1.5">
            {hasThinking
              ? isFa
                ? 'توکن‌های استدلال در لایه‌های میانی Attention بالایی دارند.'
                : 'Reasoning tokens stay heavily attended in middle layers.'
              : isFa
              ? 'تولید پاسخ مستقیم بدون متن استدلال.'
              : 'Direct answer generation without thinking chain.'}
          </p>
        </label>

        {/* 2. Tool Calling */}
        <label
          className={`console-panel p-3.5 cursor-pointer transition border ${
            hasTools ? 'border-sky-500/50 bg-sky-500/[0.06]' : 'border-white/[0.08]'
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-2 font-semibold text-white">
              <Wrench className={`w-4 h-4 ${hasTools ? 'text-sky-400' : 'text-[#6E7681]'}`} />
              <span>Tool Calling (JSON)</span>
            </span>
            <input
              type="checkbox"
              checked={hasTools}
              onChange={(e) => setHasTools(e.target.checked)}
              className="w-4 h-4 accent-sky-500 cursor-pointer"
            />
          </div>
          <p className="text-[11px] text-[#8B949E] mt-1.5">
            {hasTools
              ? isFa
                ? 'ساختار کلیدهای JSON در طول تولید محافظت می‌شود.'
                : 'JSON function schema anchors stay protected.'
              : isFa
              ? 'خاموش: متن معمولی بدون فراخوانی ابزار.'
              : 'Off: standard text completion.'}
          </p>
        </label>

        {/* 3. Sliding Window */}
        <div
          className={`console-panel p-3.5 transition border ${
            slidingWindow.enabled ? 'border-amber-500/50 bg-amber-500/[0.06]' : 'border-white/[0.08]'
          }`}
        >
          <div className="flex items-center justify-between">
            <label className="flex items-center gap-2 cursor-pointer font-semibold text-white">
              <Sliders className={`w-4 h-4 ${slidingWindow.enabled ? 'text-amber-400' : 'text-[#6E7681]'}`} />
              <span>Sliding Window (SWA)</span>
            </label>
            <input
              type="checkbox"
              checked={slidingWindow.enabled}
              onChange={(e) => setSlidingWindow((prev) => ({ ...prev, enabled: e.target.checked }))}
              className="w-4 h-4 accent-amber-500 cursor-pointer"
            />
          </div>
          {slidingWindow.enabled ? (
            <div className="flex items-center gap-1.5 mt-2">
              <span className="text-[10px] text-[#8B949E] font-mono">W:</span>
              {[32, 64, 128, 256].map((w) => (
                <button
                  key={w}
                  onClick={() => setSlidingWindow((prev) => ({ ...prev, windowSize: w }))}
                  className={`px-1.5 py-0.5 rounded text-[10px] font-mono cursor-pointer ${
                    slidingWindow.windowSize === w
                      ? 'bg-amber-500 text-slate-950 font-bold'
                      : 'bg-[#0B0F15] text-[#8B949E] hover:text-white border border-white/[0.07]'
                  }`}
                >
                  {w}
                </button>
              ))}
            </div>
          ) : (
            <p className="text-[11px] text-[#8B949E] mt-1.5">
              {isFa ? 'خاموش: Full Causal Attention روی همه Prompt' : 'Off: full causal attention'}
            </p>
          )}
        </div>

        {/* 4. GQA Ratio */}
        <div className="console-panel p-3.5 space-y-1.5">
          <div className="flex items-center justify-between text-white font-semibold">
            <span className="flex items-center gap-2">
              <Database className="w-4 h-4 text-emerald-400" />
              <span>GQA Coupling</span>
            </span>
            <span className="text-[11px] font-mono text-emerald-400 tabular-nums">{gqaRatio}:1</span>
          </div>
          <p className="text-[11px] text-[#8B949E] leading-relaxed">
            {isFa
              ? `هر KV Head بین ${gqaRatio} تا Query Head مشترک است؛ حذف یک Token روی هر ${gqaRatio} سر اثر می‌گذارد.`
              : `${activeModel.numAttentionHeads} Q-heads share ${activeModel.numKvHeads} KV-heads (${gqaRatio}:1).`}
          </p>
        </div>
      </div>

      {/* Main Split: Left 7 cols (Attention Matrix + Layer Budget + Head CV + Entropy) | Right 5 cols (PagedAttention + Code) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-7 space-y-5">
          {/* Layer & Head Explorer + Attention Matrix */}
          <div className="console-panel p-4 sm:p-5 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.07]">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-indigo-400" />
                <h2 className="text-sm font-semibold text-white">
                  {isFa ? 'ماتریس Attention در هر Layer و Head' : 'Layer & Head Attention Matrix'}
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <div className="flex items-center gap-1 bg-[#0B0F15] p-1 rounded-lg border border-white/[0.07]">
                  <button
                    onClick={() => setMaskProtocol('consensus')}
                    className={`px-2 py-0.5 rounded text-[11px] font-mono cursor-pointer transition ${
                      maskProtocol === 'consensus' ? 'bg-amber-600 text-white font-semibold' : 'text-[#8B949E] hover:text-white'
                    }`}
                  >
                    Global [≡]
                  </button>
                  <button
                    onClick={() => setMaskProtocol('native_4d')}
                    className={`px-2 py-0.5 rounded text-[11px] font-mono cursor-pointer transition ${
                      maskProtocol === 'native_4d' ? 'bg-emerald-600 text-white font-semibold' : 'text-[#8B949E] hover:text-white'
                    }`}
                  >
                    Native 4D Mask
                  </button>
                </div>

                <div className="flex items-center gap-1 bg-[#0B0F15] p-1 rounded-lg border border-white/[0.07]">
                  {(['both', 'raw', 'retained'] as const).map((mode) => (
                    <button
                      key={mode}
                      onClick={() => setViewMode(mode)}
                      className={`px-2 py-0.5 rounded text-[11px] cursor-pointer transition ${
                        viewMode === mode ? 'bg-indigo-600 text-white font-semibold' : 'text-[#8B949E] hover:text-white'
                      }`}
                    >
                      {mode === 'both' ? (isFa ? 'هر دو' : 'Both') : mode === 'raw' ? (isFa ? 'کامل' : 'Full') : isFa ? 'پس از حذف' : 'Retained'}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Layer Slider */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[#E6EDF3] font-medium tabular-nums">
                  Layer <strong className="font-mono text-indigo-400">{selectedLayer}</strong> / {activeModel.numLayers - 1}
                </span>
                <span className={`text-[11px] px-2 py-0.5 rounded border ${layerRole.tone}`}>{layerRole.label}</span>
              </div>
              <input
                type="range"
                min={0}
                max={activeModel.numLayers - 1}
                value={selectedLayer}
                onChange={(e) => setSelectedLayer(Number(e.target.value))}
                className="w-full accent-indigo-500 cursor-pointer"
              />
            </div>

            {/* Q-Head Selector */}
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
                <span className="text-[#8B949E] shrink-0">Q-Head:</span>
                {Array.from({ length: Math.min(16, activeModel.numAttentionHeads) }).map((_, h) => (
                  <button
                    key={h}
                    onClick={() => setSelectedHead(h)}
                    className={`px-2 py-0.5 rounded font-mono text-[11px] cursor-pointer transition ${
                      selectedHead === h
                        ? 'bg-indigo-600 text-white font-semibold'
                        : 'bg-[#0B0F15] text-[#8B949E] hover:text-white border border-white/[0.06]'
                    }`}
                  >
                    H{h}
                  </button>
                ))}
              </div>
              <span className="text-[11px] font-mono text-emerald-400">
                KV-Head #{mappedKvHead}
              </span>
            </div>

            {/* Metrics & Native 4D Invariants */}
            <div className="space-y-2">
              <div className="console-subpanel px-3 py-2 flex items-center justify-between text-xs font-mono tabular-nums">
                <div>
                  <span className="text-[#8B949E]">Sparsity: </span>
                  <span className="font-semibold text-amber-400">{(attentionData.headSparsity * 100).toFixed(1)}%</span>
                </div>
                <div>
                  <span className="text-[#8B949E]">Entropy: </span>
                  <span className="font-semibold text-cyan-400">{attentionData.headEntropy.toFixed(2)} bits</span>
                </div>
              </div>

              {maskProtocol === 'native_4d' && (
                <div className="bg-emerald-950/20 border border-emerald-500/25 rounded-lg p-3 text-[11px] space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                    <span className="text-emerald-300 font-semibold">
                      native_mask.py: visible[i,j] = (j ≤ i) ∧ (keep_l[j] ∨ band(i,j) ∨ j ≥ N ∨ j == i)
                    </span>
                    <span className="text-[#E6EDF3] tabular-nums">
                      L{selectedLayer} budget: <strong className="text-emerald-300">{nativeMaskInfo.layerBudgetPercent}%</strong>
                    </span>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-[10px] text-[#8B949E] tabular-nums">
                    <div className="bg-[#0B0F15] px-2 py-1 rounded border border-white/[0.06]">
                      Diag (j==i): <strong className="text-emerald-400">{nativeMaskInfo.diagonalSafeCount}/{tokens.length}</strong>
                    </div>
                    <div className="bg-[#0B0F15] px-2 py-1 rounded border border-white/[0.06]">
                      Cont (j≥N): <strong className="text-cyan-300">100%</strong>
                    </div>
                    <div className="bg-[#0B0F15] px-2 py-1 rounded border border-white/[0.06]">
                      Band Rescues: <strong className="text-amber-300">{nativeMaskInfo.slidingBandRescuedCells}</strong>
                    </div>
                    <div className="bg-[#0B0F15] px-2 py-1 rounded border border-white/[0.06]">
                      Δ vs [≡]: <strong className="text-indigo-300">±{nativeMaskInfo.consensusDivergenceCount} tok</strong>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* 2D Matrix */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs text-[#8B949E]">
                <span>{isFa ? 'ماتریس Query × Key (نگه‌دارید روی هر خانه برای جزئیات)' : 'Attention Matrix [Query i × Key j]'}</span>
                <span className="text-[11px] font-mono tabular-nums">
                  {tokens.length} × {tokens.length} ({maskProtocol === 'native_4d' ? 'Native 4D' : 'Global [≡]'})
                </span>
              </div>

              <div className="console-subpanel p-3 overflow-x-auto max-h-[340px] overflow-y-auto" dir="ltr">
                <div
                  className="grid gap-0.5"
                  style={{ gridTemplateColumns: `repeat(${Math.min(tokens.length, 36)}, minmax(10px, 1fr))` }}
                >
                  {attentionData.matrix.slice(0, 36).map((row, qIdx) =>
                    row.slice(0, 36).map((rawVal, kIdx) => {
                      if (kIdx > qIdx) {
                        return <div key={`${qIdx}-${kIdx}`} className="w-full aspect-square bg-[#090C10] opacity-25" />;
                      }

                      const isDiagonal = qIdx === kIdx;
                      const inSlidingBand =
                        nativeMaskInfo.isSlidingLayer &&
                        nativeMaskInfo.effectiveWindow !== null &&
                        qIdx - kIdx < nativeMaskInfo.effectiveWindow;
                      const nativeKept = nativeMaskInfo.layerKeepSet.has(kIdx) || isDiagonal || inSlidingBand;

                      const retVal =
                        maskProtocol === 'native_4d'
                          ? nativeKept
                            ? rawVal
                            : 0
                          : attentionData.retainedMatrix[qIdx]?.[kIdx] || 0;
                      const isEvictedInRetained = retVal === 0 && rawVal > 0.01;
                      const isRescuedByBand =
                        maskProtocol === 'native_4d' &&
                        !nativeMaskInfo.layerKeepSet.has(kIdx) &&
                        (isDiagonal || inSlidingBand);
                      const isSink = kIdx < 4;
                      const isEvidence = evidenceSet.has(kIdx);

                      const displayVal = viewMode === 'retained' ? retVal : rawVal;
                      const intensity = Math.min(1, displayVal * 3.5);

                      let cellColor = `rgba(99, 102, 241, ${Math.max(0.08, intensity)})`;
                      if (isEvidence) cellColor = `rgba(245, 158, 11, ${Math.max(0.22, intensity)})`;
                      else if (isSink) cellColor = `rgba(59, 130, 246, ${Math.max(0.18, intensity)})`;

                      if (viewMode !== 'raw' && isRescuedByBand) {
                        cellColor = `rgba(16, 185, 129, ${Math.max(0.25, intensity)})`;
                      } else if (viewMode !== 'raw' && isEvictedInRetained) {
                        cellColor = 'rgba(239, 68, 68, 0.25)';
                      }

                      return (
                        <div
                          key={`${qIdx}-${kIdx}`}
                          onMouseEnter={() => setInspectedCell({ q: qIdx, k: kIdx, rawVal, retVal })}
                          className={`w-full aspect-square rounded-xs cursor-pointer transition-all hover:scale-125 hover:z-20 hover:ring-1 hover:ring-white ${
                            isEvictedInRetained ? 'border border-dashed border-rose-500/60' : ''
                          }`}
                          style={{ backgroundColor: cellColor }}
                          title={`Q[${qIdx}]="${tokens[qIdx]}" -> K[${kIdx}]="${tokens[kIdx]}" | Full: ${rawVal.toFixed(4)} | Retained: ${retVal.toFixed(4)}`}
                        />
                      );
                    })
                  )}
                </div>
              </div>

              {inspectedCell && (
                <div className="console-subpanel p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs">
                  <div className="space-y-1">
                    <div className="flex items-center gap-2 font-mono">
                      <span className="text-indigo-300">
                        Q[{inspectedCell.q}]: "{tokens[inspectedCell.q]}"
                      </span>
                      <span className="text-[#6E7681]">→</span>
                      <span className="text-amber-300">
                        K[{inspectedCell.k}]: "{tokens[inspectedCell.k]}"
                      </span>
                    </div>
                    <p className="text-[11px] text-[#8B949E] font-mono tabular-nums">
                      Full: <strong className="text-white">{inspectedCell.rawVal.toFixed(5)}</strong> • After KV Eviction:{' '}
                      <strong className={inspectedCell.retVal > 0 ? 'text-emerald-400' : 'text-rose-400'}>
                        {inspectedCell.retVal.toFixed(5)} {inspectedCell.retVal === 0 ? '(EVICTED)' : ''}
                      </strong>
                    </p>
                  </div>
                  <button onClick={() => setInspectedCell(null)} className="text-xs text-[#8B949E] hover:text-white cursor-pointer">
                    {isFa ? 'بستن' : 'Close'}
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Layer Budget Profile Chart */}
          <div className="console-panel p-4 sm:p-5 space-y-3">
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <Flame className="w-4 h-4 text-amber-400" />
                <span>{isFa ? 'توزیع Budget حافظه KV بین لایه‌ها' : 'Layer-wise KV Budget Distribution'}</span>
              </h2>
              <p className="text-xs text-[#8B949E] mt-0.5">
                {isFa
                  ? 'مقایسه نحوه تخصیص Budget در PyramidKV، AdaKV، Uniform و Future-KL روی لایه‌های ۰ تا L-1.'
                  : 'Compares PyramidKV, AdaKV, Uniform, and Future-KL budget profiles across layers.'}
              </p>
            </div>

            <div className="h-56 w-full" dir="ltr">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={layerProfiles} margin={{ top: 10, right: 10, left: -16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E2530" />
                  <XAxis dataKey="layer" stroke="#6E7681" fontSize={10} tickFormatter={(l) => `L${l}`} />
                  <YAxis stroke="#6E7681" fontSize={10} unit="%" />
                  <Tooltip contentStyle={{ backgroundColor: '#11161F', borderColor: '#2A3342', borderRadius: '0.5rem', fontSize: '11px' }} />
                  <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }} />
                  <Line type="monotone" dataKey="pyramidBudget" name="PyramidKV" stroke="#f59e0b" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="adaKvBudget" name="AdaKV" stroke="#06b6d4" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="futureKlBudget" name="Future-KL Oracle" stroke="#10b981" strokeWidth={2.5} dot={false} />
                  <Line type="monotone" dataKey="uniformBudget" name="Uniform (H2O/SnapKV)" stroke="#64748b" strokeDasharray="4 4" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Head Importance Ranking & CV */}
          <div className="console-panel p-4 sm:p-5 space-y-3">
            <div className="flex items-center justify-between pb-3 border-b border-white/[0.07]">
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <Brain className="w-4 h-4 text-indigo-400" />
                <span>{isFa ? `رتبه‌بندی Headهای لایه L${selectedLayer}` : `Layer L${selectedLayer} Head Ranking`}</span>
              </h2>
              <span className="text-xs font-mono text-amber-300 tabular-nums">
                CV = {(headImportanceRanking.cv * 100).toFixed(1)}%
              </span>
            </div>

            <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
              {headImportanceRanking.heads.map((h) => (
                <div
                  key={h.headId}
                  onClick={() => setSelectedHead(h.headId)}
                  className={`p-2.5 rounded-lg border flex items-center justify-between text-xs cursor-pointer transition ${
                    selectedHead === h.headId
                      ? 'border-indigo-500/60 bg-indigo-500/10 text-white'
                      : 'border-white/[0.06] bg-[#0B0F15] text-[#8B949E] hover:border-white/[0.15]'
                  }`}
                >
                  <div className="flex items-center gap-2.5 font-mono">
                    <span className={`px-2 py-0.5 rounded font-semibold text-[11px] ${h.isSpecialized ? 'bg-amber-500/15 text-amber-300' : 'bg-[#11161F] text-[#E6EDF3]'}`}>
                      H{h.headId}
                    </span>
                    <div>
                      <div className="text-[#E6EDF3]">
                        Score: {h.score} {h.isSpecialized && <span className="text-[10px] text-amber-400">★ Specialized</span>}
                      </div>
                      <div className="text-[10px] text-[#8B949E] tabular-nums">
                        Future-KL {(h.futureKlRetention * 100).toFixed(0)}% vs Base {(h.baselineRetention * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>
                  <span className="font-mono text-emerald-400 font-semibold tabular-nums">+{(h.impactDelta * 100).toFixed(0)}%</span>
                </div>
              ))}
            </div>
          </div>

          {/* Cross-Layer Entropy Matrix */}
          <div className="console-panel p-4 sm:p-5 space-y-3">
            <div className="flex items-center justify-between pb-3 border-b border-white/[0.07]">
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-amber-400" />
                <span>{isFa ? 'نقشه Entropy بین لایه‌ها و Headها (H_i)' : 'Cross-Layer Entropy (H_i) Matrix'}</span>
              </h2>
              <span className="text-[11px] font-mono text-[#8B949E]">{isFa ? 'کلیک روی هر خانه' : 'Click cell'}</span>
            </div>

            <div className="space-y-1 max-h-56 overflow-y-auto p-2 console-subpanel" dir="ltr">
              {Array.from({ length: Math.min(12, activeModel.numLayers) }).map((_, lIdx) => (
                <div key={lIdx} className="flex items-center gap-1.5">
                  <span className="w-7 text-[10px] font-mono text-[#8B949E] shrink-0">L{lIdx}</span>
                  <div className="grid grid-flow-col auto-cols-fr gap-1 flex-1">
                    {Array.from({ length: Math.min(16, activeModel.numAttentionHeads) }).map((_, hIdx) => {
                      const rawEnt = optimizedTensorOut.attentionTensorSummary.layerHeadEntropy[lIdx]?.[hIdx] ?? 1.5;
                      const entropyVal = Number(rawEnt.toFixed(2));
                      const isHighUncertainty = entropyVal > 2.25;
                      const isSelected = selectedLayer === lIdx && selectedHead === hIdx;

                      return (
                        <div
                          key={hIdx}
                          onClick={() => {
                            setSelectedLayer(lIdx);
                            setSelectedHead(hIdx);
                          }}
                          className={`h-7 rounded flex items-center justify-center font-mono text-[9px] cursor-pointer transition tabular-nums ${
                            isSelected
                              ? 'ring-2 ring-cyan-400 font-bold bg-cyan-600 text-white'
                              : isHighUncertainty
                              ? 'bg-amber-500/25 text-amber-200 border border-amber-500/40'
                              : 'bg-[#11161F] text-[#8B949E] border border-white/[0.06] hover:border-white/[0.2]'
                          }`}
                          title={`Layer L${lIdx}, Head H${hIdx} | Entropy H_i = ${entropyVal} bits`}
                        >
                          {entropyVal}
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Right Column (5 cols): PagedAttention Blocks + PyTorch Snippets */}
        <div className="lg:col-span-5 space-y-5">
          <div className="console-panel p-4 sm:p-5 space-y-4">
            <div className="flex items-center justify-between pb-3 border-b border-white/[0.07]">
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <Database className="w-4 h-4 text-emerald-400" />
                <span>{isFa ? 'بلاک‌های حافظه PagedAttention' : 'Physical KV Blocks (PagedAttention)'}</span>
              </h2>
              <span className="text-[11px] font-mono text-[#8B949E]">8 tok/page</span>
            </div>

            <div className="grid grid-cols-2 gap-3 text-center">
              <div className="console-subpanel p-3">
                <span className="text-[11px] text-[#8B949E] block">{isFa ? 'صرفه‌جویی VRAM' : 'VRAM Saved'}</span>
                <span className="text-lg font-bold font-mono text-emerald-400 tabular-nums">{kvBlocksData.memorySavingsPercent}%</span>
              </div>
              <div className="console-subpanel p-3">
                <span className="text-[11px] text-[#8B949E] block">{isFa ? 'حجم کل KV مدل' : 'Full KV Size'}</span>
                <span className="text-lg font-bold font-mono text-indigo-300 tabular-nums">
                  {(kvBlocksData.totalBytes / (1024 * 1024)).toFixed(1)} MB
                </span>
              </div>
            </div>

            <div className="grid grid-cols-4 sm:grid-cols-6 gap-2 console-subpanel p-3 max-h-56 overflow-y-auto" dir="ltr">
              {kvBlocksData.blocks.map((block) => {
                const isRetained = block.status !== 'evicted';
                return (
                  <div
                    key={block.blockId}
                    className={`p-2 rounded-lg border text-center font-mono text-[10px] ${
                      block.status === 'sink'
                        ? 'bg-sky-950/60 border-sky-500/50 text-sky-200'
                        : block.status === 'needle'
                        ? 'bg-amber-950/60 border-amber-500/60 text-amber-200 font-semibold'
                        : block.status === 'active'
                        ? 'bg-emerald-950/50 border-emerald-500/50 text-emerald-300'
                        : 'bg-[#090C10] border-white/[0.05] text-[#484F58] line-through'
                    }`}
                    title={`Page #${block.blockId} | Tokens: ${block.tokenTexts.join(' ')} | Key Norm: ${block.keyNorm}`}
                  >
                    <div className="font-semibold">
                      {block.status === 'sink' ? '★' : block.status === 'needle' ? '◆' : isRetained ? '✓' : '×'} P{block.blockId}
                    </div>
                    <div className="text-[9px] text-[#8B949E] mt-0.5">‖K‖ {block.keyNorm}</div>
                  </div>
                );
              })}
            </div>

            <div className="bg-indigo-950/20 border border-indigo-500/25 rounded-lg p-3 text-xs text-[#E6EDF3] flex items-start gap-2">
              <Info className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
              <p className="text-[11px] text-[#8B949E] leading-relaxed">
                {isFa
                  ? `در مدل‌های GQA مثل Qwen و Llama-3، هر ${gqaRatio} سر Query از یک KV Block مشترک استفاده می‌کنند. Future-KL تاثیر حذف را روی همه سرهای متصل می‌سنجد.`
                  : `With GQA (${gqaRatio}:1), pruning one KV block impacts ${gqaRatio} Query heads simultaneously. Future-KL evaluates joint divergence across all coupled heads.`}
              </p>
            </div>
          </div>

          {/* Official GitHub / rasbt Code Snippets */}
          <div className="console-panel p-4 sm:p-5 space-y-3">
            <div className="flex items-center justify-between pb-3 border-b border-white/[0.07]">
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <Code2 className="w-4 h-4 text-cyan-400" />
                <span>{isFa ? 'پیاده‌سازی‌های PyTorch (rasbt و مقالات)' : 'PyTorch Reference Implementations'}</span>
              </h2>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {[
                { key: 'future_kl', label: 'Future-KL (v4.5)' },
                { key: 'rasbt_kv_cache', label: 'ch04/03_kv-cache' },
                { key: 'rasbt_gqa', label: 'ch04/04_gqa' },
                { key: 'rasbt_mla', label: 'ch04/05_mla' },
                { key: 'rasbt_swa_deltanet_dsa', label: 'ch04/06-10' },
                { key: 'rasbt_reasoning', label: 'reasoning chC/chD' },
                { key: 'lukv', label: 'LUKV' },
                { key: 'snapkv', label: 'SnapKV' },
                { key: 'h2o', label: 'H2O' },
                { key: 'streaming_llm', label: 'StreamingLLM' },
                { key: 'swat', label: 'SWAT' },
                { key: 'minicache', label: 'MiniCache' },
                { key: 'cake', label: 'CAKE' },
                { key: 'keydiff', label: 'KEYDIFF' },
                { key: 'shadowkv', label: 'ShadowKV' }
              ].map((t) => (
                <button
                  key={t.key}
                  onClick={() => {
                    setSelectedPaperKernelId(null);
                    setActiveSnippetKey(t.key);
                  }}
                  className={`px-2 py-1 rounded text-[11px] font-mono cursor-pointer transition ${
                    !selectedPaperKernel && activeSnippetKey === t.key
                      ? 'bg-cyan-600 text-white font-semibold'
                      : 'bg-[#0B0F15] text-[#8B949E] hover:text-white border border-white/[0.06]'
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {selectedPaperKernel && generatedPaperPytorch ? (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-[11px] font-mono text-[#8B949E]">
                  <span className="text-emerald-400 truncate max-w-[260px]">
                    {selectedPaperKernel.name} • {selectedPaperKernel.venue}
                  </span>
                  <button
                    onClick={() => setSelectedPaperKernelId(null)}
                    className="text-cyan-400 hover:underline cursor-pointer"
                  >
                    {isFa ? 'بازگشت به اسنیپت‌ها' : 'Back to Snippets'}
                  </button>
                </div>

                <pre dir="ltr" className="p-3 bg-[#090C10] rounded-lg border border-white/[0.07] text-[11px] font-mono text-[#E6EDF3] overflow-x-auto leading-relaxed max-h-60 text-left">
                  <code>{generatedPaperPytorch}</code>
                </pre>

                <div className="console-subpanel p-3 text-xs space-y-1">
                  <div className="font-mono text-[10px] text-cyan-300" dir="ltr">
                    {selectedPaperKernel.mechanismFormula}
                  </div>
                  <p className="text-[#8B949E] leading-relaxed">
                    {isFa ? selectedPaperKernel.summaryFa : selectedPaperKernel.summaryEn}
                  </p>
                </div>
              </div>
            ) : (
              METHOD_GITHUB_SNIPPETS[activeSnippetKey] && (
                <div className="space-y-2.5">
                  <div className="flex items-center justify-between text-[11px] font-mono text-[#8B949E]">
                    <span className="text-cyan-400 truncate max-w-[260px]">{METHOD_GITHUB_SNIPPETS[activeSnippetKey].repo}</span>
                    <span>PyTorch</span>
                  </div>

                  <pre dir="ltr" className="p-3 bg-[#090C10] rounded-lg border border-white/[0.07] text-[11px] font-mono text-[#E6EDF3] overflow-x-auto leading-relaxed max-h-60 text-left">
                    <code>{METHOD_GITHUB_SNIPPETS[activeSnippetKey].pythonCode}</code>
                  </pre>

                  <div className="console-subpanel p-3 text-xs">
                    <p className="text-[#8B949E] leading-relaxed">
                      {isFa
                        ? METHOD_GITHUB_SNIPPETS[activeSnippetKey].explanationFa
                        : METHOD_GITHUB_SNIPPETS[activeSnippetKey].explanationEn}
                    </p>
                  </div>
                </div>
              )
            )}
          </div>
        </div>
      </div>

      {/* Attached Research Papers Kernel Runner on OptimizedMultiHeadKVCache */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-3 border-b border-white/[0.08]">
          <div className="space-y-1">
            <h2 className="text-sm sm:text-base font-semibold text-white flex items-center gap-2">
              <Layers className="w-4 h-4 text-emerald-400" />
              <span>
                {isFa
                  ? 'اجرای زنده هسته ۲۷ مقاله KV Cache روی gpt_with_kv_cache_optimized.py'
                  : 'Live Research Paper Kernel Runner on gpt_with_kv_cache_optimized.py'}
              </span>
            </h2>
            <p className="text-xs text-[#8B949E]">
              {isFa
                ? 'روی هر کارت کلیک کنید تا کد کامل PyTorch آن بر پایه OptimizedCausalAttentionBase در پنل بالا باز شود.'
                : 'Click any paper card to inspect its full PyTorch implementation built on OptimizedCausalAttentionBase.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 bg-[#0B0F15] p-1 rounded-lg border border-white/[0.07] text-[11px]">
            {(
              [
                { id: 'all', fa: 'همه', en: 'All' },
                { id: 'architectural', fa: 'معماری', en: 'Architectural' },
                { id: 'compression', fa: 'فشرده‌سازی', en: 'Compression' },
                { id: 'eviction', fa: 'تخلیه کش', en: 'Eviction' },
                { id: 'hybrid_offload', fa: 'هیبرید / CPU', en: 'Hybrid & Offload' }
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setPaperFamilyFilter(tab.id)}
                className={`px-2.5 py-1 rounded cursor-pointer transition ${
                  paperFamilyFilter === tab.id
                    ? 'bg-emerald-600 text-white font-semibold'
                    : 'text-[#8B949E] hover:text-white'
                }`}
              >
                {isFa ? tab.fa : tab.en}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {filteredPaperKernels.map((kernel) => {
            const isSelected = selectedPaperKernelId === kernel.id;
            return (
              <button
                key={kernel.id}
                type="button"
                onClick={() => setSelectedPaperKernelId(kernel.id)}
                className={`console-subpanel p-3.5 text-right rtl:text-right ltr:text-left transition cursor-pointer border space-y-2 ${
                  isSelected
                    ? 'border-emerald-500/70 bg-emerald-500/[0.07]'
                    : 'border-white/[0.07] hover:border-white/[0.18]'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-white leading-snug">{kernel.name}</div>
                    <div className="text-[10px] font-mono text-cyan-400 mt-0.5">{kernel.venue}</div>
                  </div>
                  <span className="text-[11px] font-mono font-semibold text-emerald-400 tabular-nums shrink-0">
                    -{kernel.effectiveCompressionPct}%
                  </span>
                </div>

                <div className="text-[10px] font-mono text-[#E6EDF3] bg-[#090C10] px-2 py-1 rounded border border-white/[0.05] truncate" dir="ltr">
                  {kernel.mechanismFormula}
                </div>

                <p className="text-[11px] text-[#8B949E] leading-relaxed line-clamp-2">
                  {isFa ? kernel.summaryFa : kernel.summaryEn}
                </p>

                <div className="flex items-center justify-between pt-2 border-t border-white/[0.05] text-[10px] font-mono tabular-nums text-[#8B949E]">
                  <span>
                    Kept: <strong className="text-[#E6EDF3]">{kernel.retainedCount}/{kernel.totalTokens}</strong>
                  </span>
                  <span>
                    {kernel.keyMetricLabel}: <strong className="text-amber-300">{kernel.keyMetricValue}</strong>
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
