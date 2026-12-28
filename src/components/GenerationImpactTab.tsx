import React, { useState, useMemo, useEffect, useRef } from 'react';
import {
  PromptSample,
  HFModelConfig,
  AccessibilitySettings,
  GeneratedToken
} from '../types';
import { runTextGenerationEvaluation, SimulationParams } from '../utils/generationEngine';
import { runFullOptimizedKvSimulation } from '../utils/futureKlEngine';
import { KV_METHODS_REGISTRY } from '../data/benchmarkSuite';
import {
  Sparkles,
  Play,
  Pause,
  RotateCcw,
  Sliders,
  Cpu,
  Database,
  FileText,
  Copy,
  Check,
  Zap,
  Activity,
  X
} from 'lucide-react';
import { ConceptTooltip } from './ConceptTooltip';

interface GenerationImpactTabProps {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
  activeModel: HFModelConfig;
  activePrompt: PromptSample;
  budgetPercent: number;
  setBudgetPercent: (b: number) => void;
  mHorizon: number;
  setMHorizon: (m: number) => void;
  temperature: number;
  setTemperature: (t: number) => void;
  sinkCount: number;
  setSinkCount: (s: number) => void;
  datasetList: PromptSample[];
  selectedDatasetId: string;
  setSelectedDatasetId: (id: string) => void;
  onOpenModelManager: () => void;
  onOpenDatasetManager: () => void;
}

export const GenerationImpactTab: React.FC<GenerationImpactTabProps> = ({
  lang,
  accessibility,
  activeModel,
  activePrompt,
  budgetPercent,
  setBudgetPercent,
  mHorizon,
  setMHorizon,
  temperature,
  setTemperature,
  sinkCount,
  setSinkCount,
  datasetList,
  selectedDatasetId,
  setSelectedDatasetId,
  onOpenModelManager,
  onOpenDatasetManager
}) => {
  const isFa = lang === 'fa';

  const [baselineA, setBaselineA] = useState<string>('idea6_oracle_evict');
  const [baselineB, setBaselineB] = useState<string>('streaming_llm');
  const [currentStep, setCurrentStep] = useState<number>(-1);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playSpeed, setPlaySpeed] = useState<number>(1);
  const [inspectedToken, setInspectedToken] = useState<GeneratedToken | null>(null);
  const [copiedText, setCopiedText] = useState<string | null>(null);
  const [heatmapMetric, setHeatmapMetric] = useState<'attention_alpha' | 'entropy' | 'value_norm'>('attention_alpha');
  const [selectedHeatmapLayer, setSelectedHeatmapLayer] = useState<number>(0);

  const availableMethods = useMemo(
    () => KV_METHODS_REGISTRY.map((m) => ({ id: m.id, name: m.name })),
    []
  );

  const simulationParams: SimulationParams = useMemo(
    () => ({
      sample: activePrompt,
      model: activeModel,
      budgetPercent,
      mHorizon,
      temperature,
      sinkCount
    }),
    [activePrompt, activeModel, budgetPercent, mHorizon, temperature, sinkCount]
  );

  const optimizedTelemetryOut = useMemo(() => {
    return runFullOptimizedKvSimulation(
      activePrompt,
      'evict',
      'kl',
      'max',
      mHorizon,
      budgetPercent,
      sinkCount,
      activeModel,
      temperature
    );
  }, [activePrompt, activeModel, mHorizon, budgetPercent, sinkCount, temperature]);

  const activeTelemetryToken = useMemo(() => {
    const simTokens = optimizedTelemetryOut.simulation.tokens;
    if (simTokens.length === 0) return null;
    if (inspectedToken && inspectedToken.id < simTokens.length) {
      return simTokens[inspectedToken.id];
    }
    return simTokens.find((t) => t.isEvidence) || simTokens[Math.floor(simTokens.length / 2)];
  }, [optimizedTelemetryOut, inspectedToken]);

  const evaluationResults = useMemo(() => {
    return runTextGenerationEvaluation(simulationParams, ['dense', baselineA, baselineB]);
  }, [simulationParams, baselineA, baselineB]);

  const denseResult = evaluationResults[0];
  const methodAResult = evaluationResults[1];
  const methodBResult = evaluationResults[2];
  const maxTokens = denseResult?.tokens.length || 0;

  const playTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    if (isPlaying) {
      playTimerRef.current = setInterval(() => {
        setCurrentStep((prev) => {
          if (prev >= maxTokens - 1) {
            setIsPlaying(false);
            return maxTokens - 1;
          }
          return prev + 1;
        });
      }, Math.max(50, 400 / playSpeed));
    } else if (playTimerRef.current) {
      clearInterval(playTimerRef.current);
    }
    return () => {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
    };
  }, [isPlaying, maxTokens, playSpeed]);

  const handleResetScrubber = () => {
    setIsPlaying(false);
    setCurrentStep(-1);
  };

  const handleCopy = (text: string, label: string) => {
    navigator.clipboard.writeText(text);
    setCopiedText(label);
    setTimeout(() => setCopiedText(null), 1800);
  };

  const getTokenStyle = (t: GeneratedToken) => {
    const isDeut = accessibility.mode === 'deuteranopia';
    const isTrit = accessibility.mode === 'tritanopia';
    const isHighContrast = accessibility.mode === 'high_contrast';

    if (t.isNeedle) {
      return isHighContrast
        ? 'border-2 border-yellow-400 bg-yellow-400 text-slate-950 font-bold'
        : 'bg-amber-500/20 text-amber-300 border border-amber-500/50 font-semibold';
    }
    if (t.isHallucinated) {
      return isHighContrast
        ? 'border-2 border-dashed border-white text-white font-bold bg-slate-900 line-through'
        : isDeut
        ? 'bg-orange-600/20 text-orange-400 border border-orange-500/40 line-through'
        : isTrit
        ? 'bg-fuchsia-600/20 text-fuchsia-400 border border-fuchsia-500/40 line-through'
        : 'bg-rose-500/20 text-rose-400 border border-rose-500/40 line-through';
    }
    if (t.isDegenerate) {
      return 'bg-purple-500/20 text-purple-300 border border-purple-500/40 underline';
    }
    return isHighContrast
      ? 'text-slate-100 border border-slate-700'
      : isDeut
      ? 'text-blue-300 hover:bg-blue-500/10'
      : 'text-emerald-300 hover:bg-emerald-500/10';
  };

  return (
    <div className="space-y-5" dir={isFa ? 'rtl' : 'ltr'}>
      {/* Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa ? 'تست کیفیت متن تولیدشده (Text Generation)' : 'Text Generation Quality Under KV Pruning'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl">
            {isFa
              ? 'مقایسه گام‌به‌گام خروجی Dense (بدون حذف KV) با دو روش فشرده‌سازی؛ خطاهای محاسباتی، خراب شدن JSON و گم‌شدن Needle را مستقیم ببینید.'
              : 'Compare uncompressed Dense decoding side-by-side against two KV compression methods across ROUGE, BLEU, and Needle Recall.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            onClick={onOpenDatasetManager}
            className="px-3 py-1.5 rounded-lg bg-[#11161F] hover:bg-[#192231] text-[#E6EDF3] text-xs border border-white/[0.09] flex items-center gap-1.5 transition cursor-pointer"
          >
            <Database className="w-3.5 h-3.5 text-indigo-400" />
            <span>{isFa ? 'تغییر دیتاست' : 'Dataset Manager'}</span>
          </button>
          <button
            onClick={onOpenModelManager}
            className="px-3 py-1.5 rounded-lg bg-[#11161F] hover:bg-[#192231] text-[#E6EDF3] text-xs border border-white/[0.09] flex items-center gap-1.5 transition cursor-pointer"
          >
            <Cpu className="w-3.5 h-3.5 text-emerald-400" />
            <span>{activeModel.name}</span>
          </button>
        </div>
      </div>

      {/* Controls: Dataset + Parameters */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-5">
        <div className="lg:col-span-1 console-panel p-4 space-y-3.5">
          <div className="flex items-center justify-between pb-2.5 border-b border-white/[0.07]">
            <h2 className="font-semibold text-sm text-white flex items-center gap-2">
              <FileText className="w-4 h-4 text-indigo-400" />
              <span>{isFa ? 'دیتاست فعال' : 'Active Sample'}</span>
            </h2>
            <span className="text-[11px] font-mono text-[#8B949E]">{activePrompt.category}</span>
          </div>

          <select
            value={selectedDatasetId}
            onChange={(e) => setSelectedDatasetId(e.target.value)}
            className="w-full bg-[#0B0F15] border border-white/[0.1] rounded-lg px-2.5 py-2 text-xs text-white focus:outline-none focus:border-indigo-500"
          >
            {datasetList.map((p) => (
              <option key={p.id} value={p.id}>
                {isFa ? p.titleFa || p.title : p.title} ({p.language.toUpperCase()})
              </option>
            ))}
          </select>

          <div className="console-subpanel p-3 space-y-2 text-xs font-mono tabular-nums">
            <div className="flex justify-between text-[#8B949E]">
              <span>Length:</span>
              <span className="text-white font-semibold">{activePrompt.approxTokenCount} tok</span>
            </div>
            <div className="flex justify-between text-[#8B949E]">
              <span>Thinking:</span>
              <span className={activePrompt.hasThinking ? 'text-amber-300' : 'text-[#6E7681]'}>
                {activePrompt.hasThinking ? '<thinking>' : 'None'}
              </span>
            </div>
            <div className="flex justify-between text-[#8B949E]">
              <span>Needle:</span>
              <span className="text-indigo-300 truncate max-w-[130px]" title={activePrompt.needle || 'N/A'}>
                {activePrompt.needle || 'N/A'}
              </span>
            </div>
          </div>

          <p className="text-[11px] text-[#8B949E] leading-relaxed">{activePrompt.description}</p>
        </div>

        <div className="lg:col-span-3 console-panel p-4 sm:p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-white/[0.07]">
            <h2 className="font-semibold text-sm text-white flex items-center gap-2">
              <Sliders className="w-4 h-4 text-emerald-400" />
              <span>{isFa ? 'تنظیمات تولید متن و Budget' : 'Decoding & KV Budget Controls'}</span>
            </h2>
            <div className="flex items-center gap-1.5">
              {[10, 20, 35, 50].map((b) => (
                <button
                  key={b}
                  onClick={() => setBudgetPercent(b)}
                  className={`px-2 py-0.5 rounded text-xs font-mono cursor-pointer transition ${
                    budgetPercent === b
                      ? 'bg-indigo-600 text-white font-semibold'
                      : 'bg-[#0B0F15] text-[#8B949E] hover:text-white border border-white/[0.07]'
                  }`}
                >
                  {b}%
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-[#8B949E]">KV Budget (α)</span>
                <span className="font-mono text-indigo-300 font-semibold tabular-nums">{budgetPercent}%</span>
              </div>
              <input
                type="range"
                min="5"
                max="80"
                step="5"
                value={budgetPercent}
                onChange={(e) => setBudgetPercent(Number(e.target.value))}
                className="w-full accent-indigo-500 cursor-pointer"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-[#8B949E]">Horizon m</span>
                <span className="font-mono text-violet-300 font-semibold tabular-nums">m={mHorizon}</span>
              </div>
              <input
                type="range"
                min="5"
                max="100"
                step="5"
                value={mHorizon}
                onChange={(e) => setMHorizon(Number(e.target.value))}
                className="w-full accent-violet-500 cursor-pointer"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-[#8B949E]">Temperature</span>
                <span className="font-mono text-amber-300 font-semibold tabular-nums">T={temperature.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min="0.0"
                max="1.5"
                step="0.1"
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-amber-500 cursor-pointer"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-[#8B949E]">Sink Tokens</span>
                <span className="font-mono text-emerald-300 font-semibold tabular-nums">{sinkCount}</span>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {[0, 1, 4, 8].map((s) => (
                  <button
                    key={s}
                    onClick={() => setSinkCount(s)}
                    className={`py-1 text-xs rounded font-mono cursor-pointer transition ${
                      sinkCount === s ? 'bg-emerald-600 text-white font-semibold' : 'bg-[#0B0F15] text-[#8B949E] border border-white/[0.07]'
                    }`}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Method Selectors */}
          <div className="pt-3 border-t border-white/[0.07] flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 flex-wrap text-xs">
              <span className="text-[#8B949E]">{isFa ? 'مقایسه کنار Dense:' : 'Compared Methods:'}</span>
              <select
                value={baselineA}
                onChange={(e) => setBaselineA(e.target.value)}
                className="bg-[#0B0F15] border border-violet-500/40 rounded-lg px-2.5 py-1 text-xs text-violet-300 focus:outline-none"
              >
                {availableMethods.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
              <span className="text-[#6E7681] font-mono">vs</span>
              <select
                value={baselineB}
                onChange={(e) => setBaselineB(e.target.value)}
                className="bg-[#0B0F15] border border-amber-500/40 rounded-lg px-2.5 py-1 text-xs text-amber-300 focus:outline-none"
              >
                {availableMethods.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="text-xs font-mono text-[#8B949E] tabular-nums">
              KV Saved: <strong className="text-emerald-400">~{100 - budgetPercent}%</strong> ({methodAResult?.metrics.kvMemorySavedMb || 0} MB)
            </div>
          </div>
        </div>
      </div>

      {/* Step Scrubber */}
      <div className="console-panel p-4 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setIsPlaying(!isPlaying)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition cursor-pointer"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? (isFa ? 'توقف' : 'Pause') : isFa ? 'پخش قدم‌به‌قدم' : 'Play'}</span>
            </button>
            <button
              onClick={handleResetScrubber}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs bg-[#0B0F15] hover:bg-[#192231] text-[#E6EDF3] border border-white/[0.08] transition cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{isFa ? 'نمایش متن کامل' : 'Full Text'}</span>
            </button>
            <div className="flex items-center bg-[#0B0F15] border border-white/[0.07] rounded-lg p-0.5 text-xs">
              {[1, 2, 5].map((speed) => (
                <button
                  key={speed}
                  onClick={() => setPlaySpeed(speed)}
                  className={`px-2 py-0.5 rounded font-mono cursor-pointer ${
                    playSpeed === speed ? 'bg-indigo-500/20 text-indigo-300 font-semibold' : 'text-[#8B949E]'
                  }`}
                >
                  {speed}x
                </button>
              ))}
            </div>
          </div>

          <span className="text-xs font-mono text-[#E6EDF3] tabular-nums">
            {currentStep === -1 ? `${maxTokens} / ${maxTokens} (Complete)` : `${currentStep + 1} / ${maxTokens} tok`}
          </span>
        </div>

        <input
          type="range"
          min="0"
          max={Math.max(1, maxTokens - 1)}
          value={currentStep === -1 ? maxTokens - 1 : currentStep}
          onChange={(e) => {
            setIsPlaying(false);
            setCurrentStep(Number(e.target.value));
          }}
          className="w-full accent-indigo-500 cursor-pointer"
        />
      </div>

      {/* 3-Column Output Diff */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[
          { key: 'dense', res: denseResult, accent: 'border-white/[0.1]', titleColor: 'text-white', metricColor: 'text-[#E6EDF3]', sub: 'KV 100% (Dense Baseline)' },
          { key: 'methodA', res: methodAResult, accent: 'border-violet-500/35', titleColor: 'text-violet-300', metricColor: 'text-violet-300', sub: `Budget ${budgetPercent}% • m=${mHorizon}` },
          { key: 'methodB', res: methodBResult, accent: 'border-amber-500/35', titleColor: 'text-amber-300', metricColor: 'text-amber-300', sub: `Budget ${budgetPercent}% • Baseline` }
        ].map(({ key, res, accent, titleColor, metricColor, sub }) => (
          <div key={key} className={`console-panel ${accent} flex flex-col overflow-hidden`}>
            <div className="px-4 py-3 border-b border-white/[0.07] bg-[#0B0F15] flex items-center justify-between">
              <div>
                <h3 className={`text-xs font-bold ${titleColor}`}>{res.methodName}</h3>
                <p className="text-[11px] text-[#8B949E] font-mono">{sub}</p>
              </div>
              <button
                onClick={() => handleCopy(res.generatedText, key)}
                className="text-[#8B949E] hover:text-white p-1 cursor-pointer"
                title="Copy"
              >
                {copiedText === key ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              </button>
            </div>

            <div className="px-4 py-2 border-b border-white/[0.06] flex items-center justify-between text-[11px] font-mono tabular-nums">
              <span className="text-[#8B949E]">
                ROUGE-L: <strong className={metricColor}>{res.metrics.rougeL.toFixed(3)}</strong>
              </span>
              <span className="text-[#8B949E]">
                BLEU-4: <strong className={metricColor}>{res.metrics.bleu4.toFixed(3)}</strong>
              </span>
              <span className={res.metrics.needleFound ? 'text-emerald-400 font-semibold' : 'text-rose-400 font-semibold'}>
                Needle: {res.metrics.needleConfidence}%
              </span>
            </div>

            <div className="p-4 flex-1 text-xs leading-relaxed font-mono whitespace-pre-wrap overflow-y-auto max-h-[320px]">
              <div className="flex flex-wrap gap-1">
                {(currentStep === -1 ? res.tokens : res.tokens.slice(0, currentStep + 1)).map((t) => (
                  <span
                    key={t.id}
                    onClick={() => setInspectedToken(t)}
                    className={`px-1.5 py-0.5 rounded cursor-pointer transition ${
                      key === 'dense'
                        ? t.isNeedle
                          ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40 font-semibold'
                          : 'text-[#E6EDF3] hover:bg-white/[0.06]'
                        : getTokenStyle(t)
                    }`}
                    title={`Token: ${t.text} (${(t.probability * 100).toFixed(1)}%)`}
                  >
                    {t.text}
                  </span>
                ))}
              </div>
            </div>

            <div className="px-4 py-2.5 bg-[#0B0F15] border-t border-white/[0.06] text-[11px] text-[#8B949E]">
              {isFa ? res.diagnosticExplanationFa : res.diagnosticExplanationEn}
            </div>
          </div>
        ))}
      </div>

      {/* Token Click Inspector */}
      {inspectedToken && (
        <div className="console-panel p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-indigo-500/40">
          <div className="flex items-center gap-3">
            <div className="px-3 py-1.5 rounded-lg bg-[#0B0F15] border border-indigo-500/40 font-mono font-bold text-indigo-300">
              {inspectedToken.text}
            </div>
            <div>
              <div className="flex items-center gap-2 text-xs">
                <span className="font-semibold text-white">Token #{inspectedToken.id}</span>
                {inspectedToken.isNeedle && <span className="text-[10px] text-amber-300 font-mono">[Needle]</span>}
                {inspectedToken.isHallucinated && <span className="text-[10px] text-rose-400 font-mono">[Hallucinated]</span>}
              </div>
              <p className="text-[11px] font-mono text-[#8B949E] tabular-nums">
                P(token) = {(inspectedToken.probability * 100).toFixed(2)}% • Logprob: {inspectedToken.logprob.toFixed(3)}
              </p>
            </div>
          </div>

          {inspectedToken.topKAlternatives && (
            <div className="flex items-center gap-2 text-xs font-mono flex-wrap">
              <span className="text-[#8B949E]">Top-K:</span>
              {inspectedToken.topKAlternatives.map((alt, i) => (
                <span key={i} className="px-2 py-0.5 rounded bg-[#0B0F15] border border-white/[0.07] text-[#E6EDF3] tabular-nums">
                  "{alt.token}" ({(alt.prob * 100).toFixed(0)}%)
                </span>
              ))}
            </div>
          )}

          <button
            onClick={() => setInspectedToken(null)}
            className="text-xs text-[#8B949E] hover:text-white p-1 cursor-pointer self-end sm:self-center"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* 5D Telemetry + Head Heterogeneity Heatmap */}
      <div className="console-panel p-4 sm:p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.07]">
          <div>
            <h2 className="text-sm font-semibold text-white">
              {isFa ? 'مشخصات ۵بعدی Token و ناهمگنی Headها' : '5D Token Telemetry & Layer/Head Heterogeneity'}
            </h2>
            <p className="text-xs text-[#8B949E] mt-0.5">
              {isFa
                ? 'بررسی سیگنال‌های α، ||v||₂، σ، آنتروپی H و pos از روی تانسورهای cache_k / cache_v.'
                : 'Live inspection of attention mass α, value norm ||v||₂, head variance σ, entropy H, and normalized position pos.'}
            </p>
          </div>
          <div className="console-subpanel px-3 py-1.5 text-xs font-mono text-[#E6EDF3]">
            Token #{activeTelemetryToken?.id ?? 0} "{activeTelemetryToken?.text ?? ''}"
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 text-xs font-mono tabular-nums">
          <div className="console-subpanel p-3 space-y-1">
            <span className="text-indigo-300 font-semibold">1. α_i (Attention)</span>
            <div className="text-lg font-bold text-white">{(activeTelemetryToken?.stateFeatures?.alphaMean ?? 0).toFixed(4)}</div>
            <div className="text-[11px] text-[#8B949E]">max_α = {(activeTelemetryToken?.stateFeatures?.alphaMax ?? 0).toFixed(4)}</div>
          </div>

          <div className="console-subpanel p-3 space-y-1">
            <span className="text-emerald-300 font-semibold">2. ||v_i||₂ (Value Norm)</span>
            <div className="text-lg font-bold text-white">{(activeTelemetryToken?.stateFeatures?.valueNorm ?? 0).toFixed(3)}</div>
            <div className="text-[11px] text-[#8B949E]">dim = {optimizedTelemetryOut.simulation.cacheTelemetry?.headDim ?? 128}</div>
          </div>

          <div className="console-subpanel p-3 space-y-1">
            <span className="text-violet-300 font-semibold">3. σ_i (Head Variance)</span>
            <div className="text-lg font-bold text-white">{(activeTelemetryToken?.stateFeatures?.headVariance ?? 0).toFixed(4)}</div>
            <div className="text-[11px] text-[#8B949E]">GQA {optimizedTelemetryOut.simulation.cacheTelemetry?.gqaGroupSize ?? 1}:1</div>
          </div>

          <div className="console-subpanel p-3 space-y-1">
            <span className="text-amber-300 font-semibold">4. H_i (Entropy)</span>
            <div className="text-lg font-bold text-white">{(activeTelemetryToken?.stateFeatures?.recentEntropy ?? 0).toFixed(3)} bits</div>
            <div className="text-[11px] text-[#8B949E]">D_KL = {(activeTelemetryToken?.divergenceSum ?? 0).toFixed(4)}</div>
          </div>

          <div className="console-subpanel p-3 space-y-1">
            <span className="text-cyan-300 font-semibold">5. pos_i (Position)</span>
            <div className="text-lg font-bold text-white">{(activeTelemetryToken?.stateFeatures?.relPos ?? 0).toFixed(3)}</div>
            <div className="text-[11px] text-[#8B949E]">
              {activeTelemetryToken?.id ?? 0} / {optimizedTelemetryOut.simulation.totalTokens}
            </div>
          </div>
        </div>

        {/* Head Heatmap Grid */}
        <div className="console-subpanel p-4 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2.5 border-b border-white/[0.06]">
            <span className="text-xs font-semibold text-white flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
              <span>{isFa ? `Head Heatmap در لایه L${selectedHeatmapLayer}` : `Layer L${selectedHeatmapLayer} Head Heatmap`}</span>
            </span>

            <div className="flex items-center gap-1 bg-[#11161F] p-1 rounded-lg border border-white/[0.07] text-xs">
              {[
                { id: 'attention_alpha' as const, label: 'Attention α' },
                { id: 'entropy' as const, label: 'Entropy H' },
                { id: 'value_norm' as const, label: 'Value ||v||₂' }
              ].map((m) => (
                <button
                  key={m.id}
                  onClick={() => setHeatmapMetric(m.id)}
                  className={`px-2.5 py-1 rounded text-[11px] cursor-pointer transition ${
                    heatmapMetric === m.id ? 'bg-indigo-600 text-white font-semibold' : 'text-[#8B949E] hover:text-white'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-center gap-1.5 flex-wrap text-xs">
            <span className="text-[#8B949E] font-mono">Layer:</span>
            {Array.from({ length: Math.min(16, activeModel.numLayers) }).map((_, lIdx) => (
              <button
                key={lIdx}
                onClick={() => setSelectedHeatmapLayer(lIdx)}
                className={`px-2 py-0.5 rounded font-mono text-[11px] cursor-pointer transition ${
                  selectedHeatmapLayer === lIdx
                    ? 'bg-indigo-600 text-white font-semibold'
                    : 'bg-[#11161F] text-[#8B949E] border border-white/[0.07]'
                }`}
              >
                L{lIdx}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-4 sm:grid-cols-8 md:grid-cols-16 gap-2" dir="ltr">
            {Array.from({ length: activeModel.numAttentionHeads }).map((_, hIdx) => {
              const safeLayer = Math.min(selectedHeatmapLayer, Math.max(0, optimizedTelemetryOut.attentionTensorSummary.layerHeadEntropy.length - 1));
              const entropyVal = optimizedTelemetryOut.attentionTensorSummary.layerHeadEntropy[safeLayer]?.[hIdx] ?? 1.5;
              const sparsityVal = optimizedTelemetryOut.attentionTensorSummary.layerHeadSparsity[safeLayer]?.[hIdx] ?? 0.5;
              const headImpVal = optimizedTelemetryOut.attentionTensorSummary.layerHeadImportance[hIdx] ?? 0.2;

              const val =
                heatmapMetric === 'entropy'
                  ? entropyVal.toFixed(2)
                  : heatmapMetric === 'attention_alpha'
                  ? Math.min(0.99, headImpVal * 2.5).toFixed(2)
                  : (1 - sparsityVal * 0.55).toFixed(2);
              const isSpecialized =
                heatmapMetric === 'entropy'
                  ? entropyVal > 2.3 || entropyVal < 1.15
                  : headImpVal > 0.14 || sparsityVal > 0.72;

              return (
                <div
                  key={hIdx}
                  className={`p-2 rounded-lg border flex flex-col items-center justify-center font-mono tabular-nums ${
                    isSpecialized
                      ? 'border-amber-500/45 bg-amber-500/10 text-amber-300'
                      : 'border-white/[0.07] bg-[#11161F] text-[#E6EDF3]'
                  }`}
                  title={`Layer ${safeLayer}, Head ${hIdx}: ${val} | H=${entropyVal.toFixed(2)} bits`}
                >
                  <span className="text-[10px] text-[#8B949E]">H{hIdx}</span>
                  <span className="text-xs font-bold mt-0.5">{val}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Metrics Table */}
      <div className="console-panel overflow-hidden">
        <div className="px-4 py-3.5 border-b border-white/[0.07] flex items-center justify-between">
          <h2 className="font-semibold text-sm text-white flex items-center gap-2">
            <Activity className="w-4 h-4 text-indigo-400" />
            <span>{isFa ? 'جدول مقایسه متریک‌های متن تولیدشده' : 'Generated Text Quantitative Metrics'}</span>
          </h2>
          <span className="text-xs font-mono text-[#8B949E] tabular-nums">
            N = {maxTokens} tok • Budget = {budgetPercent}%
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead>
              <tr className="border-b border-white/[0.07] bg-[#0B0F15] text-[#8B949E] font-mono">
                <th className="py-2.5 px-4">{isFa ? 'روش' : 'Method'}</th>
                <th className="py-2.5 px-3"><ConceptTooltip term="rouge">ROUGE-1</ConceptTooltip></th>
                <th className="py-2.5 px-3"><ConceptTooltip term="rouge">ROUGE-2</ConceptTooltip></th>
                <th className="py-2.5 px-3"><ConceptTooltip term="rouge">ROUGE-L</ConceptTooltip></th>
                <th className="py-2.5 px-3"><ConceptTooltip term="bleu">BLEU-4</ConceptTooltip></th>
                <th className="py-2.5 px-3"><ConceptTooltip term="needle_in_a_haystack">Needle Recall</ConceptTooltip></th>
                <th className="py-2.5 px-3"><ConceptTooltip term="perplexity">Perplexity</ConceptTooltip></th>
                <th className="py-2.5 px-3">Hallucination</th>
                <th className="py-2.5 px-4"><ConceptTooltip term="vram_footprint">KV Saved</ConceptTooltip></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05] font-mono tabular-nums">
              {evaluationResults.map((res) => (
                <tr key={res.methodId} className="hover:bg-white/[0.03]">
                  <td className="py-3 px-4 font-sans font-semibold text-white">{res.methodName}</td>
                  <td className="py-3 px-3 text-[#E6EDF3]">{res.metrics.rouge1.toFixed(3)}</td>
                  <td className="py-3 px-3 text-[#E6EDF3]">{res.metrics.rouge2.toFixed(3)}</td>
                  <td className="py-3 px-3 font-semibold text-indigo-300">{res.metrics.rougeL.toFixed(3)}</td>
                  <td className="py-3 px-3 text-[#E6EDF3]">{res.metrics.bleu4.toFixed(3)}</td>
                  <td className={`py-3 px-3 font-semibold ${res.metrics.needleFound ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {res.metrics.needleConfidence}%
                  </td>
                  <td className={`py-3 px-3 ${res.metrics.perplexityRatio <= 1.2 ? 'text-emerald-400' : res.metrics.perplexityRatio < 3 ? 'text-amber-400' : 'text-rose-400'}`}>
                    {res.metrics.perplexityRatio.toFixed(2)}x
                  </td>
                  <td className={`py-3 px-3 ${res.metrics.hallucinationRate === 0 ? 'text-emerald-400' : res.metrics.hallucinationRate < 0.15 ? 'text-amber-400' : 'text-rose-400'}`}>
                    {(res.metrics.hallucinationRate * 100).toFixed(1)}%
                  </td>
                  <td className="py-3 px-4 text-emerald-400 font-semibold">
                    {100 - res.metrics.kvBudgetPercent}% ({res.metrics.kvMemorySavedMb} MB)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Common Failure Modes Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
        <div className="console-panel p-4 space-y-1.5">
          <h3 className="font-semibold text-amber-300 flex items-center gap-1.5">
            <Zap className="w-3.5 h-3.5" />
            <span>{isFa ? '۱. خطای عددی در وسط زنجیره استدلال' : '1. Intermediate Arithmetic Drift'}</span>
          </h3>
          <p className="text-[#8B949E] leading-relaxed">
            {isFa
              ? 'توکن‌های میانی مثل z=(y+20)/4 در ابتدا Attention زیادی نمی‌گیرند؛ روش‌های گذشته‌نگر آن‌ها را حذف می‌کنند ولی Future-KL نگهشان می‌دارد.'
              : 'Intermediate calculation steps collect low initial attention; past-looking baselines evict them while Future-KL retains them.'}
          </p>
        </div>

        <div className="console-panel p-4 space-y-1.5">
          <h3 className="font-semibold text-rose-300">
            {isFa ? '۲. خراب شدن ساختار JSON در Tool Calling' : '2. Tool-Calling JSON Schema Breakage'}
          </h3>
          <p className="text-[#8B949E] leading-relaxed">
            {isFa
              ? 'حذف براکت‌ها یا کلیدهایی مثل account_id باعث خطای Parse می‌شود؛ Future-KL این Tokenهای ساختاری را حفظ می‌کند.'
              : 'Dropping closing braces or parameter keys triggers JSON runtime errors; Future-KL preserves schema anchors.'}
          </p>
        </div>

        <div className="console-panel p-4 space-y-1.5">
          <h3 className="font-semibold text-indigo-300">
            {isFa ? '۳. تکه‌تکه شدن کلمات فارسی' : '3. Persian Multi-Token Fragmentation'}
          </h3>
          <p className="text-[#8B949E] leading-relaxed">
            {isFa
              ? 'چون کلمات فارسی به چند قطعه می‌شکنند (Fertility بالا)، حذف یکی از قطعات باعث بی‌معنی شدن کلمه می‌شود.'
              : 'High subtoken fertility splits Persian morphemes across tokens; Future-KL protects dependent pieces together.'}
          </p>
        </div>
      </div>
    </div>
  );
};
