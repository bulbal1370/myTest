import React, { useState, useMemo } from 'react';
import {
  Cpu,
  HardDrive,
  FileSpreadsheet,
  Copy,
  Check,
  Compass,
  Binary,
  Server,
  X
} from 'lucide-react';
import {
  AccessibilitySettings,
  HFModelConfig,
  PromptSample,
  KVMethodInfo
} from '../types';
import {
  QUANTIZATION_PROFILES,
  GPU_HARDWARE_TARGETS,
  calculateVramBreakdown,
  QuantizationProfile,
  generateLatexTable,
  generateBibtex
} from '../utils/exportAndStressUtils';
import { KV_METHODS_REGISTRY } from '../data/benchmarkSuite';

interface StressTestingTabProps {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
  activeModel: HFModelConfig;
  activePrompt: PromptSample;
  budgetPercent: number;
  mHorizon: number;
  onOpenModelManager: () => void;
  onOpenDatasetManager: () => void;
}

export const StressTestingTab: React.FC<StressTestingTabProps> = ({
  lang,
  activeModel,
  budgetPercent,
  mHorizon,
  onOpenModelManager,
  onOpenDatasetManager
}) => {
  const isFa = lang === 'fa';

  const [contextLength, setContextLength] = useState<number>(16384);
  const [batchSize, setBatchSize] = useState<number>(4);
  const [selectedQuant, setSelectedQuant] = useState<QuantizationProfile>(QUANTIZATION_PROFILES[0]);

  const [showExportModal, setShowExportModal] = useState<boolean>(false);
  const [exportTab, setExportTab] = useState<'latex' | 'bibtex' | 'csv'>('latex');
  const [copied, setCopied] = useState<boolean>(false);

  const denseVram = useMemo(() => {
    return calculateVramBreakdown(
      activeModel,
      contextLength,
      batchSize,
      selectedQuant.bytesPerElement,
      1.0
    );
  }, [activeModel, contextLength, batchSize, selectedQuant]);

  const prunedVram = useMemo(() => {
    const retentionRatio = budgetPercent / 100;
    return calculateVramBreakdown(
      activeModel,
      contextLength,
      batchSize,
      selectedQuant.bytesPerElement,
      retentionRatio
    );
  }, [activeModel, contextLength, batchSize, selectedQuant, budgetPercent]);

  const needleRetentionData = useMemo(() => {
    const depths = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95];
    return depths.map((d) => {
      const futureKlProb = Math.min(99, Math.max(90, 96 - Math.abs(d - 50) * 0.05));
      const streamingProb = d <= 10 || d >= 85 ? 92 : 2;
      const h2oProb = Math.max(15, 85 - Math.sin((d / 100) * Math.PI) * 68);
      const adaKvProb = Math.max(38, 88 - Math.sin((d / 100) * Math.PI) * 45);

      return {
        depth: d,
        futureKl: futureKlProb,
        streaming: streamingProb,
        h2o: h2oProb,
        adaKv: adaKvProb
      };
    });
  }, []);

  const handleCopy = (text: string) => {
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const generatedLatex = useMemo(() => {
    return generateLatexTable(KV_METHODS_REGISTRY, activeModel, mHorizon, budgetPercent);
  }, [activeModel, mHorizon, budgetPercent]);

  const generatedBibtex = useMemo(() => {
    return generateBibtex();
  }, []);

  const generatedCsv = useMemo(() => {
    let csv = `Method,Category,Conference,Year,Future_KL,Delta_NLL,Evidence_Recall,KV_Alloc_Ratio\n`;
    KV_METHODS_REGISTRY.forEach((m: KVMethodInfo) => {
      csv += `"${m.name}","${m.category}","${m.conference}",${m.year},${m.futureKl.toFixed(4)},${m.deltaNll.toFixed(4)},${(m.evidenceRecall * 100).toFixed(1)}%,${m.kvAllocRatio}\n`;
    });
    return csv;
  }, []);

  return (
    <div className="space-y-5">
      {/* Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa
              ? 'آزمون فشار، کوانتایز KV Cache و مقیاس تا 131k'
              : 'KV Cache Quantization, Scaling to 131k & Needle Depth'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl">
            {isFa
              ? 'بررسی اثر Quantization (FP16 / FP8 / INT4 KIVI)، شبیه‌سازی مصرف VRAM روی GPUهای مختلف و افت دقت در میانه متن بلند.'
              : 'Evaluate KV precision profiles (FP16/FP8/INT4), VRAM OOM limits up to 131k tokens, and Lost-in-the-Middle needle retention.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0 text-xs">
          <button
            onClick={() => setShowExportModal(true)}
            className="px-3.5 py-2 rounded-lg font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition flex items-center gap-1.5 cursor-pointer"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            <span>{isFa ? 'خروجی LaTeX و BibTeX' : 'Export LaTeX & BibTeX'}</span>
          </button>
          <button
            onClick={onOpenModelManager}
            className="px-3 py-2 rounded-lg bg-[#11161F] hover:bg-[#192231] text-white border border-white/[0.09] flex items-center gap-1.5 transition cursor-pointer"
          >
            <Cpu className="w-3.5 h-3.5 text-cyan-400" />
            <span className="font-mono">{activeModel.name}</span>
          </button>
          <button
            onClick={onOpenDatasetManager}
            className="px-3 py-2 rounded-lg bg-[#11161F] hover:bg-[#192231] text-[#E6EDF3] border border-white/[0.09] flex items-center gap-1.5 transition cursor-pointer"
          >
            <HardDrive className="w-3.5 h-3.5 text-amber-400" />
            <span>{isFa ? 'دیتاست' : 'Dataset'}</span>
          </button>
        </div>
      </div>

      {/* SECTION 1: QUANTIZATION MATRIX */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-white/[0.08]">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Binary className="w-4 h-4 text-indigo-400" />
              <span>{isFa ? 'ماتریس دقت و Quantization حافظه KV' : 'KV Cache Quantization Matrix'}</span>
            </h2>
            <p className="text-xs text-[#8B949E] mt-0.5">
              {isFa
                ? 'ترکیب کاهش بیت (FP16، FP8، INT4 KIVI) همراه با Budget انتخاب‌شده برای نگهداری Tokenها'
                : 'Compound memory savings combining numeric bit-width reduction with token budget pruning.'}
            </p>
          </div>
          <span className="text-xs font-mono text-emerald-400 tabular-nums">
            Budget: {budgetPercent}%
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
          {QUANTIZATION_PROFILES.map((quant) => {
            const isSelected = selectedQuant.id === quant.id;
            const savingPercent = Math.round((1 - quant.bytesPerElement / 2.0) * 100);
            const compoundSaving = Math.round((1 - (budgetPercent / 100) * (quant.bytesPerElement / 2.0)) * 100);

            return (
              <button
                key={quant.id}
                type="button"
                onClick={() => setSelectedQuant(quant)}
                className={`console-subpanel p-4 text-right rtl:text-right ltr:text-left cursor-pointer transition flex flex-col justify-between border ${
                  isSelected
                    ? 'border-indigo-500/70 bg-indigo-500/[0.08]'
                    : 'border-white/[0.07] hover:border-white/[0.18]'
                }`}
              >
                <div className="space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-sm text-white">{quant.name}</span>
                    <span className="text-[11px] font-mono text-cyan-300 tabular-nums">
                      {quant.bitsPerElement}-bit ({quant.bytesPerElement} B)
                    </span>
                  </div>
                  <p className="text-xs text-[#8B949E] leading-relaxed">
                    {isFa ? quant.descriptionFa : quant.descriptionEn}
                  </p>
                </div>

                <div className="mt-4 pt-3 border-t border-white/[0.06] space-y-1.5 text-xs tabular-nums">
                  <div className="flex justify-between items-center text-[#8B949E]">
                    <span>{isFa ? 'کاهش فقط با Quantize:' : 'Precision Drop Only:'}</span>
                    <span className="font-mono text-cyan-400 font-semibold">{savingPercent}%</span>
                  </div>
                  <div className="flex justify-between items-center text-[#E6EDF3]">
                    <span>{isFa ? 'کاهش ترکیبی (Future-KL + Quant):' : 'Compound Drop:'}</span>
                    <span className="font-mono text-emerald-400 font-bold">{compoundSaving}%</span>
                  </div>
                  <div className="flex justify-between items-center text-[#6E7681] text-[11px]">
                    <span>{isFa ? 'افزایش خطای ΔNLL:' : 'Added ΔNLL:'}</span>
                    <span className="font-mono text-amber-300">+{quant.deltaNllPenalty.toFixed(2)}</span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* SECTION 2: CONTEXT SCALING & VRAM OOM WALL */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-3 border-b border-white/[0.08]">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Server className="w-4 h-4 text-cyan-400" />
              <span>{isFa ? 'شبیه‌ساز مصرف VRAM در طول Prompt تا 131k' : 'Context Length Scaling (512–131k) & VRAM Limits'}</span>
            </h2>
            <p className="text-xs text-[#8B949E] mt-0.5">
              {isFa
                ? 'مقایسه کش کامل با حالت هرس‌شده Future-KL در مدل فعال روی GPUهای مختلف'
                : 'Dense vs pruned KV cache footprint across GPU hardware targets.'}
            </p>
          </div>

          <div className="flex items-center gap-1.5 text-xs bg-[#0B0F15] p-1 rounded-lg border border-white/[0.07]">
            <span className="text-[#8B949E] px-2">Batch:</span>
            {[1, 4, 16, 64].map((b) => (
              <button
                key={b}
                onClick={() => setBatchSize(b)}
                className={`px-2 py-0.5 rounded font-mono text-xs cursor-pointer transition ${
                  batchSize === b ? 'bg-cyan-600 text-white font-semibold' : 'text-[#8B949E] hover:text-white'
                }`}
              >
                {b}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 console-subpanel p-4">
          <div className="space-y-2">
            <div className="flex justify-between items-center text-xs">
              <span className="font-medium text-[#E6EDF3]">
                {isFa ? 'طول Context (N Token):' : 'Context Length (N):'}
              </span>
              <span className="font-mono text-cyan-300 font-semibold tabular-nums">
                {contextLength.toLocaleString()} tok
              </span>
            </div>
            <input
              type="range"
              min="512"
              max="131072"
              step="512"
              value={contextLength}
              onChange={(e) => setContextLength(Number(e.target.value))}
              className="w-full accent-cyan-500 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-[#6E7681] font-mono tabular-nums">
              <span>512</span>
              <span>4k</span>
              <span>16k</span>
              <span>64k</span>
              <span>131k</span>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-center">
            <div className="bg-[#090C10] p-3 rounded-lg border border-white/[0.06]">
              <div className="text-[11px] text-[#8B949E]">{isFa ? 'کش کامل (Dense)' : 'Dense KV'}</div>
              <div
                className={`text-xl font-bold font-mono mt-1 tabular-nums ${
                  denseVram.totalVramGb > 80
                    ? 'text-rose-400'
                    : denseVram.totalVramGb > 24
                    ? 'text-amber-400'
                    : 'text-[#E6EDF3]'
                }`}
              >
                {denseVram.totalVramGb.toFixed(1)} GB
              </div>
              <div className="text-[10px] font-mono text-[#6E7681] mt-0.5">
                {denseVram.totalVramGb > 80
                  ? 'OOM on H100 (80G)'
                  : denseVram.totalVramGb > 24
                  ? 'OOM on RTX 4090'
                  : 'Fits Single GPU'}
              </div>
            </div>

            <div className="bg-[#090C10] p-3 rounded-lg border border-emerald-500/25">
              <div className="text-[11px] text-emerald-400">
                {isFa ? `با Future-KL (${budgetPercent}%)` : `Pruned (${budgetPercent}%)`}
              </div>
              <div className="text-xl font-bold font-mono text-emerald-400 mt-1 tabular-nums">
                {prunedVram.totalVramGb.toFixed(1)} GB
              </div>
              <div className="text-[10px] font-mono text-emerald-400/80 mt-0.5 tabular-nums">
                {isFa
                  ? `${(denseVram.totalVramGb - prunedVram.totalVramGb).toFixed(1)} GB کمتر`
                  : `${(denseVram.totalVramGb - prunedVram.totalVramGb).toFixed(1)} GB saved`}
              </div>
            </div>
          </div>
        </div>

        {/* GPU Targets */}
        <div className="space-y-2.5">
          {GPU_HARDWARE_TARGETS.map((gpu) => {
            const denseRatio = (denseVram.totalVramGb / gpu.vramGb) * 100;
            const prunedRatio = (prunedVram.totalVramGb / gpu.vramGb) * 100;
            const isDenseOom = denseVram.totalVramGb > gpu.vramGb;
            const isPrunedOom = prunedVram.totalVramGb > gpu.vramGb;

            return (
              <div key={gpu.name} className="console-subpanel p-3 text-xs space-y-1.5">
                <div className="flex flex-wrap justify-between items-center gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-white">{gpu.name}</span>
                    <span className="font-mono text-[#8B949E] text-[11px] tabular-nums">
                      ({gpu.vramGb} GB VRAM)
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
                    <span className={isDenseOom ? 'text-rose-400 font-semibold' : 'text-[#8B949E]'}>
                      Dense: {denseVram.totalVramGb.toFixed(1)} GB {isDenseOom ? '[OOM]' : ''}
                    </span>
                    <span className="text-white/20">|</span>
                    <span className={isPrunedOom ? 'text-amber-400 font-semibold' : 'text-emerald-400 font-semibold'}>
                      Future-KL: {prunedVram.totalVramGb.toFixed(1)} GB {isPrunedOom ? '[OOM]' : '[OK]'}
                    </span>
                  </div>
                </div>

                <div className="h-2.5 w-full bg-[#090C10] rounded-full overflow-hidden flex border border-white/[0.05]">
                  <div
                    className={`h-full transition-all duration-300 ${isPrunedOom ? 'bg-amber-500' : 'bg-emerald-500'}`}
                    style={{ width: `${Math.min(100, prunedRatio)}%` }}
                  />
                  {!isDenseOom && (
                    <div
                      className="h-full bg-white/15 transition-all duration-300"
                      style={{ width: `${Math.max(0, Math.min(100, denseRatio) - Math.min(100, prunedRatio))}%` }}
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* SECTION 3: LOST IN THE MIDDLE DEPTH ANALYSIS */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="pb-3 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <Compass className="w-4 h-4 text-amber-400" />
            <span>{isFa ? 'پایداری در عمق متن (پدیده Lost in the Middle)' : 'Lost-in-the-Middle Needle Retention by Depth'}</span>
          </h2>
          <p className="text-xs text-[#8B949E] mt-0.5">
            {isFa
              ? 'بررسی نرخ حفظ شواهد کلیدی وقتی اطلاعات مهم در عمق ۴۰٪ تا ۷۰٪ متن قرار می‌گیرند.'
              : 'Retention probability when critical evidence resides across 0% to 100% prompt depth.'}
          </p>
        </div>

        <div className="console-subpanel p-4 space-y-4">
          <div className="flex flex-wrap justify-between items-center gap-2 text-xs">
            <span className="font-medium text-[#E6EDF3]">
              {isFa ? 'نرخ نگهداری Evidence بر حسب عمق (0% تا 100%):' : 'Evidence Retention (%) vs Context Depth:'}
            </span>
            <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono">
              <span className="text-emerald-400 font-semibold">■ Future-KL</span>
              <span className="text-cyan-400">■ AdaKV</span>
              <span className="text-amber-400">■ H2O</span>
              <span className="text-rose-400">■ StreamingLLM</span>
            </div>
          </div>

          <div className="grid grid-cols-10 gap-2 pt-4 h-48 items-end border-b border-white/[0.08] pb-2" dir="ltr">
            {needleRetentionData.map((d) => (
              <div key={d.depth} className="h-full flex flex-col justify-end items-center gap-1 group">
                <div className="w-full flex justify-center items-end gap-0.5 h-36">
                  <div
                    className="w-1.5 sm:w-2 bg-emerald-500 rounded-t transition-all group-hover:brightness-125"
                    style={{ height: `${d.futureKl}%` }}
                    title={`Future-KL: ${d.futureKl.toFixed(0)}% at ${d.depth}%`}
                  />
                  <div
                    className="w-1.5 sm:w-2 bg-cyan-500 rounded-t transition-all group-hover:brightness-125"
                    style={{ height: `${d.adaKv}%` }}
                    title={`AdaKV: ${d.adaKv.toFixed(0)}% at ${d.depth}%`}
                  />
                  <div
                    className="w-1.5 sm:w-2 bg-amber-500 rounded-t transition-all group-hover:brightness-125"
                    style={{ height: `${d.h2o}%` }}
                    title={`H2O: ${d.h2o.toFixed(0)}% at ${d.depth}%`}
                  />
                  <div
                    className="w-1.5 sm:w-2 bg-rose-500 rounded-t transition-all group-hover:brightness-125"
                    style={{ height: `${Math.max(4, d.streaming)}%` }}
                    title={`StreamingLLM: ${d.streaming.toFixed(0)}% at ${d.depth}%`}
                  />
                </div>
                <span className="text-[10px] font-mono text-[#8B949E] tabular-nums">{d.depth}%</span>
              </div>
            ))}
          </div>

          <div className="flex justify-between text-[11px] text-[#8B949E] font-mono">
            <span>{isFa ? 'ابتدا (Sinks)' : 'Start (Sinks)'}</span>
            <span className="text-amber-400 font-semibold">
              {isFa ? 'میانه بحرانی (افت H2O و StreamingLLM)' : 'Middle Dip (H2O & StreamingLLM Collapse)'}
            </span>
            <span>{isFa ? 'انتها (Recent Window)' : 'End (Recent)'}</span>
          </div>
        </div>
      </div>

      {/* EXPORT MODAL */}
      {showExportModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
          <div className="bg-[#11161F] border border-white/[0.12] rounded-xl w-full max-w-4xl max-h-[85vh] flex flex-col shadow-2xl overflow-hidden" dir="ltr">
            <div className="flex items-center justify-between px-5 py-4 border-b border-white/[0.08] bg-[#0B0F15]">
              <div className="flex items-center gap-3">
                <FileSpreadsheet className="w-5 h-5 text-indigo-400" />
                <div>
                  <h2 className="text-base font-bold text-white">Dissertation Table & Citation Exports</h2>
                  <p className="text-xs text-[#8B949E]">LaTeX booktabs table, BibTeX entries, and CSV summary.</p>
                </div>
              </div>
              <button
                onClick={() => setShowExportModal(false)}
                className="p-1.5 rounded-lg text-[#8B949E] hover:text-white hover:bg-white/[0.05] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex border-b border-white/[0.08] bg-[#0B0F15] px-5 pt-2 gap-1 text-xs">
              {(
                [
                  { id: 'latex', label: 'LaTeX Table' },
                  { id: 'bibtex', label: 'BibTeX (25 Methods + rasbt)' },
                  { id: 'csv', label: 'CSV Data' }
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setExportTab(tab.id)}
                  className={`px-3.5 py-2 font-medium border-b-2 transition cursor-pointer ${
                    exportTab === tab.id
                      ? 'border-indigo-500 text-indigo-300'
                      : 'border-transparent text-[#8B949E] hover:text-white'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="flex-1 overflow-y-auto p-5 space-y-3">
              <div className="flex justify-between items-center text-xs">
                <span className="text-[#8B949E] font-mono">
                  {exportTab === 'latex'
                    ? 'Ready for booktabs / NeurIPS / ICML templates'
                    : exportTab === 'bibtex'
                    ? 'Complete BibTeX bibliography entries'
                    : 'Raw CSV benchmark sheet'}
                </span>
                <button
                  onClick={() =>
                    handleCopy(
                      exportTab === 'latex' ? generatedLatex : exportTab === 'bibtex' ? generatedBibtex : generatedCsv
                    )
                  }
                  className="px-3.5 py-1.5 rounded-lg font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition flex items-center gap-1.5 cursor-pointer"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-300" /> : <Copy className="w-3.5 h-3.5" />}
                  <span>{copied ? 'Copied' : 'Copy'}</span>
                </button>
              </div>

              <pre className="bg-[#090C10] p-4 rounded-lg border border-white/[0.07] text-xs font-mono text-[#E6EDF3] overflow-x-auto max-h-96 leading-relaxed select-all">
                {exportTab === 'latex' ? generatedLatex : exportTab === 'bibtex' ? generatedBibtex : generatedCsv}
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
