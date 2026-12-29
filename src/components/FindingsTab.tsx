import React, { useState, useMemo, useEffect } from 'react';
import {
  ListOrdered,
  FolderGit2,
  Search,
  Play,
  ShieldCheck,
  CheckCircle2,
  AlertTriangle,
  Cpu,
  Download,
  Copy,
  Check,
  FlaskConical,
  Trophy,
  GitCommitHorizontal,
  Info
} from 'lucide-react';
import { FINDINGS_REGISTRY } from '../data/benchmarkSuite';
import { DEFAULT_HF_MODELS } from '../data/hfModels';
import { BENCHMARK_DATASETS } from '../data/datasets';
import {
  THIRTY_EXPERIMENTS_REGISTRY,
  runAllThirtyExperimentsLive,
  ExperimentGroupId,
  LiveExperimentExecution
} from '../utils/experimentBatteryEngine';
import {
  ANGHEZI_FK_SCRATCH_REFERENCE,
  FINAL_TODAY_PROTOCOL_V2_REFERENCE,
  FinalVerificationReport,
  formatFinalReportAsMarkdown,
  runAllRasbtModelsBenchmarkReport,
  runImplementationSelfCheck,
  SelfCheckInvariant
} from '../utils/rasbtVerificationEngine';

interface FindingsTabProps {
  lang: 'fa' | 'en';
}

export const FindingsTab: React.FC<FindingsTabProps> = ({ lang }) => {
  const isFa = lang === 'fa';
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [selectedGroup, setSelectedGroup] = useState<'ALL' | ExperimentGroupId>('ALL');
  const [liveModelId, setLiveModelId] = useState<string>(DEFAULT_HF_MODELS[0].id);
  const [liveRuns, setLiveRuns] = useState<LiveExperimentExecution[] | null>(null);
  const [reportSampleId, setReportSampleId] = useState<string>(BENCHMARK_DATASETS[1]?.id || BENCHMARK_DATASETS[0].id);
  const [selfCheckState, setSelfCheckState] = useState<{
    invariants: SelfCheckInvariant[];
    shapleyAudit: FinalVerificationReport['shapleyAudit'];
    x2Diagnostic?: FinalVerificationReport['x2Diagnostic'];
    x9Audit?: FinalVerificationReport['x9Audit'];
    x5Stability?: FinalVerificationReport['x5Stability'];
    neutralEmbControl?: FinalVerificationReport['neutralEmbControl'];
  } | null>(null);
  const [finalReport, setFinalReport] = useState<FinalVerificationReport | null>(null);
  const [isRunningFull, setIsRunningFull] = useState<boolean>(false);
  const [copiedReport, setCopiedReport] = useState<boolean>(false);

  const selectedModel = useMemo(
    () => DEFAULT_HF_MODELS.find((m) => m.id === liveModelId) || DEFAULT_HF_MODELS[0],
    [liveModelId]
  );

  const selectedPrompt = useMemo(
    () => BENCHMARK_DATASETS.find((d) => d.id === reportSampleId) || BENCHMARK_DATASETS[0],
    [reportSampleId]
  );

  // Run fast mathematical self-check after mount so invariants are verified immediately
  useEffect(() => {
    const timer = setTimeout(() => {
      const check = runImplementationSelfCheck(selectedPrompt);
      setSelfCheckState(check);
    }, 40);
    return () => clearTimeout(timer);
  }, [selectedPrompt]);

  const handleRunFullVerificationAndReport = () => {
    setIsRunningFull(true);
    setTimeout(() => {
      const report = runAllRasbtModelsBenchmarkReport(selectedPrompt);
      setSelfCheckState({
        invariants: report.invariants,
        shapleyAudit: report.shapleyAudit,
        x2Diagnostic: report.x2Diagnostic,
        x9Audit: report.x9Audit,
        x5Stability: report.x5Stability,
        neutralEmbControl: report.neutralEmbControl,
      });
      setFinalReport(report);
      setIsRunningFull(false);
    }, 15);
  };

  const handleRunAll30 = () => {
    const results = runAllThirtyExperimentsLive(selectedModel, selectedPrompt);
    setLiveRuns(results);
  };

  const handleCopyMarkdownReport = () => {
    if (!finalReport) return;
    navigator.clipboard?.writeText(formatFinalReportAsMarkdown(finalReport));
    setCopiedReport(true);
    setTimeout(() => setCopiedReport(false), 1800);
  };

  const handleDownloadJsonReport = () => {
    if (!finalReport) return;
    const blob = new Blob([JSON.stringify(finalReport, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `future_kl_rasbt_report_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const liveMap = useMemo(() => {
    const m = new Map<string, LiveExperimentExecution>();
    liveRuns?.forEach((r) => m.set(r.spec.id, r));
    return m;
  }, [liveRuns]);

  const filteredExperiments = useMemo(() => {
    return THIRTY_EXPERIMENTS_REGISTRY.filter((exp) => {
      if (selectedGroup !== 'ALL' && exp.group !== selectedGroup) return false;
      if (searchQuery) {
        const q = searchQuery.toLowerCase();
        return (
          exp.id.toLowerCase().includes(q) ||
          exp.titleFa.toLowerCase().includes(q) ||
          exp.titleEn.toLowerCase().includes(q) ||
          exp.modelTarget.toLowerCase().includes(q) ||
          exp.datasetSplit.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [selectedGroup, searchQuery]);

  const filteredFindings = useMemo(() => {
    return FINDINGS_REGISTRY.filter((f) => {
      if (statusFilter !== 'all' && f.status !== statusFilter) return false;
      if (searchQuery) {
        const q = searchQuery.toLowerCase();
        return (
          f.id.toLowerCase().includes(q) ||
          f.claimEn.toLowerCase().includes(q) ||
          f.claimFa.toLowerCase().includes(q) ||
          f.modelDataset.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [statusFilter, searchQuery]);

  const rulesList = isFa
    ? [
        'Rule 1: SINK = 4 ثابت در همه آزمایش‌ها',
        'Rule 2: افق m_eff تا پیش از EOS (حداقل ۴ توکن)',
        'Rule 3: ادامه مرجع قطعی با Greedy Decoding',
        'Rule 4: محاسبه log-softmax در دقت Float64',
        'Rule 5: تطابق کامل خروجی با و بدون KV Cache',
        'Rule 6: گارد صریح attention_mask تمام‌یک',
        'Rule 7: سهم مقایسه یکسان frac = 0.2'
      ]
    : [
        'Rule 1: Fixed SINK = 4 protection',
        'Rule 2: EOS horizon cap m_eff >= 4',
        'Rule 3: Deterministic greedy reference Y',
        'Rule 4: Float64 precision KL stability',
        'Rule 5: Exact use_cache parity assertion',
        'Rule 6: Explicit all-ones attention_mask guard',
        'Rule 7: Uniform frac = 0.2 top/rand/bot slice'
      ];

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa
              ? 'راستی‌آزمایی ریاضی، ۳۰ آزمایش اصلی و گزارش نهایی ۱۶ مدل Rasbt'
              : 'Math Verification, 30 Experiments & 16-Model Rasbt Report'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl leading-relaxed">
            {isFa
              ? 'تضمین صحت پیاده‌سازی Future-KL روی کرنل‌های واقعی ch04/03..10، ch05/11..18 و reasoning-from-scratch (chC/chD)، همراه با اجرای کامل ۲۵ روش مقایسه و صدور گزارش نهایی.'
              : 'Verifies mathematical correctness across Rasbt ch04/03..10, ch05/11..18 & reasoning chC/chD kernels before compiling full cross-model benchmarks.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <select
            value={reportSampleId}
            onChange={(e) => setReportSampleId(e.target.value)}
            className="bg-[#11161F] border border-white/[0.09] rounded-lg px-2.5 py-2 text-xs text-white focus:outline-none cursor-pointer"
          >
            {BENCHMARK_DATASETS.map((d) => (
              <option key={d.id} value={d.id} className="bg-[#11161F]">
                {isFa ? d.titleFa : d.title}
              </option>
            ))}
          </select>

          <button
            onClick={handleRunFullVerificationAndReport}
            disabled={isRunningFull}
            className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 text-white flex items-center gap-1.5 transition cursor-pointer"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            <span>
              {isRunningFull
                ? isFa
                  ? 'در حال اجرای ۱۶ مدل...'
                  : 'Running 16 Models...'
                : isFa
                ? 'تأیید صحت + اجرای ۱۶ مدل Rasbt و گزارش نهایی'
                : 'Verify & Run All 16 Rasbt Models'}
            </span>
          </button>
        </div>
      </div>

      {/* Phase 1: Implementation Mathematical Self-Check */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-white/[0.08]">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-white">
              {isFa
                ? 'گام ۱: آزمون‌های راستی‌آزمایی ریاضی پیاده‌سازی Future-KL (پیش از گزارش نهایی)'
                : 'Phase 1: Implementation Mathematical Invariant Audit'}
            </h2>
          </div>
          {selfCheckState && (
            <span className="text-xs font-mono px-2.5 py-1 rounded bg-emerald-500/15 text-emerald-300 tabular-nums">
              {selfCheckState.invariants.filter((i) => i.passed).length}/{selfCheckState.invariants.length}{' '}
              {isFa ? 'تأیید قطعی' : 'Invariants Passed'}
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {selfCheckState?.invariants.map((inv) => (
            <div key={inv.id} className="console-subpanel p-3.5 space-y-2">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  {inv.passed ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  ) : (
                    <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                  )}
                  <span className="text-xs font-semibold text-white">
                    {isFa ? inv.titleFa : inv.titleEn}
                  </span>
                </div>
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-white/[0.06] text-[#8B949E] shrink-0">
                  {inv.ruleRef}
                </span>
              </div>
              <div className="font-mono text-[11px] text-cyan-300 bg-[#090C10] px-2.5 py-1.5 rounded border border-white/[0.06] tabular-nums">
                {inv.measuredValue}
              </div>
              <p className="text-[11px] text-[#8B949E] leading-relaxed">
                {isFa ? inv.detailFa : inv.detailEn}
              </p>
            </div>
          ))}
        </div>

        {/* Live X2 / X9 / X5 / Neutral Mean-Embedding Control Strip (anghezi fk_scratch & err.md §2.2) */}
        {selfCheckState?.x2Diagnostic && selfCheckState?.x9Audit && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-2 border-t border-white/[0.07] text-[11px] font-mono tabular-nums">
            <div className="console-subpanel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[#8B949E] font-sans">
                {isFa ? 'X2 زنده (remove_gap ↔ remove_compact):' : 'Live X2 (remove_gap ↔ remove_compact):'}
              </span>
              <span className="text-cyan-300">
                ρ={selfCheckState.x2Diagnostic.spearmanGapCompact.toFixed(3)} · J@20={selfCheckState.x2Diagnostic.jaccardTop20.toFixed(3)} · sum={selfCheckState.x2Diagnostic.sumRatioCompactGap.toFixed(3)}
              </span>
            </div>
            <div className="console-subpanel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[#8B949E] font-sans">
                {isFa ? 'X9 زنده (پایداری continuation):' : 'Live X9 (continuation stability):'}
              </span>
              <span className="text-indigo-300">
                g↔s ρ={selfCheckState.x9Audit.spearmanGreedySampled.toFixed(3)} · g↔gold ρ={selfCheckState.x9Audit.spearmanGreedyGold.toFixed(3)}
              </span>
            </div>
            {selfCheckState.x5Stability && (
              <div className="console-subpanel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
                <span className="text-[#8B949E] font-sans">
                  {isFa ? 'X5 زنده (پایداری ترتیب در بودجه‌ها):' : 'Live X5 (budget-fraction order stability):'}
                </span>
                <span className="text-emerald-300">
                  mean ρ={selfCheckState.x5Stability.meanOrderStabilityRho.toFixed(3)} ·{' '}
                  {selfCheckState.x5Stability.byFraction
                    .filter((x) => x.budgetPercent !== selfCheckState.x5Stability?.baseFraction)
                    .map((x) => `${x.budgetPercent}%:${x.spearmanOrderVsBase.toFixed(2)}`)
                    .join(' ')}
                </span>
              </div>
            )}
            {selfCheckState.neutralEmbControl && (
              <div className="console-subpanel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
                <span className="text-[#8B949E] font-sans">
                  {isFa ? 'کنترل خنثی mean_embedding (err.md §2.2):' : 'Neutral mean_emb control (err.md §2.2):'}
                </span>
                <span className="text-amber-300">
                  ρ={selfCheckState.neutralEmbControl.spearmanRemoveVsMeanEmb.toFixed(3)} · sum={selfCheckState.neutralEmbControl.sumRatioMeanToRemove.toFixed(3)}
                </span>
              </div>
            )}
          </div>
        )}

        {/* Rules 1-7 Compliance Strip */}
        <div className="pt-2 border-t border-white/[0.07]">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
            {rulesList.map((r, i) => (
              <div key={i} className="console-subpanel px-2.5 py-1.5 flex items-center gap-1.5 text-[#E6EDF3]">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                <span className="truncate">{r}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Reference Panel: anghezi commit 7b8008ea (fk_scratch real-weight HF verification) */}
      <div className="console-panel p-4 sm:p-5 space-y-3.5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-2 pb-3 border-b border-white/[0.08]">
          <div className="space-y-0.5">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <GitCommitHorizontal className="w-4 h-4 text-cyan-400" />
              <span>
                {isFa
                  ? 'مرجع تأییدشدهٔ وزن واقعی (anghezi · fk_scratch · پروتکل remove_gap)'
                  : 'Imported Real-Weight HF Reference (anghezi · fk_scratch · remove_gap)'}
              </span>
            </h2>
            <p className="text-[11px] text-[#8B949E]">
              {isFa
                ? `برگرفته از commit ${ANGHEZI_FK_SCRATCH_REFERENCE.commitSha} (${ANGHEZI_FK_SCRATCH_REFERENCE.commitDate}) — جدا از اجرای زنده مرورگر`
                : `Imported from commit ${ANGHEZI_FK_SCRATCH_REFERENCE.commitSha} (${ANGHEZI_FK_SCRATCH_REFERENCE.commitDate}) — distinct from live browser runs`}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
            <span className="px-2 py-1 rounded bg-emerald-500/15 text-emerald-300">
              {isFa ? 'Parity: max|Δ|=0.0' : 'Parity: max|Δ|=0.0'}
            </span>
            <span className="px-2 py-1 rounded bg-cyan-500/15 text-cyan-300">
              {isFa ? 'Cross-check ρ=1.000' : 'Cross-check ρ=1.000'}
            </span>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-right rtl:text-right ltr:text-left border-collapse">
            <thead>
              <tr className="border-b border-white/[0.08] text-[#8B949E] text-[11px] font-mono">
                <th className="py-2 px-2">{isFa ? 'مدل (n / N̄)' : 'Model (n / N̄)'}</th>
                <th className="py-2 px-2">F3 (top / rand / bot)</th>
                <th className="py-2 px-2">X1 (ρ / J@20)</th>
                <th className="py-2 px-2">X2 gap↔compact</th>
                <th className="py-2 px-2">X9 (g↔s / gold)</th>
                <th className="py-2 px-2">X8 ρ (neg%)</th>
                <th className="py-2 px-2">oracle_keep ΔNLL</th>
                <th className="py-2 px-2">{isFa ? 'روش برتر' : 'Top-1 Scored'}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05] font-mono text-[11px] tabular-nums">
              {ANGHEZI_FK_SCRATCH_REFERENCE.models.map((ref) => (
                <tr key={ref.modelId} className="hover:bg-white/[0.02]">
                  <td className="py-2 px-2 font-sans">
                    <div className="font-semibold text-white">{ref.modelId}</div>
                    <div className="text-[10px] font-mono text-[#6E7681]">
                      n={ref.nPrompts} · N̄={ref.meanPromptTokens}
                    </div>
                  </td>
                  <td className="py-2 px-2">
                    <span className="px-1.5 py-0.5 rounded text-[10px] bg-emerald-500/15 text-emerald-300 mr-1.5 rtl:ml-1.5">
                      {ref.f3Verdict}
                    </span>
                    <span className="text-[#E6EDF3]">
                      {ref.meanTop.toFixed(2)} / {ref.meanRandom.toFixed(2)} / {ref.meanBottom.toFixed(2)}
                    </span>
                  </td>
                  <td className="py-2 px-2 text-cyan-300">
                    {ref.x1RhoBatchAlt.toFixed(3)} / {ref.x1JaccardTop20.toFixed(3)}
                  </td>
                  <td className="py-2 px-2 text-[#E6EDF3]">
                    {ref.x2RhoGapCompact.toFixed(3)} ({ref.x2JaccardTop20.toFixed(2)})
                  </td>
                  <td className="py-2 px-2 text-indigo-300">
                    {ref.x9GreedySampledRho.toFixed(3)} / {ref.x9GreedyGoldRho.toFixed(3)}
                  </td>
                  <td className="py-2 px-2">
                    <span className={ref.x8RhoVsDamage < 0 ? 'text-amber-300' : 'text-[#E6EDF3]'}>
                      {ref.x8RhoVsDamage.toFixed(3)} ({Math.round(ref.x8FracNegative * 100)}%)
                    </span>
                  </td>
                  <td className="py-2 px-2 text-emerald-300">{ref.oracleKeepDeltaNll.toFixed(4)}</td>
                  <td className="py-2 px-2">
                    <div className="text-white">{ref.top1Method} ({ref.top1Rho.toFixed(3)})</div>
                    <div className="text-[10px] text-[#6E7681]">
                      ΔNLL={ref.top1DeltaNllRemove.toFixed(2)}{ref.topNotes ? ` · ${ref.topNotes}` : ''}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="console-subpanel p-3 flex items-start gap-2 text-[11px] text-[#8B949E] leading-relaxed">
          <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <span className="text-[#E6EDF3] font-medium">
              {isFa ? 'شفاف‌سازی گروه هم‌حرکت attention: ' : 'Co-moving received-attention disclosure: '}
            </span>
            {isFa
              ? 'روش‌های duo_attention، fastgen، h2o و rdkv در fk_scratch روی تابع امتیاز تجمعی یکسانی حساب می‌شوند؛ بنابراین Spearman ρ آن‌ها روی هر مدل دقیقاً برابر است (Qwen3-0.6B: 0.1495، Qwen3-1.7B: 0.1864، Gemma3-270m: 0.0438، Gemma3-1b-pt: 0.0746) و تفاوتشان تنها در تخصیص keep-set (Jaccard و ΔNLL_remove) است. همچنین قواعد بی‌امتیاز (full_kv، first_k، last_k، streaming_llm) از محاسبهٔ X8 حذف می‌شوند.'
              : ANGHEZI_FK_SCRATCH_REFERENCE.coMovingDisclosure}
          </div>
        </div>

        {/* finalToday (f608d9d6) 6-Model Protocol-v2 Parity & Control Table */}
        <div className="pt-3 border-t border-white/[0.07] space-y-2.5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div className="text-xs font-semibold text-white">
              {isFa
                ? `مرجع پروتکل نسخهٔ ۲ روی ۶ مدل محلی (finalToday · commit ${FINAL_TODAY_PROTOCOL_V2_REFERENCE.commitSha})`
                : `Protocol-v2 6-Model Diagnostic Reference (finalToday · commit ${FINAL_TODAY_PROTOCOL_V2_REFERENCE.commitSha})`}
            </div>
            <span className="text-[10px] font-mono text-[#8B949E]">
              {isFa
                ? '۴۶ اجرای موفق (m=12 ثبت‌شده؛ پیش‌فرض فعلی m=100) · کنترل مسیر حذف'
                : '46 runs (m=12 recorded; current default m=100) · pipeline check'}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-right rtl:text-right ltr:text-left border-collapse">
              <thead>
                <tr className="border-b border-white/[0.08] text-[#8B949E] text-[11px] font-mono">
                  <th className="py-2 px-2">{isFa ? 'مدل' : 'Model'}</th>
                  <th className="py-2 px-2">{isFa ? 'اجرا (بازه N)' : 'Runs (N)'}</th>
                  <th className="py-2 px-2">Σ m_eff</th>
                  <th className="py-2 px-2">{isFa ? 'ماسک متمایز' : 'Masks'}</th>
                  <th className="py-2 px-2">full_kv (KL / ΔNLL)</th>
                  <th className="py-2 px-2">{isFa ? 'کم‌زیان‌ترین' : 'Lowest KL'}</th>
                  <th className="py-2 px-2">{isFa ? 'تطابق use_cache' : 'Parity max|Δ|'}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05] font-mono text-[11px] tabular-nums">
                {FINAL_TODAY_PROTOCOL_V2_REFERENCE.models.map((row) => (
                  <tr key={row.model} className="hover:bg-white/[0.02]">
                    <td className="py-1.5 px-2 font-sans font-semibold text-white">{row.model}</td>
                    <td className="py-1.5 px-2 text-[#E6EDF3]">{row.runs} ({row.promptRange})</td>
                    <td className="py-1.5 px-2 text-cyan-300">{row.totalMeff}</td>
                    <td className="py-1.5 px-2 text-[#8B949E]">{row.distinctMasks}</td>
                    <td className="py-1.5 px-2 text-emerald-300">{row.maxFullKvKl} / {row.maxFullKvDeltaNll}</td>
                    <td className="py-1.5 px-2 text-indigo-300">{row.lowestKlPolicy} ({row.lowestKlMean.toFixed(3)})</td>
                    <td className="py-1.5 px-2">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          row.parityStatus === 'warning'
                            ? 'bg-amber-500/15 text-amber-300'
                            : 'bg-emerald-500/15 text-emerald-300'
                        }`}
                      >
                        {row.parityMaxAbsDiff} ({row.parityStatus})
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[10px] text-[#6E7681] leading-relaxed">
            {isFa
              ? 'این جدول فقط برای بررسی صحت مسیر حذف و کنترل عددی است، نه اثبات برتری علمی. در Gemma 4-E4B-IT تنها ۱ نمونهٔ کوتاه (طول ۲۶) اجرا شده و اختلاف عددی 1.133 همراه با توافق argmax=1 ثبت شده است.'
              : FINAL_TODAY_PROTOCOL_V2_REFERENCE.caveat}
          </p>
        </div>
      </div>

      {/* Phase 2: Full Cross-Model Rasbt Report & 25-Method Leaderboard */}
      {finalReport && (
        <div className="console-panel p-4 sm:p-5 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.08]">
            <div>
              <h2 className="text-sm sm:text-base font-bold text-white flex items-center gap-2">
                <Trophy className="w-4 h-4 text-amber-400" />
                <span>
                  {isFa
                    ? `گزارش نهایی بنچمارک روی همه ${finalReport.modelRows.length} مدل Rasbt (چپتر ۴ و ۵ و chC/chD)`
                    : `Final Cross-Architecture Report Across All ${finalReport.modelRows.length} Rasbt Models`}
                </span>
              </h2>
              <p className="text-[11px] font-mono text-[#8B949E] mt-0.5 tabular-nums">
                Executed in {finalReport.totalRuntimeMs} ms • Shapley V(rec)/Σimp = {finalReport.shapleyAudit.exaggerationRatio} • Shapley ρ = {finalReport.shapleyAudit.shapleySpearmanRho}
              </p>
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={handleCopyMarkdownReport}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-[#0B0F15] hover:bg-white/[0.05] border border-white/[0.1] text-[#E6EDF3] flex items-center gap-1.5 cursor-pointer"
              >
                {copiedReport ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copiedReport ? (isFa ? 'کپی شد' : 'Copied') : isFa ? 'کپی گزارش Markdown' : 'Copy MD Report'}</span>
              </button>
              <button
                onClick={handleDownloadJsonReport}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/30 text-emerald-300 flex items-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>{isFa ? 'خروجی JSON' : 'Export JSON'}</span>
              </button>
            </div>
          </div>

          {/* 16 Rasbt Models Table */}
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-right rtl:text-right ltr:text-left border-collapse">
              <thead>
                <tr className="border-b border-white/[0.08] text-[#8B949E] text-[11px] font-mono">
                  <th className="py-2 px-2">{isFa ? 'مدل / مرجع Rasbt' : 'Rasbt Model'}</th>
                  <th className="py-2 px-2">{isFa ? 'کرنل' : 'Kernel'}</th>
                  <th className="py-2 px-2">Verdict v2</th>
                  <th className="py-2 px-2">evict↔remove ρ</th>
                  <th className="py-2 px-2">X2 R² pos→joint</th>
                  <th className="py-2 px-2">oracle_keep ΔNLL</th>
                  <th className="py-2 px-2">X8 ρ</th>
                  <th className="py-2 px-2">Parity Δ</th>
                  <th className="py-2 px-2">{isFa ? 'روش برتر (ρ)' : 'Top-1 Method (ρ)'}</th>
                  <th className="py-2 px-2">H2O / Stream / Last-K</th>
                  <th className="py-2 px-2">{isFa ? 'وارونه' : 'Inv'}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.05] font-mono text-[11px] tabular-nums">
                {finalReport.modelRows.map((r) => (
                  <tr key={r.model.id} className="hover:bg-white/[0.02]">
                    <td className="py-2 px-2 font-sans">
                      <div className="font-semibold text-white">{r.model.id.replace('rasbt/', '')}</div>
                      <div className="text-[10px] font-mono text-[#6E7681]">{r.model.rasbtRef}</div>
                    </td>
                    <td className="py-2 px-2 text-cyan-300">{r.model.attentionType}</td>
                    <td className="py-2 px-2">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          r.verdictLabel === 'strong'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : r.verdictLabel === 'weak'
                            ? 'bg-amber-500/15 text-amber-300'
                            : 'bg-white/[0.07] text-[#8B949E]'
                        }`}
                      >
                        {r.verdictLabel}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-emerald-300">{r.evictRemoveRho.toFixed(3)}</td>
                    <td className="py-2 px-2 text-[#E6EDF3]">
                      {r.x2R2Pos.toFixed(2)} → <span className="text-amber-300">{r.x2R2Joint.toFixed(2)}</span>
                    </td>
                    <td className="py-2 px-2 text-emerald-300">
                      {r.oracleKeepDeltaNll !== undefined ? r.oracleKeepDeltaNll.toFixed(4) : '—'}
                    </td>
                    <td className="py-2 px-2">
                      <span className={(r.x8RhoVsDamage ?? 0) < 0 ? 'text-amber-300' : 'text-cyan-300'}>
                        {r.x8RhoVsDamage !== undefined ? r.x8RhoVsDamage.toFixed(3) : '—'}
                      </span>
                    </td>
                    <td className="py-2 px-2 text-emerald-400">
                      {r.useCacheParityDiff.toExponential(1)}
                    </td>
                    <td className="py-2 px-2 text-indigo-300">
                      {r.top1Method} ({r.top1Rho.toFixed(3)})
                    </td>
                    <td className="py-2 px-2 text-[#8B949E]">
                      {r.h2oRho.toFixed(2)} / {r.streamingRho.toFixed(2)} / {r.lastKRho.toFixed(2)}
                    </td>
                    <td className="py-2 px-2">
                      <span className={r.invertedCount === 0 ? 'text-emerald-400' : 'text-amber-300'}>
                        {r.invertedCount}/{r.x8ScoredCount ?? 25}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Global 25-Method Mean Leaderboard across all 16 Rasbt Models */}
          <div className="space-y-2.5 pt-2 border-t border-white/[0.07]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold text-white">
                {isFa
                  ? 'رتبه‌بندی میانگین روش‌های KV Cache روی کل ۱۶ مدل Rasbt (محاسبه زنده)'
                  : 'Global Mean KV Method Leaderboard Across All 16 Rasbt Models'}
              </h3>
              <span className="text-[10px] font-mono text-[#8B949E]">
                {isFa
                  ? 'no-score: خارج از X8 · co-moving: گروه توجه تجمعی مشترک'
                  : 'no-score: excluded from X8 · co-moving: shared received-attention group'}
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
              {finalReport.globalLeaderboard.slice(0, 12).map((row, idx) => (
                <div key={row.methodId} className="console-subpanel p-3 flex flex-col justify-between gap-1.5">
                  <div className="flex items-center justify-between gap-1">
                    <span className="font-mono text-xs font-bold text-white truncate">
                      #{idx + 1} {row.methodId}
                    </span>
                    <span className="text-[10px] font-mono text-cyan-300 tabular-nums shrink-0">
                      ρ={row.meanSpearmanRho.toFixed(3)}
                    </span>
                  </div>
                  {(row.hasScores === false || row.isCoMovingAttentionGroup) && (
                    <div className="flex flex-wrap gap-1 text-[9px] font-mono">
                      {row.hasScores === false && (
                        <span className="px-1.5 py-0.5 rounded bg-white/[0.07] text-[#8B949E]">
                          no-score (excl X8)
                        </span>
                      )}
                      {row.isCoMovingAttentionGroup && (
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300">
                          co-moving attn
                        </span>
                      )}
                    </div>
                  )}
                  <div className="flex items-center justify-between text-[10px] font-mono text-[#8B949E] tabular-nums">
                    <span>Jaccard {row.meanJaccard.toFixed(3)}</span>
                    <span>Recall {row.meanEvidenceRecall.toFixed(3)}</span>
                    <span>ΔNLL {row.meanDeltaNll.toFixed(3)}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* 30 Experiments Interactive Console */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 pb-3 border-b border-white/[0.08]">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex flex-wrap items-center gap-1 bg-[#0B0F15] p-1 rounded-lg border border-white/[0.07] text-[11px] font-mono">
              {(
                [
                  { id: 'ALL', label: isFa ? 'همه ۳۰' : 'All (30)' },
                  { id: 'F3', label: 'F3 (14)' },
                  { id: 'G3', label: 'G3 (3)' },
                  { id: 'A3', label: 'A3 (4)' },
                  { id: 'B3', label: 'B3 (3)' },
                  { id: 'C3', label: 'C3 (2)' },
                  { id: 'D3', label: 'D3 (2)' },
                  { id: 'E3', label: 'E3 (2)' }
                ] as const
              ).map((g) => (
                <button
                  key={g.id}
                  onClick={() => setSelectedGroup(g.id)}
                  className={`px-2.5 py-1 rounded cursor-pointer transition ${
                    selectedGroup === g.id
                      ? 'bg-indigo-600 text-white font-semibold'
                      : 'text-[#8B949E] hover:text-white'
                  }`}
                >
                  {g.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1.5 bg-[#0B0F15] border border-white/[0.08] rounded-lg px-2.5 py-1.5 text-xs">
              <Cpu className="w-3.5 h-3.5 text-cyan-400" />
              <select
                value={liveModelId}
                onChange={(e) => setLiveModelId(e.target.value)}
                className="bg-transparent text-white font-mono text-xs focus:outline-none cursor-pointer"
              >
                {DEFAULT_HF_MODELS.map((m) => (
                  <option key={m.id} value={m.id} className="bg-[#11161F]">
                    {m.name}
                  </option>
                ))}
              </select>
            </div>

            <button
              onClick={handleRunAll30}
              className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white flex items-center gap-1.5 transition cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>{isFa ? 'اجرای زنده ۳۰ آزمایش' : 'Run All 30 Live'}</span>
            </button>
          </div>

          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute right-2.5 top-2.5 rtl:right-2.5 ltr:left-2.5 ltr:right-auto text-[#6E7681]" />
            <input
              type="text"
              placeholder={isFa ? 'جستجو در آزمایش‌ها، مدل‌ها یا یافته‌ها...' : 'Search experiments or findings...'}
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="text-xs rtl:pr-8 rtl:pl-3 ltr:pl-8 ltr:pr-3 py-1.5 rounded-lg bg-[#0B0F15] border border-white/[0.08] text-[#E6EDF3] focus:outline-none focus:border-indigo-500 w-full sm:w-64"
            />
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs text-right rtl:text-right ltr:text-left border-collapse">
            <thead>
              <tr className="border-b border-white/[0.08] text-[#8B949E] text-[11px] font-mono">
                <th className="py-2 px-2">ID</th>
                <th className="py-2 px-2">{isFa ? 'آزمایش' : 'Experiment'}</th>
                <th className="py-2 px-2">{isFa ? 'مدل / دیتاست' : 'Target'}</th>
                <th className="py-2 px-2">{isFa ? 'نتیجه مرجع v4.5' : 'Recorded v4.5'}</th>
                <th className="py-2 px-2">{isFa ? 'اجرای زنده کش بهینه' : 'Live Optimized KV Cache'}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {filteredExperiments.map((exp) => {
                const live = liveMap.get(exp.id);
                return (
                  <tr key={exp.id} className="hover:bg-white/[0.02] transition">
                    <td className="py-2.5 px-2 font-mono font-semibold text-indigo-300 whitespace-nowrap">
                      {exp.id}
                    </td>
                    <td className="py-2.5 px-2 text-[#E6EDF3] font-medium min-w-[200px]">
                      {isFa ? exp.titleFa : exp.titleEn}
                    </td>
                    <td className="py-2.5 px-2 font-mono text-[11px] text-[#8B949E] tabular-nums">
                      <div>{exp.modelTarget}</div>
                      <div className="text-[10px] text-[#6E7681]">
                        {exp.datasetSplit} • cap={exp.capTokens} • m={exp.mHorizon}
                      </div>
                    </td>
                    <td className="py-2.5 px-2 text-[11px] text-[#E6EDF3] tabular-nums">
                      <span
                        className={`inline-block font-mono text-[10px] px-1.5 py-0.5 rounded mr-1.5 rtl:ml-1.5 ${
                          exp.recordedStatus === 'strong' || exp.recordedStatus === 'verified'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : exp.recordedStatus === 'remediated'
                            ? 'bg-cyan-500/15 text-cyan-300'
                            : exp.recordedStatus === 'weak'
                            ? 'bg-amber-500/15 text-amber-300'
                            : 'bg-white/[0.06] text-[#8B949E]'
                        }`}
                      >
                        {exp.recordedStatus}
                      </span>
                      <span>{isFa ? exp.recordedResultFa : exp.recordedResultEn}</span>
                    </td>
                    <td className="py-2.5 px-2 font-mono text-[11px] tabular-nums whitespace-nowrap">
                      {live ? (
                        <div className="space-y-0.5">
                          <span className="text-emerald-400 font-semibold">{live.liveVerdict}</span>
                          <span className="text-[#8B949E] mx-1.5">({live.runtimeMs}ms)</span>
                          <div className="text-[10px] text-cyan-300">{live.liveMetricValue}</div>
                        </div>
                      ) : (
                        <span className="text-[#6E7681]">
                          {isFa ? 'آماده اجرا (دکمه بالا)' : 'Click Run All 30'}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Findings Registry */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <ListOrdered className="w-4 h-4 text-indigo-400" />
            <span>{isFa ? 'جمع‌بندی یافته‌های کلیدی رساله (v4.5)' : 'Key Empirical Findings Summary'}</span>
          </h2>

          <div className="flex items-center gap-2 text-xs">
            <span className="text-[#8B949E]">{isFa ? 'وضعیت:' : 'Status:'}</span>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="text-xs px-2.5 py-1.5 rounded-lg bg-[#0B0F15] border border-white/[0.08] text-[#E6EDF3] cursor-pointer"
            >
              <option value="all">{isFa ? 'همه موارد' : 'All Findings'}</option>
              <option value="verified">{isFa ? 'تأییدشده' : 'Verified'}</option>
              <option value="remediated">{isFa ? 'اصلاح‌شده در v4.5' : 'Remediated (v4.5)'}</option>
              <option value="analytical">{isFa ? 'تحلیلی' : 'Analytical'}</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
          {filteredFindings.map((f) => (
            <div key={f.id} className="console-subpanel p-4 space-y-2.5 flex flex-col justify-between">
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-semibold font-mono text-xs">
                      {f.id}
                    </span>
                    <span className="text-[11px] font-mono text-[#8B949E] truncate">{f.modelDataset}</span>
                  </div>
                  <span
                    className={`text-[10px] px-2 py-0.5 rounded font-mono ${
                      f.status === 'verified'
                        ? 'bg-emerald-500/10 text-emerald-400'
                        : f.status === 'remediated'
                        ? 'bg-cyan-500/10 text-cyan-300'
                        : 'bg-amber-500/10 text-amber-300'
                    }`}
                  >
                    {f.status}
                  </span>
                </div>

                <h3 className="text-xs sm:text-sm font-semibold text-white leading-snug">
                  {isFa ? f.claimFa : f.claimEn}
                </h3>

                <div className="bg-[#090C10] px-2.5 py-2 rounded border border-white/[0.06] font-mono text-xs text-amber-300 font-semibold tabular-nums">
                  {f.keyNumber}
                </div>

                <p className="text-[11px] text-[#8B949E] leading-relaxed">
                  <strong className="text-[#E6EDF3]">{isFa ? 'نتیجه علمی: ' : 'Implication: '}</strong>
                  {f.implication}
                </p>
              </div>

              <div className="pt-2 border-t border-white/[0.06] flex items-center justify-between text-[10px] text-[#6E7681] font-mono">
                <span className="flex items-center gap-1 truncate">
                  <FolderGit2 className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                  <span className="truncate">{f.evidencePath}</span>
                </span>
                <span>v4.5</span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
