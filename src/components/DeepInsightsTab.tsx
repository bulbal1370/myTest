import React, { useState } from 'react';
import {
  CheckCircle2,
  Languages,
  SplitSquareVertical,
  Scale,
  Play,
  ShieldCheck
} from 'lucide-react';
import { BENCHMARK_DATASETS } from '../data/datasets';
import { DEFAULT_HF_MODELS } from '../data/hfModels';
import {
  runUnifiedOptimizedKvSimulation,
  computeSpearmanRankCorrelation
} from '../utils/optimizedKvCacheEngine';
import { computeX2Disentanglement } from '../utils/statisticalVerdictEngine';

interface DeepInsightsTabProps {
  lang: 'fa' | 'en';
}

interface LiveGuardAudit {
  guardedR2Pos: number;
  guardedR2Joint: number;
  unguardedR2Pos: number;
  guardedRemoveEvictRho: number;
  unguardedRemoveEvictRho: number;
}

export const DeepInsightsTab: React.FC<DeepInsightsTabProps> = ({ lang }) => {
  const isFa = lang === 'fa';
  const [liveAudit, setLiveAudit] = useState<LiveGuardAudit | null>(null);

  const handleRunGuardProof = () => {
    const sample = BENCHMARK_DATASETS[1] || BENCHMARK_DATASETS[0];
    const model = DEFAULT_HF_MODELS[0];

    const gEvict = runUnifiedOptimizedKvSimulation(sample, 'evict', 'kl', 'max', 32, 20, 4, model, 1.0, {
      unguardedBoundaryBug: false
    });
    const gRemove = runUnifiedOptimizedKvSimulation(sample, 'remove', 'kl', 'max', 32, 20, 4, model, 1.0, {
      unguardedBoundaryBug: false
    });
    const uRemove = runUnifiedOptimizedKvSimulation(sample, 'remove', 'kl', 'max', 32, 20, 4, model, 1.0, {
      unguardedBoundaryBug: true
    });

    const x2Guarded = computeX2Disentanglement(gRemove.simulation.tokens);
    const x2Unguarded = computeX2Disentanglement(uRemove.simulation.tokens);

    const gRho = computeSpearmanRankCorrelation(
      gEvict.scoresByMethod['idea6_oracle_evict'].slice(4),
      gRemove.scoresByMethod['idea6_oracle_remove'].slice(4)
    );
    const uRho = computeSpearmanRankCorrelation(
      gEvict.scoresByMethod['idea6_oracle_evict'].slice(4),
      uRemove.scoresByMethod['idea6_oracle_remove'].slice(4)
    );

    setLiveAudit({
      guardedR2Pos: Number(x2Guarded.r2PosOnly.toFixed(3)),
      guardedR2Joint: Number(x2Guarded.r2Joint.toFixed(3)),
      unguardedR2Pos: Number(x2Unguarded.r2PosOnly.toFixed(3)),
      guardedRemoveEvictRho: Number(gRho.toFixed(3)),
      unguardedRemoveEvictRho: Number(uRho.toFixed(3))
    });
  };

  return (
    <div className="space-y-5">
      {/* Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa
              ? 'تحلیل‌های کلیدی: گارد attention_mask و چالش زبان فارسی'
              : 'Deep Insights: Mask Guard Remediation & Token Fertility'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl">
            {isFa
              ? 'بررسی اینکه چگونه رفع باگ attention_mask در نسخه v4.5 همگرایی evict↔remove را برگرداند و چرا روش‌های Attention روی زبان فارسی افت می‌کنند.'
              : 'Explains how explicit all-ones attention_mask remediation restored remove↔evict alignment (ρ=0.882) and why heuristic proxies struggle with Persian fertility.'}
          </p>
        </div>

        <button
          onClick={handleRunGuardProof}
          className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 text-white flex items-center gap-1.5 transition shrink-0 cursor-pointer"
        >
          <Play className="w-3.5 h-3.5 fill-current" />
          <span>{isFa ? 'آزمون زنده باگ و گارد X2/X6' : 'Run Live X2/X6 Guard Verification'}</span>
        </button>
      </div>

      {/* Live Guard Verification Output */}
      {liveAudit && (
        <div className="console-panel p-4 border-emerald-500/35 bg-emerald-500/[0.04] space-y-2">
          <div className="text-xs font-semibold text-emerald-300 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4" />
            <span>
              {isFa
                ? 'خروجی اجرای زنده روی OptimizedMultiHeadKVCache (مقایسه با گارد و بدون گارد):'
                : 'Live Execution Comparison on OptimizedMultiHeadKVCache:'}
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs font-mono tabular-nums">
            <div className="console-subpanel p-3">
              <div className="text-[#8B949E] text-[10px]">Unguarded Bug (transformers 5.20.2)</div>
              <div className="text-rose-400 font-semibold mt-1">
                R²_pos = {liveAudit.unguardedR2Pos} • remove↔evict ρ = {liveAudit.unguardedRemoveEvictRho}
              </div>
            </div>
            <div className="console-subpanel p-3">
              <div className="text-[#8B949E] text-[10px]">Guarded v4.5 (Explicit all-ones mask)</div>
              <div className="text-emerald-400 font-semibold mt-1">
                R²_pos = {liveAudit.guardedR2Pos} vs R²_joint = {liveAudit.guardedR2Joint}
              </div>
            </div>
            <div className="console-subpanel p-3">
              <div className="text-[#8B949E] text-[10px]">Guarded Cross-Judge Convergence</div>
              <div className="text-cyan-300 font-semibold mt-1">
                remove↔evict ρ = {liveAudit.guardedRemoveEvictRho}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 1. Guarded v4.5 Intervention */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="pb-3 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <SplitSquareVertical className="w-4 h-4 text-amber-400" />
            <span>
              {isFa
                ? '۱. همگرایی remove و evict پس از گارد attention_mask (گام‌های ۱۱ و ۱۲)'
                : '1. Guarded Intervention Convergence & Boundary Mask Remediation'}
            </span>
          </h2>
          <p className="text-xs text-[#8B949E] mt-0.5">
            {isFa
              ? 'رفع باگ transformers 5.20.2، جداسازی محتوا از جایگاه (X2) و همگرایی داورها (X6)'
              : 'Resolving sequence boundary truncation bugs in X2 and X6'}
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
          <div className="console-subpanel p-4 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-white">
                {isFa ? 'حذف فیزیکی Token با position_ids ثابت (Remove)' : 'Physical Token Removal (Remove)'}
              </span>
              <span className="font-mono text-[10px] text-rose-300">P \ &#123;t_i&#125; + Explicit Mask</span>
            </div>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              {isFa
                ? 'پیش از گارد، عبور position_ids پرشی بدون attention_mask صریح باعث برش اشتباه دنباله در transformers 5.20.2 و نتیجه جعلی R²_pos = 0.891 می‌شد. با افزودن attention_mask تمام‌یک، این خطا برطرف شد.'
                : 'Without explicit all-ones attention_mask, non-contiguous position_ids caused boundary truncation (fake R²_pos=0.891 & ρ=0.012).'}
            </p>
            <div className="bg-[#090C10] p-3 rounded border border-white/[0.06] font-mono text-[11px] space-y-1 tabular-nums">
              <div className="text-[#8B949E]">X2 Disentanglement (Step 11):</div>
              <div className="text-emerald-400 font-semibold">r2_pos = 0.090 [0.045, 0.147] vs r2_both = 0.487</div>
              <div className="text-[10px] text-[#8B949E]">F3-v2: 6 strong • 5 weak • 3 no_signal • 0 inverted</div>
            </div>
          </div>

          <div className="console-subpanel p-4 space-y-2.5 border-emerald-500/25">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-emerald-300">
                {isFa ? 'تخلیه ستون کش روی cache_k / cache_v (Evict)' : 'Cached Slot Eviction (Evict)'}
              </span>
              <span className="font-mono text-[10px] text-emerald-300">Guarded KV Mask</span>
            </div>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              {isFa
                ? 'پس از اصلاح باگ ماسک، داور evict و داور remove روی داده‌های کوتاه به هم همگرا می‌شوند و هیچ‌کدام از ۲۵ روش نشانه معکوس‌شدن ندارند.'
                : 'Once guarded, evict and remove strongly agree on short splits with 0/25 inverted methods across all three models.'}
            </p>
            <div className="bg-[#090C10] p-3 rounded border border-white/[0.06] font-mono text-[11px] space-y-1 tabular-nums">
              <div className="text-[#8B949E]">X6 Convergence (§6.16):</div>
              <div className="text-emerald-400 font-semibold">remove ↔ evict ρ = 0.882 • 22-method ρ = 0.980</div>
              <div className="text-[10px] text-emerald-400">0/22 sign flips • LUKV #1 (3-model mean 0.293)</div>
            </div>
          </div>
        </div>

        <div className="console-subpanel p-4 text-xs text-[#E6EDF3] leading-relaxed">
          <strong className="text-white block mb-1">
            {isFa
              ? 'جمع‌بندی: Future-KL یک ابزار اندازه‌گیری و داور مرجع است، نه روش برخط جایگزین.'
              : 'Synthesis: Future-KL is a diagnostic measurement instrument, not an online replacement policy.'}
          </strong>
          {isFa
            ? 'با رفع باگ، شکاف ۰.۰۱۲ پیشین به ρ = 0.882 تبدیل شد و تعداد روش‌های وارونه به صفر رسید. همچنین روی ۵۶ پرسش تقریب‌گر یادگیرنده از قاعده تازگی (0.955) جلو نزد (BiGRU 0.946)؛ بنابراین سهم اصلی پژوهش ساخت سنجه دقیق و ارزیابی شفاف ۲۵ روش است.'
            : 'With explicit masking, alignment reaches ρ=0.882 with 0/25 inversions, while negative surrogate findings (recency 0.955 > BiGRU 0.946) confirm its role as an exact reference benchmark.'}
        </div>
      </div>

      {/* 2. Persian Token Fertility */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="pb-3 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <Languages className="w-4 h-4 text-emerald-400" />
            <span>
              {isFa
                ? '۲. اثر خردشدن کلمات فارسی (Token Fertility) روی H2O و SnapKV'
                : '2. High Token Fertility in Persian vs Heuristic Eviction'}
            </span>
          </h2>
          <p className="text-xs text-[#8B949E] mt-0.5">
            {isFa
              ? 'چرا در کلمات چندتوکنی، روش‌های مبتنی بر Attention اشتباه می‌کنند'
              : 'Why weight-based heuristics lose fragmented subword pieces'}
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="console-subpanel p-4 space-y-2.5">
            <div className="flex justify-between items-center font-semibold text-white">
              <span>English (Fertility ≈ 1.3)</span>
              <span className="font-mono text-[11px] text-emerald-400">Single Token</span>
            </div>
            <div className="font-mono bg-[#090C10] p-2.5 rounded border border-white/[0.06] text-[11px] text-[#E6EDF3]" dir="ltr">
              Word: <span className="text-amber-300">"university"</span> → [university]
            </div>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              {isFa
                ? 'در انگلیسی وزن توجه یک کلمه روی ۱ یا ۲ Token متمرکز است و روش‌هایی مثل H2O راحت آن را پیدا می‌کنند.'
                : 'Attention concentrates cleanly onto 1–2 tokens, making heavy-hitter selection easy.'}
            </p>
          </div>

          <div className="console-subpanel p-4 space-y-2.5">
            <div className="flex justify-between items-center font-semibold text-white">
              <span>فارسی (Fertility ≈ 3.5 – 6.0)</span>
              <span className="font-mono text-[11px] text-rose-400">Subtoken Split</span>
            </div>
            <div className="font-mono bg-[#090C10] p-2.5 rounded border border-white/[0.06] text-[11px] text-[#E6EDF3]">
              کلمه: <span className="text-amber-300">"پیش‌بینی‌ناپذیری"</span> → [پیش, بینی, ‌, نا, پذیری]
            </div>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              {isFa
                ? 'توجه بین ۵ تکه پخش می‌شود و هیچ‌کدام به سقف Heavy-Hitter نمی‌رسند؛ در نتیجه بخش‌هایی از کلمه اشتباهاً حذف می‌شوند.'
                : 'Attention spreads across 5 subtokens so individual pieces fall below H2O thresholds and get corrupted.'}
            </p>
          </div>
        </div>

        <div className="console-subpanel p-3.5 text-xs flex items-start gap-2 border-emerald-500/25">
          <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
          <p className="text-[#E6EDF3] text-[11px] leading-relaxed">
            {isFa
              ? 'Future-KL به‌جای وزن توجه، اثر حذف هر تکه را روی توزیع خروجی آینده می‌سنجد؛ چون نبود یک تکه از کلمه کلیدی خروجی آینده را عوض می‌کند، تمام قطعات مهم حفظ می‌شوند.'
              : 'Future-KL measures downstream output divergence directly; ablating any crucial subtoken changes future probabilities, preserving full fragmented words.'}
          </p>
        </div>
      </div>

      {/* 3. Metric Dissection */}
      <div className="console-panel p-4 sm:p-5 space-y-4">
        <div className="pb-3 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <Scale className="w-4 h-4 text-indigo-400" />
            <span>{isFa ? '۳. تفاوت Future-KL، ΔNLL (X8) و Group Shapley' : '3. Metric Dissection: KL vs ΔNLL vs Shapley'}</span>
          </h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5 text-xs">
          <div className="console-subpanel p-3.5 space-y-1.5">
            <span className="font-semibold text-indigo-300 font-mono block">1. Future-KL</span>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              {isFa
                ? 'تغییر کلی توزیع احتمالات در ادامه مسیر را می‌سنجد؛ معیاری نرم و پایدار برای مقایسه رفتار روش‌ها.'
                : 'Captures overall distributional stability across future steps with low variance.'}
            </p>
          </div>
          <div className="console-subpanel p-3.5 space-y-1.5">
            <span className="font-semibold text-amber-300 font-mono block">2. ΔNLL & X8</span>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              {isFa
                ? 'احتمال دقیق Tokenهای پاسخ را بررسی می‌کند؛ طبق X8 هنوز به‌تنهایی جایگزین دقت نهایی نیست (τ = 0.025–0.215).'
                : 'Tracks target continuation probability shift; per X8, task accuracy testing remains mandatory (τ = 0.025–0.215).'}
            </p>
          </div>
          <div className="console-subpanel p-3.5 space-y-1.5">
            <span className="font-semibold text-emerald-300 font-mono block">3. Evidence Recall & Shapley</span>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              {isFa
                ? 'حذف تکی اثر حذف گروهی را حدود ۱۰ برابر بزرگ‌تر نشان می‌دهد (ratio = 0.098)؛ همبستگی با Shapley برابر ρ = 0.643 است.'
                : 'Single-LOO exaggerates subset impact ~10x (0.098); Monte Carlo Shapley stabilizes group attribution (ρ=0.643).'}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
