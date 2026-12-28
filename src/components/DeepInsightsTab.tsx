import React from 'react';
import { 
  BrainCircuit, 
  ArrowRightLeft, 
  AlertTriangle, 
  CheckCircle2, 
  HelpCircle, 
  Sparkles, 
  Languages, 
  SplitSquareVertical,
  Scale,
  Binary
} from 'lucide-react';

interface DeepInsightsTabProps {
  lang: 'fa' | 'en';
}

export const DeepInsightsTab: React.FC<DeepInsightsTabProps> = ({ lang }) => {
  const isFa = lang === 'fa';

  return (
    <div className="space-y-6">
      {/* Top Banner */}
      <div className="bg-gradient-to-r from-slate-900 via-indigo-950/50 to-slate-900 border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div className="space-y-1.5">
          <div className="flex items-center gap-2">
            <BrainCircuit className="w-5 h-5 text-indigo-400" />
            <h2 className="text-base sm:text-lg font-bold text-white">
              {isFa 
                ? 'تحلیل‌های عمیق روش‌شناختی: بازبینی گارد v4.5 و چالش زبان فارسی' 
                : 'Methodological Insights: Guarded v4.5 Remediation & Cross-Lingual Fertility'}
            </h2>
          </div>
          <p className="text-xs sm:text-sm text-slate-300 leading-relaxed max-w-4xl">
            {isFa
              ? 'این بخش دو محور کلیدی رساله را تشریح می‌کند: (۱) چگونه رفع باگ attention_mask در نسخه v4.5 گسست ظاهری ۰.۰۱۲ میان remove و evict را به همگرایی ρ = ۰.۸۸۲ (۰.۹۸۰ در ۲۲ روش) تبدیل و تسلط محتوا در X2 را اثبات کرد؛ و (۲) چرا روش‌های مبتنی بر توجه روی زبان فارسی دچار افت می‌شوند.'
              : 'Theoretical foundations covering (1) how explicit all-ones attention_mask remediation in v4.5 resolved the pre-guard 0.012 artifact into remove↔evict convergence (ρ = 0.882, 22-method ρ = 0.980) and X2 content_matters, and (2) why attention proxies fail on high-fertility languages like Persian.'}
          </p>
        </div>
      </div>

      {/* Insight 1: Guarded v4.5 Intervention & Mask Remediation */}
      <div className="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 space-y-4 shadow-sm">
        <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
          <SplitSquareVertical className="w-5 h-5 text-amber-400" />
          <div>
            <h3 className="text-sm sm:text-base font-bold text-slate-100">
              {isFa 
                ? '۱. همگرایی مداخله پس از گارد attention_mask (نسخه v4.5 — گام‌های ۱۱ و ۱۲)' 
                : '1. Guarded Intervention Convergence & Boundary Mask Remediation (v4.5)'}
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              {isFa ? 'اصلاح باگ transformers 5.20.2: تفکیک X2 (content_matters) و همبستگی X6' : 'Resolving transformers 5.20.2 boundary truncation: X2 & X6'}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
          {/* Card A: Remove scheme */}
          <div className="bg-slate-950 border border-slate-800 p-4 rounded-xl space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-bold text-slate-200 flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-rose-500"></span>
                مداخله حذف توکن با شناسه جایگاه پرشی (Remove)
              </span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-rose-500/10 text-rose-300 border border-rose-500/30">
                P \ &#123;t_i&#125; + Explicit Mask
              </span>
            </div>

            <p className="text-slate-400 leading-relaxed text-[11px]">
              {isFa
                ? 'پیش از گارد، عبور position_ids پرشی بدون attention_mask سراسری یک (در transformers 5.20.2) باعث برش کاذب دنباله و تولید غلبه جعلی جایگاه (R²=0.891) و گسست ρ=0.012 می‌شد. با افزودن attention_mask صریح تمام‌یک، این خطای مهندسی برطرف شد.'
                : 'Pre-guard jumped position_ids without explicit all-ones attention_mask caused sequence boundary bugs (bogus R²_pos=0.891 & ρ=0.012). Explicit all-ones masking eliminated this artifact.'}
            </p>

            <div className="bg-slate-900 p-3 rounded-lg border border-slate-800/80 space-y-1 font-mono text-[11px]">
              <div className="text-slate-400">نتیجه X2 پس از گارد (Step 11):</div>
              <div className="text-emerald-400 font-bold">r2_pos = 0.090 [0.045, 0.147] vs r2_both = 0.487</div>
              <div className="text-[10px] text-slate-400">status: content_matters • آزمون F3-v2: ۶ قوی، ۵ ضعیف، ۳ بی‌اثر، ۰ واژگونی</div>
            </div>
          </div>

          {/* Card B: Evict scheme */}
          <div className="bg-slate-950 border border-emerald-900/30 p-4 rounded-xl space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-bold text-emerald-300 flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-400"></span>
                مداخله تخلیه کش KV روی بافرهای cache_k/cache_v (Evict)
              </span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
                Guarded KV Mask
              </span>
            </div>

            <p className="text-slate-400 leading-relaxed text-[11px]">
              {isFa
                ? 'پس از اصلاح باگ ماسک، داور evict (حذف ستون KV پس از پیش‌تکمیل) و داور remove روی داده‌های کوتاه با هم همگرا می‌شوند و هیچ‌یک از ۲۵ روش علامت وارونه نشان نمی‌دهند.'
                : 'Once guarded, evict and remove judges strongly converge on short splits with 0/25 inverted methods across all three evaluated models.'}
            </p>

            <div className="bg-slate-900 p-3 rounded-lg border border-slate-800/80 space-y-1 font-mono text-[11px]">
              <div className="text-slate-400">نتیجه همسویی داورها (X6 & §6.16):</div>
              <div className="text-emerald-400 font-bold">remove ↔ evict ρ = 0.882 • ۲۲ روش: ρ = 0.980 (τ = 0.911)</div>
              <div className="text-[10px] text-emerald-400">۰/۲۲ تغییر علامت • ۲۴/۲۴ آزمون زوجی حفظ‌شده • صدرنشین سه‌مدله: LUKV (۰.۲۹۳)</div>
            </div>
          </div>
        </div>

        {/* The Fundamental Conclusion Box */}
        <div className="bg-indigo-950/30 border border-indigo-500/40 p-4 rounded-xl space-y-2 text-xs">
          <div className="flex items-center gap-2 font-bold text-indigo-300">
            <Sparkles className="w-4 h-4 text-amber-400" />
            <span>{isFa ? 'جمع‌بندی روش‌شناختی نسخه v4.5 (Measurement Instrument):' : 'Guarded v4.5 Synthesis (Measurement Instrument):'}</span>
          </div>
          <p className="text-slate-300 leading-relaxed text-xs">
            {isFa ? (
              <>
                <strong className="text-white">«داور Future-KL یک ابزار اندازه‌گیری و توصیف رفتار روش‌هاست، نه جایگزین رقیب برای اجرای برخط.»</strong>
                <br />
                با گارد کامل، شکاف مصنوعی ۰.۰۱۲ پیشین به{' '}
                <span className="font-mono text-emerald-400 mx-1">ρ = 0.882</span>
                {' '}ارتقا یافت و تعداد روش‌های وارونه از ۷ به{' '}
                <span className="font-mono text-amber-400 mx-1">۰ از ۲۵</span>
                {' '}کاهش یافت. همچنین به‌دلیل نتیجه منفی تقریب‌گر یادگیرنده روی ۵۶ پرسش (تازگی ۰.۹۵۵ در برابر BiGRU ۰.۹۴۶)، ارزش علمی رساله در دقیق‌سازی معیار مرجع و ممیزی شفاف هر ۲۵ روش تثبیت شد.
              </>
            ) : (
              'With guarded attention_mask, remove↔evict converges at ρ = 0.882 (22-method ρ = 0.980) and 0/25 methods invert. Combined with the surrogate negative finding (recency 0.955 > BiGRU 0.946), Future-KL is positioned rigorously as a measurement & behavioral characterization instrument.'
            )}
          </p>
        </div>
      </div>

      {/* Insight 2: Cross-Lingual & Persian Token Fertility */}
      <div className="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 space-y-4 shadow-sm">
        <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
          <Languages className="w-5 h-5 text-emerald-400" />
          <div>
            <h3 className="text-sm sm:text-base font-bold text-slate-100">
              {isFa 
                ? '۲. معمای زبان فارسی: چرا H2O و SnapKV در زبان‌های پربار (High-Fertility) می‌شکنند؟' 
                : '2. The Multilingual Token Fertility Dilemma'}
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              {isFa ? 'چرا توجه در زبان‌های غیرلاتین پراکنده می‌شود و چگونه Future-KL آن را حل می‌کند؟' : 'Why heuristic attention methods fail on subtoken-fragmented languages'}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-3">
            <div className="flex items-center justify-between text-slate-300 font-semibold">
              <span>انگلیسی (Fertility ≈ 1.3)</span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400">توکن‌های یکپارچه</span>
            </div>
            <div className="font-mono bg-slate-900 p-2.5 rounded border border-slate-800 text-[11px] text-slate-300">
              Word: <span className="text-amber-400">"university"</span> → 1 token: <span className="text-emerald-400">[university]</span>
            </div>
            <p className="text-slate-400 text-[11px] leading-relaxed">
              در انگلیسی، مفهوم کلمه در یک یا دو توکن متمرکز است. روش‌های هیوریستیک مثل H2O به راحتی وزن بالای توجه این یک توکن را شناسایی می‌کنند و آن را نگه می‌دارند.
            </p>
          </div>

          <div className="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-3">
            <div className="flex items-center justify-between text-slate-300 font-semibold">
              <span>فارسی (Fertility ≈ 3.5 - 6.0)</span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-rose-500/10 text-rose-400">خردشدن به بایت‌توکن</span>
            </div>
            <div className="font-mono bg-slate-900 p-2.5 rounded border border-slate-800 text-[11px] text-slate-300">
              کلمه: <span className="text-amber-400">"پیش‌بینی‌ناپذیری"</span> → ۵ توکن: <span className="text-rose-400">[پیش, بینی, ‌, نا, پذیری]</span>
            </div>
            <p className="text-slate-400 text-[11px] leading-relaxed">
              وزن توجه بین ۵ قطعه تقسیم می‌شود؛ بنابراین هیچ قطعه‌ای به حد نصاب «Heavy Hitter» روش H2O نمی‌رسد! مدل تصادفاً ۲ قطعه را حذف کرده و کل کلمه را تحریف می‌کند.
            </p>
          </div>
        </div>

        <div className="bg-slate-950 p-4 rounded-xl border border-emerald-900/40 text-xs space-y-2">
          <span className="font-bold text-emerald-400 flex items-center gap-1.5">
            <CheckCircle2 className="w-4 h-4" />
            {isFa ? 'چرا ایده Future-KL در برابر این مشکل مقاوم است؟' : 'Why Future-KL solves this:'}
          </span>
          <p className="text-slate-300 text-[11px] leading-relaxed">
            {isFa
              ? 'روش Future-KL به وزن توجه گذشته نگاه نمی‌کند؛ بلکه بررسی می‌کند که اگر این قطعه حذف شود، آیا خروجی ۱۰۰ توکن آینده تغییر می‌کند یا خیر؟ چون حذف حتی یک تکه از کلمه کلیدی، توزیع آینده را به شدت دگرگون می‌سازد، Future-KL تمام قطعات حامل معنا را با امتیاز واگرایی بالا حفظ می‌کند.'
              : 'Future-KL evaluates downstream distributional impact. Ablating any critical sub-piece causes massive multi-step divergence, successfully retaining fragmented Persian words.'}
          </p>
        </div>
      </div>

      {/* Insight 3: Metric Dissection - KL vs ΔNLL vs Evidence Recall */}
      <div className="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 space-y-4 shadow-sm">
        <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
          <Scale className="w-5 h-5 text-indigo-400" />
          <div>
            <h3 className="text-sm sm:text-base font-bold text-slate-100">
              {isFa ? '۳. کالبدشکافی سه معیار: چرا روش‌ها در KL خوب ولی در ΔNLL متفاوتند؟' : '3. Metric Dissection: KL vs ΔNLL vs Evidence Recall'}
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              {isFa ? 'پارادوکس خلاصه نماینده در برابر واقعیت مشخص' : 'The Representative Summary vs Specific Fact trade-off'}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div className="bg-slate-950 p-3.5 rounded-xl border border-slate-800 space-y-2">
            <span className="font-bold text-indigo-400 block font-mono">1. Future-KL (واگرایی توزیع)</span>
            <p className="text-slate-400 text-[11px] leading-relaxed">
              <strong>چه می‌پرسد؟</strong> «آیا مدل به‌طور کلی ساختار زبان و عدم‌قطعیت کلمات بعدی را حفظ کرده است؟»
              <br />
              یک معیار میانگین‌گیر و نرم که به متن خاص وابسته نیست و نویز پایینی دارد.
            </p>
          </div>

            <div className="bg-slate-950 p-3.5 rounded-xl border border-slate-800 space-y-2">
            <span className="font-bold text-amber-400 block font-mono">2. ΔNLL و معیار X8 (آسیب به پاسخ مرجع)</span>
            <p className="text-slate-400 text-[11px] leading-relaxed">
              <strong>چه می‌پرسد؟</strong> «آیا احتمال توکن‌های پاسخ دقیق کاهش یافته است؟»
              <br />
              نکته انتقادی X8 در نسخه v4.5: همبستگی ΔNLL با دقت وظیفه نهایی هنوز تثبیت نشده (τ = ۰.۰۲۵ تا ۰.۲۱۵)؛ پس سنجش پایان-به-پایان ضروری است.
            </p>
          </div>

          <div className="bg-slate-950 p-3.5 rounded-xl border border-slate-800 space-y-2">
            <span className="font-bold text-emerald-400 block font-mono">3. Evidence Recall &amp; Group Shapley</span>
            <p className="text-slate-400 text-[11px] leading-relaxed">
              <strong>چه می‌پرسد؟</strong> «آیا شواهد پاسخ در کش باقی ماندند و اثر حذف گروهی چیست؟»
              <br />
              حذف تک‌توکنی اثر گروهی را حدود ۱۰ برابر بزرگ‌نمایی می‌کند (همبستگی Shapley مونت‌کارلو برابر ρ = ۰.۶۴۳).
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
