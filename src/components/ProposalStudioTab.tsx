import React, { useState } from 'react';
import {
  Copy,
  Check,
  Download,
  CheckCircle2,
  HelpCircle,
  FileCode2
} from 'lucide-react';
import { RESEARCH_QUESTIONS } from '../data/benchmarkSuite';

interface ProposalStudioTabProps {
  lang: 'fa' | 'en';
}

export const ProposalStudioTab: React.FC<ProposalStudioTabProps> = ({ lang }) => {
  const isFa = lang === 'fa';
  const [copiedType, setCopiedType] = useState<'md' | 'tex' | null>(null);
  const [selectedTitleIndex, setSelectedTitleIndex] = useState<number>(0);

  const proposedTitles = [
    {
      titleFa: 'برآورد علّی کاربردپذیری آینده توکن‌ها برای مدیریت حافظه محدود KV در مدل‌های زبانی خودبازگشتی',
      titleEn: 'Causal Future-Utility Estimation for Memory-Bounded Language Model Inference in Autoregressive Transformers',
      focus: isFa ? 'ترکیبی: سیستم و نظریه (پیشنهادی)' : 'Systems & Theory (Recommended)'
    },
    {
      titleFa: 'سنجش حساسیت توزیع آینده (Future-KL): ساخت داور مرجع و ممیزی سیاست‌های تخلیه کش KV',
      titleEn: 'Future-Distribution Sensitivity Attribution: Constructing Reference Judges and Auditing KV-Cache Eviction Policies',
      focus: isFa ? 'ارزیابی و یادگیری سیاست' : 'Policy Evaluation & Interpretability'
    },
    {
      titleFa: 'مدیریت حافظه KV Cache با تکیه بر واگرایی آینده و پایداری در برابر خردشدن زیرتوکن‌ها',
      titleEn: 'Robust KV-Cache Retention via Future-Distribution Divergence: Overcoming Subtoken Fragmentation in Multilingual LLMs',
      focus: isFa ? 'تمرکز بر فارسی و چندزبانه' : 'Cross-Lingual & Persian NLP'
    }
  ];

  const markdownProposal = `# پروپوزال رساله دکتری مهندسی کامپیوتر / هوش مصنوعی

## عنوان رساله:
${proposedTitles[selectedTitleIndex].titleFa}
**English Title:** ${proposedTitles[selectedTitleIndex].titleEn}

---

### ۱. بیان مسئله و شکاف پژوهش
مدل‌های زبانی بزرگ (LLMs) در پردازش متن‌های بلند با گلوگاه حافظه KV Cache روبه‌رو هستند. با افزایش طول ورودی، مصرف VRAM به‌صورت خطی رشد می‌کند و حذف نادرست Tokenها به افت کیفیت منجر می‌شود. ۲۵ روش موجود (از H2O و SnapKV تا LUKV، KVzip و Palu) معمولاً بر پایه تخمین‌های مبتنی بر Attention عمل می‌کنند، بدون آنکه معیار مرجع مستقیمی اهمیت واقعی هر Token را در ادامه تولید بسنجد.

### ۲. پرسش‌های پژوهشی و یافته‌های نسخه v4.5
- **RQ1 (X2 & F3-v2):** آیا داور Future-KL اهمیت واقعی محتوا را از جایگاه و نویز جدا می‌کند؟ (با رفع باگ attention_mask، $R^2_{\\text{pos}}$ از ۰.۸۹۱ به ۰.۰۹۰ افت کرد و $R^2_{\\text{both}}=0.487$ شد؛ ۶ قوی، ۵ ضعیف، ۳ بی‌اثر و ۰ واژگونی).
- **RQ2 (X6 & §6.16):** آیا داورهای حذف فیزیکی (remove) و تخلیه کش (evict) همگرا هستند؟ (همبستگی evict↔remove به $\\rho = 0.882$ و در ۲۲ روش به $\\rho = 0.980$ با صفر تغییر علامت رسید).
- **RQ3 (§6.5):** آیا هیچ‌یک از ۲۵ روش به داور مرجع نزدیک می‌شوند؟ (۰ از ۲۵ روش وارونه؛ StreamingLLM به رتبه ۹ افت کرد و LUKV با میانگین ۰.۲۹۳ صدرنشین شد که همچنان با $\\rho \\ge 0.70$ فاصله دارد).
- **RQ4 (§7.4–7.6):** آیا تقریب‌گر یادگیرنده سبک از قاعده تازگی بهتر است؟ (نتیجه منفی روی ۵۶ پرسش: تازگی ۰.۹۵۵ > BiGRU ۰.۹۴۶ > MLP ۰.۹۳۴ > GBM ۰.۸۷۲؛ در نتیجه ارزش Future-KL به‌عنوان **داور مرجع و ابزار اندازه‌گیری** تثبیت می‌شود).

### ۳. مشارکت‌های علمی و پیاده‌سازی مرجع
1. **پیاده‌سازی داور مرجع Future-KL (نسخه v4.5)** روی بافرهای از پیش تخصیص‌یافته \`cache_k / cache_v\` مطابق \`rasbt/LLMs-from-scratch\` (\`gpt_with_kv_cache_optimized.py\`).
2. **شناسایی و رفع باگ مرزی \`attention_mask\`** و همگراسازی \`evict\` و \`remove\` ($\\rho = 0.882$).
3. **ارزیابی ۳۰ آزمایش و ۲۵ روش** به‌همراه تحلیل حذف گروهی و Shapley مونت‌کارلو ($\\rho = 0.643$).`;

  const latexProposal = `\\documentclass[12pt,a4paper]{article}
\\usepackage{amsmath,amssymb,amsfonts}
\\usepackage{booktabs}
\\usepackage{hyperref}

\\title{\\textbf{${proposedTitles[selectedTitleIndex].titleEn}}}
\\author{PhD Candidate in Computer Engineering / AI}
\\date{2026--2027}

\\begin{document}
\\maketitle

\\begin{abstract}
We establish \\textbf{Future-KL} as an artifact-free leave-one-out measurement instrument built directly over pre-allocated \\texttt{cache\\_k/cache\\_v} buffers. Applying an explicit all-ones \\texttt{attention\\_mask} guard resolves positional dominance ($R^2_{\\text{pos}}$ drops from $0.891$ to $0.090$ vs.\\ $R^2_{\\text{both}}=0.487$) and aligns \\texttt{remove} and \\texttt{evict} ($\\rho = 0.882$; $22$-method $\\rho = 0.980$, $0/22$ sign flips). Across $396$ short and $90$ long test prompts spanning $30$ experiments and $25$ KV policies, $0/25$ methods invert and \\textbf{LUKV} leads at $3$-model mean $\\rho = 0.293$.
\\end{abstract}

\\section{Research Questions (Guarded v4.5)}
\\begin{itemize}
    \\item \\textbf{RQ1 (X2 \\& F3-v2):} Content vs.\\ position disentanglement ($r^2_{\\text{pos}} = 0.090$ vs.\\ $r^2_{\\text{both}} = 0.487$).
    \\item \\textbf{RQ2 (X6):} Convergence between guarded \\texttt{remove} and \\texttt{evict} ($\\rho = 0.882$).
    \\item \\textbf{RQ3 (\\S6.5):} Evaluation of 25 published KV-cache policies ($0/25$ inverted; LUKV leads at $0.293$).
    \\item \\textbf{RQ4 (\\S7.4):} Learned online surrogates vs.\\ recency baseline ($0.955$ recency vs.\\ $0.946$ BiGRU).
\\end{itemize}

\\end{document}`;

  const copyToClipboard = (text: string, type: 'md' | 'tex') => {
    navigator.clipboard.writeText(text);
    setCopiedType(type);
    setTimeout(() => setCopiedType(null), 2500);
  };

  const downloadFile = (content: string, filename: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa ? 'استودیوی پروپوزال و جمع‌بندی دفاع (نسخه v4.5)' : 'PhD Proposal & Defense Summary Studio'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl">
            {isFa
              ? 'انتخاب عنوان، مرور پرسش‌های پژوهشی (RQ1 تا RQ4)، پاسخ به پرسش‌های داوران و دریافت خروجی Markdown / LaTeX.'
              : 'Select title framing, inspect RQ1–RQ4 alignment, review committee Q&A, and export Markdown or LaTeX.'}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0 text-xs">
          <button
            onClick={() => copyToClipboard(markdownProposal, 'md')}
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg font-medium bg-[#11161F] hover:bg-[#192231] text-[#E6EDF3] border border-white/[0.09] cursor-pointer transition"
          >
            {copiedType === 'md' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{isFa ? 'کپی Markdown' : 'Copy MD'}</span>
          </button>
          <button
            onClick={() => downloadFile(latexProposal, 'phd_proposal_future_kl.tex')}
            className="flex items-center gap-1.5 px-3.5 py-2 rounded-lg font-semibold bg-amber-600 hover:bg-amber-500 text-white cursor-pointer transition"
          >
            <Download className="w-3.5 h-3.5" />
            <span>{isFa ? 'دانلود LaTeX (.tex)' : 'Download .tex'}</span>
          </button>
        </div>
      </div>

      {/* Title Selector */}
      <div className="console-panel p-4 sm:p-5 space-y-3">
        <div className="flex items-center justify-between pb-2.5 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white">
            {isFa ? 'انتخاب عنوان پیشنهادی رساله' : 'Dissertation Title Framing'}
          </h2>
          <span className="text-xs font-mono text-[#8B949E]">{proposedTitles.length} options</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {proposedTitles.map((t, idx) => (
            <button
              key={idx}
              onClick={() => setSelectedTitleIndex(idx)}
              className={`console-subpanel p-3.5 text-right rtl:text-right ltr:text-left transition cursor-pointer flex flex-col justify-between space-y-2 border ${
                selectedTitleIndex === idx
                  ? 'border-amber-500/70 bg-amber-500/[0.07]'
                  : 'border-white/[0.07] hover:border-white/[0.18]'
              }`}
            >
              <div className="space-y-1.5">
                <span className="text-[10px] font-mono text-amber-300 block">{t.focus}</span>
                <p className="text-xs font-semibold leading-relaxed text-white">
                  {isFa ? t.titleFa : t.titleEn}
                </p>
              </div>
              <p className="text-[10px] text-[#6E7681] font-mono" dir="ltr">
                {isFa ? t.titleEn : t.titleFa}
              </p>
            </button>
          ))}
        </div>
      </div>

      {/* RQ1 - RQ4 */}
      <div className="console-panel p-4 sm:p-5 space-y-3.5">
        <div className="flex items-center justify-between pb-2.5 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <HelpCircle className="w-4 h-4 text-indigo-400" />
            <span>{isFa ? 'سؤالات پژوهشی چهارگانه (RQ1 تا RQ4)' : 'Core Research Questions (RQ1–RQ4)'}</span>
          </h2>
          <span className="text-[11px] text-emerald-400 font-mono">Guarded v4.5</span>
        </div>

        <div className="space-y-3">
          {RESEARCH_QUESTIONS.map((rq) => (
            <div key={rq.id} className="console-subpanel p-4 space-y-2">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-semibold font-mono text-xs">
                    {rq.id}
                  </span>
                  <span className="text-xs font-semibold text-white">
                    {isFa ? rq.questionFa : rq.question}
                  </span>
                </div>
                <span className="text-[10px] text-emerald-400 font-mono flex items-center gap-1 shrink-0">
                  <CheckCircle2 className="w-3 h-3" /> {rq.status}
                </span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs pt-1">
                <div className="bg-[#090C10] p-2.5 rounded border border-white/[0.06]">
                  <span className="text-[#6E7681] text-[10px] block">{isFa ? 'نتیجه کلیدی:' : 'Finding Summary:'}</span>
                  <p className="text-[#E6EDF3] text-[11px] mt-0.5 leading-relaxed">
                    {isFa ? rq.findingSummaryFa : rq.findingSummary}
                  </p>
                </div>
                <div className="bg-[#090C10] p-2.5 rounded border border-white/[0.06] font-mono text-[11px] space-y-1 tabular-nums">
                  <div className="text-indigo-300 truncate">{rq.evidenceArtifact}</div>
                  <div className="text-emerald-400">{rq.metricComparison}</div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Committee Q&A */}
      <div className="console-panel p-4 sm:p-5 space-y-3.5">
        <div className="pb-2.5 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white">
            {isFa ? 'پرسش‌های متداول داوران و پاسخ‌های مستند' : 'Committee Q&A & Documented Rebuttals'}
          </h2>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5 text-xs">
          <div className="console-subpanel p-3.5 space-y-2">
            <span className="font-semibold text-rose-300 block">
              {isFa
                ? 'سؤال ۱: «اوراکل آفلاین است و در تولید بلادرنگ اجرا نمی‌شود.»'
                : 'Q1: "Offline reference judge is too slow for serving."'}
            </span>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              <strong className="text-[#E6EDF3]">{isFa ? 'پاسخ (v4.5): ' : 'Answer: '}</strong>
              {isFa
                ? 'هدف ما جایگزینی موتور تولید نیست، بلکه ساخت داور مرجع برای سنجش ۲۵ روش است. نتیجه منفی تقریب‌گر یادگیرنده روی ۵۶ پرسش (تازگی ۰.۹۵۵ در برابر BiGRU ۰.۹۴۶) هم شفاف گزارش شده است.'
                : 'Future-KL is positioned as an offline measurement instrument across 25 methods, paired with transparent reporting of the surrogate negative result (0.955 recency > 0.946 BiGRU).'}
            </p>
          </div>

          <div className="console-subpanel p-3.5 space-y-2">
            <span className="font-semibold text-rose-300 block">
              {isFa
                ? 'سؤال ۲: «حذف تک‌توکن تعاملات گروهی را نادیده نمی‌گیرد؟»'
                : 'Q2: "Does single-token LOO miss group interactions?"'}
            </span>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              <strong className="text-[#E6EDF3]">{isFa ? 'پاسخ (§6.12): ' : 'Answer: '}</strong>
              {isFa
                ? 'اثر بزرگ‌نمایی ~۱۰ برابری تکرارها (نسبت ۰.۰۹۸) را با آزمون سوزن تکراری اندازه‌گیری کردیم و Shapley مونت‌کارلو (ρ = ۰.۶۴۳) را برای برآورد گروهی افزودیم.'
                : 'We quantified the ~10x repetition inflation (0.098) and added Monte Carlo group Shapley attribution (ρ = 0.643).'}
            </p>
          </div>

          <div className="console-subpanel p-3.5 space-y-2">
            <span className="font-semibold text-rose-300 block">
              {isFa
                ? 'سؤال ۳: «چرا ΔNLL معیار نهایی دقت وظیفه نیست؟»'
                : 'Q3: "Can ΔNLL replace downstream task accuracy?"'}
            </span>
            <p className="text-[#8B949E] text-[11px] leading-relaxed">
              <strong className="text-[#E6EDF3]">{isFa ? 'پاسخ (X8 و گام ۱۱): ' : 'Answer: '}</strong>
              {isFa
                ? 'باگ اولیه ناشی از نبود attention_mask در transformers 5.20.2 رفع شد (evict↔remove ρ=0.882). طبق X8، همبستگی ΔNLL با دقت نهایی (τ=0.025–0.215) هنوز نیازمند آزمون پایان-به-پایان است.'
                : 'Guarded masking lifted evict↔remove to ρ=0.882, while X8 confirms ΔNLL must complement rather than replace end-task accuracy.'}
            </p>
          </div>
        </div>
      </div>

      {/* Preview */}
      <div className="console-panel p-4 sm:p-5 space-y-3">
        <div className="flex items-center justify-between pb-2.5 border-b border-white/[0.08]">
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <FileCode2 className="w-4 h-4 text-indigo-400" />
            <span>{isFa ? 'پیش‌نمایش متن Markdown' : 'Markdown Preview'}</span>
          </h2>
          <button
            onClick={() => copyToClipboard(markdownProposal, 'md')}
            className="text-xs text-cyan-400 hover:underline cursor-pointer"
          >
            {copiedType === 'md' ? (isFa ? 'کپی شد' : 'Copied') : isFa ? 'کپی کامل' : 'Copy All'}
          </button>
        </div>

        <pre className="bg-[#090C10] p-4 rounded-lg border border-white/[0.07] font-mono text-xs text-[#E6EDF3] overflow-x-auto max-h-80 whitespace-pre-wrap leading-relaxed select-all">
          {markdownProposal}
        </pre>
      </div>
    </div>
  );
};
