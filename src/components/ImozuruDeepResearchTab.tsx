import React, { useState } from 'react';
import {
  AccessibilitySettings,
  ImozuruConceptNode
} from '../types';
import {
  IMOZURU_CITATIONS,
  IMOZURU_EXTRACTS,
  IMOZURU_SUBAGENTS,
  IMOZURU_CONCEPTS
} from '../data/imozuruResearchData';
import {
  GitBranch,
  Quote,
  Scale,
  BrainCircuit,
  Cpu,
  Search,
  ExternalLink,
  Download,
  Copy,
  Check,
  ShieldCheck,
  FileCode
} from 'lucide-react';

interface ImozuruDeepResearchTabProps {
  lang: 'fa' | 'en';
  accessibility: AccessibilitySettings;
}

export const ImozuruDeepResearchTab: React.FC<ImozuruDeepResearchTabProps> = ({
  lang
}) => {
  const isFa = lang === 'fa';

  const [activeSubTab, setActiveSubTab] = useState<'hypotheses' | 'extracts' | 'map' | 'export'>('hypotheses');
  const [selectedPaperFilter, setSelectedPaperFilter] = useState<string>('all');
  const [selectedConcept, setSelectedConcept] = useState<ImozuruConceptNode>(IMOZURU_CONCEPTS[0]);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState<string>('');

  const handleCopy = (text: string, id: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const filteredExtracts = IMOZURU_EXTRACTS.filter((ext) => {
    const matchesPaper = selectedPaperFilter === 'all' || ext.paperId === selectedPaperFilter;
    const matchesSearch =
      !searchQuery ||
      ext.verbatimQuote.toLowerCase().includes(searchQuery.toLowerCase()) ||
      ext.claimSummaryFa.toLowerCase().includes(searchQuery.toLowerCase()) ||
      ext.claimId.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesPaper && matchesSearch;
  });

  const handleExportDossier = (type: 'markdown' | 'json' | 'html') => {
    let content = '';
    let filename = '';
    let mime = 'text/plain';

    if (type === 'markdown') {
      filename = 'imozuru_futurekl_dossier.md';
      content = `# IMOZURU RESEARCH DOSSIER: Future-KL & KV-Cache Token Utility
*Methodology: Primary Source Lineage (Imozuru-shiki)*

## 1. Domain Concept Map
${IMOZURU_CONCEPTS.map(
  (c) => `### ${c.termEn} (${c.termFa})
- Category: ${c.category}
- Origin Paper: ${c.originPaperId}
- Key Researchers: ${c.keyResearchers.join(', ')}
- Definition: ${c.definitionEn}
- Supported Findings: ${c.supportedFindings.join(', ')}
`
).join('\n')}

## 2. Dual Subagent Hypotheses
${IMOZURU_SUBAGENTS.map(
  (agent) => `### ${agent.nameEn}
- Core Hypothesis: ${agent.hypothesisEn}
- Evidence:
${agent.evidencePointsEn.map((p) => `  * ${p}`).join('\n')}
- Counter-Arguments:
${agent.counterArgumentsEn.map((c) => `  * ${c}`).join('\n')}
- Resolution: ${agent.resolutionVerdictEn}
`
).join('\n')}

## 3. Verbatim Extracts
${IMOZURU_EXTRACTS.map((ext) => {
  const paper = IMOZURU_CITATIONS.find((p) => p.id === ext.paperId);
  return `### [${ext.id}] Claim ${ext.claimId}
- Source: ${paper?.title} (${paper?.authors[0]} et al., ${paper?.year})
- Section: ${ext.section}
- Verbatim Quote: "${ext.verbatimQuote}"
- Summary: ${ext.claimSummaryEn}
`;
}).join('\n')}`;
    } else if (type === 'json') {
      filename = 'imozuru_extracts.json';
      mime = 'application/json';
      content = JSON.stringify(
        {
          project: 'Future-KL KV-Cache Token Utility',
          version: 'v4.5',
          citations: IMOZURU_CITATIONS,
          extracts: IMOZURU_EXTRACTS,
          subagents: IMOZURU_SUBAGENTS,
          concepts: IMOZURU_CONCEPTS
        },
        null,
        2
      );
    } else {
      filename = 'imozuru_report.html';
      mime = 'text/html';
      content = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Imozuru Research Report - Future-KL</title>
  <style>
    body { font-family: system-ui, sans-serif; line-height: 1.6; max-width: 900px; margin: 40px auto; padding: 20px; color: #0f172a; background: #f8fafc; }
    blockquote { border: 1px solid #cbd5e1; padding: 12px 16px; background: #f1f5f9; border-radius: 8px; }
    .card { background: white; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px; margin-bottom: 16px; }
  </style>
</head>
<body>
  <h1>Imozuru Research Report: Future-KL KV-Cache Utility</h1>
  ${IMOZURU_EXTRACTS.map((ext) => {
    const paper = IMOZURU_CITATIONS.find((p) => p.id === ext.paperId);
    return `
    <div class="card">
      <div><strong>${ext.claimId}</strong> • ${paper?.title} (${paper?.year})</div>
      <p>Section: ${ext.section} | Venue: ${paper?.venue}</p>
      <blockquote>"${ext.verbatimQuote}"</blockquote>
      <p>${ext.claimSummaryEn}</p>
    </div>`;
  }).join('')}
</body>
</html>`;
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Clean Page Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-4 border-b border-white/[0.08]">
        <div className="space-y-1">
          <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
            {isFa ? 'مرور منابع، نقل‌قول‌های دقیق و ساقه مفاهیم (Imozuru)' : 'Primary Literature & Verbatim Citation Vault'}
          </h1>
          <p className="text-xs sm:text-sm text-[#8B949E] max-w-3xl">
            {isFa
              ? 'ردیابی مستقیم هر ادعا تا مقاله اصلی، مقایسه دو فرضیه موافق و مخالف و بررسی پیوند مفاهیم پایه KV Cache در نسخه v4.5.'
              : 'Trace every dissertation claim back to primary papers, inspect opposing hypotheses, and export structured citations.'}
          </p>
        </div>

        <button
          onClick={() => handleExportDossier('markdown')}
          className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-indigo-600 hover:bg-indigo-500 text-white flex items-center gap-1.5 transition shrink-0 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" />
          <span>{isFa ? 'دانلود گزارش کامل (.md)' : 'Export Dossier (.md)'}</span>
        </button>
      </div>

      {/* Sub-Tabs */}
      <div className="flex flex-wrap items-center gap-1.5 bg-[#0B0F15] p-1 rounded-lg border border-white/[0.07] text-xs w-fit">
        {[
          { id: 'hypotheses', fa: 'مقایسه دو فرضیه مقابل', en: 'Dual Hypotheses', icon: Scale },
          { id: 'extracts', fa: 'نقل‌قول‌های دقیق مقالات', en: 'Verbatim Extracts', icon: Quote },
          { id: 'map', fa: 'نقشه ارتباط مفاهیم', en: 'Concept Map', icon: GitBranch },
          { id: 'export', fa: 'دانلود خروجی‌ها', en: 'Export Archive', icon: FileCode }
        ].map((tab) => {
          const Icon = tab.icon;
          const isActive = activeSubTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveSubTab(tab.id as any)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md transition cursor-pointer ${
                isActive ? 'bg-indigo-600 text-white font-semibold' : 'text-[#8B949E] hover:text-white'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{isFa ? tab.fa : tab.en}</span>
            </button>
          );
        })}
      </div>

      {/* Sub-Tab 1: Dual Hypotheses */}
      {activeSubTab === 'hypotheses' && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {IMOZURU_SUBAGENTS.map((agent) => {
              const isCausal = agent.id === 'subagent_causal';
              return (
                <div key={agent.id} className="console-panel p-5 flex flex-col justify-between space-y-4">
                  <div className="space-y-4">
                    <div className="flex items-center gap-3 pb-3 border-b border-white/[0.07]">
                      <div className="w-8 h-8 rounded-lg bg-[#0B0F15] border border-white/[0.08] flex items-center justify-center text-indigo-400">
                        {isCausal ? <BrainCircuit className="w-4 h-4" /> : <Cpu className="w-4 h-4 text-amber-400" />}
                      </div>
                      <div>
                        <h3 className="text-sm font-semibold text-white">
                          {isFa ? agent.nameFa : agent.nameEn}
                        </h3>
                        <span className="text-[11px] font-mono text-[#8B949E]">{agent.stance}</span>
                      </div>
                    </div>

                    <div className="console-subpanel p-3.5 text-xs space-y-1">
                      <span className="font-semibold text-indigo-300 block">
                        {isFa ? 'فرضیه اصلی:' : 'Core Hypothesis:'}
                      </span>
                      <p className="text-[#E6EDF3] leading-relaxed">
                        {isFa ? agent.hypothesisFa : agent.hypothesisEn}
                      </p>
                    </div>

                    <div className="space-y-1.5">
                      <h4 className="text-xs font-semibold text-emerald-400 flex items-center gap-1.5">
                        <ShieldCheck className="w-3.5 h-3.5" />
                        <span>{isFa ? 'شواهد موافق:' : 'Supporting Evidence:'}</span>
                      </h4>
                      <ul className="space-y-1.5 text-xs text-[#8B949E]">
                        {(isFa ? agent.evidencePointsFa : agent.evidencePointsEn).map((point, idx) => (
                          <li key={idx} className="console-subpanel px-3 py-2 leading-relaxed">
                            {point}
                          </li>
                        ))}
                      </ul>
                    </div>

                    <div className="space-y-1.5">
                      <h4 className="text-xs font-semibold text-rose-400">
                        {isFa ? 'نقدها و چالش‌ها:' : 'Counter-Arguments:'}
                      </h4>
                      <ul className="space-y-1.5 text-xs text-[#8B949E]">
                        {(isFa ? agent.counterArgumentsFa : agent.counterArgumentsEn).map((c, idx) => (
                          <li key={idx} className="console-subpanel px-3 py-2 leading-relaxed">
                            {c}
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>

                  <div className="console-subpanel p-3.5 text-xs border-indigo-500/25">
                    <span className="font-semibold text-indigo-300 block mb-1">
                      {isFa ? 'جمع‌بندی:' : 'Resolution:'}
                    </span>
                    <p className="text-[#E6EDF3] leading-relaxed">
                      {isFa ? agent.resolutionVerdictFa : agent.resolutionVerdictEn}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="console-panel p-4 border-emerald-500/30 space-y-1.5">
            <h3 className="text-sm font-semibold text-emerald-300">
              {isFa
                ? 'جمع‌بندی نهایی (نسخه v4.5): Future-KL به‌عنوان داور مرجع و ابزار اندازه‌گیری'
                : 'Synthesis (v4.5): Future-KL as Measurement & Reference Judge'}
            </h3>
            <p className="text-xs text-[#E6EDF3] leading-relaxed">
              {isFa
                ? 'داور Future-KL به‌عنوان معیار آفلاین روی cache_k/cache_v رفتار ۲۵ روش را می‌سنجد (همگرایی evict↔remove برابر ρ=0.882، صفر روش وارونه، LUKV صدرنشین سه‌مدله با ۰.۲۹۳). چون روی ۵۶ پرسش تقریب‌گر یادگیرنده از تازگی (۰.۹۵۵) جلو نزد (BiGRU ۰.۹۴۶)، تمرکز پژوهش روی سنجش دقیق و تحلیل Shapley گروهی (ρ=0.643) است.'
                : 'Future-KL acts as an offline reference judge across 25 KV policies (remove↔evict ρ=0.882, 0/25 inverted, LUKV #1 at 0.293), anchored by Shapley probing (ρ=0.643) and transparent negative surrogate findings.'}
            </p>
          </div>
        </div>
      )}

      {/* Sub-Tab 2: Verbatim Extracts */}
      {activeSubTab === 'extracts' && (
        <div className="space-y-4">
          <div className="console-panel p-4 flex flex-col sm:flex-row items-center justify-between gap-3">
            <div className="flex items-center gap-2 w-full sm:w-auto text-xs">
              <span className="text-[#8B949E] shrink-0">{isFa ? 'مقاله:' : 'Paper:'}</span>
              <select
                value={selectedPaperFilter}
                onChange={(e) => setSelectedPaperFilter(e.target.value)}
                className="bg-[#0B0F15] border border-white/[0.08] rounded-lg px-2.5 py-1.5 text-xs text-[#E6EDF3] cursor-pointer"
              >
                <option value="all">{isFa ? 'همه مقالات' : 'All Papers'}</option>
                {IMOZURU_CITATIONS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.title.slice(0, 48)}... ({p.year})
                  </option>
                ))}
              </select>
            </div>

            <div className="relative w-full sm:w-64">
              <Search className="w-3.5 h-3.5 text-[#6E7681] absolute right-2.5 top-2.5" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder={isFa ? 'جستجو در متن نقل‌قول...' : 'Search verbatim text...'}
                className="w-full bg-[#0B0F15] border border-white/[0.08] rounded-lg pr-8 pl-3 py-1.5 text-xs text-[#E6EDF3] focus:outline-none focus:border-indigo-500"
              />
            </div>
          </div>

          <div className="space-y-3.5">
            {filteredExtracts.map((ext) => {
              const paper = IMOZURU_CITATIONS.find((p) => p.id === ext.paperId);
              return (
                <div key={ext.id} className="console-panel p-4 space-y-3">
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-2.5 border-b border-white/[0.07]">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="px-2 py-0.5 rounded text-xs font-mono font-semibold bg-indigo-500/15 text-indigo-300">
                        {ext.claimId}
                      </span>
                      <span className="text-xs font-semibold text-white">{paper?.title}</span>
                      <span className="text-[11px] font-mono text-[#8B949E]">
                        ({paper?.authors[0]} et al., {paper?.year})
                      </span>
                    </div>

                    <div className="flex items-center gap-2 text-xs">
                      <span className="text-[11px] font-mono text-amber-300">{ext.section}</span>
                      {paper?.url && (
                        <a
                          href={paper.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-[#8B949E] hover:text-cyan-400 p-1"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </a>
                      )}
                      <button
                        onClick={() => handleCopy(ext.verbatimQuote, ext.id)}
                        className="text-[#8B949E] hover:text-white p-1 cursor-pointer"
                      >
                        {copiedId === ext.id ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                  </div>

                  <div className="bg-[#090C10] border border-white/[0.07] rounded-lg p-3.5 text-xs font-mono text-[#E6EDF3] leading-relaxed" dir="ltr">
                    "{ext.verbatimQuote}"
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                    <div className="console-subpanel p-3 space-y-1">
                      <span className="font-semibold text-emerald-300 block">
                        {isFa ? 'ارتباط با یافته پژوهش:' : 'Supported Claim:'}
                      </span>
                      <p className="text-[#E6EDF3] text-[11px] leading-relaxed">
                        {isFa ? ext.claimSummaryFa : ext.claimSummaryEn}
                      </p>
                    </div>
                    <div className="console-subpanel p-3 space-y-1">
                      <span className="font-semibold text-amber-300 block">
                        {isFa ? 'ردیابی منبع:' : 'Citation Trace:'}
                      </span>
                      <p className="text-[#8B949E] text-[11px] leading-relaxed">{ext.imozuruVineLead}</p>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Sub-Tab 3: Concept Map */}
      {activeSubTab === 'map' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-5 console-panel p-4 space-y-2.5">
            <div className="flex items-center justify-between pb-2.5 border-b border-white/[0.07]">
              <h3 className="font-semibold text-sm text-white flex items-center gap-2">
                <GitBranch className="w-4 h-4 text-indigo-400" />
                <span>{isFa ? 'فهرست مفاهیم' : 'Concept List'}</span>
              </h3>
              <span className="text-xs font-mono text-[#8B949E] tabular-nums">{IMOZURU_CONCEPTS.length}</span>
            </div>

            <div className="space-y-1.5">
              {IMOZURU_CONCEPTS.map((concept) => {
                const isSelected = selectedConcept.id === concept.id;
                return (
                  <button
                    key={concept.id}
                    onClick={() => setSelectedConcept(concept)}
                    className={`w-full text-right rtl:text-right ltr:text-left p-2.5 rounded-lg border transition flex items-center justify-between cursor-pointer ${
                      isSelected
                        ? 'border-indigo-500/70 bg-indigo-500/[0.08] text-white'
                        : 'border-white/[0.06] bg-[#0B0F15] text-[#8B949E] hover:text-white'
                    }`}
                  >
                    <div>
                      <div className="text-xs font-semibold text-white">
                        {isFa ? concept.termFa : concept.termEn}
                      </div>
                      <div className="text-[10px] font-mono text-[#6E7681]">{concept.termEn}</div>
                    </div>
                    <span className="text-[10px] font-mono text-cyan-300">{concept.category}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-7 console-panel p-5 space-y-4">
            <div className="border-b border-white/[0.08] pb-3">
              <span className="text-[11px] font-mono text-indigo-300 uppercase">{selectedConcept.category}</span>
              <h3 className="text-lg font-bold text-white mt-1">
                {isFa ? selectedConcept.termFa : selectedConcept.termEn}
              </h3>
              <p className="text-xs font-mono text-[#8B949E]">{selectedConcept.termEn}</p>
            </div>

            <div className="console-subpanel p-3.5 text-xs space-y-1">
              <span className="font-semibold text-white block">{isFa ? 'تعریف فنی:' : 'Definition:'}</span>
              <p className="text-[#8B949E] leading-relaxed">
                {isFa ? selectedConcept.definitionFa : selectedConcept.definitionEn}
              </p>
            </div>

            {(() => {
              const origPaper = IMOZURU_CITATIONS.find((p) => p.id === selectedConcept.originPaperId);
              return origPaper ? (
                <div className="console-subpanel p-3.5 space-y-1.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-indigo-300">{isFa ? 'منبع اصلی:' : 'Primary Paper:'}</span>
                    {origPaper.url && (
                      <a
                        href={origPaper.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:underline font-mono"
                      >
                        <span>arXiv:{origPaper.arxivId}</span>
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    )}
                  </div>
                  <div className="font-semibold text-white">{origPaper.title}</div>
                  <div className="text-[11px] text-[#8B949E] font-mono">
                    {origPaper.authors.join(', ')} ({origPaper.year}) • {origPaper.venue}
                  </div>
                </div>
              ) : null;
            })()}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <div className="console-subpanel p-3 space-y-1.5">
                <span className="font-semibold text-[#E6EDF3] block">{isFa ? 'یافته‌های مرتبط:' : 'Findings:'}</span>
                <div className="flex flex-wrap gap-1.5">
                  {selectedConcept.supportedFindings.map((fId) => (
                    <span key={fId} className="px-2 py-0.5 rounded text-[11px] font-mono bg-emerald-500/10 text-emerald-300">
                      {fId}
                    </span>
                  ))}
                </div>
              </div>
              <div className="console-subpanel p-3 space-y-1.5">
                <span className="font-semibold text-[#E6EDF3] block">{isFa ? 'نویسندگان:' : 'Researchers:'}</span>
                <div className="text-[11px] text-[#8B949E]">{selectedConcept.keyResearchers.join(' • ')}</div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Sub-Tab 4: Export */}
      {activeSubTab === 'export' && (
        <div className="console-panel p-5 space-y-4">
          <div className="pb-3 border-b border-white/[0.08]">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <FileCode className="w-4 h-4 text-indigo-400" />
              <span>{isFa ? 'دانلود آرشیو کامل استنادها و مفاهیم' : 'Export Complete Citation Archive'}</span>
            </h3>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
            <div className="console-subpanel p-4 space-y-3 flex flex-col justify-between">
              <div>
                <div className="font-mono text-indigo-300">Markdown</div>
                <div className="font-semibold text-white mt-1">imozuru_futurekl_dossier.md</div>
                <p className="text-[#8B949E] text-[11px] mt-1">
                  {isFa ? 'نسخه یکپارچه متنی همراه با فرضیه‌ها و نقل‌قول‌ها.' : 'Full markdown dossier.'}
                </p>
              </div>
              <button
                onClick={() => handleExportDossier('markdown')}
                className="w-full py-2 rounded-lg font-semibold bg-indigo-600 hover:bg-indigo-500 text-white transition flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download .md</span>
              </button>
            </div>

            <div className="console-subpanel p-4 space-y-3 flex flex-col justify-between">
              <div>
                <div className="font-mono text-emerald-300">JSON</div>
                <div className="font-semibold text-white mt-1">imozuru_extracts.json</div>
                <p className="text-[#8B949E] text-[11px] mt-1">
                  {isFa ? 'داده ساختاری برای اسکریپت‌های پایتون و ارجاع.' : 'Structured extracts JSON.'}
                </p>
              </div>
              <button
                onClick={() => handleExportDossier('json')}
                className="w-full py-2 rounded-lg font-semibold bg-emerald-600 hover:bg-emerald-500 text-white transition flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download .json</span>
              </button>
            </div>

            <div className="console-subpanel p-4 space-y-3 flex flex-col justify-between">
              <div>
                <div className="font-mono text-amber-300">HTML</div>
                <div className="font-semibold text-white mt-1">imozuru_report.html</div>
                <p className="text-[#8B949E] text-[11px] mt-1">
                  {isFa ? 'گزارش تمیز قابل بازشدن در مرورگر.' : 'Standalone HTML citation report.'}
                </p>
              </div>
              <button
                onClick={() => handleExportDossier('html')}
                className="w-full py-2 rounded-lg font-semibold bg-amber-600 hover:bg-amber-500 text-white transition flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Download .html</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
