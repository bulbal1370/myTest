import React, { useState } from 'react';
import { GLOSSARY_DICTIONARY } from '../data/glossaryData';
import {
  BookOpen,
  Search,
  X,
  Lightbulb,
  FileCode,
  Target,
  Info
} from 'lucide-react';

interface GlobalGlossaryModalProps {
  isOpen: boolean;
  onClose: () => void;
  lang: 'fa' | 'en';
}

export const GlobalGlossaryModal: React.FC<GlobalGlossaryModalProps> = ({
  isOpen,
  onClose,
  lang
}) => {
  const isFa = lang === 'fa';
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedCategory, setSelectedCategory] = useState<string>('all');
  const [selectedTermId, setSelectedTermId] = useState<string>('kv_cache');

  if (!isOpen) return null;

  const entries = Object.values(GLOSSARY_DICTIONARY);

  const categories = [
    { id: 'all', labelFa: 'همه مفاهیم', labelEn: 'All' },
    { id: 'phd_core', labelFa: 'مفاهیم Future-KL', labelEn: 'Future-KL' },
    { id: 'memory', labelFa: 'حافظه KV Cache', labelEn: 'KV Cache' },
    { id: 'architecture', labelFa: 'معماری مدل', labelEn: 'Architecture' },
    { id: 'metrics', labelFa: 'معیارهای ارزیابی', labelEn: 'Metrics' },
    { id: 'information_theory', labelFa: 'آمار و اطلاعات', labelEn: 'Statistics' }
  ];

  const filteredEntries = entries.filter((e) => {
    const matchesCat = selectedCategory === 'all' || e.category === selectedCategory;
    const matchesSearch =
      !searchQuery ||
      e.termFa.toLowerCase().includes(searchQuery.toLowerCase()) ||
      e.termEn.toLowerCase().includes(searchQuery.toLowerCase()) ||
      e.simpleExplanationFa.toLowerCase().includes(searchQuery.toLowerCase()) ||
      e.concreteExampleFa.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesCat && matchesSearch;
  });

  const activeEntry = GLOSSARY_DICTIONARY[selectedTermId] || filteredEntries[0] || entries[0];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm"
      dir={isFa ? 'rtl' : 'ltr'}
    >
      <div className="relative w-full max-w-5xl max-h-[90vh] bg-[#11161F] border border-white/[0.12] rounded-xl shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-4 border-b border-white/[0.08] bg-[#0B0F15] flex items-center justify-between">
          <div className="flex items-center gap-3">
            <BookOpen className="w-5 h-5 text-indigo-400" />
            <div>
              <h2 className="text-base font-bold text-white flex items-center gap-2">
                <span>{isFa ? 'راهنمای اصطلاحات فنی' : 'Technical Concept Dictionary'}</span>
                <span className="text-xs font-mono text-[#8B949E] tabular-nums">({entries.length})</span>
              </h2>
              <p className="text-xs text-[#8B949E]">
                {isFa
                  ? 'توضیح روان، مثال کاربردی و تعریف دقیق تمام اصطلاحات آزمایشگاه'
                  : 'Plain explanations, concrete examples, and formulas for all lab terms'}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="text-[#8B949E] hover:text-white p-1.5 rounded-lg hover:bg-white/[0.05] cursor-pointer transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Search & Filter */}
        <div className="p-4 border-b border-white/[0.08] bg-[#0B0F15] flex flex-col sm:flex-row items-center gap-3">
          <div className="relative w-full sm:w-64">
            <Search className="w-4 h-4 text-[#6E7681] absolute left-3 top-2.5 rtl:right-3 rtl:left-auto" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={isFa ? 'جستجو در اصطلاحات...' : 'Search terms...'}
              className="w-full bg-[#11161F] border border-white/[0.08] rounded-lg pl-9 pr-3 rtl:pr-9 rtl:pl-3 py-1.5 text-xs text-white placeholder-[#6E7681] focus:outline-none focus:border-indigo-500"
            />
          </div>

          <div className="flex items-center gap-1 overflow-x-auto w-full pb-1 sm:pb-0">
            {categories.map((c) => (
              <button
                key={c.id}
                onClick={() => setSelectedCategory(c.id)}
                className={`px-2.5 py-1.5 rounded-lg text-xs whitespace-nowrap cursor-pointer transition ${
                  selectedCategory === c.id
                    ? 'bg-indigo-600 text-white font-semibold'
                    : 'bg-[#11161F] text-[#8B949E] hover:text-white border border-white/[0.06]'
                }`}
              >
                {isFa ? c.labelFa : c.labelEn}
              </button>
            ))}
          </div>
        </div>

        {/* Split Content */}
        <div className="grid grid-cols-1 md:grid-cols-12 flex-1 overflow-hidden">
          <div className="md:col-span-5 border-r border-white/[0.08] rtl:border-r-0 rtl:border-l overflow-y-auto p-3 space-y-1.5 max-h-[60vh]">
            {filteredEntries.map((e) => {
              const isSelected = activeEntry.id === e.id;
              return (
                <button
                  key={e.id}
                  onClick={() => setSelectedTermId(e.id)}
                  className={`w-full text-right rtl:text-right ltr:text-left p-2.5 rounded-lg border transition flex items-center justify-between cursor-pointer ${
                    isSelected
                      ? 'border-indigo-500/70 bg-indigo-500/[0.09] text-white'
                      : 'border-white/[0.06] bg-[#0B0F15] text-[#8B949E] hover:text-white'
                  }`}
                >
                  <div>
                    <div className="text-xs font-semibold text-white">{e.termFa.split('(')[0].trim()}</div>
                    <div className="text-[10px] font-mono text-[#6E7681]" dir="ltr">
                      {e.termEn}
                    </div>
                  </div>
                  <span className="text-[10px] font-mono text-cyan-300 shrink-0">{e.categoryLabelFa}</span>
                </button>
              );
            })}
          </div>

          <div className="md:col-span-7 overflow-y-auto p-5 space-y-4 max-h-[60vh] bg-[#090C10]">
            {activeEntry && (
              <div className="space-y-4">
                <div className="border-b border-white/[0.08] pb-3">
                  <div className="flex items-center gap-2 text-[11px] font-mono text-indigo-300">
                    <span>{activeEntry.categoryLabelFa}</span>
                    {activeEntry.pronunciation && (
                      <span className="text-[#8B949E]" dir="ltr">
                        • {activeEntry.pronunciation}
                      </span>
                    )}
                  </div>
                  <h3 className="text-lg font-bold text-white mt-1">{activeEntry.termFa}</h3>
                  <p className="text-xs font-mono text-[#8B949E]" dir="ltr">
                    {activeEntry.termEn}
                  </p>
                </div>

                <div className="console-subpanel p-3.5 space-y-1 text-xs">
                  <h4 className="font-semibold text-amber-300 flex items-center gap-1.5">
                    <Info className="w-3.5 h-3.5" />
                    <span>{isFa ? 'به زبان ساده:' : 'Plain Explanation:'}</span>
                  </h4>
                  <p className="text-[#E6EDF3] leading-relaxed">{activeEntry.simpleExplanationFa}</p>
                </div>

                <div className="console-subpanel p-3.5 space-y-1 text-xs">
                  <h4 className="font-semibold text-emerald-300 flex items-center gap-1.5">
                    <Lightbulb className="w-3.5 h-3.5" />
                    <span>{isFa ? 'مثال کاربردی:' : 'Concrete Example:'}</span>
                  </h4>
                  <p className="text-[#E6EDF3] leading-relaxed">{activeEntry.concreteExampleFa}</p>
                </div>

                <div className="console-subpanel p-3.5 space-y-2 text-xs">
                  <h4 className="font-semibold text-indigo-300 flex items-center gap-1.5">
                    <FileCode className="w-3.5 h-3.5" />
                    <span>{isFa ? 'تعریف فنی و فرمول:' : 'Technical Details:'}</span>
                  </h4>
                  <p className="text-[#8B949E] leading-relaxed">{activeEntry.technicalDetailsFa}</p>
                  {activeEntry.formulaOrSyntax && (
                    <div
                      className="font-mono text-xs bg-[#090C10] p-2.5 rounded border border-white/[0.06] text-cyan-300 text-center"
                      dir="ltr"
                    >
                      {activeEntry.formulaOrSyntax}
                    </div>
                  )}
                </div>

                <div className="console-subpanel p-3.5 space-y-1 text-xs">
                  <h4 className="font-semibold text-violet-300 flex items-center gap-1.5">
                    <Target className="w-3.5 h-3.5" />
                    <span>{isFa ? 'کاربرد در این آزمایشگاه:' : 'Role in Lab:'}</span>
                  </h4>
                  <p className="text-[#8B949E] leading-relaxed">{activeEntry.futureKlRoleFa}</p>
                </div>

                {activeEntry.relatedTerms && activeEntry.relatedTerms.length > 0 && (
                  <div className="pt-2 border-t border-white/[0.08]">
                    <span className="text-xs text-[#8B949E] block mb-2">
                      {isFa ? 'مفاهیم مرتبط:' : 'Related Terms:'}
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {activeEntry.relatedTerms.map((relId) => {
                        const rel = GLOSSARY_DICTIONARY[relId];
                        if (!rel) return null;
                        return (
                          <button
                            key={relId}
                            onClick={() => setSelectedTermId(relId)}
                            className="px-2.5 py-1 rounded text-xs bg-[#11161F] hover:bg-indigo-600 text-[#E6EDF3] hover:text-white border border-white/[0.08] cursor-pointer transition"
                          >
                            {rel.termFa.split('(')[0].trim()}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="px-5 py-3 border-t border-white/[0.08] bg-[#0B0F15] flex items-center justify-between text-xs text-[#8B949E]">
          <span>
            {isFa
              ? 'نکته: با نگه داشتن موس روی اصطلاحات خط‌چین‌دار، توضیح کوتاه نمایش داده می‌شود.'
              : 'Tip: Hover over any underlined term anywhere in the app for a quick definition.'}
          </span>
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg bg-[#192231] hover:bg-[#232F44] text-white font-medium cursor-pointer transition"
          >
            {isFa ? 'بستن' : 'Close'}
          </button>
        </div>
      </div>
    </div>
  );
};
