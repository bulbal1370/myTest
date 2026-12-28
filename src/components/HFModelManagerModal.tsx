import React, { useState } from 'react';
import {
  Bot,
  ExternalLink,
  Search,
  Plus,
  Check,
  AlertCircle,
  Loader2,
  X
} from 'lucide-react';
import { HFModelConfig } from '../types';
import { fetchHFModelMetadata } from '../utils/hfHubApi';

interface HFModelManagerModalProps {
  isOpen: boolean;
  onClose: () => void;
  activeModel: HFModelConfig;
  onSelectModel: (model: HFModelConfig) => void;
  modelsList: HFModelConfig[];
  setModelsList: React.Dispatch<React.SetStateAction<HFModelConfig[]>>;
  lang: 'fa' | 'en';
}

export const HFModelManagerModal: React.FC<HFModelManagerModalProps> = ({
  isOpen,
  onClose,
  activeModel,
  onSelectModel,
  modelsList,
  setModelsList,
  lang
}) => {
  const isFa = lang === 'fa';

  const [searchFilter, setSearchFilter] = useState<string>('');
  const [categoryFilter, setCategoryFilter] = useState<'all' | 'light' | 'multilingual' | 'gqa'>('all');

  const [customRepoId, setCustomRepoId] = useState<string>('');
  const [isLoadingCustom, setIsLoadingCustom] = useState<boolean>(false);
  const [customError, setCustomError] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleAddCustomModel = async () => {
    const trimmed = customRepoId.trim();
    if (!trimmed) return;

    const existing = modelsList.find((m) => m.id.toLowerCase() === trimmed.toLowerCase());
    if (existing) {
      onSelectModel(existing);
      onClose();
      return;
    }

    setIsLoadingCustom(true);
    setCustomError(null);

    try {
      const newModel = await fetchHFModelMetadata(trimmed);
      setModelsList((prev) => [newModel, ...prev]);
      onSelectModel(newModel);
      setCustomRepoId('');
      setIsLoadingCustom(false);
    } catch {
      setCustomError(
        isFa ? 'خطا در دریافت اطلاعات مخزن از Hugging Face' : 'Failed to profile model from Hugging Face'
      );
      setIsLoadingCustom(false);
    }
  };

  const filteredModels = modelsList.filter((m) => {
    if (categoryFilter === 'light' && !m.isLightweight) return false;
    if (categoryFilter === 'multilingual' && m.persianFertility > 2.5) return false;
    if (categoryFilter === 'gqa' && m.attentionType !== 'GQA') return false;

    if (searchFilter) {
      const q = searchFilter.toLowerCase();
      return (
        m.name.toLowerCase().includes(q) ||
        m.id.toLowerCase().includes(q) ||
        m.family.toLowerCase().includes(q)
      );
    }
    return true;
  });

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div
        className="bg-[#11161F] border border-white/[0.12] rounded-xl w-full max-w-4xl max-h-[90vh] flex flex-col shadow-2xl overflow-hidden"
        dir={isFa ? 'rtl' : 'ltr'}
      >
        {/* Header */}
        <div className="px-5 py-4 border-b border-white/[0.08] flex items-center justify-between bg-[#0B0F15]">
          <div className="flex items-center gap-3">
            <Bot className="w-5 h-5 text-amber-400" />
            <div>
              <h3 className="text-base font-bold text-white">
                {isFa ? 'مدیریت مدل‌های Hugging Face' : 'Hugging Face Model Manager'}
              </h3>
              <p className="text-xs text-[#8B949E]">
                {isFa
                  ? 'انتخاب مدل فعال یا افزودن مخزن جدید از Hugging Face Hub'
                  : 'Select active model or profile a custom repo ID from Hugging Face Hub.'}
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-[#8B949E] hover:text-white hover:bg-white/[0.05] cursor-pointer transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Custom Model Input */}
        <div className="p-4 bg-[#0B0F15] border-b border-white/[0.08] space-y-2">
          <label className="text-xs font-medium text-[#E6EDF3] flex items-center gap-1.5">
            <Plus className="w-3.5 h-3.5 text-amber-400" />
            <span>{isFa ? 'افزودن مدل با شناسه Hugging Face:' : 'Add Custom Model Repo ID:'}</span>
          </label>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              type="text"
              placeholder="e.g. Qwen/Qwen3-0.6B, google/gemma-3-4b-it, allenai/Olmo-3-7B-Instruct"
              value={customRepoId}
              onChange={(e) => setCustomRepoId(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleAddCustomModel()}
              className="flex-1 text-xs px-3 py-2 rounded-lg bg-[#11161F] border border-white/[0.08] text-white focus:outline-none focus:border-amber-500 font-mono"
              dir="ltr"
            />
            <button
              onClick={handleAddCustomModel}
              disabled={isLoadingCustom || !customRepoId.trim()}
              className="px-4 py-2 rounded-lg text-xs font-semibold bg-amber-600 hover:bg-amber-500 text-white disabled:opacity-50 disabled:cursor-not-allowed transition flex items-center justify-center gap-1.5 cursor-pointer"
            >
              {isLoadingCustom ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>{isFa ? 'در حال دریافت...' : 'Loading...'}</span>
                </>
              ) : (
                <>
                  <Plus className="w-3.5 h-3.5" />
                  <span>{isFa ? 'افزودن مدل' : 'Load Model'}</span>
                </>
              )}
            </button>
          </div>
          {customError && (
            <p className="text-xs text-rose-400 flex items-center gap-1">
              <AlertCircle className="w-3.5 h-3.5" />
              <span>{customError}</span>
            </p>
          )}
        </div>

        {/* Filter & Search */}
        <div className="p-3 bg-[#11161F] border-b border-white/[0.08] flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'all', label: isFa ? 'همه مدل‌ها' : 'All' },
              { id: 'light', label: isFa ? 'سبک (≤ 1.5B)' : 'Lightweight' },
              { id: 'multilingual', label: isFa ? 'بهینه فارسی' : 'Persian Optimized' },
              { id: 'gqa', label: 'GQA' }
            ].map((cat) => (
              <button
                key={cat.id}
                onClick={() => setCategoryFilter(cat.id as any)}
                className={`px-2.5 py-1 rounded-lg transition cursor-pointer ${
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
            <Search className="w-3.5 h-3.5 absolute right-2.5 top-2.5 text-[#6E7681]" />
            <input
              type="text"
              placeholder={isFa ? 'جستجوی مدل...' : 'Search...'}
              value={searchFilter}
              onChange={(e) => setSearchFilter(e.target.value)}
              className="text-xs pr-8 pl-3 py-1.5 rounded-lg bg-[#0B0F15] border border-white/[0.08] text-white focus:outline-none focus:border-indigo-500 w-52"
            />
          </div>
        </div>

        {/* Models Grid */}
        <div className="flex-1 overflow-y-auto p-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {filteredModels.map((model) => {
              const isActive = activeModel.id === model.id;
              return (
                <div
                  key={model.id}
                  onClick={() => onSelectModel(model)}
                  className={`console-subpanel p-4 transition cursor-pointer flex flex-col justify-between space-y-3 border ${
                    isActive
                      ? 'border-amber-500/70 bg-amber-500/[0.07]'
                      : 'border-white/[0.07] hover:border-white/[0.18]'
                  }`}
                >
                  <div className="space-y-2">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <div className="font-semibold text-white text-xs sm:text-sm">{model.name}</div>
                        <a
                          href={model.hfUrl}
                          target="_blank"
                          rel="noreferrer"
                          onClick={(e) => e.stopPropagation()}
                          className="text-[11px] font-mono text-cyan-400 hover:underline flex items-center gap-1 mt-0.5"
                          dir="ltr"
                        >
                          <span>{model.id}</span>
                          <ExternalLink className="w-2.5 h-2.5" />
                        </a>
                      </div>

                      {isActive ? (
                        <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 font-semibold text-[11px] flex items-center gap-1 shrink-0">
                          <Check className="w-3 h-3" />
                          {isFa ? 'فعال' : 'Active'}
                        </span>
                      ) : (
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectModel(model);
                          }}
                          className="px-2.5 py-1 rounded text-[11px] bg-[#192231] hover:bg-[#243146] text-white transition cursor-pointer shrink-0"
                        >
                          {isFa ? 'انتخاب' : 'Select'}
                        </button>
                      )}
                    </div>

                    <p className="text-[11px] text-[#8B949E] leading-relaxed">
                      {isFa ? model.descriptionFa : model.descriptionEn}
                    </p>
                  </div>

                  <div className="grid grid-cols-3 gap-1.5 pt-2 border-t border-white/[0.06] text-[10px] font-mono text-[#8B949E] tabular-nums">
                    <div className="bg-[#090C10] p-1.5 rounded text-center">
                      <span className="text-[#6E7681] block">Params</span>
                      <span className="font-semibold text-amber-300">{model.paramSize}</span>
                    </div>
                    <div className="bg-[#090C10] p-1.5 rounded text-center">
                      <span className="text-[#6E7681] block">Kernel</span>
                      <span className="font-semibold text-indigo-300">
                        {model.attentionType} ({model.numKvHeads}H)
                      </span>
                    </div>
                    <div className="bg-[#090C10] p-1.5 rounded text-center">
                      <span className="text-[#6E7681] block">FA Fertility</span>
                      <span className={`font-semibold ${model.persianFertility <= 2 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {model.persianFertility}x
                      </span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Footer */}
        <div className="px-5 py-3.5 bg-[#0B0F15] border-t border-white/[0.08] flex flex-col sm:flex-row items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 text-[#8B949E]">
            <span>{isFa ? 'مدل فعال:' : 'Active Model:'}</span>
            <strong className="text-amber-300 font-mono">
              {activeModel.name} ({activeModel.paramSize})
            </strong>
          </div>
          <button
            onClick={onClose}
            className="w-full sm:w-auto px-4 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-semibold transition cursor-pointer"
          >
            {isFa ? 'تأیید و بستن' : 'Confirm'}
          </button>
        </div>
      </div>
    </div>
  );
};
