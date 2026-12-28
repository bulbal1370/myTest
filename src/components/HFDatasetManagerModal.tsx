import React, { useState } from 'react';
import {
  X,
  Database,
  Search,
  Plus,
  Check,
  Download,
  ExternalLink,
  AlertCircle,
  FileCode,
  Tag,
  Trash2,
  Loader2
} from 'lucide-react';
import { PromptSample } from '../types';
import { POPULAR_HF_DATASETS, fetchHFDatasetMetadata, HFDatasetInfo } from '../utils/hfDatasetApi';

interface HFDatasetManagerModalProps {
  isOpen: boolean;
  onClose: () => void;
  datasetList: PromptSample[];
  setDatasetList: React.Dispatch<React.SetStateAction<PromptSample[]>>;
  selectedDatasetId: string;
  onSelectDataset: (datasetId: string) => void;
  lang: 'fa' | 'en';
}

export const HFDatasetManagerModal: React.FC<HFDatasetManagerModalProps> = ({
  isOpen,
  onClose,
  datasetList,
  setDatasetList,
  selectedDatasetId,
  onSelectDataset,
  lang
}) => {
  const isFa = lang === 'fa';
  const [activeTab, setActiveTab] = useState<'presets' | 'custom_hf' | 'manage'>('presets');
  const [searchRepoId, setSearchRepoId] = useState<string>('');
  const [isFetching, setIsFetching] = useState<boolean>(false);
  const [fetchedInfo, setFetchedInfo] = useState<HFDatasetInfo | null>(null);
  const [fetchError, setFetchError] = useState<string | null>(null);

  const [selectedPromptCol, setSelectedPromptCol] = useState<string>('');
  const [selectedAnswerCol, setSelectedAnswerCol] = useState<string>('');
  const [customTitle, setCustomTitle] = useState<string>('');
  const [customCategory, setCustomCategory] = useState<PromptSample['category']>('math_hard_think');
  const [customLanguage, setCustomLanguage] = useState<'fa' | 'en'>('en');
  const [customHasThinking, setCustomHasThinking] = useState<boolean>(false);
  const [customHasTools, setCustomHasTools] = useState<boolean>(false);

  if (!isOpen) return null;

  const handleLoadPreset = (preset: (typeof POPULAR_HF_DATASETS)[0]) => {
    const newItems = preset.sampleItems.filter((item) => !datasetList.some((d) => d.id === item.id));
    if (newItems.length > 0) {
      setDatasetList((prev) => [...prev, ...newItems]);
    }
    if (preset.sampleItems[0]) {
      onSelectDataset(preset.sampleItems[0].id);
    }
    onClose();
  };

  const handleInspectDataset = async () => {
    if (!searchRepoId.trim()) return;
    setIsFetching(true);
    setFetchError(null);
    setFetchedInfo(null);

    try {
      const info = await fetchHFDatasetMetadata(searchRepoId.trim());
      setFetchedInfo(info);
      setCustomTitle(searchRepoId.trim().split('/').pop() || searchRepoId.trim());

      const promptCandidates = ['question', 'prompt', 'context', 'instruction', 'input', 'text', 'source'];
      const answerCandidates = ['answer', 'answers', 'output', 'response', 'ground_truth', 'completion', 'target'];

      const foundPrompt = info.features?.find((f) => promptCandidates.includes(f.toLowerCase())) || info.features?.[0] || 'question';
      const foundAnswer = info.features?.find((f) => answerCandidates.includes(f.toLowerCase())) || info.features?.[1] || 'answer';

      setSelectedPromptCol(foundPrompt);
      setSelectedAnswerCol(foundAnswer);

      if (searchRepoId.toLowerCase().includes('persian') || searchRepoId.toLowerCase().includes('fa')) {
        setCustomLanguage('fa');
        setCustomCategory('persian_fertility');
      } else if (searchRepoId.toLowerCase().includes('math') || searchRepoId.toLowerCase().includes('gsm')) {
        setCustomCategory('math_hard_think');
        setCustomHasThinking(true);
      } else if (searchRepoId.toLowerCase().includes('tool') || searchRepoId.toLowerCase().includes('berkeley')) {
        setCustomCategory('tool_call');
        setCustomHasTools(true);
      }
    } catch (err: any) {
      setFetchError(err.message || 'Error inspecting Hugging Face dataset repository.');
    } finally {
      setIsFetching(false);
    }
  };

  const handleImportCustom = () => {
    if (!fetchedInfo) return;

    const sampleRow = fetchedInfo.previewRows?.[0] || {};
    const promptText = String(sampleRow[selectedPromptCol] || `Sample benchmark prompt from ${fetchedInfo.id}`);
    const answerText = String(sampleRow[selectedAnswerCol] || `Ground truth target continuation.`);

    const newSample: PromptSample = {
      id: `hf_${fetchedInfo.id.replace(/[^a-zA-Z0-9_]/g, '_')}_${Date.now()}`,
      title: customTitle.trim() || fetchedInfo.id,
      titleFa: isFa ? `مجموعه داده ${customTitle}` : customTitle,
      category: customCategory,
      language: customLanguage,
      lengthType: promptText.length > 500 ? 'long' : promptText.length > 150 ? 'medium' : 'short',
      approxTokenCount: Math.round(promptText.split(/\s+/).length * (customLanguage === 'fa' ? 1.8 : 1.2)),
      prompt: promptText,
      fixedContinuation: answerText,
      evidenceIndices: [0, 1, 2, 3],
      needle: answerText.slice(0, 30),
      hasThinking: customHasThinking,
      thinkingTrace: customHasThinking
        ? '<thinking>\n1. Step 1 reasoning token sequence.\n2. Eviction boundary verified.\n</thinking>'
        : undefined,
      hasTools: customHasTools,
      description: `Imported directly from Hugging Face Hub repository (${fetchedInfo.id}).`
    };

    setDatasetList((prev) => [newSample, ...prev]);
    onSelectDataset(newSample.id);
    onClose();
  };

  const handleDeleteDataset = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setDatasetList((prev) => prev.filter((d) => d.id !== id));
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
      <div
        className="bg-[#11161F] border border-white/[0.12] rounded-xl w-full max-w-4xl max-h-[90vh] flex flex-col shadow-2xl overflow-hidden"
        dir={isFa ? 'rtl' : 'ltr'}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-white/[0.08] bg-[#0B0F15]">
          <div className="flex items-center gap-3">
            <Database className="w-5 h-5 text-cyan-400" />
            <div>
              <h2 className="text-base font-bold text-white">
                {isFa ? 'مدیریت دیتاست‌های Hugging Face' : 'Hugging Face Dataset Manager'}
              </h2>
              <p className="text-xs text-[#8B949E]">
                {isFa
                  ? 'انتخاب دیتاست‌های آماده یا وارد کردن مستقیم دیتاست از Hugging Face Hub'
                  : 'Load standard benchmarks or import any custom dataset from Hugging Face'}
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

        {/* Tab Switcher */}
        <div className="flex border-b border-white/[0.08] bg-[#0B0F15] px-5 pt-2 gap-1 text-xs">
          <button
            onClick={() => setActiveTab('presets')}
            className={`px-3.5 py-2 font-medium border-b-2 transition cursor-pointer ${
              activeTab === 'presets'
                ? 'border-cyan-500 text-cyan-300'
                : 'border-transparent text-[#8B949E] hover:text-white'
            }`}
          >
            {isFa ? 'دیتاست‌های آماده' : 'Standard Benchmarks'}
          </button>
          <button
            onClick={() => setActiveTab('custom_hf')}
            className={`px-3.5 py-2 font-medium border-b-2 transition cursor-pointer flex items-center gap-1.5 ${
              activeTab === 'custom_hf'
                ? 'border-cyan-500 text-cyan-300'
                : 'border-transparent text-[#8B949E] hover:text-white'
            }`}
          >
            <Search className="w-3.5 h-3.5" />
            <span>{isFa ? 'افزودن از Hugging Face' : 'Import from HF Hub'}</span>
          </button>
          <button
            onClick={() => setActiveTab('manage')}
            className={`px-3.5 py-2 font-medium border-b-2 transition cursor-pointer flex items-center gap-1.5 ${
              activeTab === 'manage'
                ? 'border-cyan-500 text-cyan-300'
                : 'border-transparent text-[#8B949E] hover:text-white'
            }`}
          >
            <Tag className="w-3.5 h-3.5" />
            <span>
              {isFa ? `دیتاست‌های فعال (${datasetList.length})` : `Active (${datasetList.length})`}
            </span>
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {/* TAB 1: PRESETS */}
          {activeTab === 'presets' && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              {POPULAR_HF_DATASETS.map((preset) => {
                const isAlreadyAdded = preset.sampleItems.every((s) => datasetList.some((d) => d.id === s.id));
                return (
                  <div key={preset.id} className="console-subpanel p-4 flex flex-col justify-between space-y-3">
                    <div className="space-y-1.5">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <span className="text-[10px] font-mono text-cyan-400" dir="ltr">
                            {preset.id}
                          </span>
                          <h3 className="font-semibold text-white text-sm mt-0.5">
                            {isFa ? preset.nameFa : preset.name}
                          </h3>
                        </div>
                        <span className="text-[10px] font-mono uppercase text-amber-300">
                          {preset.language}
                        </span>
                      </div>
                      <p className="text-xs text-[#8B949E] leading-relaxed">
                        {isFa ? preset.descriptionFa : preset.description}
                      </p>
                      <div className="text-[10px] font-mono text-[#6E7681]">
                        {preset.category} • {preset.sampleItems.length} {isFa ? 'نمونه' : 'samples'}
                      </div>
                    </div>

                    <div className="pt-2.5 border-t border-white/[0.06] flex items-center justify-between text-xs">
                      <a
                        href={`https://huggingface.co/datasets/${preset.id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[11px] text-[#8B949E] hover:text-cyan-400 flex items-center gap-1"
                      >
                        <span>HF Hub</span>
                        <ExternalLink className="w-3 h-3" />
                      </a>
                      <button
                        onClick={() => handleLoadPreset(preset)}
                        className="px-3 py-1.5 rounded-lg font-semibold bg-cyan-600 hover:bg-cyan-500 text-white transition flex items-center gap-1.5 cursor-pointer"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>{isAlreadyAdded ? (isFa ? 'انتخاب' : 'Select') : isFa ? 'بارگذاری' : 'Import'}</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* TAB 2: CUSTOM HF */}
          {activeTab === 'custom_hf' && (
            <div className="space-y-4">
              <div className="console-subpanel p-4 space-y-3">
                <label className="block text-xs font-medium text-[#E6EDF3]">
                  {isFa ? 'شناسه مخزن دیتاست در Hugging Face:' : 'Hugging Face Dataset Repo ID:'}
                </label>
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={searchRepoId}
                    onChange={(e) => setSearchRepoId(e.target.value)}
                    placeholder="openai/gsm8k, SajjadAyoubi/persian_qa, THUDM/LongBench"
                    className="flex-1 bg-[#11161F] border border-white/[0.08] rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-cyan-500 font-mono"
                    dir="ltr"
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleInspectDataset();
                    }}
                  />
                  <button
                    onClick={handleInspectDataset}
                    disabled={isFetching || !searchRepoId.trim()}
                    className="px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white transition flex items-center gap-1.5 cursor-pointer"
                  >
                    {isFetching ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
                    <span>{isFa ? 'بررسی ستون‌ها' : 'Inspect'}</span>
                  </button>
                </div>
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-[#8B949E]">
                  <span>{isFa ? 'نمونه‌ها:' : 'Examples:'}</span>
                  {['openai/gsm8k', 'THUDM/LongBench', 'SajjadAyoubi/persian_qa', 'tatsu-lab/alpaca'].map((s) => (
                    <button
                      key={s}
                      onClick={() => setSearchRepoId(s)}
                      className="text-cyan-400 hover:underline font-mono text-[10px] cursor-pointer"
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>

              {fetchError && (
                <div className="console-subpanel border-rose-500/40 text-rose-300 p-3 text-xs flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                  <span>{fetchError}</span>
                </div>
              )}

              {fetchedInfo && (
                <div className="console-subpanel border-cyan-500/35 p-4 space-y-4">
                  <div className="flex items-start justify-between pb-3 border-b border-white/[0.08]">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-semibold text-white text-sm font-mono" dir="ltr">
                          {fetchedInfo.id}
                        </span>
                        <a
                          href={`https://huggingface.co/datasets/${fetchedInfo.id}`}
                          target="_blank"
                          rel="noreferrer"
                          className="text-cyan-400"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </a>
                      </div>
                      <p className="text-xs text-[#8B949E] mt-1">{fetchedInfo.description}</p>
                    </div>
                    <div className="text-[11px] font-mono text-[#8B949E] tabular-nums">
                      Likes: {fetchedInfo.likes || 0} • Downloads: {fetchedInfo.downloads || 0}
                    </div>
                  </div>

                  <div className="space-y-3">
                    <h4 className="text-xs font-semibold text-cyan-300 flex items-center gap-1.5">
                      <FileCode className="w-3.5 h-3.5" />
                      <span>{isFa ? 'نگاشت ستون‌های دیتاست:' : 'Column Mapping:'}</span>
                    </h4>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                      <div className="space-y-1">
                        <label className="text-[#E6EDF3]">{isFa ? 'ستون Prompt:' : 'Prompt Column:'}</label>
                        <select
                          value={selectedPromptCol}
                          onChange={(e) => setSelectedPromptCol(e.target.value)}
                          className="w-full bg-[#11161F] border border-white/[0.08] rounded-lg px-2.5 py-1.5 text-white font-mono"
                        >
                          {fetchedInfo.features?.map((feat) => (
                            <option key={feat} value={feat}>
                              {feat}
                            </option>
                          ))}
                        </select>
                      </div>

                      <div className="space-y-1">
                        <label className="text-[#E6EDF3]">{isFa ? 'ستون پاسخ مرجع:' : 'Target Column:'}</label>
                        <select
                          value={selectedAnswerCol}
                          onChange={(e) => setSelectedAnswerCol(e.target.value)}
                          className="w-full bg-[#11161F] border border-white/[0.08] rounded-lg px-2.5 py-1.5 text-white font-mono"
                        >
                          {fetchedInfo.features?.map((feat) => (
                            <option key={feat} value={feat}>
                              {feat}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                      <div>
                        <label className="text-[11px] text-[#8B949E] block mb-1">
                          {isFa ? 'دسته:' : 'Category:'}
                        </label>
                        <select
                          value={customCategory}
                          onChange={(e) => setCustomCategory(e.target.value as any)}
                          className="w-full bg-[#11161F] border border-white/[0.08] rounded-lg px-2.5 py-1.5 text-white"
                        >
                          <option value="math_hard_think">{"Math (<thinking>)"}</option>
                          <option value="synth_niah">NIAH</option>
                          <option value="tool_call">Tool Call</option>
                          <option value="persian_fertility">Persian Fertility</option>
                          <option value="chat_multiturn">Multi-turn Chat</option>
                          <option value="code">Code</option>
                          <option value="custom">Custom</option>
                        </select>
                      </div>

                      <div>
                        <label className="text-[11px] text-[#8B949E] block mb-1">
                          {isFa ? 'زبان:' : 'Language:'}
                        </label>
                        <select
                          value={customLanguage}
                          onChange={(e) => setCustomLanguage(e.target.value as any)}
                          className="w-full bg-[#11161F] border border-white/[0.08] rounded-lg px-2.5 py-1.5 text-white"
                        >
                          <option value="en">English</option>
                          <option value="fa">فارسی</option>
                        </select>
                      </div>

                      <div className="flex items-center gap-3 pt-4">
                        <label className="flex items-center gap-1.5 text-xs text-[#E6EDF3] cursor-pointer">
                          <input
                            type="checkbox"
                            checked={customHasThinking}
                            onChange={(e) => setCustomHasThinking(e.target.checked)}
                            className="accent-cyan-500"
                          />
                          <span>Thinking</span>
                        </label>
                        <label className="flex items-center gap-1.5 text-xs text-[#E6EDF3] cursor-pointer">
                          <input
                            type="checkbox"
                            checked={customHasTools}
                            onChange={(e) => setCustomHasTools(e.target.checked)}
                            className="accent-cyan-500"
                          />
                          <span>Tools</span>
                        </label>
                      </div>
                    </div>
                  </div>

                  {fetchedInfo.previewRows && fetchedInfo.previewRows[0] && (
                    <div className="bg-[#090C10] p-3 rounded border border-white/[0.06] space-y-1.5 text-xs font-mono">
                      <div className="text-[#E6EDF3] line-clamp-2">
                        <span className="text-cyan-400">PROMPT: </span>
                        {String(fetchedInfo.previewRows[0][selectedPromptCol] || '')}
                      </div>
                      <div className="text-[#E6EDF3] line-clamp-2">
                        <span className="text-emerald-400">ANSWER: </span>
                        {String(fetchedInfo.previewRows[0][selectedAnswerCol] || '')}
                      </div>
                    </div>
                  )}

                  <div className="flex justify-end">
                    <button
                      onClick={handleImportCustom}
                      className="px-4 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white transition flex items-center gap-1.5 cursor-pointer"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>{isFa ? 'افزودن و انتخاب' : 'Add & Evaluate'}</span>
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* TAB 3: MANAGE */}
          {activeTab === 'manage' && (
            <div className="space-y-2.5 max-h-96 overflow-y-auto">
              {datasetList.map((item) => {
                const isSelected = item.id === selectedDatasetId;
                return (
                  <div
                    key={item.id}
                    onClick={() => {
                      onSelectDataset(item.id);
                      onClose();
                    }}
                    className={`console-subpanel p-3.5 cursor-pointer transition flex items-center justify-between border ${
                      isSelected ? 'border-cyan-500/70 bg-cyan-500/[0.08]' : 'border-white/[0.07] hover:border-white/[0.18]'
                    }`}
                  >
                    <div className="space-y-1">
                      <div className="flex items-center gap-2 text-xs">
                        <span className="font-semibold text-white">
                          {isFa ? item.titleFa || item.title : item.title}
                        </span>
                        <span className="font-mono text-[10px] text-amber-300 uppercase">{item.language}</span>
                        <span className="font-mono text-[10px] text-[#8B949E] tabular-nums">
                          ~{item.approxTokenCount} tok
                        </span>
                      </div>
                      <p className="text-[11px] text-[#8B949E] line-clamp-1">{item.description}</p>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      {isSelected ? (
                        <span className="flex items-center gap-1 text-xs text-cyan-400 font-semibold">
                          <Check className="w-3.5 h-3.5" />
                          {isFa ? 'فعال' : 'Active'}
                        </span>
                      ) : (
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectDataset(item.id);
                            onClose();
                          }}
                          className="px-2.5 py-1 rounded text-xs bg-[#192231] hover:bg-[#243146] text-white cursor-pointer"
                        >
                          {isFa ? 'انتخاب' : 'Select'}
                        </button>
                      )}
                      {item.id.startsWith('hf_') && (
                        <button
                          onClick={(e) => handleDeleteDataset(item.id, e)}
                          className="p-1 text-[#8B949E] hover:text-rose-400 cursor-pointer"
                          title={isFa ? 'حذف' : 'Delete'}
                        >
                          <Trash2 className="w-4 h-4" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
