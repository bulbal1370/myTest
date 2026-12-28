import React, { useState } from 'react';
import {
  Sparkles,
  FlaskConical,
  BarChart3,
  FileText,
  BrainCircuit,
  ListOrdered,
  BookOpen,
  Eye,
  Check,
  Palette,
  Bot,
  Cpu,
  Database,
  Activity,
  X
} from 'lucide-react';
import { AccessibilitySettings, ColorBlindMode, HFModelConfig } from '../types';

export interface NavGroup {
  groupId: string;
  groupTitleFa: string;
  groupTitleEn: string;
  items: {
    id: string;
    labelFa: string;
    labelEn: string;
    subFa: string;
    subEn: string;
    icon: React.ComponentType<{ className?: string }>;
  }[];
}

export const WORKSPACE_NAV_GROUPS: NavGroup[] = [
  {
    groupId: 'lab',
    groupTitleFa: 'آزمایشگاه',
    groupTitleEn: 'Lab & Eval',
    items: [
      {
        id: 'playground',
        labelFa: 'Playground',
        labelEn: 'Playground',
        subFa: 'تست Future-KL و حساسیت',
        subEn: 'Future-KL & Sensitivity',
        icon: FlaskConical,
      },
      {
        id: 'benchmark',
        labelFa: 'Benchmark',
        labelEn: 'Benchmark',
        subFa: 'مقایسه ۲۵ روش',
        subEn: 'Compare 25 Methods',
        icon: BarChart3,
      },
      {
        id: 'generation',
        labelFa: 'Text Generation',
        labelEn: 'Text Generation',
        subFa: 'اثر روی متن خروجی',
        subEn: 'Output Quality & Diff',
        icon: Sparkles,
      },
    ],
  },
  {
    groupId: 'arch',
    groupTitleFa: 'معماری کش',
    groupTitleEn: 'Cache & Stress',
    items: [
      {
        id: 'architecture',
        labelFa: 'KV & Attention',
        labelEn: 'KV & Attention',
        subFa: 'ماتریس لایه‌ها، GQA و Mask',
        subEn: 'Layers, GQA & 4D Mask',
        icon: Cpu,
      },
      {
        id: 'stress',
        labelFa: 'Stress & VRAM',
        labelEn: 'Stress & VRAM',
        subFa: 'طول متن تا 131k و Quantize',
        subEn: 'VRAM & Quantization',
        icon: Activity,
      },
    ],
  },
  {
    groupId: 'research',
    groupTitleFa: 'اسناد و پژوهش',
    groupTitleEn: 'Research',
    items: [
      {
        id: 'findings',
        labelFa: 'Findings & Report',
        labelEn: 'Findings & Report',
        subFa: 'راستی‌آزمایی، ۳۰ آزمایش و ۱۶ مدل Rasbt',
        subEn: 'Self-Check, 30 Tests & 16 Models',
        icon: ListOrdered,
      },
      {
        id: 'insights',
        labelFa: 'Deep Insights',
        labelEn: 'Deep Insights',
        subFa: 'تحلیل evict/remove و فارسی',
        subEn: 'evict/remove & Fertility',
        icon: BrainCircuit,
      },
      {
        id: 'imozuru',
        labelFa: 'Primary Sources',
        labelEn: 'Primary Sources',
        subFa: 'نقل‌قول و منابع مقالات',
        subEn: 'Verbatim Quotes & Lineage',
        icon: BookOpen,
      },
      {
        id: 'proposal',
        labelFa: 'Proposal Studio',
        labelEn: 'Proposal Studio',
        subFa: 'خروجی LaTeX و متن',
        subEn: 'Draft & LaTeX Export',
        icon: FileText,
      },
    ],
  },
];

interface HeaderProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  lang: 'fa' | 'en';
  setLang: (lang: 'fa' | 'en') => void;
  onOpenProposalExport: () => void;
  onOpenGlossary?: () => void;
  accessibility: AccessibilitySettings;
  setAccessibility: React.Dispatch<React.SetStateAction<AccessibilitySettings>>;
  activeModel: HFModelConfig;
  onOpenModelManager: () => void;
  onOpenDatasetManager: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  lang,
  setLang,
  onOpenGlossary,
  accessibility,
  setAccessibility,
  activeModel,
  onOpenModelManager,
  onOpenDatasetManager,
}) => {
  const isFa = lang === 'fa';
  const [showAccessibilityMenu, setShowAccessibilityMenu] = useState<boolean>(false);

  const colorBlindModes: {
    id: ColorBlindMode;
    labelFa: string;
    labelEn: string;
    descFa: string;
    descEn: string;
    colorDot: string;
  }[] = [
    {
      id: 'standard',
      labelFa: 'پالت پیش‌فرض (Standard)',
      labelEn: 'Standard Palette',
      descFa: 'رنگ‌بندی استاندارد سبز، آبی و کهربایی',
      descEn: 'Standard semantic color scale',
      colorDot: 'bg-emerald-500',
    },
    {
      id: 'deuteranopia',
      labelFa: 'کوررنگی قرمز-سبز (Okabe-Ito)',
      labelEn: 'Red-Green (Okabe-Ito)',
      descFa: 'آبی و نارنجی با کنتراست بالا بدون تکیه به قرمز/سبز',
      descEn: 'High-contrast blue/orange palette',
      colorDot: 'bg-blue-500',
    },
    {
      id: 'tritanopia',
      labelFa: 'کوررنگی آبی-زرد (Tritanopia)',
      labelEn: 'Blue-Yellow (Tritanopia)',
      descFa: 'پالت فیروزه‌ای و سرخابی با تفکیک روشن',
      descEn: 'Teal and magenta separation',
      colorDot: 'bg-fuchsia-500',
    },
    {
      id: 'high_contrast',
      labelFa: 'کنتراست بالا (High Contrast)',
      labelEn: 'High Contrast',
      descFa: 'بافت مرزبندی صریح و رنگ زرد/سفید پرتضاد',
      descEn: 'Pure high contrast with dashed borders',
      colorDot: 'bg-yellow-400',
    },
  ];

  const simulationOptions = [
    { id: 'none', label: isFa ? 'بدون فیلتر شبیه‌ساز' : 'No Simulation' },
    { id: 'deuteranopia', label: 'Deuteranopia' },
    { id: 'protanopia', label: 'Protanopia' },
    { id: 'tritanopia', label: 'Tritanopia' },
    { id: 'achromatopsia', label: 'Achromatopsia' },
  ];

  return (
    <header className="sticky top-0 z-50 h-14 border-b border-white/[0.08] bg-[#090C10]/95 backdrop-blur-md">
      <div className="max-w-[1440px] mx-auto h-full px-4 sm:px-6 flex items-center justify-between gap-6">
        {/* Zone 1: Clean Single-Line Brand Wordmark */}
        <div className="flex items-center gap-3 shrink-0">
          <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center text-white font-bold text-sm tracking-tight">
            Ψ
          </div>
          <span className="font-bold text-base text-white tracking-tight whitespace-nowrap">
            Future-KL Studio
          </span>
        </div>

        {/* Zone 2: Active Context Selectors (Model & Dataset) */}
        <div className="hidden md:flex items-center gap-2">
          <button
            onClick={onOpenModelManager}
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs bg-[#11161F] hover:bg-[#18202D] text-slate-200 border border-white/[0.08] transition cursor-pointer whitespace-nowrap"
            title={isFa ? 'تغییر یا انتخاب مدل از Hugging Face' : 'Select active HF model'}
          >
            <Bot className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
            <span className="font-mono text-slate-100 font-medium">
              {activeModel.name.split('(')[0].trim()}
            </span>
            <span className="text-slate-500">·</span>
            <span className="font-mono text-slate-400">{activeModel.paramSize}</span>
          </button>

          <button
            onClick={onOpenDatasetManager}
            className="flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs bg-[#11161F] hover:bg-[#18202D] text-slate-200 border border-white/[0.08] transition cursor-pointer whitespace-nowrap"
            title={isFa ? 'مدیریت Prompt ها و Dataset های HF' : 'Manage prompts & HF datasets'}
          >
            <Database className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
            <span>{isFa ? 'Datasets' : 'Datasets'}</span>
          </button>
        </div>

        {/* Zone 3: Utilities */}
        <div className="flex items-center gap-2 relative shrink-0">
          {onOpenGlossary && (
            <button
              onClick={onOpenGlossary}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-[#11161F] hover:bg-[#18202D] text-slate-200 border border-white/[0.08] transition cursor-pointer whitespace-nowrap"
            >
              <BookOpen className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <span className="hidden sm:inline">{isFa ? 'واژه‌نامه (Glossary)' : 'Glossary'}</span>
            </button>
          )}

          {/* Accessibility Menu */}
          <div className="relative">
            <button
              onClick={() => setShowAccessibilityMenu(!showAccessibilityMenu)}
              className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition cursor-pointer whitespace-nowrap ${
                accessibility.mode !== 'standard' || accessibility.simulationFilter !== 'none'
                  ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                  : 'bg-[#11161F] hover:bg-[#18202D] text-slate-300 border-white/[0.08]'
              }`}
              title={isFa ? 'تنظیمات دید رنگی (Color-Blind Mode)' : 'Color-Blind Accessibility'}
            >
              <Eye className="w-3.5 h-3.5 text-slate-400 shrink-0" />
              <span className="hidden lg:inline">{isFa ? 'دید رنگی' : 'Vision'}</span>
            </button>

            {showAccessibilityMenu && (
              <div
                className="absolute left-0 rtl:left-0 ltr:right-0 mt-2 w-80 bg-[#11161F] border border-white/[0.12] rounded-xl p-4 shadow-2xl z-50 space-y-3 text-xs"
                dir={isFa ? 'rtl' : 'ltr'}
              >
                <div className="flex items-center justify-between border-b border-white/[0.08] pb-2">
                  <span className="font-semibold text-white flex items-center gap-1.5">
                    <Palette className="w-4 h-4 text-indigo-400" />
                    {isFa ? 'تنظیمات پالت و کوررنگی' : 'Color Vision Settings'}
                  </span>
                  <button
                    onClick={() => setShowAccessibilityMenu(false)}
                    className="text-slate-400 hover:text-white cursor-pointer p-1"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="space-y-1.5">
                  {colorBlindModes.map((m) => {
                    const isCurrent = accessibility.mode === m.id;
                    return (
                      <button
                        key={m.id}
                        onClick={() => setAccessibility((prev) => ({ ...prev, mode: m.id }))}
                        className={`w-full text-start p-2.5 rounded-lg border transition cursor-pointer flex items-start gap-2.5 ${
                          isCurrent
                            ? 'bg-indigo-500/15 border-indigo-500/50 text-white'
                            : 'bg-[#0B0F15] border-white/[0.06] text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        <span className={`w-2.5 h-2.5 rounded-full mt-1 shrink-0 ${m.colorDot}`} />
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center justify-between">
                            <span className="font-medium text-slate-200">{isFa ? m.labelFa : m.labelEn}</span>
                            {isCurrent && <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" />}
                          </div>
                          <p className="text-[11px] text-slate-400 mt-0.5">{isFa ? m.descFa : m.descEn}</p>
                        </div>
                      </button>
                    );
                  })}
                </div>

                <div className="pt-2 border-t border-white/[0.08] flex items-center justify-between">
                  <span className="text-slate-300">{isFa ? 'نمایش علائم کنار رنگ [✓ / ✗]' : 'Show symbols [✓ / ✗]'}</span>
                  <input
                    type="checkbox"
                    checked={accessibility.showSymbols}
                    onChange={(e) => setAccessibility((prev) => ({ ...prev, showSymbols: e.target.checked }))}
                    className="w-4 h-4 accent-indigo-500 cursor-pointer"
                  />
                </div>

                <div className="pt-2 border-t border-white/[0.08] space-y-1.5">
                  <label className="text-[11px] text-slate-400 block">
                    {isFa ? 'شبیه‌ساز دید صفحه:' : 'Screen Vision Filter:'}
                  </label>
                  <select
                    value={accessibility.simulationFilter}
                    onChange={(e) =>
                      setAccessibility((prev) => ({ ...prev, simulationFilter: e.target.value as any }))
                    }
                    className="w-full text-xs p-2 rounded-lg bg-[#0B0F15] border border-white/[0.1] text-slate-200 cursor-pointer"
                  >
                    {simulationOptions.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}
          </div>

          <button
            onClick={() => setLang(isFa ? 'en' : 'fa')}
            className="px-3 py-1.5 rounded-lg text-xs font-medium bg-[#11161F] hover:bg-[#18202D] text-slate-200 border border-white/[0.08] transition cursor-pointer whitespace-nowrap"
          >
            {isFa ? 'EN' : 'فارسی'}
          </button>
        </div>
      </div>
    </header>
  );
};

interface WorkspaceSidebarProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  lang: 'fa' | 'en';
  activeModel: HFModelConfig;
  onOpenModelManager: () => void;
  onOpenDatasetManager: () => void;
}

export const WorkspaceSidebar: React.FC<WorkspaceSidebarProps> = ({
  activeTab,
  setActiveTab,
  lang,
  activeModel,
  onOpenModelManager,
  onOpenDatasetManager,
}) => {
  const isFa = lang === 'fa';

  return (
    <>
      {/* Desktop Grouped Sidebar */}
      <aside className="hidden lg:flex flex-col w-60 shrink-0 border-e border-white/[0.08] bg-[#0B0F15]/70 min-h-[calc(100vh-3.5rem)] px-3 py-5 justify-between">
        <div className="space-y-6">
          {WORKSPACE_NAV_GROUPS.map((group) => (
            <div key={group.groupId} className="space-y-1.5">
              <div className="px-2.5 text-[11px] font-semibold text-slate-500">
                {isFa ? group.groupTitleFa : group.groupTitleEn}
              </div>
              <nav className="space-y-1">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const isActive = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActiveTab(item.id)}
                      className={`w-full flex items-start gap-2.5 px-2.5 py-2 rounded-lg text-start transition cursor-pointer ${
                        isActive
                          ? 'bg-indigo-600/15 text-white border border-indigo-500/30'
                          : 'text-slate-400 hover:text-slate-100 hover:bg-white/[0.04] border border-transparent'
                      }`}
                    >
                      <Icon
                        className={`w-4 h-4 mt-0.5 shrink-0 ${
                          isActive ? 'text-indigo-400' : 'text-slate-500'
                        }`}
                      />
                      <div className="min-w-0 flex-1">
                        <div className="text-xs font-semibold leading-tight truncate">
                          {isFa ? item.labelFa : item.labelEn}
                        </div>
                        <div className="text-[11px] text-slate-500 mt-0.5 leading-tight truncate">
                          {isFa ? item.subFa : item.subEn}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </nav>
            </div>
          ))}
        </div>

        {/* Bottom Quiet Context Card */}
        <div className="pt-4 border-t border-white/[0.06] space-y-2 text-xs">
          <button
            onClick={onOpenModelManager}
            className="w-full text-start px-3 py-2 rounded-lg bg-[#11161F] hover:bg-[#161E2B] border border-white/[0.07] transition cursor-pointer"
          >
            <div className="text-[11px] text-slate-500">{isFa ? 'مدل فعال' : 'Active Model'}</div>
            <div className="font-mono text-xs text-slate-200 font-medium truncate mt-0.5">
              {activeModel.name}
            </div>
          </button>
        </div>
      </aside>

      {/* Mobile Compact Scrollable Tab Strip */}
      <div className="lg:hidden border-b border-white/[0.08] bg-[#0B0F15] px-3 py-2 overflow-x-auto no-scrollbar">
        <div className="flex items-center gap-1.5 min-w-max">
          <button
            onClick={onOpenModelManager}
            className="px-2.5 py-1.5 rounded-lg text-xs font-mono bg-[#11161F] border border-white/[0.08] text-slate-300 shrink-0 whitespace-nowrap"
          >
            {activeModel.name.split('(')[0].trim()}
          </button>
          <button
            onClick={onOpenDatasetManager}
            className="px-2.5 py-1.5 rounded-lg text-xs bg-[#11161F] border border-white/[0.08] text-cyan-300 shrink-0 whitespace-nowrap"
          >
            Datasets
          </button>
          {WORKSPACE_NAV_GROUPS.flatMap((g) => g.items).map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap shrink-0 transition cursor-pointer ${
                  isActive
                    ? 'bg-indigo-600 text-white'
                    : 'bg-[#11161F] text-slate-400 hover:text-white'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{isFa ? item.labelFa : item.labelEn}</span>
              </button>
            );
          })}
        </div>
      </div>
    </>
  );
};
