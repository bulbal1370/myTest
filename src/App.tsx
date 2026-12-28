import React, { useState, useMemo, useEffect } from 'react';
import { Header, WorkspaceSidebar } from './components/Header';
import { PlaygroundTab } from './components/PlaygroundTab';
import { BenchmarkTab } from './components/BenchmarkTab';
import { KVCacheArchitectureInspector } from './components/KVCacheArchitectureInspector';
import { StressTestingTab } from './components/StressTestingTab';
import { DeepInsightsTab } from './components/DeepInsightsTab';
import { ProposalStudioTab } from './components/ProposalStudioTab';
import { FindingsTab } from './components/FindingsTab';
import { GenerationImpactTab } from './components/GenerationImpactTab';
import { ImozuruDeepResearchTab } from './components/ImozuruDeepResearchTab';
import { GlobalGlossaryModal } from './components/GlobalGlossaryModal';
import {
  AccessibilitySettings,
  HFModelConfig,
  InterventionScheme,
  DivergenceMetric,
  NormalizationMethod,
  PromptSample,
} from './types';
import { DEFAULT_ACCESSIBILITY, COLORBLIND_SVG_FILTERS } from './utils/accessibility';
import { DEFAULT_HF_MODELS } from './data/hfModels';
import { BENCHMARK_DATASETS } from './data/datasets';
import { runFutureKlSimulation } from './utils/futureKlEngine';
import { HFModelManagerModal } from './components/HFModelManagerModal';
import { HFDatasetManagerModal } from './components/HFDatasetManagerModal';
import { Eye, SlidersHorizontal } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState<string>('playground');
  const [lang, setLang] = useState<'fa' | 'en'>('fa');
  const [accessibility, setAccessibility] = useState<AccessibilitySettings>(DEFAULT_ACCESSIBILITY);

  useEffect(() => {
    document.documentElement.dir = lang === 'fa' ? 'rtl' : 'ltr';
    document.documentElement.lang = lang;
  }, [lang]);

  // Hugging Face Models State
  const [modelsList, setModelsList] = useState<HFModelConfig[]>(DEFAULT_HF_MODELS);
  const [activeModel, setActiveModel] = useState<HFModelConfig>(DEFAULT_HF_MODELS[0]);
  const [showHFModal, setShowHFModal] = useState<boolean>(false);

  // Hugging Face Datasets State
  const [datasetList, setDatasetList] = useState<PromptSample[]>(() => {
    try {
      const saved = localStorage.getItem('futurekl_datasets');
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {}
    return BENCHMARK_DATASETS;
  });
  const [showHFDatasetModal, setShowHFDatasetModal] = useState<boolean>(false);
  const [showGlossaryModal, setShowGlossaryModal] = useState<boolean>(false);

  useEffect(() => {
    try {
      localStorage.setItem('futurekl_datasets', JSON.stringify(datasetList));
    } catch {}
  }, [datasetList]);

  // Shared Dataset & Input State across tabs
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('math_thinking_chain');
  const [isCustom, setIsCustom] = useState<boolean>(false);
  const [customPromptText, setCustomPromptText] = useState<string>('');
  const [customReferenceY, setCustomReferenceY] = useState<string>('');
  const [customHasThinking, setCustomHasThinking] = useState<boolean>(true);
  const [customHasTools, setCustomHasTools] = useState<boolean>(false);

  // Shared Hyperparameters
  const [mHorizon, setMHorizon] = useState<number>(100);
  const [budgetPercent, setBudgetPercent] = useState<number>(20);
  const [intervention, setIntervention] = useState<InterventionScheme>('evict');
  const [metric, setMetric] = useState<DivergenceMetric>('kl');
  const [normalization, setNormalization] = useState<NormalizationMethod>('max');
  const [temperature, setTemperature] = useState<number>(1.0);
  const [sinkCount, setSinkCount] = useState<number>(4);

  const isFa = lang === 'fa';

  const activePrompt: PromptSample = useMemo(() => {
    if (isCustom && customPromptText.trim()) {
      const isPersian = /[\u0600-\u06FF]/.test(customPromptText);
      return {
        id: 'custom_input',
        title: 'Custom Prompt',
        titleFa: 'Prompt سفارشی شما',
        category: 'custom',
        language: isPersian ? 'fa' : 'en',
        lengthType: customPromptText.length > 500 ? 'long' : customPromptText.length > 150 ? 'medium' : 'short',
        approxTokenCount: Math.round(customPromptText.split(/\s+/).length * (isPersian ? 1.8 : 1.2)),
        prompt: customPromptText,
        fixedContinuation:
          customReferenceY.trim() ||
          (isFa ? 'پاسخ مرجع برای محاسبه Future-KL.' : 'Reference continuation for Future-KL.'),
        evidenceIndices: [0, 1, 2],
        needle: isFa ? 'مهم' : 'key',
        hasThinking: customHasThinking,
        hasTools: customHasTools,
        description: 'Custom interactive input',
      };
    }
    const found = datasetList.find((p) => p.id === selectedDatasetId) || datasetList[0] || BENCHMARK_DATASETS[0];
    return {
      ...found,
      hasThinking: customHasThinking,
      hasTools: customHasTools,
    };
  }, [datasetList, selectedDatasetId, isCustom, customPromptText, customReferenceY, customHasThinking, customHasTools, isFa]);

  const activeSimulation = useMemo(() => {
    return runFutureKlSimulation(
      activePrompt,
      intervention,
      metric,
      normalization,
      mHorizon,
      budgetPercent,
      sinkCount,
      activeModel,
      temperature
    );
  }, [activePrompt, intervention, metric, normalization, mHorizon, budgetPercent, sinkCount, activeModel, temperature]);

  const retainedTokenIndices = useMemo(() => {
    const s = new Set<number>();
    activeSimulation.tokens.forEach((t) => {
      if (t.isRetainedByMethod.idea6_oracle) s.add(t.id);
    });
    return s;
  }, [activeSimulation]);

  const filterMatrix =
    accessibility.simulationFilter !== 'none'
      ? (COLORBLIND_SVG_FILTERS as any)[accessibility.simulationFilter]
      : null;

  return (
    <div
      className="min-h-screen bg-[#090C10] text-[#E6EDF3] flex flex-col selection:bg-indigo-500/40 selection:text-white"
      style={{
        filter: filterMatrix ? 'url(#colorblind-sim-filter)' : 'none',
      }}
    >
      {filterMatrix && (
        <svg className="hidden">
          <defs>
            <filter id="colorblind-sim-filter">
              <feColorMatrix type="matrix" values={filterMatrix.trim()} />
            </filter>
          </defs>
        </svg>
      )}

      {/* Compact Accessibility Notice Bars */}
      {accessibility.mode !== 'standard' && (
        <div className="bg-amber-500/10 border-b border-amber-500/25 text-amber-200 px-4 py-1.5 text-xs flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Eye className="w-3.5 h-3.5 text-amber-400" />
            <span>
              {isFa ? 'حالت دید رنگی فعال:' : 'Vision palette:'}{' '}
              <strong className="font-mono">{accessibility.mode}</strong>
            </span>
          </div>
          <button
            onClick={() => setAccessibility(DEFAULT_ACCESSIBILITY)}
            className="text-xs underline hover:text-white cursor-pointer"
          >
            {isFa ? 'بازگشت به پیش‌فرض' : 'Reset'}
          </button>
        </div>
      )}

      {accessibility.simulationFilter !== 'none' && (
        <div className="bg-indigo-500/10 border-b border-indigo-500/25 text-indigo-200 px-4 py-1.5 text-xs flex items-center justify-between">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="w-3.5 h-3.5 text-indigo-400" />
            <span>
              {isFa ? 'فیلتر شبیه‌ساز فعال:' : 'Vision simulator:'}{' '}
              <strong className="font-mono">{accessibility.simulationFilter}</strong>
            </span>
          </div>
          <button
            onClick={() => setAccessibility((prev) => ({ ...prev, simulationFilter: 'none' }))}
            className="text-xs underline hover:text-white cursor-pointer"
          >
            {isFa ? 'خاموش کردن' : 'Disable'}
          </button>
        </div>
      )}

      {/* Single-Row Top Bar */}
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        lang={lang}
        setLang={setLang}
        onOpenProposalExport={() => setActiveTab('proposal')}
        onOpenGlossary={() => setShowGlossaryModal(true)}
        accessibility={accessibility}
        setAccessibility={setAccessibility}
        activeModel={activeModel}
        onOpenModelManager={() => setShowHFModal(true)}
        onOpenDatasetManager={() => setShowHFDatasetModal(true)}
      />

      {/* Asymmetric Split Workspace: Grouped Navigation Rail + Main Viewport */}
      <div className="flex-1 max-w-[1440px] w-full mx-auto flex flex-col lg:flex-row">
        <WorkspaceSidebar
          activeTab={activeTab}
          setActiveTab={setActiveTab}
          lang={lang}
          activeModel={activeModel}
          onOpenModelManager={() => setShowHFModal(true)}
          onOpenDatasetManager={() => setShowHFDatasetModal(true)}
        />

        <main className="flex-1 min-w-0 px-4 sm:px-6 lg:px-8 py-6">
          {activeTab === 'playground' && (
            <PlaygroundTab
              lang={lang}
              accessibility={accessibility}
              activeModel={activeModel}
              onOpenModelManager={() => setShowHFModal(true)}
              selectedDatasetId={selectedDatasetId}
              setSelectedDatasetId={setSelectedDatasetId}
              isCustom={isCustom}
              setIsCustom={setIsCustom}
              customPromptText={customPromptText}
              setCustomPromptText={setCustomPromptText}
              customReferenceY={customReferenceY}
              setCustomReferenceY={setCustomReferenceY}
              customHasThinking={customHasThinking}
              setCustomHasThinking={setCustomHasThinking}
              customHasTools={customHasTools}
              setCustomHasTools={setCustomHasTools}
              mHorizon={mHorizon}
              setMHorizon={setMHorizon}
              budgetPercent={budgetPercent}
              setBudgetPercent={setBudgetPercent}
              intervention={intervention}
              setIntervention={setIntervention}
              metric={metric}
              setMetric={setMetric}
              normalization={normalization}
              setNormalization={setNormalization}
              temperature={temperature}
              setTemperature={setTemperature}
              sinkCount={sinkCount}
              setSinkCount={setSinkCount}
              onGoToComparativeBenchmark={() => setActiveTab('benchmark')}
              onGoToArchitecture={() => setActiveTab('architecture')}
              onGoToGeneration={() => setActiveTab('generation')}
              datasetList={datasetList}
              onOpenDatasetManager={() => setShowHFDatasetModal(true)}
            />
          )}
          {activeTab === 'benchmark' && (
            <BenchmarkTab
              lang={lang}
              accessibility={accessibility}
              activeModel={activeModel}
              modelsList={modelsList}
              onOpenModelManager={() => setShowHFModal(true)}
              selectedDatasetId={selectedDatasetId}
              setSelectedDatasetId={setSelectedDatasetId}
              isCustom={isCustom}
              customPromptText={customPromptText}
              customReferenceY={customReferenceY}
              customHasThinking={customHasThinking}
              customHasTools={customHasTools}
              mHorizon={mHorizon}
              setMHorizon={setMHorizon}
              budgetPercent={budgetPercent}
              setBudgetPercent={setBudgetPercent}
              intervention={intervention}
              metric={metric}
              normalization={normalization}
              temperature={temperature}
              sinkCount={sinkCount}
              onGoToIdeaTab={() => setActiveTab('playground')}
              onGoToArchitecture={() => setActiveTab('architecture')}
              datasetList={datasetList}
              onOpenDatasetManager={() => setShowHFDatasetModal(true)}
            />
          )}
          {activeTab === 'architecture' && (
            <KVCacheArchitectureInspector
              lang={lang}
              accessibility={accessibility}
              activeModel={activeModel}
              activePrompt={activePrompt}
              retainedTokenIndices={retainedTokenIndices}
              budgetPercent={budgetPercent}
              onOpenModelManager={() => setShowHFModal(true)}
              hasThinking={customHasThinking}
              setHasThinking={setCustomHasThinking}
              hasTools={customHasTools}
              setHasTools={setCustomHasTools}
            />
          )}
          {activeTab === 'generation' && (
            <GenerationImpactTab
              lang={lang}
              accessibility={accessibility}
              activeModel={activeModel}
              activePrompt={activePrompt}
              budgetPercent={budgetPercent}
              setBudgetPercent={setBudgetPercent}
              mHorizon={mHorizon}
              setMHorizon={setMHorizon}
              temperature={temperature}
              setTemperature={setTemperature}
              sinkCount={sinkCount}
              setSinkCount={setSinkCount}
              datasetList={datasetList}
              selectedDatasetId={selectedDatasetId}
              setSelectedDatasetId={setSelectedDatasetId}
              onOpenModelManager={() => setShowHFModal(true)}
              onOpenDatasetManager={() => setShowHFDatasetModal(true)}
            />
          )}
          {activeTab === 'stress' && (
            <StressTestingTab
              lang={lang}
              accessibility={accessibility}
              activeModel={activeModel}
              activePrompt={activePrompt}
              budgetPercent={budgetPercent}
              mHorizon={mHorizon}
              onOpenModelManager={() => setShowHFModal(true)}
              onOpenDatasetManager={() => setShowHFDatasetModal(true)}
            />
          )}
          {activeTab === 'insights' && <DeepInsightsTab lang={lang} />}
          {activeTab === 'proposal' && <ProposalStudioTab lang={lang} />}
          {activeTab === 'imozuru' && (
            <ImozuruDeepResearchTab lang={lang} accessibility={accessibility} />
          )}
          {activeTab === 'findings' && <FindingsTab lang={lang} />}
        </main>
      </div>

      {/* Modals */}
      <HFModelManagerModal
        isOpen={showHFModal}
        onClose={() => setShowHFModal(false)}
        activeModel={activeModel}
        onSelectModel={(model) => {
          setActiveModel(model);
          setShowHFModal(false);
        }}
        modelsList={modelsList}
        setModelsList={setModelsList}
        lang={lang}
      />

      <HFDatasetManagerModal
        isOpen={showHFDatasetModal}
        onClose={() => setShowHFDatasetModal(false)}
        datasetList={datasetList}
        setDatasetList={setDatasetList}
        selectedDatasetId={selectedDatasetId}
        onSelectDataset={(id) => {
          setSelectedDatasetId(id);
          setIsCustom(false);
        }}
        lang={lang}
      />

      <GlobalGlossaryModal
        isOpen={showGlossaryModal}
        onClose={() => setShowGlossaryModal(false)}
        lang={lang}
      />

      {/* Quiet Footer */}
      <footer className="border-t border-white/[0.06] bg-[#090C10] py-4 text-xs text-slate-500">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 flex flex-col sm:flex-row items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-slate-400">
            <span>Future-KL Studio</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono text-slate-500">Guarded v4.5 · rasbt KV Kernel</span>
          </div>
          <p className="text-slate-500">
            {isFa
              ? 'ابزار آزمایش و مقایسه روش‌های KV Cache Eviction'
              : 'KV Cache Eviction & Causal Token Utility Testbed'}
          </p>
        </div>
      </footer>
    </div>
  );
}
