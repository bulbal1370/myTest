import {
  InterventionScheme,
  DivergenceMetric,
  NormalizationMethod,
  PromptSample,
  SimulationResult,
  HFModelConfig,
} from '../types';
import { DEFAULT_HF_MODELS } from '../data/hfModels';
import {
  tokenizePromptOptimized,
  runUnifiedOptimizedKvSimulation,
  FullOptimizedRunOutput,
} from './optimizedKvCacheEngine';

export function tokenizePrompt(text: string, lang: 'fa' | 'en', fertility: number = 1.7): string[] {
  return tokenizePromptOptimized(text, lang, fertility);
}

/**
 * Runs leave-one-out Future-KL causal oracle & all 25 KV eviction methods directly on
 * the pre-allocated cache_k/cache_v architecture from rasbt/LLMs-from-scratch
 * (ch04/03_kv-cache/gpt_with_kv_cache_optimized.py).
 */
export function runFutureKlSimulation(
  sample: PromptSample,
  intervention: InterventionScheme,
  metric: DivergenceMetric,
  normalization: NormalizationMethod,
  mHorizon: number = 100,
  budgetPercent: number = 20,
  sinkCount: number = 4,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  temperature: number = 1.0
): SimulationResult {
  return runUnifiedOptimizedKvSimulation(
    sample,
    intervention,
    metric,
    normalization,
    mHorizon,
    budgetPercent,
    sinkCount,
    modelConfig,
    temperature
  ).simulation;
}

export function runFullOptimizedKvSimulation(
  sample: PromptSample,
  intervention: InterventionScheme,
  metric: DivergenceMetric,
  normalization: NormalizationMethod,
  mHorizon: number = 100,
  budgetPercent: number = 20,
  sinkCount: number = 4,
  modelConfig: HFModelConfig = DEFAULT_HF_MODELS[0],
  temperature: number = 1.0
): FullOptimizedRunOutput {
  return runUnifiedOptimizedKvSimulation(
    sample,
    intervention,
    metric,
    normalization,
    mHorizon,
    budgetPercent,
    sinkCount,
    modelConfig,
    temperature
  );
}
