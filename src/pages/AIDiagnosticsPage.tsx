import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FlaskConical,
  RefreshCw,
  Server,
  Trash2,
} from 'lucide-react';
import {
  clearPredictionDiagnostics,
  subscribePredictionDiagnostics,
} from '../lib/diagnostics';
import { EvaluationBenchmarkReport, runFullEvaluationSuite } from '../lib/evaluation';
import { fetchThreeSystemStatusApi, ThreeSystemModelsStatus } from '../services/apiClient';
import { PredictionDiagnosticRecord } from '../types/bestfit';

interface HealthPayload {
  status: string;
  aiConfigured?: boolean;
  modelVerification?: {
    configuredModel: string;
    validSyntax: boolean;
    verified: boolean;
    supportedActions: string[];
    checkedAtIso: string;
    warning?: string;
  };
  promptVersions?: Record<string, string>;
  segmentationProvider?: string;
  colorClassifier?: {
    online?: boolean;
    modelVersion?: string | null;
    modelFamily?: string | null;
  };
  expressionClassifier?: {
    online?: boolean;
    modelVersion?: string | null;
    modelFamily?: string | null;
  };
  opencvEngine?: {
    online?: boolean;
    version?: string;
  };
  categoryFallback?: {
    online?: boolean;
    artifactPresent?: boolean;
    modelVersion?: string;
    modelFamily?: string;
  };
  configuredPrimaryProvider?: 'cloudflare_workers_ai' | 'local_ml' | 'unavailable';
  localMlAvailable?: boolean;
}

export const AIDiagnosticsPage: React.FC = () => {
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [mlStatus, setMlStatus] = useState<ThreeSystemModelsStatus | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [diagnostics, setDiagnostics] = useState<PredictionDiagnosticRecord[]>([]);
  const [report, setReport] = useState<EvaluationBenchmarkReport | null>(null);

  const loadHealth = async () => {
    setHealthLoading(true);
    try {
      const [res, ml] = await Promise.all([
        fetch('/api/health'),
        fetchThreeSystemStatusApi(),
      ]);
      if (res.ok) {
        setHealth((await res.json()) as HealthPayload);
      }
      setMlStatus(ml);
    } catch {
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  };

  useEffect(() => {
    loadHealth();
    const unsub = subscribePredictionDiagnostics(setDiagnostics);
    return () => unsub();
  }, []);

  const handleRunEvaluation = () => {
    const res = runFullEvaluationSuite();
    setReport(res);
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="bg-[#101329] text-white rounded-3xl p-6 sm:p-8 flex flex-col md:flex-row md:items-center justify-between gap-6">
        <div className="space-y-2 max-w-xl">
          <div className="inline-flex items-center gap-2 text-xs font-medium text-[#C89BE8]">
            <Activity className="w-4 h-4" />
            AI Accuracy & Observability
          </div>
          <h2 className="font-display text-2xl font-bold">Model Verification & Evaluation Bench</h2>
          <p className="text-xs sm:text-sm text-white/75 leading-relaxed">
            Inspect active             Cloudflare Workers AI status, schema validation outcomes, and isolated
            before-vs-after benchmarks across non-ideal garment vision, skin undertone, and outfit
            scoring fixtures.
          </p>
        </div>
        <div className="flex flex-wrap gap-2.5 shrink-0">
          <button
            type="button"
            onClick={loadHealth}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white/10 text-white text-xs font-semibold hover:bg-white/15 cursor-pointer"
          >
            <RefreshCw className={`w-4 h-4 ${healthLoading ? 'animate-spin' : ''}`} />
            Refresh Status
          </button>
          <button
            type="button"
            onClick={handleRunEvaluation}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#C89BE8] text-[#101329] text-xs font-bold hover:bg-[#E5D5F0] cursor-pointer"
          >
            <FlaskConical className="w-4 h-4" />
            Run Evaluation Benchmark
          </button>
        </div>
      </div>

      {/* Model & Segmentation Provider Status */}
      <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Server className="w-4 h-4 text-[#101329]" />
            <h3 className="font-display text-base font-bold">Configured AI Provider & Capabilities</h3>
          </div>
          {health?.modelVerification?.verified ? (
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700">
              <CheckCircle2 className="w-4 h-4" />
              Cloudflare Workers AI Verified
            </span>
          ) : health?.configuredPrimaryProvider !== 'cloudflare_workers_ai' &&
            health?.colorClassifier?.online &&
            health?.opencvEngine?.online ? (
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-700">
              <CheckCircle2 className="w-4 h-4" />
              Local ML + OpenCV Active (Zero-API Mode)
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-amber-700">
              <AlertTriangle className="w-4 h-4" />
              {healthLoading ? 'Checking…' : 'Verification Pending / Offline'}
            </span>
          )}
        </div>

        <div className="grid sm:grid-cols-2 xl:grid-cols-5 gap-4 text-xs">
          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">Attribute & Category Provider</p>
            <p className="font-bold text-[#101329] font-mono-num">
              {health?.configuredPrimaryProvider === 'cloudflare_workers_ai' &&
              health.modelVerification?.configuredModel
                ? `${health.modelVerification.configuredModel} (${health.modelVerification.verified ? 'verified' : 'configured'})`
                : health?.categoryFallback?.online || mlStatus?.category_fallback_model?.loaded
                ? `${health?.categoryFallback?.modelVersion || 'local-category-v1'} (${health?.categoryFallback?.modelFamily || 'HistGradientBoosting'})`
                : 'Offline'}
            </p>
            {health?.modelVerification?.warning && (
              <p className="text-[11px] text-amber-700 pt-1">{health.modelVerification.warning}</p>
            )}
          </div>

          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">Prompt & Schema Versions</p>
            {health?.promptVersions ? (
              <p className="font-semibold text-[#101329] font-mono-num">
                garment {health.promptVersions.garment} · skin {health.promptVersions.skin} · stylist{' '}
                {health.promptVersions.stylist} · outfit {health.promptVersions.outfitRecommendation || '—'}
              </p>
            ) : (
              <p className="text-[#9292A2]">—</p>
            )}
          </div>

          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">Primary Segmentation Provider</p>
            <p className="font-bold text-[#101329]">
              {health?.segmentationProvider || 'canvas_lab_edge'}
            </p>
          </div>

          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">Configured Primary AI</p>
            <p className="font-bold text-[#101329] capitalize">
              {health?.configuredPrimaryProvider === 'cloudflare_workers_ai'
                ? 'Cloudflare Workers AI'
                : health?.configuredPrimaryProvider || '—'}
            </p>
            <p className="text-[11px] text-[#9292A2]">
              Cloudflare verification: {health?.modelVerification?.verified ? 'passed' : 'pending'}
            </p>
          </div>

          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">Local ML Availability</p>
            <p className="font-bold text-[#101329]">
              {health?.localMlAvailable ? 'Available' : 'Unavailable'}
            </p>
            <p className="text-[11px] text-[#9292A2]">
              Local models can remain online while Cloudflare Workers AI is primary.
            </p>
          </div>
        </div>

        {/* Three-System Custom ML & OpenCV Status */}
        <div className="grid sm:grid-cols-3 gap-4 text-xs pt-2 border-t border-[#101329]/8">
          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">System 1 · Shirt Color ML</p>
            <p className="font-bold text-[#101329]">
              {mlStatus?.color_model?.loaded || health?.colorClassifier?.online
                ? `Online (${health?.colorClassifier?.modelFamily || 'Trained'})`
                : 'Offline / Fallback'}
            </p>
            <p className="text-[11px] font-mono-num text-[#9292A2]">
              {health?.colorClassifier?.modelVersion || 'bestfit_color_classifier.joblib'}
            </p>
          </div>

          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">System 2 · Expression ML</p>
            <p className="font-bold text-[#101329]">
              {mlStatus?.expression_model?.loaded || health?.expressionClassifier?.online
                ? `Online (${health?.expressionClassifier?.modelFamily || 'Trained'})`
                : 'Offline'}
            </p>
            <p className="text-[11px] font-mono-num text-[#9292A2]">
              {health?.expressionClassifier?.modelVersion || 'bestfit_expression_classifier.joblib'}
            </p>
          </div>

          <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
            <p className="text-[#9292A2] font-medium">System 3 · OpenCV Engine</p>
            <p className="font-bold text-[#101329]">
              {mlStatus?.opencv_engine?.ready || health?.opencvEngine?.online ? 'Ready' : 'Offline'}
            </p>
            <p className="text-[11px] font-mono-num text-[#9292A2]">
              {health?.opencvEngine?.version || 'opencv-hybrid-v1'}
            </p>
          </div>
        </div>
      </div>

      {/* Isolated Before vs After Benchmark Report */}
      {report && (
        <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h3 className="font-display text-lg font-bold">
                Isolated Benchmark Report (Before vs After)
              </h3>
              <p className="text-xs text-[#9292A2]">
                Computed live against synthetic non-ideal fixtures; never reads or modifies your
                wardrobe.
              </p>
            </div>
            <span className="text-xs font-mono-num text-[#9292A2]">
              {new Date(report.generatedAtIso).toLocaleTimeString()}
            </span>
          </div>

          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
              <p className="text-xs text-[#9292A2]">Color Mean ΔE₀₀ (Lower = Better)</p>
              <p className="font-display text-xl font-bold font-mono-num text-[#101329]">
                {report.garmentVision.beforeMeanDeltaE00} → {report.garmentVision.afterMeanDeltaE00}
              </p>
              <p className="text-[11px] text-[#9292A2] font-mono-num">
                Palette Acc {(report.garmentVision.beforeColorAccuracy * 100).toFixed(0)}% →{' '}
                {(report.garmentVision.afterColorAccuracy * 100).toFixed(0)}%
              </p>
            </div>

            <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
              <p className="text-xs text-[#9292A2]">Challenging Segmentation IoU</p>
              <p className="font-display text-xl font-bold font-mono-num text-[#101329]">
                {report.garmentVision.beforeMeanIoU} → {report.garmentVision.afterMeanIoU}
              </p>
              <p className="text-[11px] text-[#9292A2]">
                Low-contrast safely flagged: {report.garmentVision.failuresSafelyDetected}
              </p>
            </div>

            <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
              <p className="text-xs text-[#9292A2]">Skin Undertone Macro F1</p>
              <p className="font-display text-xl font-bold font-mono-num text-[#101329]">
                {report.skinUndertone.beforeMacroF1} → {report.skinUndertone.afterMacroF1}
              </p>
              <p className="text-[11px] text-[#9292A2]">
                Amber cast flagged: {report.skinUndertone.lightingCastFlagged ? 'Yes' : 'No'}
              </p>
            </div>

            <div className="rounded-2xl bg-[#F5F4F7] p-4 space-y-1">
              <p className="text-xs text-[#9292A2]">Outfit Precision@3 & MAE</p>
              <p className="font-display text-xl font-bold font-mono-num text-[#101329]">
                {report.outfitRecommendation.beforePrecisionAt3} →{' '}
                {report.outfitRecommendation.afterPrecisionAt3}
              </p>
              <p className="text-[11px] text-[#9292A2] font-mono-num">
                Violations {report.outfitRecommendation.beforeHardConstraintViolations} →{' '}
                {report.outfitRecommendation.afterHardConstraintViolations} · r=
                {report.outfitRecommendation.compatibilityPearsonR}
              </p>
            </div>
          </div>

          <div className="rounded-2xl bg-amber-50 border border-amber-200 p-4 text-xs space-y-1">
            <p className="font-bold text-amber-900">
              Weakest Component Identified: {report.weakestComponent.name}
            </p>
            <p className="text-amber-800">{report.weakestComponent.metricSummary}</p>
            <p className="text-amber-800 font-medium">{report.weakestComponent.recommendation}</p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-[#101329]/10 text-[#9292A2]">
                  <th className="py-2 pr-4 font-semibold">Synthetic Fixture</th>
                  <th className="py-2 pr-4 font-semibold">Expected</th>
                  <th className="py-2 pr-4 font-semibold">Before Color (ΔE₀₀)</th>
                  <th className="py-2 pr-4 font-semibold">After Color (ΔE₀₀)</th>
                  <th className="py-2 pr-4 font-semibold">IoU (Before → After)</th>
                  <th className="py-2 font-semibold">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#101329]/8">
                {report.garmentVision.rows.map((row) => (
                  <tr key={row.id}>
                    <td className="py-2.5 pr-4 font-medium text-[#101329]">{row.label}</td>
                    <td className="py-2.5 pr-4">{row.expectedColor}</td>
                    <td className="py-2.5 pr-4 font-mono-num text-[#9292A2]">
                      {row.beforeColor} ({row.beforeDeltaE00})
                    </td>
                    <td className="py-2.5 pr-4 font-mono-num font-semibold text-[#101329]">
                      {row.afterColor} ({row.afterDeltaE00})
                    </td>
                    <td className="py-2.5 pr-4 font-mono-num">
                      {row.beforeIoU} → {row.afterIoU}
                    </td>
                    <td className="py-2.5 font-mono-num text-[#101329]">{row.afterSegStatus}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Recent Non-Sensitive Prediction Diagnostics */}
      <div className="bg-white rounded-3xl p-6 border border-[#101329]/8 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="font-display text-base font-bold">Session Prediction Diagnostics</h3>
            <p className="text-xs text-[#9292A2]">
              Non-sensitive execution trace of model version, validation status, corrections, and
              fallbacks during this session.
            </p>
          </div>
          {diagnostics.length > 0 && (
            <button
              type="button"
              onClick={clearPredictionDiagnostics}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#9292A2] hover:text-rose-600 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear Log
            </button>
          )}
        </div>

        {diagnostics.length === 0 ? (
          <p className="text-xs text-[#9292A2] py-4">
            No AI or vision predictions recorded in this browser session yet. Upload a garment,
            analyze lighting/undertone, or generate outfits to inspect diagnostics here.
          </p>
        ) : (
          <div className="space-y-2.5">
            {diagnostics.map((d) => (
              <div
                key={d.id}
                className="rounded-2xl bg-[#F5F4F7] p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs"
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2 font-semibold text-[#101329]">
                    <span>{d.task}</span>
                    <span className="text-[#9292A2] font-mono-num">· {d.model}</span>
                    <span className="text-[#9292A2] font-mono-num">· {d.promptVersion}</span>
                    <span
                      className={`font-bold ${
                        d.validationStatus === 'accepted'
                          ? 'text-emerald-700'
                          : d.validationStatus === 'corrected'
                          ? 'text-indigo-700'
                          : d.validationStatus === 'rejected'
                          ? 'text-rose-700'
                          : 'text-amber-700'
                      }`}
                    >
                      [{d.validationStatus}]
                    </span>
                  </div>
                  <p className="text-[#101329]/80">{d.summaryResult}</p>
                  {d.failureReason && <p className="text-rose-700">Reason: {d.failureReason}</p>}
                  {d.correctionsApplied && d.correctionsApplied.length > 0 && (
                    <p className="text-[#9292A2]">
                      Corrections: {d.correctionsApplied.join(' · ')}
                    </p>
                  )}
                </div>
                <div className="text-right font-mono-num text-[#9292A2] shrink-0">
                  <p>{d.durationMs} ms</p>
                  <p>{Math.round(d.confidence * 100)}% conf</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
