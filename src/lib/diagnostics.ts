import { PredictionDiagnosticRecord } from '../types/bestfit';

const MAX_DIAGNOSTIC_RECORDS = 100;
const records: PredictionDiagnosticRecord[] = [];
const listeners = new Set<(items: PredictionDiagnosticRecord[]) => void>();

function notify() {
  const snapshot = [...records];
  for (const cb of listeners) {
    cb(snapshot);
  }
}

export function recordPredictionDiagnostic(
  input: Omit<PredictionDiagnosticRecord, 'id' | 'timestamp'> & { timestamp?: string }
): PredictionDiagnosticRecord {
  const entry: PredictionDiagnosticRecord = {
    ...input,
    id: `diag_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    timestamp: input.timestamp ?? new Date().toISOString(),
    // Strip any accidental overly long strings to prevent memory bloat
    summaryResult: String(input.summaryResult ?? '').slice(0, 220),
    failureReason: input.failureReason ? String(input.failureReason).slice(0, 220) : undefined,
  };

  records.unshift(entry);
  if (records.length > MAX_DIAGNOSTIC_RECORDS) {
    records.length = MAX_DIAGNOSTIC_RECORDS;
  }
  notify();
  return entry;
}

export function getPredictionDiagnostics(): PredictionDiagnosticRecord[] {
  return [...records];
}

export function clearPredictionDiagnostics(): void {
  records.length = 0;
  notify();
}

export function subscribePredictionDiagnostics(
  cb: (items: PredictionDiagnosticRecord[]) => void
): () => void {
  listeners.add(cb);
  cb([...records]);
  return () => {
    listeners.delete(cb);
  };
}
