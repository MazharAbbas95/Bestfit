const RETRYABLE_HTTP_STATUSES = new Set([408, 429, 500, 502, 503, 504]);
const RETRYABLE_API_STATUSES = new Set([
  'ABORTED',
  'DEADLINE_EXCEEDED',
  'INTERNAL',
  'RESOURCE_EXHAUSTED',
  'UNAVAILABLE',
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function parseErrorMessage(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'string') return null;
  try {
    const parsed: unknown = JSON.parse(value);
    return isRecord(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

export function isRetryableModelError(error: unknown): boolean {
  const root = isRecord(error) ? error : {};
  const parsedMessage = parseErrorMessage(root.message);
  const apiError = isRecord(root.error)
    ? root.error
    : parsedMessage && isRecord(parsedMessage.error)
      ? parsedMessage.error
      : {};

  const statusCode = Number(root.status ?? root.statusCode ?? apiError.code);
  const apiStatus = String(apiError.status ?? '').toUpperCase();
  const errorText = `${String(root.message ?? '')} ${String(apiError.message ?? '')}`.toUpperCase();

  return (
    RETRYABLE_HTTP_STATUSES.has(statusCode) ||
    RETRYABLE_API_STATUSES.has(apiStatus) ||
    [...RETRYABLE_API_STATUSES].some((status) => errorText.includes(status))
  );
}

export async function retryTransientModelRequest<T>(
  request: () => Promise<T>,
  sleep: (milliseconds: number) => Promise<void> = (milliseconds) =>
    new Promise((resolve) => setTimeout(resolve, milliseconds))
): Promise<T> {
  const maxAttempts = 3;

  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    try {
      return await request();
    } catch (error) {
      if (attempt === maxAttempts - 1 || !isRetryableModelError(error)) throw error;
      await sleep(500 * 2 ** attempt);
    }
  }

  throw new Error('Model request retry loop exited unexpectedly.');
}
