export const DEFAULT_CLOUDFLARE_MODEL = '@cf/meta/llama-4-scout-17b-16e-instruct';

const ACCOUNT_ID_PATTERN = /^[a-f0-9]{32}$/i;
const MODEL_ID_PATTERN = /^@cf\/[a-z0-9][a-z0-9._-]*(?:\/[a-z0-9][a-z0-9._-]*)+$/i;

export interface CloudflareImageInput {
  mimeType: string;
  base64: string;
}

export interface CloudflareWorkersAiRequest {
  accountId: string;
  apiToken: string;
  model: string;
  systemPrompt: string;
  userPrompt: string;
  guidedJson?: Record<string, unknown>;
  image?: CloudflareImageInput;
  maxTokens: number;
  temperature?: number;
}

export class CloudflareWorkersAiError extends Error {
  constructor(
    message: string,
    readonly status: number
  ) {
    super(message);
    this.name = 'CloudflareWorkersAiError';
  }
}

export function isValidCloudflareModelId(model: string): boolean {
  return MODEL_ID_PATTERN.test(model.trim());
}

export function parseStructuredModelResponse(text: string): unknown {
  const trimmed = text.trim();
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed);
  return JSON.parse(fenced ? fenced[1] : trimmed) as unknown;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function getProviderError(payload: unknown): string | null {
  if (!isRecord(payload) || !Array.isArray(payload.errors)) return null;

  const messages = payload.errors
    .map((error) => (isRecord(error) && typeof error.message === 'string' ? error.message : ''))
    .filter(Boolean);
  return messages.length > 0 ? messages.join('; ').slice(0, 240) : null;
}

export async function generateCloudflareWorkersAiText(
  request: CloudflareWorkersAiRequest,
  fetcher: typeof fetch = fetch
): Promise<string> {
  const accountId = request.accountId.trim();
  const apiToken = request.apiToken.trim();
  const model = request.model.trim();

  if (!ACCOUNT_ID_PATTERN.test(accountId)) {
    throw new CloudflareWorkersAiError('CLOUDFLARE_ACCOUNT_ID is missing or invalid.', 400);
  }
  if (!apiToken) {
    throw new CloudflareWorkersAiError('CLOUDFLARE_API_TOKEN is not configured.', 400);
  }
  if (!isValidCloudflareModelId(model)) {
    throw new CloudflareWorkersAiError(`Unsupported Cloudflare model ID "${model}".`, 400);
  }

  const userContent = request.image
    ? [
        {
          type: 'text',
          text: `${request.userPrompt}\n\nReturn exactly one valid JSON object. Do not include markdown, code fences, or text outside the JSON.`,
        },
        {
          type: 'image_url',
          image_url: {
            url: `data:${request.image.mimeType};base64,${request.image.base64}`,
          },
        },
      ]
    : `${request.userPrompt}\n\nReturn exactly one valid JSON object. Do not include markdown, code fences, or text outside the JSON.`;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 45_000);
  let response: Response;
  try {
    response = await fetcher(
      `https://api.cloudflare.com/client/v4/accounts/${accountId}/ai/run/${model}`,
      {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          messages: [
            { role: 'system', content: request.systemPrompt },
            { role: 'user', content: userContent },
          ],
          ...(request.guidedJson ? { guided_json: request.guidedJson } : {}),
          max_tokens: request.maxTokens,
          temperature: request.temperature ?? 0.2,
        }),
        signal: controller.signal,
      }
    );
  } catch (error) {
    const message = error instanceof Error && error.name === 'AbortError'
      ? 'Cloudflare Workers AI request timed out.'
      : 'Cloudflare Workers AI could not be reached.';
    throw new CloudflareWorkersAiError(message, 503);
  } finally {
    clearTimeout(timeout);
  }

  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new CloudflareWorkersAiError(
      `Cloudflare Workers AI returned an unreadable response (HTTP ${response.status}).`,
      response.status
    );
  }

  if (!response.ok || (isRecord(payload) && payload.success === false)) {
    const detail = getProviderError(payload);
    throw new CloudflareWorkersAiError(
      detail || `Cloudflare Workers AI request failed (HTTP ${response.status}).`,
      response.status
    );
  }

  const result = isRecord(payload) && isRecord(payload.result) ? payload.result : null;
  if (!result || result.response === undefined || result.response === null) {
    throw new CloudflareWorkersAiError('Cloudflare Workers AI returned no generated text.', 502);
  }

  if (typeof result.response === 'string') {
    if (!result.response.trim()) {
      throw new CloudflareWorkersAiError('Cloudflare Workers AI returned no generated text.', 502);
    }
    return result.response.trim();
  }

  if (typeof result.response === 'object') {
    return JSON.stringify(result.response);
  }

  throw new CloudflareWorkersAiError('Cloudflare Workers AI returned no generated text.', 502);
}
