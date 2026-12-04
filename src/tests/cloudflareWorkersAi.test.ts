import { describe, expect, it, vi } from 'vitest';
import {
  CloudflareWorkersAiError,
  generateCloudflareWorkersAiText,
  parseStructuredModelResponse,
} from '../lib/cloudflareWorkersAi';

const validRequest = {
  accountId: '0123456789abcdef0123456789abcdef',
  apiToken: 'test-token',
  model: '@cf/meta/llama-4-scout-17b-16e-instruct',
  systemPrompt: 'Return a JSON object.',
  userPrompt: 'Classify this garment.',
  maxTokens: 400,
};

describe('Cloudflare Workers AI adapter', () => {
  it('parses JSON responses with or without a JSON code fence', () => {
    expect(parseStructuredModelResponse('{"category":"Tops"}')).toEqual({ category: 'Tops' });
    expect(parseStructuredModelResponse('```json\n{"category":"Tops"}\n```')).toEqual({
      category: 'Tops',
    });
  });

  it('sends authenticated multimodal messages and returns generated text', async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ success: true, result: { response: '{"category":"Tops"}' } }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );

    await expect(
      generateCloudflareWorkersAiText(
        {
          ...validRequest,
          image: { mimeType: 'image/jpeg', base64: 'aGVsbG8=' },
          guidedJson: { type: 'object', properties: { category: { type: 'string' } } },
        },
        fetcher
      )
    ).resolves.toBe('{"category":"Tops"}');

    expect(fetcher).toHaveBeenCalledOnce();
    const [url, init] = fetcher.mock.calls[0];
    expect(url).toBe(
      'https://api.cloudflare.com/client/v4/accounts/0123456789abcdef0123456789abcdef/ai/run/@cf/meta/llama-4-scout-17b-16e-instruct'
    );
    expect(new Headers(init?.headers).get('authorization')).toBe('Bearer test-token');
    const body = JSON.parse(String(init?.body)) as {
      messages: Array<{ role: string; content: unknown }>;
      max_tokens: number;
      guided_json: Record<string, unknown>;
    };
    expect(body.max_tokens).toBe(400);
    expect(body.guided_json).toEqual({
      type: 'object',
      properties: { category: { type: 'string' } },
    });
    expect(body.messages[1].content).toEqual([
      {
        type: 'text',
        text: expect.stringContaining('Return exactly one valid JSON object.'),
      },
      {
        type: 'image_url',
        image_url: { url: 'data:image/jpeg;base64,aGVsbG8=' },
      },
    ]);
  });

  it('serializes structured JSON-mode responses returned as objects', async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({ success: true, result: { response: { category: 'Tops' } } }),
        {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }
      )
    );

    await expect(
      generateCloudflareWorkersAiText({ ...validRequest, guidedJson: { type: 'object' } }, fetcher)
    ).resolves.toBe('{"category":"Tops"}');
  });

  it('preserves HTTP status for transient-error retry handling', async () => {
    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ success: false, errors: [{ message: 'Over capacity' }] }), {
        status: 429,
        headers: { 'Content-Type': 'application/json' },
      })
    );

    await expect(generateCloudflareWorkersAiText(validRequest, fetcher)).rejects.toMatchObject({
      name: 'CloudflareWorkersAiError',
      status: 429,
      message: 'Over capacity',
    });
  });

  it('rejects invalid credentials and malformed model responses', async () => {
    await expect(
      generateCloudflareWorkersAiText({ ...validRequest, accountId: 'invalid' }, vi.fn())
    ).rejects.toBeInstanceOf(CloudflareWorkersAiError);

    const fetcher = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ success: true, result: {} }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    );
    await expect(generateCloudflareWorkersAiText(validRequest, fetcher)).rejects.toMatchObject({
      status: 502,
      message: 'Cloudflare Workers AI returned no generated text.',
    });
  });
});
