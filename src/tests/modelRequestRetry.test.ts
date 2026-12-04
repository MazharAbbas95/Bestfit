import { describe, expect, it } from 'vitest';
import {
  isRetryableModelError,
  retryTransientModelRequest,
} from '../lib/modelRequestRetry';

function overloadedError(): Error {
  return new Error(
    JSON.stringify({
      error: {
        code: 503,
        message: 'This model is currently experiencing high demand.',
        status: 'UNAVAILABLE',
      },
    })
  );
}

describe('transient model request retries', () => {
  it('retries transient model overload responses with bounded backoff', async () => {
    let attempts = 0;
    const delays: number[] = [];

    const result = await retryTransientModelRequest(
      async () => {
        attempts += 1;
        if (attempts < 3) throw overloadedError();
        return 'model response';
      },
      async (milliseconds) => {
        delays.push(milliseconds);
      }
    );

    expect(result).toBe('model response');
    expect(attempts).toBe(3);
    expect(delays).toEqual([500, 1000]);
  });

  it('does not retry non-transient errors', async () => {
    const error = Object.assign(new Error('Invalid request'), { status: 400 });
    let attempts = 0;

    await expect(
      retryTransientModelRequest(async () => {
        attempts += 1;
        throw error;
      }, async () => undefined)
    ).rejects.toBe(error);
    expect(attempts).toBe(1);
  });

  it('returns the last transient error after the retry limit', async () => {
    const error = overloadedError();
    let attempts = 0;

    await expect(
      retryTransientModelRequest(async () => {
        attempts += 1;
        throw error;
      }, async () => undefined)
    ).rejects.toBe(error);
    expect(attempts).toBe(3);
    expect(isRetryableModelError(error)).toBe(true);
  });
});
