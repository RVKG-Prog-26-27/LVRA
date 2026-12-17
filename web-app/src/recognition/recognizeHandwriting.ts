import { devInspector } from './devInspector';
import { AppError, toAppError } from './errors';
import { mockSettings } from './mockSettings';
import type { HandwritingRecognitionService, RecognitionResult, RecognizedWord } from './types';

export interface RecognizeHandwritingOptions {
  timeoutMs: number;
  trainingConsent: boolean;
  /** true when the developer panel is open (admin only). */
  dev: boolean;
  /** Aborted when the user presses "Atcelt". */
  signal?: AbortSignal;
}

export interface RecognizeHandwritingOutcome {
  result: RecognitionResult;
  /** Photos left after this one, as the server reported it (null = no limit, undefined = not reported). */
  remaining?: number | null;
}

/**
 * The single entry point the UI uses: one photo in, recognised text out.
 * Adds the timeout and cancellation on top of whichever service is active
 * and joins the returned lines into text for the editor.
 */
export async function recognizeHandwriting(
  service: HandwritingRecognitionService,
  photo: Blob,
  { timeoutMs, trainingConsent, dev, signal }: RecognizeHandwritingOptions,
): Promise<RecognizeHandwritingOutcome> {
  if (signal?.aborted) throw new AppError('CANCELLED');
  devInspector.recordRequest(mockSettings.backend, trainingConsent);

  const controller = new AbortController();
  let timedOut = false;

  const onUserAbort = () => controller.abort();
  signal?.addEventListener('abort', onUserAbort, { once: true });

  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
      reject(new AppError('TIMEOUT'));
    }, timeoutMs);
  });

  let response;
  try {
    response = await Promise.race([
      service.recognize(
        { photo, trainingConsent, dev, lm: dev && mockSettings.lm !== 'server' ? mockSettings.lm === 'on' : undefined },
        { signal: controller.signal },
      ),
      timeout,
    ]);
  } catch (error) {
    if (timedOut) throw new AppError('TIMEOUT');
    throw toAppError(error);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onUserAbort);
  }
  devInspector.recordResponse(response.lines, response.crops ?? [], response.raw ?? [], response.lm);

  const textLines = response.lines.map((line) => line.replace(/\r?\n/g, ' ').trim());
  if (textLines.every((t) => t === '')) throw new AppError('NO_TEXT_FOUND', 'Empty result');

<<<<<<< HEAD
  // Word confidences, line after line in reading order (buildSegments finds each word in the text).
  const words: RecognizedWord[] = (response.words ?? []).flatMap((line) =>
    line.map((w) => ({ text: w.text, confidence: w.confidence })),
  );
  return { result: { text: textLines.join('\n'), words }, remaining: response.remaining };
=======
  return { result: { text: textLines.join('\n'), words: response.words ?? [] }, remaining: response.remaining };
>>>>>>> 106d536bab0c3cd9714be7c87710e4c10a7da48d
}
