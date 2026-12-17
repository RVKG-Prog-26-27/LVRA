/**
 * The real AI: sends one photo to our server (web-app/server/app.py,
 * POST /api/recognize) and returns the recognised lines.
 *
 * Request (multipart/form-data):
 *   image             the photo (JPEG), rotated and scaled to fit 1920 x 1080
 *   training_consent  "true" or "false"
 *   dev               "1" from the developer panel (admins only get line images back)
 *   lm                "1" / "0" from the developer panel: language model on / off (admins only)
 * Response:
<<<<<<< HEAD
 *   200      JSON {"lines": [...], "words": [[{text, confidence, category}, ...], ...],
 *                  "remaining": 2 | null, "lm": false, "crops"?: [...], "raw"?: [...]}
=======
 *   200      JSON {"lines": [...], "words": [...], "remaining": 2 | null, "crops"?: [...]}
>>>>>>> 106d536bab0c3cd9714be7c87710e4c10a7da48d
 *   4xx/5xx  JSON {"error": "<AppErrorCode>"}
 * The login cookie goes along automatically (same site), so the server knows
 * whose free photos to count.
 */
import { config } from '../config/config';
import { AppError, type AppErrorCode } from './errors';
import type {
  HandwritingRecognitionService,
  RecognitionRequest,
  RecognitionResponse,
  RecognizeOptions,
  ServerWord,
} from './types';

const SERVER_CODES: AppErrorCode[] = [
  'NO_TEXT_FOUND',
  'POOR_QUALITY',
  'INVALID_IMAGE',
  'SERVICE_UNAVAILABLE',
  'LIMIT_REACHED',
];

function parseLineWords(line: unknown): ServerWord[] {
  if (!Array.isArray(line)) return [];
  return line
    .filter((w): w is ServerWord => !!w && typeof w.text === 'string' && typeof w.confidence === 'number')
    .map((w) => ({ text: w.text, confidence: w.confidence, category: w.category }));
}

export class ServerRecognitionService implements HandwritingRecognitionService {
  constructor(private readonly url: string = config.recognition.apiUrl) {}

  async recognize(request: RecognitionRequest, { signal }: RecognizeOptions): Promise<RecognitionResponse> {
    if (typeof navigator !== 'undefined' && navigator.onLine === false) throw new AppError('OFFLINE');

    const form = new FormData();
    form.append('image', request.photo, 'photo.jpg');
    form.append('training_consent', request.trainingConsent ? 'true' : 'false');
    if (request.dev) form.append('dev', '1');
    if (request.dev && request.lm !== undefined) form.append('lm', request.lm ? '1' : '0');

    let response: Response;
    try {
      response = await fetch(this.url, { method: 'POST', body: form, signal, credentials: 'same-origin' });
    } catch (error) {
      if (signal.aborted) throw new AppError('CANCELLED');
      if (typeof navigator !== 'undefined' && navigator.onLine === false) throw new AppError('OFFLINE');
      throw new AppError('SERVICE_UNAVAILABLE', error instanceof Error ? error.message : undefined);
    }

    if (response.ok) {
      try {
        const body = (await response.json()) as Partial<RecognitionResponse>;
        if (!Array.isArray(body.lines)) throw new Error('No lines');
        return {
          lines: body.lines.map((line) => String(line ?? '')),
          words: Array.isArray(body.words)
            ? body.words.map((w) => ({ text: String(w.text), confidence: Number(w.confidence) }))
            : undefined,
          remaining: typeof body.remaining === 'number' || body.remaining === null ? body.remaining : undefined,
          crops: Array.isArray(body.crops) ? body.crops : undefined,
          words: Array.isArray(body.words) ? body.words.map(parseLineWords) : undefined,
          raw: Array.isArray(body.raw) ? body.raw.map((line) => String(line ?? '')) : undefined,
          lm: body.lm === true,
        };
      } catch (error) {
        throw new AppError('UNKNOWN', error instanceof Error ? error.message : 'Bad answer');
      }
    }

    let code: AppErrorCode = response.status >= 500 ? 'SERVICE_UNAVAILABLE' : 'INVALID_IMAGE';
    try {
      const body = (await response.json()) as { error?: string };
      if (body.error && SERVER_CODES.includes(body.error as AppErrorCode)) code = body.error as AppErrorCode;
    } catch {
      // Not JSON (for example a hosting error page): keep the status-based code.
    }
    throw new AppError(code, `HTTP ${response.status}`);
  }
}
