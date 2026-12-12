/**
 * TEMPORARY MOCK. NOT THE REAL AI MODEL.
 *
 * For development without the server: it ignores the photo and answers with
 * Latvian sample lines. Selected only from the developer panel (?dev=1);
 * while it is active the UI shows the "Demonstrācijas režīms" notice. The
 * mock does not count toward the free photos.
 */
import { AppError } from './errors';
import { mockSettings, type MockSettings } from './mockSettings';
import type { HandwritingRecognitionService, RecognitionRequest, RecognitionResponse, RecognizeOptions } from './types';

export const MOCK_SAMPLE_LINES = [
  'Šodien no rīta devos uz tirgu.',
  'Nopirku maizi, pienu un ābolus.',
  'Vakarā ciemos atbrauks vecmāmiņa.',
];

export class MockRecognitionService implements HandwritingRecognitionService {
  constructor(private readonly settings: MockSettings = mockSettings) {}

  recognize(request: RecognitionRequest, { signal }: RecognizeOptions): Promise<RecognitionResponse> {
    return new Promise((resolve, reject) => {
      if (signal.aborted) {
        reject(new AppError('CANCELLED'));
        return;
      }
      const { scenario, delayMs } = this.settings;

      const onAbort = () => {
        clearTimeout(timer);
        reject(new AppError('CANCELLED'));
      };
      signal.addEventListener('abort', onAbort, { once: true });

      const timer = setTimeout(
        () => {
          signal.removeEventListener('abort', onAbort);
          if (request.photo.size === 0) {
            reject(new AppError('INVALID_IMAGE', 'Empty photo'));
            return;
          }
          switch (scenario) {
            case 'success':
              resolve({ lines: [...MOCK_SAMPLE_LINES] });
              return;
            case 'hang':
              return; // Never answers; the timeout in recognizeHandwriting takes over.
            default:
              reject(new AppError(scenario, 'Mock scenario'));
          }
        },
        scenario === 'hang' ? 0 : delayMs,
      );
    });
  }
}
