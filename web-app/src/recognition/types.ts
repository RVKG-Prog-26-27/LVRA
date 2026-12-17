/**
 * The contract between the app and any handwriting recognition backend.
 *
 * The browser turns the photo the right way up, scales it to fit
 * 1920 x 1080 and sends it whole. The server splits it into lines
 * (web-app/server/segmentation.py), reads every line with the AI and sends
 * back the text, one entry per line, top line first.
 *
 * The UI only ever talks to HandwritingRecognitionService. Backends:
 *   serverRecognitionService.ts  the real AI on our server (web-app/server)
 *   mockRecognitionService.ts    TEMPORARY sample text for development
 */

export interface RecognitionRequest {
  /** The photo as a JPEG, already rotated and scaled by the browser. */
  photo: Blob;
  /** The user's choice in the terms window. false = the server must not keep anything. */
  trainingConsent: boolean;
  /** Sent from the developer panel (?dev=1). Only the admin account gets the line images back. */
  dev: boolean;
}

export interface RecognitionResponse {
  /** Recognised text, one entry per line, top line first. Crossed-out word marks already removed. */
  lines: string[];
  /** Per-word confidence in reading order (all lines); absent = no highlighting. */
  words?: RecognizedWord[];
  /** Photos the user has left after this one; null = no limit (admin), undefined = not reported (mock). */
  remaining?: number | null;
  /** Developer panel only: the line images the server cut out, as PNG data URLs. */
  crops?: string[];
}

export interface RecognizedWord {
  /** The word exactly as it appears in RecognitionResult.text. */
  text: string;
  /** Model confidence between 0 and 1. */
  confidence: number;
}

export interface RecognitionResult {
  /** Recognised text, one line per text line, joined with "\n". Not spell-corrected. */
  text: string;
  /** Optional per-word confidence, in reading order. Empty while the AI returns text only. */
  words: RecognizedWord[];
}

export interface RecognizeOptions {
  /** Aborted when the user cancels or the timeout is reached. */
  signal: AbortSignal;
}

export interface HandwritingRecognitionService {
  /** Sends one photo, returns its lines. Must reject with an AppError (see errors.ts) on failure. */
  recognize(request: RecognitionRequest, options: RecognizeOptions): Promise<RecognitionResponse>;
}
