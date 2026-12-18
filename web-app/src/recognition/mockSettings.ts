/**
 * Settings changed from the developer panel (open the app with ?dev=1).
 * Development only: normal users always get config.recognition.defaultBackend.
 */
import { config } from '../config/config';

export type Backend = 'server' | 'mock';

/** Language model for the developer's own requests: the server's setting (LVRA_LM), or forced on / off. */
export type LmMode = 'server' | 'on' | 'off';

export type MockScenario =
  | 'success'
  | 'NO_TEXT_FOUND'
  | 'POOR_QUALITY'
  | 'INVALID_IMAGE'
  | 'SERVICE_UNAVAILABLE'
  | 'hang'
  | 'UNKNOWN';

export interface MockSettings {
  /** Which recognition backend is used: the real AI server or the mock. */
  backend: Backend;
  scenario: MockScenario;
  /** Simulated processing time. */
  delayMs: number;
  /** When set, overrides the normal 60 s timeout so the timeout error can be tested quickly. */
  timeoutOverrideMs: number | null;
  /** Language model on the real AI server (sent only with the developer panel open). */
  lm: LmMode;
}

export const mockSettings: MockSettings = {
  backend: config.recognition.defaultBackend,
  scenario: 'success',
  delayMs: 1500,
  timeoutOverrideMs: null,
  lm: 'server',
};

export const MOCK_SCENARIO_LABELS: Record<MockScenario, string> = {
  success: 'Success (three sample lines)',
  NO_TEXT_FOUND: 'Error: no handwriting found',
  POOR_QUALITY: 'Error: poor image quality',
  INVALID_IMAGE: 'Error: image rejected',
  SERVICE_UNAVAILABLE: 'Error: service unavailable',
  hang: 'Never answers (tests timeout)',
  UNKNOWN: 'Error: unexpected',
};
