/**
 * Development only. Keeps the requests of the last "Atpazīt tekstu" press
 * (one per photo) with the lines that came back and the line images the
 * server cut out, so the developer panel (?dev=1, admin account only) can
 * show them. Nothing is recorded unless the panel is enabled.
 */

export interface Inspection {
  backend: string;
  trainingConsent: boolean;
  /** null while waiting, or when the request failed. */
  lines: string[] | null;
  /** PNG data URLs of the line images, from the server (empty for the mock). */
  crops: string[];
  /** The text exactly as the model read it, per line (server only). */
  raw: string[];
  /** Whether the server used the language model (undefined for the mock). */
  lm?: boolean;
}

let enabled = false;
let batch: Inspection[] = [];
const listeners = new Set<() => void>();

function emit() {
  for (const listener of listeners) listener();
}

export const devInspector = {
  enable() {
    enabled = true;
  },
  get enabled(): boolean {
    return enabled;
  },
  get(): Inspection[] {
    return batch;
  },
  subscribe(listener: () => void): () => void {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },
  /** Called once per "Atpazīt tekstu" press, before the first photo is sent. */
  startBatch() {
    if (!enabled) return;
    batch = [];
    emit();
  },
  recordRequest(backend: string, trainingConsent: boolean) {
    if (!enabled) return;
    batch = [...batch, { backend, trainingConsent, lines: null, crops: [], raw: [] }];
    emit();
  },
  recordResponse(lines: string[], crops: string[], raw: string[] = [], lm?: boolean) {
    if (!enabled || batch.length === 0) return;
    batch = [...batch.slice(0, -1), { ...batch[batch.length - 1], lines, crops, raw, lm }];
    emit();
  },
};
