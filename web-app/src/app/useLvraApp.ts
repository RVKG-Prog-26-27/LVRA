import { useCallback, useEffect, useMemo, useReducer, useRef } from 'react';
import { config } from '../config/config';
import { loadImageFile, preparePhoto } from '../image/imageProcessing';
import { createRecognitionService } from '../recognition/createRecognitionService';
import { devInspector } from '../recognition/devInspector';
import { toAppError, type AppErrorCode } from '../recognition/errors';
import { mockSettings } from '../recognition/mockSettings';
import { recognizeHandwriting } from '../recognition/recognizeHandwriting';
import { buildSegments } from '../recognition/segments';
import { appReducer, initialState, type PhotoItem, type PhotoResult } from './appState';

export interface LvraAppOptions {
  /** The user's choice in the terms window; the server keeps line images for training only when true. */
  trainingConsent: boolean;
  /** The developer panel is open (admin account with ?dev=1). */
  dev: boolean;
  /** Photos the user has left (null = no limit), from the account status. */
  remaining: number | null;
  /** Called with the new count after each photo the server recognised (or refused for the limit). */
  onRemaining: (remaining: number | null | undefined) => void;
}

/**
 * Connects the UI to the image and recognition layers.
 */
export function useLvraApp({ trainingConsent, dev, remaining, onRemaining }: LvraAppOptions) {
  const service = useMemo(() => createRecognitionService(), []);
  /** The count during a batch of photos (the prop only updates after a render). */
  const remainingRef = useRef(remaining);
  useEffect(() => {
    remainingRef.current = remaining;
  }, [remaining]);
  const [state, dispatch] = useReducer(appReducer, initialState);
  /** The photos currently held in memory, so they can always be released. */
  const itemsRef = useRef<PhotoItem[]>([]);
  const nextIdRef = useRef(1);
  const abortRef = useRef<AbortController | null>(null);

  const releaseItems = useCallback((items: PhotoItem[]) => {
    for (const item of items) item.image.release();
    const ids = new Set(items.map((i) => i.id));
    itemsRef.current = itemsRef.current.filter((i) => !ids.has(i.id));
  }, []);

  /** Deletes every photo from memory. Called after recognition and whenever the user starts over. */
  const releaseAll = useCallback(() => releaseItems([...itemsRef.current]), [releaseItems]);

  useEffect(
    () => () => {
      abortRef.current?.abort();
      releaseAll();
    },
    [releaseAll],
  );

  /** Adds the chosen photos (one from the camera, or several from the gallery) in the order given. */
  const selectFiles = useCallback(
    async (files: File[] | null) => {
      if (!files || files.length === 0) {
        dispatch({ type: 'SELECTION_CANCELLED' });
        return;
      }
      dispatch({ type: 'LOAD_START' });

      let total = itemsRef.current.reduce((sum, item) => sum + item.bytes, 0);
      const added: PhotoItem[] = [];
      let skippedForSize = false;
      let loadError: AppErrorCode | null = null;

      for (const file of files) {
        if (total + file.size > config.photos.maxTotalBytes) {
          skippedForSize = true;
          continue;
        }
        try {
          const image = await loadImageFile(file, config.image.maxLongSide, config.image.maxShortSide);
          const item: PhotoItem = { id: nextIdRef.current++, image, rotation: 0, bytes: file.size };
          added.push(item);
          itemsRef.current.push(item);
          total += file.size;
        } catch (error) {
          loadError = toAppError(error).code;
        }
      }
      dispatch({ type: 'LOAD_DONE', added, skippedForSize, loadError });
    },
    [],
  );

  const rotate = useCallback((id: number, delta: 90 | -90) => dispatch({ type: 'ROTATE', id, delta }), []);

  const remove = useCallback(
    (id: number) => {
      const item = itemsRef.current.find((i) => i.id === id);
      if (item) releaseItems([item]);
      dispatch({ type: 'REMOVE', id });
    },
    [releaseItems],
  );

  const recognize = useCallback(async () => {
    if (state.step !== 'preview' || state.items.length === 0) return;
    const { items } = state;
    dispatch({ type: 'RECOGNIZE_START' });

    const controller = new AbortController();
    abortRef.current = controller;
    devInspector.startBatch();
    const timeoutMs = mockSettings.timeoutOverrideMs || config.recognitionTimeoutMs;
    const results: PhotoResult[] = [];

    try {
      // One photo after another, each as its own request; the server splits it into lines.
      for (let i = 0; i < items.length; i++) {
        dispatch({ type: 'RECOGNIZE_PROGRESS', current: i });
        // No free photos left: the rest are not sent (the mock does not count).
        if (mockSettings.backend === 'server' && remainingRef.current === 0) {
          results.push({ ok: false, error: 'LIMIT_REACHED' });
          continue;
        }
        try {
          const { image, rotation } = items[i];
          const photo = await preparePhoto(image, rotation, config.image);
          const outcome = await recognizeHandwriting(service, photo, {
            timeoutMs,
            trainingConsent,
            dev,
            signal: controller.signal,
          });
          if (outcome.remaining !== undefined) remainingRef.current = outcome.remaining;
          onRemaining(outcome.remaining);
          const words = config.highlightUncertainWords ? outcome.result.words : [];
          results.push({
            ok: true,
            segments: buildSegments(outcome.result.text, words, config.uncertainConfidenceThreshold),
          });
        } catch (error) {
          const { code } = toAppError(error);
          if (code === 'CANCELLED') {
            dispatch({ type: 'RECOGNIZE_CANCELLED' });
            return;
          }
          if (code === 'LIMIT_REACHED') {
            remainingRef.current = 0;
            onRemaining(0);
          }
          // This photo failed; the others are still recognised.
          results.push({ ok: false, error: code });
        }
      }

      const firstError = results.find((r): r is { ok: false; error: AppErrorCode } => !r.ok);
      if (firstError && results.every((r) => !r.ok)) {
        // Nothing worked (for example no internet): keep the photos so the user can retry.
        dispatch({ type: 'RECOGNIZE_FAILURE', error: firstError.error });
        return;
      }
      // Recognition done: delete the photos right away, keep only the text.
      releaseAll();
      dispatch({ type: 'RECOGNIZE_DONE', results });
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  }, [state, service, releaseAll, trainingConsent, dev, onRemaining]);

  const cancel = useCallback(() => abortRef.current?.abort(), []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    releaseAll();
    dispatch({ type: 'RESET' });
  }, [releaseAll]);

  return { state, selectFiles, rotate, remove, recognize, cancel, reset };
}
