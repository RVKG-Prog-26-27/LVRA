/**
 * Developer panel, visible only when the address contains ?dev=1.
 * Intentionally in English: it is a developer tool, not part of the
 * user-facing app.
 *
 * - Switch between the real AI server and the mock.
 * - Mock scenarios, simulated delay, short timeout.
 * - The last recognition, per photo: every line image the server cut out
 *   (segmentation.py) next to the text the AI read from it.
 *
 * Shown only to the admin account ("cloudy") with ?dev=1; the server sends
 * the line images only to that account.
 */
import { useState, useSyncExternalStore } from 'react';
import { devInspector } from '../recognition/devInspector';
import { MOCK_SCENARIO_LABELS, mockSettings, type Backend, type MockScenario } from '../recognition/mockSettings';

interface Props {
  backend: Backend;
  onBackendChange: (backend: Backend) => void;
}

export function DevPanel({ backend, onBackendChange }: Props) {
  const [, forceRender] = useState(0);
  const batch = useSyncExternalStore(devInspector.subscribe, devInspector.get);

  const update = (change: Partial<typeof mockSettings>) => {
    Object.assign(mockSettings, change);
    if (change.backend) onBackendChange(change.backend);
    forceRender((n) => n + 1);
  };

  return (
    <details className="devpanel" lang="en" open>
      <summary>Developer panel</summary>

      <fieldset>
        <legend>Recognition backend</legend>
        <label className="inline">
          <input
            type="radio"
            name="backend"
            checked={backend === 'server'}
            onChange={() => update({ backend: 'server' })}
          />
          Real AI server (/api/recognize)
        </label>
        <label className="inline">
          <input type="radio" name="backend" checked={backend === 'mock'} onChange={() => update({ backend: 'mock' })} />
          Mock (sample text)
        </label>
      </fieldset>

      {backend === 'mock' && (
        <>
          <label>
            Mock scenario
            <select
              value={mockSettings.scenario}
              onChange={(e) => update({ scenario: e.target.value as MockScenario })}
            >
              {Object.entries(MOCK_SCENARIO_LABELS).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Simulated delay (ms)
            <input
              type="number"
              min={0}
              step={250}
              value={mockSettings.delayMs}
              onChange={(e) => update({ delayMs: Math.max(0, Number(e.target.value) || 0) })}
            />
          </label>
        </>
      )}
      <label>
        Timeout override (s, empty = 60)
        <input
          type="number"
          min={1}
          value={mockSettings.timeoutOverrideMs ? mockSettings.timeoutOverrideMs / 1000 : ''}
          onChange={(e) =>
            update({ timeoutOverrideMs: e.target.value ? Math.max(1, Number(e.target.value)) * 1000 : null })
          }
        />
      </label>

      <h3>Last recognition</h3>
      {batch.length === 0 ? (
        <p>Nothing sent yet. Choose photos and press "Atpazīt tekstu".</p>
      ) : (
        batch.map((inspection, index) => (
          <div key={index} className="devbatch">
            <p>
              <strong>Photo {index + 1}</strong> · backend: <strong>{inspection.backend}</strong> · lines:{' '}
              <strong>{inspection.lines?.length ?? '?'}</strong> · training_consent:{' '}
              <strong>{String(inspection.trainingConsent)}</strong>
            </p>
            {inspection.lines === null ? (
              <p>(waiting, or the request failed)</p>
            ) : (
              <ol className="devlines">
                {inspection.lines.map((text, k) => (
                  <li key={k}>
                    <span>{String(k + 1).padStart(4, '0')}</span>
                    <div>
                      {inspection.crops[k] && <img src={inspection.crops[k]} alt={`line ${k + 1}`} />}
                      <code>{text || '(empty)'}</code>
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </div>
        ))
      )}
    </details>
  );
}
