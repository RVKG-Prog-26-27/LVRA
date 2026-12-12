import { useCallback, useEffect, useState } from 'react';
import { accountApi, GUEST, type AccountStatus } from './account';

/**
 * The login state and the photos left, loaded from the server when the app
 * opens. After each recognised photo the server reports the new count, which
 * is put in with setRemaining, so no extra request is needed.
 */
export function useAccount() {
  const [status, setStatus] = useState<AccountStatus>(GUEST);
  const [loaded, setLoaded] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setStatus(await accountApi.me());
    } catch {
      // Server not reachable: keep the guest state; recognition will show the real error.
    } finally {
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const setRemaining = useCallback((remaining: number | null | undefined) => {
    if (remaining === undefined) return; // Not reported (mock backend): nothing changes.
    setStatus((s) => ({ ...s, remaining }));
  }, []);

  const logout = useCallback(async () => {
    try {
      setStatus(await accountApi.logout());
    } catch {
      void refresh();
    }
  }, [refresh]);

  return { status, loaded, setStatus, setRemaining, refresh, logout };
}
