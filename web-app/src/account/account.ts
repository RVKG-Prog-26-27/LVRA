/**
 * Accounts: talks to the server's /api/me, /api/login, /api/register and
 * /api/logout (web-app/server/app.py). The server keeps the login in a
 * cookie, so the browser stores nothing here itself.
 *
 * Limits (decided by the server, shown by the app):
 *   not logged in    3 photos in total
 *   logged in        5 photos per day (resets at midnight Riga time)
 *   admin "cloudy"   no limit, and the only account that sees ?dev=1
 */
import { config } from '../config/config';

export interface AccountStatus {
  /** User name, or null when not logged in. */
  user: string | null;
  admin: boolean;
  /** Photos left; null = no limit. */
  remaining: number | null;
  /** 3 (total, no account), 5 (per day), or null (admin). */
  limit: number | null;
  period: 'total' | 'day' | null;
}

export type AccountErrorCode =
  | 'BAD_USERNAME'
  | 'BAD_PASSWORD'
  | 'USERNAME_TAKEN'
  | 'BAD_LOGIN'
  | 'TOO_MANY_ATTEMPTS'
  | 'OFFLINE'
  | 'UNKNOWN';

const KNOWN: AccountErrorCode[] = ['BAD_USERNAME', 'BAD_PASSWORD', 'USERNAME_TAKEN', 'BAD_LOGIN', 'TOO_MANY_ATTEMPTS'];

export class AccountError extends Error {
  constructor(readonly code: AccountErrorCode) {
    super(code);
    this.name = 'AccountError';
  }
}

/** Shown until the server answers (and if it cannot be reached): not logged in, 3 photos. */
export const GUEST: AccountStatus = { user: null, admin: false, remaining: null, limit: null, period: null };

function parseStatus(body: unknown): AccountStatus {
  const b = (body ?? {}) as Partial<AccountStatus>;
  return {
    user: typeof b.user === 'string' ? b.user : null,
    admin: b.admin === true,
    remaining: typeof b.remaining === 'number' ? b.remaining : null,
    limit: typeof b.limit === 'number' ? b.limit : null,
    period: b.period === 'total' || b.period === 'day' ? b.period : null,
  };
}

async function call(url: string, body?: object): Promise<AccountStatus> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: body === undefined && url === config.account.meUrl ? 'GET' : 'POST',
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      credentials: 'same-origin',
    });
  } catch {
    throw new AccountError('OFFLINE');
  }
  let json: unknown = null;
  try {
    json = await response.json();
  } catch {
    // Not JSON: handled below.
  }
  if (!response.ok) {
    const code = (json as { error?: string } | null)?.error as AccountErrorCode | undefined;
    throw new AccountError(code && KNOWN.includes(code) ? code : 'UNKNOWN');
  }
  return parseStatus(json);
}

export const accountApi = {
  me: () => call(config.account.meUrl),
  login: (username: string, password: string) => call(config.account.loginUrl, { username, password }),
  register: (username: string, password: string) => call(config.account.registerUrl, { username, password }),
  logout: () => call(config.account.logoutUrl, {}),
};

/** Same rules as the server, checked before sending so the user sees the problem at once. */
export function usernameProblem(username: string): AccountErrorCode | null {
  return config.account.usernamePattern.test(username.trim()) ? null : 'BAD_USERNAME';
}

export function passwordProblem(password: string): AccountErrorCode | null {
  if (password.length < config.account.passwordMinLength) return 'BAD_PASSWORD';
  const hasDigit = /\d/.test(password);
  const hasSpecial = /[^\p{L}\p{N}\s]/u.test(password);
  return hasDigit && hasSpecial ? null : 'BAD_PASSWORD';
}
