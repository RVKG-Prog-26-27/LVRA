import { useEffect, useRef, useState } from 'react';
import {
  accountApi,
  AccountError,
  passwordProblem,
  usernameProblem,
  type AccountErrorCode,
  type AccountStatus,
} from '../account/account';
import { lv } from '../i18n/lv';

export type AuthMode = 'login' | 'register';

interface Props {
  open: boolean;
  mode: AuthMode;
  onModeChange: (mode: AuthMode) => void;
  onDone: (status: AccountStatus) => void;
  onClose: () => void;
}

/**
 * Login and sign-up in one window, with two tabs. Sign-up asks only for a
 * user name and a password; the rules are checked here first and again on
 * the server. The password is sent only to our own server, which keeps a
 * one-way hash of it.
 */
export function AuthDialog({ open, mode, onModeChange, onDone, onClose }: Props) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [password2, setPassword2] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
    if (!open) {
      setPassword('');
      setPassword2('');
      setProblem(null);
    }
  }, [open]);

  useEffect(() => setProblem(null), [mode]);

  const isRegister = mode === 'register';

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (busy) return;
    const name = username.trim();
    let code: AccountErrorCode | null = null;
    if (isRegister) {
      code = usernameProblem(name) ?? passwordProblem(password);
      if (!code && password !== password2) {
        setProblem(lv.passwordsDiffer);
        return;
      }
    } else if (!name || !password) {
      code = 'BAD_LOGIN';
    }
    if (code) {
      setProblem(lv.accountErrors[code]);
      return;
    }
    setBusy(true);
    setProblem(null);
    try {
      const status = isRegister ? await accountApi.register(name, password) : await accountApi.login(name, password);
      setUsername('');
      onDone(status);
    } catch (error) {
      setProblem(lv.accountErrors[error instanceof AccountError ? error.code : 'UNKNOWN']);
    } finally {
      setBusy(false);
    }
  };

  return (
    <dialog ref={dialogRef} className="privacy auth" aria-labelledby="auth-title" onClose={onClose}>
      <p className="auth-logo" aria-hidden="true">
        {lv.appName}
      </p>
      <h2 id="auth-title" className="sr-only">
        {isRegister ? lv.register : lv.login}
      </h2>
      <div className="auth-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={!isRegister}
          className={`auth-tab${!isRegister ? ' is-active' : ''}`}
          onClick={() => onModeChange('login')}
        >
          {lv.login}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={isRegister}
          className={`auth-tab${isRegister ? ' is-active' : ''}`}
          onClick={() => onModeChange('register')}
        >
          {lv.register}
        </button>
      </div>

      <form className="auth-form" onSubmit={submit} noValidate>
        <label className="field">
          <span>{lv.username}</span>
          <input
            type="text"
            name="username"
            autoComplete="username"
            autoCapitalize="none"
            spellCheck={false}
            maxLength={20}
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            required
          />
          {isRegister && <small>{lv.usernameHint}</small>}
        </label>
        <label className="field">
          <span>{lv.password}</span>
          <input
            type="password"
            name="password"
            autoComplete={isRegister ? 'new-password' : 'current-password'}
            maxLength={128}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
          />
          {isRegister && <small>{lv.passwordHint}</small>}
        </label>
        {isRegister && (
          <label className="field">
            <span>{lv.passwordAgain}</span>
            <input
              type="password"
              name="password2"
              autoComplete="new-password"
              maxLength={128}
              value={password2}
              onChange={(e) => setPassword2(e.target.value)}
              required
            />
          </label>
        )}

        {problem && (
          <p className="auth-problem" role="alert">
            {problem}
          </p>
        )}

        <div className="actions">
          <button type="submit" className="btn btn-primary auth-submit" disabled={busy}>
            {busy ? lv.pleaseWait : isRegister ? lv.register : lv.login}
          </button>
          <button type="button" className="btn btn-quiet" onClick={onClose}>
            {lv.close}
          </button>
        </div>
      </form>

      <p className="muted auth-switch">
        {isRegister ? lv.haveAccount : lv.noAccountYet}{' '}
        <button type="button" className="link" onClick={() => onModeChange(isRegister ? 'login' : 'register')}>
          {isRegister ? lv.login : lv.register}
        </button>
        {!isRegister && <> · {lv.registerPerks}</>}
      </p>
    </dialog>
  );
}
