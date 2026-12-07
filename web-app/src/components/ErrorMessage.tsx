import type { ReactNode } from 'react';
import { errorMessage, lv } from '../i18n/lv';
import type { AppErrorCode } from '../recognition/errors';

interface Props {
  code: AppErrorCode;
  /** Show the "Neizdevās atpazīt tekstu" heading (recognition errors). */
  withTitle?: boolean;
  /** Replaces the standard text for the code (used for the free-photo limit). */
  message?: string;
  children?: ReactNode;
}

export function ErrorMessage({ code, withTitle, message, children }: Props) {
  return (
    <div className="error" role="alert">
      {withTitle && <p className="error-title">{lv.errorTitle}</p>}
      <p>{message ?? errorMessage(code)}</p>
      {children && <div className="actions">{children}</div>}
    </div>
  );
}
