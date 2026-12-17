/**
 * Central app configuration: fixed product decisions in one place.
 */
export const config = {
  /** After this long the recognition attempt is cancelled and a timeout error is shown. */
  recognitionTimeoutMs: 60_000,

  recognition: {
    /**
     * Which backend the app uses when it opens.
     * 'server' = the real AI on our PythonAnywhere server (web-app/server/app.py).
     * 'mock'   = the temporary sample-text service, for development without a server.
     * The developer panel (?dev=1) can switch between them while testing.
     */
    defaultBackend: 'server' as 'server' | 'mock',
    /** Address of the recognition endpoint. Relative, because the website and the AI run on the same server. */
    apiUrl: '/api/recognize',
  },

  account: {
    /** Account endpoints on the same server (web-app/server/app.py). */
    meUrl: '/api/me',
    loginUrl: '/api/login',
    registerUrl: '/api/register',
    logoutUrl: '/api/logout',
    /** Same rules as the server (accounts.py): 4 to 20 English letters a-z and digits. */
    usernamePattern: /^[A-Za-z0-9]{4,20}$/,
    passwordMinLength: 8,
  },

  /**
<<<<<<< HEAD
   * Highlighting of uncertain words in the editor, for everyone. The server
   * sends a confidence for every word (web-app/server/confidence.py).
   */
  highlightUncertainWords: true,

  /**
   * Words with confidence below this value are highlighted as uncertain.
   * Same as CONF_SURE in web-app/server/confidence.py (and latvian_htr/confidence.py):
   * everything below it is category 1 ("???") or 2 (not sure).
   */
=======
   * Highlighting of uncertain words in the editor. The server sends a
   * confidence per word (server/confidence.py); set to false to switch it off.
   */
  highlightUncertainWords: true,

  /** Words with confidence below this value are highlighted as uncertain (when highlighting is on). */
>>>>>>> 106d536bab0c3cd9714be7c87710e4c10a7da48d
  uncertainConfidenceThreshold: 0.85,

  image: {
    /** The processed image must fit inside 1920 x 1080 (or 1080 x 1920 for portrait). */
    maxLongSide: 1920,
    maxShortSide: 1080,
  },

  photos: {
    /** Total size of all selected photos together (the original files). */
    maxTotalBytes: 50 * 1024 * 1024,
  },

  terms: {
    /**
     * Version of the terms of use. When it changes, every user sees the terms
     * window again and has to choose again. Use the "Spēkā no" date.
     */
    version: '2026-12-07',
    /** Key in the browser's localStorage where the user's choice is remembered. */
    storageKey: 'lvra.terms',
  },

  /** Contact email shown in the terms of use and the privacy notice. */
  privacyContactEmail: 'slepie.dev@gmail.com',
} as const;
