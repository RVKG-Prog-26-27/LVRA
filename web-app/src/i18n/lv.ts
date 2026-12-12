/**
 * All user-facing texts in Latvian. Keeping them in one file makes wording
 * reviews easy and keeps technical terms out of components.
 * The long texts of the terms of use and the privacy notice are in
 * TermsDialog.tsx and PrivacyNotice.tsx.
 */
import type { AccountErrorCode } from '../account/account';
import type { AppErrorCode } from '../recognition/errors';

/** Latvian number agreement: 1, 21, 31 ... (but not 11) take the singular. */
function singular(n: number): boolean {
  return n % 10 === 1 && n % 100 !== 11;
}

export const lv = {
  appName: 'LVRA',
  appFullName: 'Latvijas Valodas Rokraksta Atpazīšana',
  intro:
    'Nofotografējiet vai izvēlieties attēlu ar rokrakstu latviešu valodā, un LVRA to pārvērtīs tekstā, ko varat labot un kopēt.',

  chooseImage: 'Izvēlēties attēlus',
  takePhoto: 'Uzņemt foto',
  takeAnotherPhoto: 'Uzņemt vēl foto',
  addFromGallery: 'Pievienot no galerijas',
  remove: 'Noņemt',
  sizeLimit: 'Kopējais attēlu izmērs nedrīkst pārsniegt 50 MB. Šo attēlu nevarēja pievienot.',
  formatHint: 'Izmantojiet JPEG vai PNG attēlu.',
  privacyShortConsent:
    'Rindu attēli tiks saglabāti AI modeļa apmācībai. Izvēli var mainīt sadaļā "Lietošanas noteikumi".',
  privacyShortNoConsent: 'Attēli tiek izmantoti tikai teksta atpazīšanai un pēc tam tiek dzēsti.',
  loadingImage: 'Atver attēlu…',
  selectionCancelled:
    'Attēls netika izvēlēts. Ja kamera vai attēlu galerija neatveras, pārlūka vai ierīces iestatījumos atļaujiet tai piekļuvi.',

  previewTitle: 'Vai šis ir pareizais attēls?',
  previewTitleMany: 'Vai šie ir pareizie attēli?',
  photoLabel: (n: number) => `${n}. attēls`,
  previewHint: 'Ja teksts ir šķībs vai apgriezts, pagrieziet attēlu.',
  previewAlt: 'Izvēlētā attēla priekšskatījums',
  rotateLeft: 'Pagriezt pa kreisi',
  rotateRight: 'Pagriezt pa labi',
  chooseAnother: 'Izvēlēties citu attēlu',
  recognize: 'Atpazīt tekstu',

  processing: 'Apstrādā attēlu…',
  processingMany: (n: number, total: number) => `Apstrādā ${n}. attēlu no ${total}…`,
  processingHint: 'Katrs attēls var aizņemt līdz vienai minūtei.',
  cancel: 'Atcelt',

  resultTitle: 'Atpazītais teksts',
  resultHint: 'Pārbaudiet tekstu un, ja nepieciešams, izlabojiet to.',
  uncertainLegend:
    'Iekrāsotie vārdi, iespējams, ir atpazīti neprecīzi. Kad vārdu izlabojat, iekrāsojums pazūd.',
  editorLabel: 'Atpazītais teksts, ko var labot',
  copy: 'Kopēt tekstu',
  copyAll: 'Kopēt visu',
  copied: 'Teksts nokopēts!',
  copyFailed: 'Neizdevās nokopēt tekstu. Iezīmējiet to un nokopējiet manuāli.',
  emptyText: 'Teksta lauks ir tukšs.',
  startOver: 'Atpazīt citu attēlu',

  errorTitle: 'Neizdevās atpazīt tekstu',
  retry: 'Mēģināt vēlreiz',

  /** Shown while the real AI is in use. */
  aiBanner: 'AI vēl mācās, tāpēc atpazītais teksts var būt neprecīzs. Pārbaudiet to un izlabojiet.',
  /** Shown only when the developer panel switches to the mock service. */
  demoBanner:
    'Demonstrācijas režīms: tiek rādīts parauga teksts, nevis jūsu attēla saturs.',

  /** Photos left, shown under the introduction. */
  remainingGuest: (n: number) =>
    n === 0 ? 'Bezmaksas attēli ir izlietoti' : singular(n) ? `Atlicis ${n} bezmaksas attēls` : `Atlikuši ${n} bezmaksas attēli`,
  remainingToday: (n: number) =>
    n === 0 ? 'Šodienas attēli ir izlietoti' : singular(n) ? `Šodien atlicis ${n} attēls` : `Šodien atlikuši ${n} attēli`,
  limitGuest: 'Bezmaksas attēli ir izlietoti. Pieslēdzieties vai reģistrējieties, lai atpazītu līdz 5 attēliem dienā.',
  limitUser: 'Šodienas attēli ir izlietoti. Rīt varēsiet atpazīt vēl 5 attēlus.',

  login: 'Pieslēgties',
  register: 'Reģistrēties',
  logout: 'Iziet',
  adminBadge: 'Administrators',
  username: 'Lietotājvārds',
  password: 'Parole',
  passwordAgain: 'Parole vēlreiz',
  usernameHint: 'No 4 līdz 20 simboliem: angļu burti un cipari.',
  passwordHint: 'Vismaz 8 simboli, tostarp cipars un speciālais simbols, piemēram, ! vai ?.',
  registerPerks: 'Reģistrētiem lietotājiem 5 attēli dienā.',
  noAccountYet: 'Vēl nav konta?',
  haveAccount: 'Jau ir konts?',
  passwordsDiffer: 'Paroles nesakrīt.',
  pleaseWait: 'Lūdzu, uzgaidiet…',
  accountErrors: {
    BAD_USERNAME: 'Lietotājvārdā jābūt no 4 līdz 20 simboliem: tikai angļu burti un cipari.',
    BAD_PASSWORD:
      'Parolē jābūt vismaz 8 simboliem, tostarp vismaz vienam ciparam un vienam speciālajam simbolam, piemēram, ! vai ?.',
    USERNAME_TAKEN: 'Šis lietotājvārds jau ir aizņemts. Izvēlieties citu.',
    BAD_LOGIN: 'Nepareizs lietotājvārds vai parole.',
    TOO_MANY_ATTEMPTS: 'Pārāk daudz neveiksmīgu mēģinājumu. Mēģiniet vēlreiz pēc 15 minūtēm.',
    OFFLINE: 'Nav savienojuma ar serveri. Pārbaudiet internetu un mēģiniet vēlreiz.',
    UNKNOWN: 'Radās neparedzēta kļūda. Lūdzu, mēģiniet vēlreiz.',
  } satisfies Record<AccountErrorCode, string>,

  footer: 'LVRA · Izstrādāja Slepie',
  privacyLink: 'Privātuma paziņojums',
  termsLink: 'Lietošanas noteikumi',
  close: 'Aizvērt',

  termsAcceptAll: 'Piekrītu visiem noteikumiem',
  termsAcceptMandatory: 'Piekrītu tikai obligātajiem',
  termsCurrentConsent: 'Jūsu pašreizējā izvēle: piekrītat visiem noteikumiem, arī AI modeļa apmācībai.',
  termsCurrentNoConsent: 'Jūsu pašreizējā izvēle: piekrītat tikai obligātajiem noteikumiem.',

  errors: {
    NO_IMAGE: 'Vispirms izvēlieties vai nofotografējiet attēlu.',
    NOT_AN_IMAGE: 'Izvēlētais fails nav attēls. Lūdzu, izvēlieties JPEG vai PNG attēlu.',
    UNSUPPORTED_FORMAT: 'Šo attēlu nevar atvērt. Lūdzu, izvēlieties JPEG vai PNG attēlu.',
    IMAGE_PROCESSING_FAILED: 'Attēlu neizdevās sagatavot. Mēģiniet izvēlēties citu attēlu.',
    NO_TEXT_FOUND:
      'Attēlā netika atrasts rokraksts. Pārliecinieties, ka teksts ir labi redzams, un mēģiniet vēlreiz.',
    POOR_QUALITY:
      'Attēls ir pārāk neskaidrs vai tumšs. Nofotografējiet tekstu tuvāk un labākā apgaismojumā.',
    INVALID_IMAGE: 'Šo attēlu nevar apstrādāt. Mēģiniet izvēlēties citu attēlu.',
    LIMIT_REACHED: 'Bezmaksas attēli ir izlietoti.',
    SERVICE_UNAVAILABLE: 'Atpazīšana pašlaik nav pieejama. Lūdzu, mēģiniet vēlāk.',
    TIMEOUT: 'Atpazīšana aizņem pārāk ilgi. Lūdzu, mēģiniet vēlreiz.',
    OFFLINE: 'Nav interneta savienojuma. Pārbaudiet savienojumu un mēģiniet vēlreiz.',
    CANCELLED: 'Atpazīšana tika atcelta.',
    UNKNOWN: 'Radās neparedzēta kļūda. Lūdzu, mēģiniet vēlreiz.',
  } satisfies Record<AppErrorCode, string>,
};

export function errorMessage(code: AppErrorCode): string {
  return lv.errors[code] ?? lv.errors.UNKNOWN;
}
