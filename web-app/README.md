# LVRA, Latvijas Valodas Rokraksta Atpazīšana

A responsive web app (phone first) that turns a photo of handwritten Latvian text into digital text the user can read, correct and copy. Made by the Konstantins, team Slepie.

> **Version 0.3 (GOLD).** The web app and the AI run together on PythonAnywhere (EU). The AI is the CRNN model from `../latvian_htr` (`checkpoints/stage2/crnn_best.pt`), run with numpy. New in 0.3: the line splitting runs on the server, user accounts with free-use limits, and a dark design. The lines are found by a small neural network (PaddleOCR text detector, run with onnxruntime).

## User flow

1. **First visit:** the "Lietošanas noteikumi" window opens and cannot be skipped. The user chooses **Piekrītu visiem noteikumiem** (includes consent to AI training) or **Piekrītu tikai obligātajiem** (no training). The choice is remembered in the browser. The footer link "Lietošanas noteikumi" reopens the window to change it.
2. The user taps **Izvēlēties attēlus** (photo library, several photos at once) or **Uzņemt foto** (camera). More photos can be added from the preview with **Uzņemt vēl foto** and **Pievienot no galerijas**. All photos together may be up to 50 MB.
3. The app shows a preview of each photo. The user can rotate or remove each one and confirms with **Atpazīt tekstu**.
4. The photos are recognised one after another. For each photo the browser rotates it and scales it to fit 1920 x 1080 (1080 x 1920 for portrait), then sends it as a JPEG with the consent choice to the server.
5. The server **splits the photo into one image per text line** (straightening it if the writing is tilted), reads every line with the AI and sends the lines back as JSON, top line first, together with the number of photos the user has left.
6. The editor shows the text, one line per text line, in order. With several photos each photo has its own tab ("1. attēls", "2. attēls", ...); a photo that failed shows its error in its tab. The user can correct the text. **Kopēt tekstu** copies one photo's text, **Kopēt visu** copies all of them. Corrections are not sent anywhere.
7. After recognition the photos are deleted from the browser's memory and only the text remains.

**Accounts and limits.** Without an account a browser may recognise **3 photos** in total. A free account (user name and password only) allows **5 photos per day**; the count resets at midnight Riga time. The header shows "Pieslēgties" or the user name with "Iziet", and a small counter under the introduction shows how many photos are left. When the photos run out, the message offers "Pieslēgties" and "Reģistrēties" and the selected photos are kept, so "Mēģināt vēlreiz" works right after logging in. The admin accounts **cloudy** and **FxJzoE** have no limit and are the only accounts that see the developer panel. FxJzoE is premade and sees every number as "67" and every word as "slava_ukraine" (the training data still gets the real reading).

**Uncertain words.** Every recognised word gets a confidence (`server/confidence.py`, a copy of `latvian_htr/confidence.py`). Below 0.40 the word is unreadable and shown as `???`; from 0.40 to 0.85 the word is not sure and its weakest letter is replaced by the network's second choice; from 0.85 it is shown as read. Words below 0.85 (so `???` and the unsure ones) are highlighted in the editor, for everyone.

**Language model.** `server/lm_decode.py` (a copy of `latvian_htr/lm_decode.py`) can decode with the Latvian character model `latvian_htr/data/lm_char6.json`. It is off by default. Switch it on for everyone with `LVRA_LM` in the WSGI file (see Updating), or for your own requests in the developer panel.

## Folder layout

```
LVRA/
  latvian_htr/            the AI (training code, checkpoints).
  web-app/
    src/                  the website (React + TypeScript)
    server/app.py         Flask server: serves the website, the AI endpoint and the account endpoints
    server/segmentation.py    splits a photo into line images (numpy + Pillow)
    server/line_detector.py   finds where the text lines are (neural network, onnxruntime)
    server/models/        the line detector model (PP-OCRv6_det_small.onnx, 10 MB) and its license
    server/htr_numpy.py   the CRNN model run with numpy, and the line image preparation
    server/alphabet_table.py  copy of the character tables and CTC decoding from latvian_htr
    server/lm_decode.py   copy of latvian_htr/lm_decode.py: decoding with the Latvian language model
    server/confidence.py  copy of latvian_htr/confidence.py: word confidence and categories
    server/accounts.py    accounts (werkzeug password hashes) and the free-use limits
    server/manage_users.py    command line tool to add, change or delete accounts
    requirements.txt      Python packages for the server (pythonanywhere.com)
    dist/                 the built website ("npm run build"), this is what the server serves
```

The server reads two files from `latvian_htr` without changing them: `checkpoints/stage2/crnn_best.pt` (the trained weights) and, when the language model is on, `data/lm_char6.json`. It does not import any code from `latvian_htr`, because that code needs PyTorch.

### Keep the server in sync with latvian_htr

The server has its own copies of things the AI side may change. When one of these files changes in `latvian_htr`, the matching server file has to be updated:

| latvian_htr | server |
|---|---|
| `alphabet.py` (letters, punctuation, decoding) | `server/alphabet_table.py` |
| `lm_decode.py` (language model decoding) | `server/lm_decode.py` |
| `confidence.py` (thresholds, categories) | `server/confidence.py` |
| `infer.py` `--lm-alpha`, `--lm-beta`, beam 10 with the LM | `LM_ALPHA`, `LM_BETA`, `LM_BEAM_WIDTH` in `server/htr_numpy.py` |
| `model.py` (layers, pooling sizes) | `forward()` and `check_architecture()` in `server/htr_numpy.py` |
| `synthetic_data.py` `TARGET_HEIGHT` (now 64) | `TARGET_HEIGHT` in `server/htr_numpy.py` |
| `infer.py` / `dataset.py` (image preparation, beam width) | `prepare_line()` and `BEAM_WIDTH` in `server/htr_numpy.py` |
| `dataset.py` `binarize_ink` and the `BW_*` numbers | `binarize_ink()` and `BW_*` in `server/htr_numpy.py` (an exact copy) |

`server/alphabet_table.py` holds four character tables: 181 classes (the current `alphabet.py` with ō, `checkpoints/gold_stage1` and newer), 180 classes (`checkpoints/stage2/crnn_best.pt`, the default), 137 classes (used by `crnn_best_migrated.pt`) and 131 classes (`old_alphabet.py`, used by the older `crnn_best.pt`). The server counts the classes in the checkpoint and picks the matching table. When the checkpoint stores its alphabet fingerprint (`alphabet_hash`, newer checkpoints do), the server also checks that it matches the table. `x_stride` (2 or 4) is read from the checkpoint as well.

**Grey or black-and-white input.** `train.py` stores the image preparation in every new checkpoint (`meta.preprocess`): `"bw"` means `binarize_ink` from `dataset.py`, `"gray"` the older autocontrast and invert. The server reads it and prepares each line the same way. `crnn_best_migrated.pt` stores nothing, so it gets `"gray"`, as it was trained. A new checkpoint trained in `"bw"` mode switches the server to black-and-white by itself; `/api/health` shows which mode is in use.

If the model file no longer fits the server's copy, the server does not return wrong text: recognition fails, users see "Atpazīšana pašlaik nav pieejama", and the error log names the layer or the class count that does not match.

## Running it on your computer

### 1. Install Node.js and Python (one time)

- Node.js **LTS** from https://nodejs.org (check with `node -v`)
- Python 3.10 or newer from https://www.python.org (check with `python --version`)

### 2. Install the packages (one time)

Open a terminal in the `web-app` folder:

```
npm install
pip install -r requirements.txt
```

### 3. Build and run the server

```
npm run build
python server/app.py
```

Open http://127.0.0.1:5000. This is exactly what runs on PythonAnywhere.

For development with automatic reload, keep `python server/app.py` running and start `npm run dev` in a second terminal, then open http://localhost:5173. Requests to `/api` are passed on to the server on port 5000.

### Trying it on a phone

1. Connect the computer and the phone to the same Wi-Fi network.
2. Run the server (`python server/app.py`) and, in a second terminal, `npm run dev:phone`. The terminal prints a "Network" address such as `http://192.168.1.20:5173`.
3. Open that address on the phone.

### Developer panel

Log in as an admin account (**cloudy** or **FxJzoE**) and add `?dev=1` to the address, for example http://localhost:5173/?dev=1. For any other visitor `?dev=1` does nothing. A panel appears at the bottom of the page where you can:

- switch between the **real AI server** and the **mock** (sample text, no server needed),
- choose a mock scenario (success, no handwriting found, poor quality, image rejected, service unavailable, never answers, unexpected error) and the simulated delay,
- shorten the timeout to see the timeout message quickly,
- switch the **language model** on or off for your own requests (everyone else gets the server's setting, `LVRA_LM`),
- see the **last request**: every line image the server cut out, next to the text the AI read from it (and the raw reading when it differs: crossed-out marks, unsure words). Use this to check the line splitting. Only the admin accounts get the line images from the server.

The panel is a developer tool. The admin account has no photo limit, and the mock never counts.

### Accounts on your computer

The accounts live outside the project in `~/lvra_data` (on Windows `%USERPROFILE%\lvra_data`). Create the admin account once, from the `web-app` folder:

```
python server/manage_users.py add cloudy
```

It asks for the password twice (hidden). Other commands: `password <name>` (new password), `delete <name>` (deletes the account and its photo count, for example after a deletion request by email) and `list`.

## Deploying on PythonAnywhere (EU)

The free plan allows one web app, so the website and the AI run as one Flask app.

### 1. Build the website

In the `web-app` folder: `npm run build`. This creates `web-app/dist`.

### 2. Upload the files

Sign in at https://eu.pythonanywhere.com. In the **Files** tab create `/home/user.name/LVRA` and upload into it:

```
/home/user.name/LVRA/web-app/server/        app.py, segmentation.py, line_detector.py, htr_numpy.py,
                                            alphabet_table.py, lm_decode.py, confidence.py,
                                            accounts.py, manage_users.py
/home/user.name/LVRA/web-app/server/models/ PP-OCRv6_det_small.onnx, MODEL_LICENSE.md,
                                            LICENSE-Apache-2.0.txt
/home/user.name/LVRA/web-app/dist/          everything from dist (index.html, favicon.svg, assets/)
/home/user.name/LVRA/web-app/requirements.txt
/home/user.name/LVRA/latvian_htr/checkpoints/stage2/crnn_best.pt
/home/user.name/LVRA/latvian_htr/data/lm_char6.json
```

The zip `LVRA_SERVER_GOLD.zip` already holds exactly these files in these folders: upload it to `/home/user.name`, then in a Bash console run `cd ~` and `unzip -o LVRA_SERVER_GOLD.zip`. Replace `user.name` with your PythonAnywhere username, here and in the steps below. Do not upload `node_modules`. The free plan has little disk space, so upload only the one checkpoint the server uses. An easier way for many files: zip them on your computer, upload the zip, then in a **Bash console** go to the folder with `cd ~` and unpack it with `unzip` followed by the zip's name.

### 3. Install the Python packages

Open a **Bash console** (Consoles tab) and run:

```
pip3.10 install --user -r ~/LVRA/web-app/requirements.txt
```

Flask, numpy and Pillow are usually already installed there; the command then just confirms them. It also installs `onnxruntime` (about 17 MB download), which runs the line detector.

Then create the admin account (it asks for the password twice):

```
cd ~/LVRA/web-app
python3.10 server/manage_users.py add cloudy
```

### 4. Create the web app

**Web** tab, then **Add a new web app**, then **Manual configuration**, then **Python 3.10**.

### 5. Edit the WSGI file

On the Web tab, open the link **WSGI configuration file**, delete everything in it and paste:

```python
import os
import sys

os.environ.setdefault("LVRA_DATA_DIR", "/home/user.name/lvra_data/real_dataset")

path = "/home/user.name/LVRA/web-app/server"
if path not in sys.path:
    sys.path.insert(0, path)

from app import app as application
```

Save it.

### 6. Turn on HTTPS and reload

On the Web tab switch on **Force HTTPS** (copying to the clipboard needs HTTPS), then press **Reload**.

### 7. Check

- https://user.name.eu.pythonanywhere.com/api/health should show `true` for `website_built`, `checkpoint_found`, `detector_found` and `lm_found`. `model_loaded` and `detector_loaded` turn `true` after the first recognition, and `preprocess` then shows `gray` or `bw`.
- https://user.name.eu.pythonanywhere.com shows the app.
- If something fails, the Web tab has an **Error log** link.

### Updating

- Website changed: `npm run build`, upload the new `dist` folder (replace the old one), press **Reload**.
- Server code changed: upload the changed files from `server/`, press **Reload**. The accounts and counts in `~/lvra_data` stay as they are.
- Language model for everyone: in the WSGI file add `os.environ.setdefault("LVRA_LM", "1")` under the `LVRA_DATA_DIR` line and press **Reload** (`"0"` or no line = off). `/api/health` shows `lm_on`. It needs about 80 MB more memory and about 0.02 s per line.
- New model: the simplest way is to upload the new weights into `latvian_htr/checkpoints/stage2/` under the name `crnn_best.pt` (replacing the old file) and press **Reload**. For `checkpoints/gold_stage1/crnn_best.pt` (181 classes) the server already has the table. The grey or black-and-white preparation and the character table follow the checkpoint by themselves. To use a file with another name, add an `LVRA_CHECKPOINT` line to the WSGI file, written like the `LVRA_DATA_DIR` line, with the full path of the new file. If `alphabet.py`, `model.py`, `TARGET_HEIGHT` or the image preparation changed, update the server first (see "Keep the server in sync with latvian_htr").

## Server API

`POST /api/recognize`, `multipart/form-data`:

| Field | Content |
|---|---|
| `image` | the photo (JPEG or PNG), rotated and scaled by the browser to fit 1920 x 1080 |
| `training_consent` | `true` or `false` |
| `dev` | `1` from the developer panel; only the admin accounts get the line images back |
| `lm` | `1` or `0` from the developer panel: language model on or off for this request (admins only) |

Answer `200`: JSON `{"lines": ["first line", ...], "words": [[{"text", "confidence", "category"}, ...], ...], "remaining": 2, "lm": false}` (crossed-out word marks `¤` removed, unreadable words `???`, unsure words with the second choice letter; `words` per line, category 1 unreadable, 2 not sure, 3 sure; `remaining` is `null` for the admins; `lm` = language model used). For the admins with `dev=1` also `"crops"`: the line images as PNG data URLs, and `"raw"`: the text exactly as the model read it. Errors: JSON `{"error": "<code>"}` with `INVALID_IMAGE` (400/413), `NO_TEXT_FOUND` (422), `POOR_QUALITY` (422, more than 100 lines), `LIMIT_REACHED` (429, no free photos left) or `SERVICE_UNAVAILABLE` (503). The web app shows each code as a Latvian message. A photo is counted only after it was recognised.

Limits: 16 MB per request, photos up to 4000 px on the long side (larger ones are refused; anything above 1920 x 1080 is scaled down).

Accounts (JSON in and out, login kept in a signed cookie for 30 days):

| Request | Body | Answer |
|---|---|---|
| `GET /api/me` | | `{"user", "admin", "remaining", "limit", "period"}` |
| `POST /api/register` | `{"username", "password"}` | the same as `/api/me`, logged in; or `BAD_USERNAME`, `BAD_PASSWORD` (400), `USERNAME_TAKEN` (409) |
| `POST /api/login` | `{"username", "password"}` | the same as `/api/me`; or `BAD_LOGIN` (401), `TOO_MANY_ATTEMPTS` (429, 10 wrong passwords in 15 minutes) |
| `POST /api/logout` | | the same as `/api/me`, logged out |

User names: 4 to 20 characters, English letters and digits, not case sensitive ("Anna" = "anna"). "cloudy" and "fxjzoe" cannot be registered on the website. Passwords: at least 8 characters with at least one digit and one special symbol. POST requests from other websites are refused (`FORBIDDEN`, 403).

`GET /api/health`: JSON with `website_built`, `checkpoint_found`, `model_loaded`, `preprocess`, `detector_found`, `detector_loaded`.

Settings (environment variables, all optional): `LVRA_HTR_DIR` (folder of the AI code, default `../latvian_htr`), `LVRA_CHECKPOINT` (default `checkpoints/stage2/crnn_best.pt` in `LVRA_HTR_DIR`), `LVRA_LM` (`1` = language model on for everyone, default off), `LVRA_LM_FILE` (default `data/lm_char6.json` in `LVRA_HTR_DIR`), `LVRA_DATA_DIR` (default `~/lvra_data/real_dataset`), `LVRA_STATE_DIR` (accounts and counts, default `~/lvra_data`), `LVRA_SECRET_KEY` (signs the login cookie; by default a random key is made once and kept in `~/lvra_data/secret_key`).

Files in `~/lvra_data` (never inside the project, so never on GitHub): `users.json` (user name and werkzeug password hash), `usage.json` (photos used per account and per random browser id), `secret_key`.

## Training data

Only for users who chose **Piekrītu visiem noteikumiem** (`training_consent=true`), the server adds the lines to `/home/user.name/lvra_data/real_dataset`:

```
real_dataset/
  labels.csv     filename,text
  images/        20261108_161530_k3f9a2_0001.png, ...
```

This is the format `latvian_htr/train.py --real-data` reads. The `text` column holds the **AI's guess** (crossed-out word marks `¤` kept). The Slepie team checks the images and corrects the text before training. Download the folder from the Files tab (or zip it in a Bash console: `cd ~/lvra_data && zip -r real_dataset.zip real_dataset`).

The photo itself is never saved, and the saved lines are not linked to any account. With `training_consent=false` nothing from the photo is written to disk.

## Architecture

```
User interface          src/App.tsx, src/components/*
                        (short Latvian texts in src/i18n/lv.ts,
                         terms in TermsDialog.tsx, privacy notice in PrivacyNotice.tsx,
                         login and sign-up in AuthDialog.tsx)
Look                    src/styles.css (dark theme), logo font Caveat (@fontsource/caveat, bundled)
Consent                 src/consent/consentStorage.ts (browser localStorage, versioned)
Accounts                src/account/account.ts (API calls, rules), src/account/useAccount.ts
Screen state            src/app/appState.ts, src/app/useLvraApp.ts
Image handling          src/image/imageProcessing.ts (rotate, scale, JPEG), src/image/imageSize.ts
Recognition entry       src/recognition/recognizeHandwriting.ts (timeout, cancel)
Recognition service     src/recognition/types.ts (interface)
                        src/recognition/serverRecognitionService.ts (the real AI)
                        src/recognition/mockRecognitionService.ts (sample text)
                        src/recognition/createRecognitionService.ts (picks the service)
Recognised text         src/recognition/segments.ts (uncertain word highlighting)
Editing and copying     src/editor/editorDom.ts, src/components/ResultEditor.tsx,
                        src/components/ResultTabs.tsx, src/utils/clipboard.ts
Server                  server/app.py (routes), server/segmentation.py (line splitting),
                        server/line_detector.py (finds the lines),
                        server/htr_numpy.py (model), server/alphabet_table.py,
                        server/lm_decode.py (language model), server/confidence.py (word confidence),
                        server/accounts.py (accounts, limits), server/manage_users.py
```

Errors from every layer use one set of codes (`src/recognition/errors.ts`). The UI turns each code into a plain Latvian message, so no technical error text reaches the user.

Fixed product values are in `src/config/config.ts`: backend (`server` or `mock`), 60 s timeout per photo, uncertain word highlighting (on, below 0.85), 1920 x 1080 limit, 50 MB for all photos together, account rules, terms version, privacy contact email. The photo limits (3, 5 per day) are in `server/accounts.py`.

## Line splitting

`server/segmentation.py` splits each photo into line images on the server, with numpy and Pillow. Where the lines are is decided by a small neural network (`server/line_detector.py`).

1. **Lighting:** evens out the lighting, so paper becomes white and shadows disappear.
2. **Ink shapes:** marks the ink and finds the separate ink shapes. Shapes that are not writing are thrown away: anything touching the left or right edge of the photo (table, neighbouring page, fingers), large shapes at the top or bottom edge, a finger coming in from below, page outlines, long printed or ruled lines and filled patches.
3. **Straightening:** measures how much the writing is tilted (up to 12 degrees either way) and straightens the photo, so the lines run level. The line images are cut from the straightened photo.
4. **Finding the lines:** the line detector looks at the cleaned, straightened page and marks a thin band through the middle of every text line. Every ink shape goes to the band it touches. Parts of one line that came out as separate bands (a wide gap between words) are joined when they lie at the same height. A tall shape that reaches into two bands (a long descender touching the line below) is cut between them.
5. **Small marks:** shapes that touch no band go to a line too. A diacritic goes with the letter right over or under it (a hacek or macron with the letter below, a cedilla of ķ, ļ, ņ with the letter above), a period or comma with the line whose baseline it sits on. A word the detector missed becomes a line of its own.
6. **Cutting out:** cuts out each line with a margin. The ink of the lines above and below that falls inside the rectangle is painted white, so every image holds exactly one line.

### The line detector

The detector is PaddleOCR's text detection network PP-OCRv6 det small, as the ONNX file that RapidOCR distributes: about 10 MB, Apache License 2.0 (`server/models/MODEL_LICENSE.md`). It runs with `onnxruntime` on the CPU, no PyTorch. The page is scaled to 1280 pixels on its longer side for the network. The model is loaded on the first recognition. If the model file is missing or cannot be run, the server answers `SERVICE_UNAVAILABLE`; there is no fallback to the old rules.

Why it was added: the old rules grouped the shapes into lines by their position alone. On real handwriting, diacritics floating high over a line (the hacek of Š, the macron of ā) came out as "lines" of their own, and their letters lost them. On the test page "Šis vispār nav mans pirmais rokraksts..." the old rules gave 15 line images for 8 lines; with the detector it is 8, with every diacritic and period in its line.

### Other fixes from the browser version

For letters that came out **white** (vanished into the background) in the browser version:

- The "filled patch" rule threw away short letters written with a thick pen (n, m, u, a), because they fill most of their box. A shape now has to be clearly bigger than a letter and almost solid to count as a patch.
- Step 6 kept only the ink it had detected and painted everything else white, so faint strokes and light pen disappeared. Now each line keeps its own ink with a wider soft edge, faint letter-sized marks inside its letter band, and letter-sized shapes that step 2 threw away but that sit right inside the line. Only other lines' ink and real non-writing are removed.

The crop is greyscale (paper white, ink dark). `prepare_line()` in `server/htr_numpy.py` then makes the network input the checkpoint expects: grey (autocontrast) or black-and-white (`binarize_ink`). The line images saved for training are these greyscale crops.

### Speed and limits

A photo of 1920 x 710 takes about 0.8 to 1 s to split on a desktop computer (the detector itself about 0.5 s), plus about 0.5 s per line to read; PythonAnywhere is slower. Tested on a real handwritten page, on generated pages with ruled lines, uneven light, a tilt and a wide gap between words, and on a page with very tightly packed lines. Known limits: when a mark physically touches a letter of the other line (lines packed so tightly that the ink of two lines meets), it stays with the line that has more of the joined ink. Very strongly curved lines can still come out split. Text from a neighbouring page that is fully inside the photo (not touching its edge) can end up in the line images.
