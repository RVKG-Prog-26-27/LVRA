"""
LVRA server: one Flask app that serves the website and runs the AI.

  GET  /                 the built website (web-app/dist, made with "npm run build")
  POST /api/recognize    one photo in, recognised lines out
  GET  /api/me           who is logged in and how many photos are left
  POST /api/register     new account {"username", "password"}, logs in
  POST /api/login        {"username", "password"}
  POST /api/logout
  GET  /api/health       quick check that the server and the model are in place

POST /api/recognize, multipart/form-data:
  image             the photo (JPEG or PNG), already turned the right way up and
                    scaled by the browser to fit 1920 x 1080
  training_consent  "true" or "false"
  dev               "1" from the developer panel (?dev=1); only the admins get
                    the line images and the raw text back
  lm                "1" or "0" from the developer panel: the language model on or
                    off for this request (admins only; everyone else gets LVRA_LM)
The server splits the photo into lines (segmentation.py, which finds the
lines with the detector network in line_detector.py), reads every line with
the model (htr_numpy.py) and answers 200 with JSON
  {"lines": ["first line", "second line", ...],
<<<<<<< HEAD
   "words": [[{"text": "first", "confidence": 0.93, "category": 3}, ...], ...],
   "remaining": 2, "lm": false}
("lines" = what the user sees: crossed-out word marks removed, unreadable words
as "???", unsure words with the second choice letter (confidence.py);
"words" = the same words per line, the website highlights those below 0.85;
"remaining" = photos left, null = no limit; "lm" = language model used),
=======
   "words": [{"text": "first", "confidence": 0.93}, ...], "remaining": 2}
("remaining" = photos left, null = no limit; crossed-out word marks removed),
>>>>>>> 106d536bab0c3cd9714be7c87710e4c10a7da48d
or an error as JSON {"error": "<code>"} with a code the web app knows:
INVALID_IMAGE, NO_TEXT_FOUND, POOR_QUALITY, SERVICE_UNAVAILABLE, LIMIT_REACHED.

Accounts and limits: see accounts.py (3 photos without an account, 5 per day
with one, no limit for the admins "cloudy" and "fxjzoe"). Add or remove accounts
by hand with manage_users.py. The account "fxjzoe" is premade (accounts.PREMADE)
and sees every number as "67" and every word as "slava_ukraine".

Privacy (must match the privacy notice):
  * Uploads are read into memory only, never into temporary files.
  * training_consent=false: nothing from the photo is written to disk; the
    photo and its line images are gone when the request ends.
  * training_consent=true: only the line images and the AI's raw text are added
    to DATA_DIR (images/ + labels.csv), in the format latvian_htr/train.py
    reads with --real-data. The photo itself is never saved. Files get unique
    names, and nothing links them to a person or an account.
  * Accounts: user name + password hash (users.json); counts of used photos
    per account and per random browser id (usage.json). No IP addresses.

Settings (environment variables, all optional):
  LVRA_HTR_DIR      folder of the AI code, default: ../../latvian_htr from this file
  LVRA_CHECKPOINT   model weights, default: checkpoints/stage2/crnn_best.pt in LVRA_HTR_DIR
  LVRA_LM           "1" switches the language model on for everyone, default: off
  LVRA_LM_FILE      the language model, default: data/lm_char6.json in LVRA_HTR_DIR
  LVRA_DATA_DIR     where training data is kept, default: ~/lvra_data/real_dataset
                    (on PythonAnywhere: /home/user.name/lvra_data/real_dataset)
  LVRA_STATE_DIR    accounts and counts, default: ~/lvra_data
  LVRA_DETECTOR     line detector model, default: models/PP-OCRv6_det_small.onnx next to this file
  LVRA_DETECTOR_THREADS  CPU threads for the line detector, default: 2
"""

import base64
import csv
import datetime
import io
import os
import re
import secrets
import time
from urllib.parse import urlparse

from flask import Flask, Request, g, jsonify, request, send_from_directory, session
from flask.sessions import SecureCookieSessionInterface
from PIL import Image, ImageOps

import accounts
from alphabet_table import strip_struck
from htr_numpy import Recognizer
from line_detector import LineDetector
from confidence import align
from segmentation import crop_to_image, split_into_lines

try:
    import fcntl  # file locking on Linux (PythonAnywhere)
except ImportError:  # Windows, local testing only
    fcntl = None

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_APP_DIR = os.path.dirname(HERE)
DIST_DIR = os.path.join(WEB_APP_DIR, "dist")
HTR_DIR = os.path.abspath(os.environ.get("LVRA_HTR_DIR", os.path.join(WEB_APP_DIR, "..", "latvian_htr")))
CHECKPOINT = os.environ.get("LVRA_CHECKPOINT", os.path.join(HTR_DIR, "checkpoints", "stage2", "crnn_best.pt"))
LM_FILE = os.environ.get("LVRA_LM_FILE", os.path.join(HTR_DIR, "data", "lm_char6.json"))
LM_ON = os.environ.get("LVRA_LM", "0") == "1"   # the language model for everyone (switch in the WSGI file)
DATA_DIR = os.path.expanduser(os.environ.get("LVRA_DATA_DIR", "~/lvra_data/real_dataset"))

MAX_LINES = 100            # more lines than this in one photo is treated as unreadable
MAX_PHOTO_SIDE = 4000      # larger uploads are refused (the browser sends at most 1920 x 1080)
FIT_LONG, FIT_SHORT = 1920, 1080
ANON_COOKIE = "lvra_anon"
ANON_COOKIE_DAYS = 365
LOGIN_ATTEMPTS = 10        # wrong passwords per user name ...
LOGIN_WINDOW_S = 15 * 60   # ... within this time, then logins for that name pause
Image.MAX_IMAGE_PIXELS = 40_000_000


class InMemoryRequest(Request):
    """Keeps uploaded files in memory. Flask would otherwise put large uploads into temporary files on disk."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


def _https():
    return request.is_secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https"


class SessionInterface(SecureCookieSessionInterface):
    """The login cookie is marked Secure on https (the live site) but still works on http://127.0.0.1."""

    def get_cookie_secure(self, app):
        return _https()


app = Flask(__name__, static_folder=None)
app.request_class = InMemoryRequest
app.session_interface = SessionInterface()
app.config.update(
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16 MB per request
    SECRET_KEY=accounts.secret_key(),
    SESSION_COOKIE_NAME="lvra_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=datetime.timedelta(days=30),
)

accounts.ensure_premade()
recognizer = Recognizer(CHECKPOINT, LM_FILE)
detector = LineDetector()
_failed_logins = {}  # user name -> times of recent wrong passwords (this process only)


def error(code, status, **extra):
    return jsonify({"error": code, **extra}), status


@app.errorhandler(413)
def too_large(_):
    return error("INVALID_IMAGE", 413)


# ---------------------------------------------------------------- who is asking

def current_user():
    """The logged-in user name, or None. An account deleted meanwhile counts as logged out."""
    name = session.get("user")
    if name and not accounts.user_exists(name):
        session.clear()
        return None
    return name


def anon_id():
    """The random id of this browser (cookie), made on first use. Used only to count free photos."""
    value = request.cookies.get(ANON_COOKIE, "")
    if len(value) < 16 or len(value) > 64 or not value.replace("-", "").replace("_", "").isalnum():
        value = getattr(g, "new_anon", None) or secrets.token_urlsafe(16)
        g.new_anon = value
    return value


@app.after_request
def set_anon_cookie(response):
    if getattr(g, "new_anon", None):
        response.set_cookie(
            ANON_COOKIE, g.new_anon, max_age=ANON_COOKIE_DAYS * 86400,
            httponly=True, samesite="Lax", secure=_https(),
        )
    return response


@app.before_request
def same_site_only():
    """API changes are accepted only from our own pages (a simple guard against other sites posting here)."""
    if request.method == "POST" and request.path.startswith("/api/"):
        origin = request.headers.get("Origin")
        if origin and urlparse(origin).netloc != request.host:
            return error("FORBIDDEN", 403)
    return None


def status_payload():
    return accounts.status(current_user(), anon_id())


# ---------------------------------------------------------------- website

@app.get("/")
def index():
    if not os.path.isfile(os.path.join(DIST_DIR, "index.html")):
        return "The website is not built yet. Run 'npm run build' in the web-app folder.", 503
    return send_from_directory(DIST_DIR, "index.html")


@app.get("/<path:path>")
def static_files(path):
    if path.startswith("api/"):
        return error("UNKNOWN", 404)
    return send_from_directory(DIST_DIR, path)


# ---------------------------------------------------------------- accounts

def _credentials():
    body = request.get_json(silent=True) or {}
    return str(body.get("username") or ""), body.get("password")


def _log_in(name):
    session.clear()
    session["user"] = name
    session.permanent = True  # stays logged in for 30 days (PERMANENT_SESSION_LIFETIME)


@app.get("/api/me")
def me():
    return jsonify(status_payload())


@app.post("/api/register")
def register():
    if not request.is_json:
        return error("INVALID_REQUEST", 400)
    name, password = _credentials()
    problem = accounts.create_user(name, password)
    if problem:
        return error(problem, 409 if problem == "USERNAME_TAKEN" else 400)
    _log_in(accounts.normalize_username(name))
    return jsonify(status_payload())


@app.post("/api/login")
def login():
    if not request.is_json:
        return error("INVALID_REQUEST", 400)
    name, password = _credentials()
    key = accounts.normalize_username(name)
    now = time.time()
    recent = [t for t in _failed_logins.get(key, []) if now - t < LOGIN_WINDOW_S]
    if len(recent) >= LOGIN_ATTEMPTS:
        return error("TOO_MANY_ATTEMPTS", 429)
    user = accounts.check_login(name, password)
    if user is None:
        _failed_logins[key] = recent + [now]
        return error("BAD_LOGIN", 401)
    _failed_logins.pop(key, None)
    _log_in(user)
    return jsonify(status_payload())


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(status_payload())


# ---------------------------------------------------------------- API

@app.get("/api/health")
def health():
    return jsonify(
        {
            "website_built": os.path.isfile(os.path.join(DIST_DIR, "index.html")),
            "checkpoint_found": os.path.isfile(CHECKPOINT),
            "model_loaded": recognizer.loaded,
            "detector_found": detector.found,
            "detector_loaded": detector.loaded,
            "preprocess": recognizer.preprocess if recognizer.loaded else None,
            "lm_on": LM_ON,
            "lm_found": os.path.isfile(LM_FILE),
            "lm_loaded": recognizer.lm_loaded,
        }
    )


def read_photo(upload):
    """The uploaded photo as an RGB Pillow image, scaled to fit 1920 x 1080. None if it is not a usable image."""
    try:
        img = Image.open(io.BytesIO(upload.read()))
        if img.format not in ("JPEG", "PNG"):
            return None
        if max(img.size) > MAX_PHOTO_SIDE:
            return None
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
    except Exception:
        return None
    w, h = img.size
    scale = min(1.0, FIT_LONG / max(w, h), FIT_SHORT / min(w, h))
    if scale < 1:
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return img


@app.post("/api/recognize")
def recognize():
    user = current_user()
    anon = anon_id()
    left = accounts.remaining(user, anon)
    if left == 0:
        return error("LIMIT_REACHED", 429, remaining=0)

    upload = request.files.get("image")
    if upload is None:
        return error("INVALID_IMAGE", 400)
    consent = request.form.get("training_consent") == "true"
    admin = accounts.is_admin(user)
    dev = request.form.get("dev") == "1" and admin
    use_lm = LM_ON
    if admin and request.form.get("lm") in ("0", "1"):
        use_lm = request.form.get("lm") == "1"   # the developer panel's switch, for this request only

    photo = read_photo(upload)
    if photo is None:
        return error("INVALID_IMAGE", 400)

    try:
        crops = split_into_lines(photo, detector)
    except FileNotFoundError:
        app.logger.exception("Line detector model missing")
        return error("SERVICE_UNAVAILABLE", 503)
    except Exception:
        app.logger.exception("Line splitting failed")
        return error("SERVICE_UNAVAILABLE", 503)
    if not crops:
        return error("NO_TEXT_FOUND", 422)
    if len(crops) > MAX_LINES:
        return error("POOR_QUALITY", 422)
    images = [crop_to_image(c) for c in crops]

    # Recognise every line.
    try:
        readings = [recognizer.read(img, use_lm) for img in images]
    except FileNotFoundError:
        app.logger.exception("Model files missing")
        return error("SERVICE_UNAVAILABLE", 503)
    except Exception:
        app.logger.exception("Recognition failed")
        return error("SERVICE_UNAVAILABLE", 503)

    texts = [r.raw for r in readings]  # training data: what the model really read
    shown = [strip_struck(r.shown).replace("\n", " ").strip() for r in readings]
    words = [
        [{"text": w.site_value, "confidence": round(w.confidence, 3), "category": w.category} for w in r.words]
        for r in readings
    ]
    if not any(shown):
        return error("NO_TEXT_FOUND", 422)
    if user in accounts.JOKE_USERS:
        shown = [joke_text(t) for t in shown]
        for line in words:
            for w in line:
                w["text"] = joke_text(w["text"])

    if consent:
        try:
            save_for_training(images, texts)
        except Exception:
            # The user still gets the text; the failed save is only logged.
            app.logger.exception("Saving training data failed")

    left = accounts.count_photo(user, anon)
    body = {"lines": shown, "words": words, "remaining": left, "lm": use_lm}
    if dev:
        body["crops"] = [_png_data_url(img) for img in images]
        body["raw"] = texts
    return jsonify(body)


_TOKEN = re.compile(r"[^\W_]+")  # a run of letters and digits (any alphabet)


def joke_text(text):
    """For accounts.JOKE_USERS: every number becomes "67", every word "slava_ukraine".
    Spaces, punctuation and "???" stay. A token with any letter in it ("H2Bs") is a word."""
    return _TOKEN.sub(lambda m: "slava_ukraine" if any(c.isalpha() for c in m.group()) else "67", text)


def _png_bytes(img):
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _png_data_url(img):
    return "data:image/png;base64," + base64.b64encode(_png_bytes(img)).decode("ascii")


def save_for_training(images, texts):
    """
    Adds the lines to DATA_DIR in latvian_htr's format:
      DATA_DIR/labels.csv   filename,text   (text = the AI's guess, the team corrects it;
                                             crossed-out word marks are kept here)
      DATA_DIR/images/<YYYYMMDD_HHMMSS>_<random>_0001.png
    """
    images_dir = os.path.join(DATA_DIR, "images")
    os.makedirs(images_dir, exist_ok=True)
    batch = f"{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"

    rows = []
    for k, (img, text) in enumerate(zip(images, texts)):
        stored = f"{batch}_{k + 1:04d}.png"
        with open(os.path.join(images_dir, stored), "wb") as f:
            f.write(_png_bytes(img))
        rows.append([stored, text])

    labels_path = os.path.join(DATA_DIR, "labels.csv")
    with open(labels_path, "a", encoding="utf-8", newline="") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if f.tell() == 0:
                f.write("filename,text\n")
            csv.writer(f, lineterminator="\n").writerows(rows)
        finally:
            if fcntl:
                fcntl.flock(f, fcntl.LOCK_UN)


if __name__ == "__main__":
    # Local testing: python server/app.py, then open http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=False)