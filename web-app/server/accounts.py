"""
User accounts and free-use limits for the LVRA server.

Files (outside the project, so they are never committed or served):
  ~/lvra_data/users.json    {"anna": "<werkzeug password hash>", ...}
  ~/lvra_data/usage.json    how many photos each visitor has used
  ~/lvra_data/secret_key    random key that signs the login cookie (made on first start)
On PythonAnywhere ~ is /home/user.name. Change the folder with LVRA_STATE_DIR.

Passwords are never stored: werkzeug.security.generate_password_hash makes a
salted one-way hash (scrypt) and check_password_hash compares a login against it.

Limits (must match the terms of use):
  * not logged in: ANON_TOTAL photos in total per browser (counted by a random
    cookie id, so clearing the browser's cookies starts again)
  * logged in: USER_DAILY photos per day; the day changes at midnight Riga time
  * ADMINS ("cloudy" and "fxjzoe"): no limit, and the only accounts that may
    use ?dev=1. They cannot be registered on the website. "cloudy" is created
    with manage_users.py; "fxjzoe" is premade (PREMADE below).
  * JOKE_USERS ("fxjzoe"): the server shows this account every number as "67"
    and every word as "slava_ukraine" (app.py joke_text). The training data
    still gets what the model really read.
"""

import datetime
import json
import os
import re
import secrets
import tempfile
import threading

from werkzeug.security import check_password_hash, generate_password_hash

try:
    import fcntl  # file locking on Linux (PythonAnywhere)
except ImportError:  # Windows, local testing only
    fcntl = None

try:
    from zoneinfo import ZoneInfo

    RIGA = ZoneInfo("Europe/Riga")
except Exception:  # Windows without the tzdata package: fixed winter time is close enough for local testing
    RIGA = datetime.timezone(datetime.timedelta(hours=2))

STATE_DIR = os.path.expanduser(os.environ.get("LVRA_STATE_DIR", "~/lvra_data"))
USERS_FILE = os.path.join(STATE_DIR, "users.json")
USAGE_FILE = os.path.join(STATE_DIR, "usage.json")
SECRET_FILE = os.path.join(STATE_DIR, "secret_key")
LOCK_FILE = os.path.join(STATE_DIR, ".lock")

ANON_TOTAL = 3
USER_DAILY = 5
ADMIN = "cloudy"
FXJZOE = "fxjzoe"  # "FxJzoE": user names are not case sensitive, so it is stored in lower case
ADMINS = {ADMIN, FXJZOE}
JOKE_USERS = {FXJZOE}
RESERVED = set(ADMINS)  # names that cannot be registered on the website

# Premade accounts: added to users.json on start if missing (ensure_premade). Only the
# password hash is kept here (pbkdf2:sha256, made with werkzeug generate_password_hash),
# never the password. Deleting the account with manage_users.py lasts until the next
# reload; to remove it for good, delete its line here too.
PREMADE = {
    FXJZOE: "pbkdf2:sha256:600000$bqmKk6EjOrDCEE1O$d9bcfd7af7298ca9722e5bf1717ecebcd00a3febd51f3003bd3e009faadc79aa",
}

USERNAME_RE = re.compile(r"^[a-z0-9]{4,20}$")
PASSWORD_MIN = 8
PASSWORD_MAX = 128

_thread_lock = threading.Lock()


# ---------------------------------------------------------------- validation

def normalize_username(name):
    """User names are case-insensitive: "Anna" and "anna" are the same account."""
    return (name or "").strip().lower()


def username_problem(name):
    """None if the (normalised) user name is allowed, else an error code."""
    return None if USERNAME_RE.match(name or "") else "BAD_USERNAME"


def password_problem(password):
    """
    None if the password is allowed, else "BAD_PASSWORD".
    Rules: at least 8 characters, at least one digit and at least one special
    symbol (anything that is not a letter, a digit or a space).
    """
    if not isinstance(password, str) or not PASSWORD_MIN <= len(password) <= PASSWORD_MAX:
        return "BAD_PASSWORD"
    has_digit = any(c.isdigit() for c in password)
    has_special = any(not c.isalnum() and not c.isspace() for c in password)
    return None if has_digit and has_special else "BAD_PASSWORD"


# ---------------------------------------------------------------- files

class _Locked:
    """Holds a lock while the JSON files are read and written (threads and, on Linux, processes)."""

    def __enter__(self):
        _thread_lock.acquire()
        os.makedirs(STATE_DIR, exist_ok=True)
        self._f = open(LOCK_FILE, "a")
        if fcntl:
            fcntl.flock(self._f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        try:
            if fcntl:
                fcntl.flock(self._f, fcntl.LOCK_UN)
            self._f.close()
        finally:
            _thread_lock.release()


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}


def _write(path, data):
    """Writes to a temporary file first, then swaps it in, so a crash never leaves half a file."""
    fd, tmp = tempfile.mkstemp(dir=STATE_DIR, prefix=".tmp_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, path)


def secret_key():
    """The key that signs the login cookie. LVRA_SECRET_KEY, or a random key kept in STATE_DIR."""
    if os.environ.get("LVRA_SECRET_KEY"):
        return os.environ["LVRA_SECRET_KEY"]
    with _Locked():
        if not os.path.isfile(SECRET_FILE):
            with open(SECRET_FILE, "w") as f:
                f.write(secrets.token_hex(32))
            try:
                os.chmod(SECRET_FILE, 0o600)
            except OSError:
                pass
        with open(SECRET_FILE) as f:
            return f.read().strip()


# ---------------------------------------------------------------- accounts

_DUMMY_HASH = generate_password_hash("not a real password 1!")


def is_admin(user):
    return user in ADMINS


def ensure_premade():
    """Adds the PREMADE accounts that are not in users.json yet. Existing accounts are never changed."""
    with _Locked():
        users = _read(USERS_FILE)
        missing = {name: hashed for name, hashed in PREMADE.items() if name not in users}
        if missing:
            users.update(missing)
            _write(USERS_FILE, users)


def list_users():
    with _Locked():
        return sorted(_read(USERS_FILE))


def user_exists(name):
    with _Locked():
        return name in _read(USERS_FILE)


def create_user(name, password, allow_reserved=False):
    """Adds an account. Returns None or an error code (BAD_USERNAME, BAD_PASSWORD, USERNAME_TAKEN)."""
    name = normalize_username(name)
    problem = username_problem(name) or password_problem(password)
    if problem:
        return problem
    if name in RESERVED and not allow_reserved:
        return "USERNAME_TAKEN"
    hashed = generate_password_hash(password)
    with _Locked():
        users = _read(USERS_FILE)
        if name in users:
            return "USERNAME_TAKEN"
        users[name] = hashed
        _write(USERS_FILE, users)
    return None


def set_password(name, password):
    """Changes the password of an existing account. Returns None or an error code."""
    name = normalize_username(name)
    problem = password_problem(password)
    if problem:
        return problem
    hashed = generate_password_hash(password)
    with _Locked():
        users = _read(USERS_FILE)
        if name not in users:
            return "NO_SUCH_USER"
        users[name] = hashed
        _write(USERS_FILE, users)
    return None


def delete_user(name):
    """Deletes an account and its usage count (a deletion request under the privacy notice)."""
    name = normalize_username(name)
    with _Locked():
        users = _read(USERS_FILE)
        if name not in users:
            return "NO_SUCH_USER"
        del users[name]
        _write(USERS_FILE, users)
        usage = _read(USAGE_FILE)
        if name in usage.get("users", {}):
            del usage["users"][name]
            _write(USAGE_FILE, usage)
    return None


def check_login(name, password):
    """The normalised user name if the password is right, else None."""
    name = normalize_username(name)
    with _Locked():
        hashed = _read(USERS_FILE).get(name)
    if not isinstance(password, str) or len(password) > PASSWORD_MAX:
        return None
    if hashed is None:
        check_password_hash(_DUMMY_HASH, password)  # same time either way: does not reveal which names exist
        return None
    return name if check_password_hash(hashed, password) else None


# ---------------------------------------------------------------- limits

def today():
    return datetime.datetime.now(RIGA).date().isoformat()


def _remaining(usage, user, anon_id):
    if is_admin(user):
        return None
    if user:
        entry = usage.get("users", {}).get(user) or {}
        used = entry.get("count", 0) if entry.get("date") == today() else 0
        return max(0, USER_DAILY - used)
    used = usage.get("anon", {}).get(anon_id or "", 0)
    return max(0, ANON_TOTAL - used)


def remaining(user, anon_id):
    """Photos left: an int, or None for no limit (the admins)."""
    with _Locked():
        return _remaining(_read(USAGE_FILE), user, anon_id)


def count_photo(user, anon_id):
    """Counts one recognised photo. Returns the photos left afterwards (None = no limit)."""
    if is_admin(user):
        return None
    with _Locked():
        usage = _read(USAGE_FILE)
        if user:
            users = usage.setdefault("users", {})
            entry = users.get(user) or {}
            if entry.get("date") != today():
                entry = {"date": today(), "count": 0}
            entry["count"] = entry.get("count", 0) + 1
            users[user] = entry
        else:
            anon = usage.setdefault("anon", {})
            anon[anon_id] = anon.get(anon_id, 0) + 1
        _write(USAGE_FILE, usage)
        return _remaining(usage, user, anon_id)


def status(user, anon_id):
    """What the web app shows: who is logged in, admin or not, photos left and the kind of limit."""
    left = remaining(user, anon_id)
    if is_admin(user):
        return {"user": user, "admin": True, "remaining": None, "limit": None, "period": None}
    if user:
        return {"user": user, "admin": False, "remaining": left, "limit": USER_DAILY, "period": "day"}
    return {"user": None, "admin": False, "remaining": left, "limit": ANON_TOTAL, "period": "total"}