"""Local administrator credentials and hashed client API keys."""

import argparse
import getpass
import hashlib
import secrets
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

MAX_REQUEST_METRICS = 10000


class AuthStore:
    """Persist credentials, sessions and keys without storing bearer secrets."""

    def __init__(self, path: str = "jobs.db") -> None:
        self.path = path
        with sqlite3.connect(path) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS auth_admin (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    salt BLOB NOT NULL, password_hash BLOB NOT NULL,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY, expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_keys (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, token_hash TEXT UNIQUE NOT NULL,
                    created_at REAL NOT NULL, revoked_at REAL
                );
                CREATE TABLE IF NOT EXISTS auth_options (
                    name TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS request_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL,
                    client_id TEXT, client_name TEXT, method TEXT NOT NULL, path TEXT NOT NULL,
                    status INTEGER NOT NULL, model TEXT, input_tokens INTEGER,
                    output_tokens INTEGER, latency_ms REAL NOT NULL, actor_type TEXT
                );
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(request_metrics)")}
            if "actor_type" not in columns:
                db.execute("ALTER TABLE request_metrics ADD COLUMN actor_type TEXT")

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @staticmethod
    def _hash_password(password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1)

    def setup(self, password: str) -> None:
        """Create the initial admin credential exactly once."""
        if not 12 <= len(password) <= 1024:
            raise ValueError("Administrator password must contain 12 to 1024 characters")
        salt = secrets.token_bytes(16)
        digest = self._hash_password(password, salt)
        with sqlite3.connect(self.path) as db:
            try:
                db.execute("INSERT INTO auth_admin (id, salt, password_hash) VALUES (1, ?, ?)",
                           (salt, digest))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Administrator is already configured") from exc

    def configured(self) -> bool:
        with sqlite3.connect(self.path) as db:
            return db.execute("SELECT 1 FROM auth_admin WHERE id=1").fetchone() is not None

    def reset_admin(self) -> None:
        """Remove the stored administrator credential and invalidate sessions.

        Client keys, enforcement settings and request metrics are untouched.
        Local console access is the proof of host ownership, matching setup().
        """
        with sqlite3.connect(self.path) as db:
            removed = db.execute("DELETE FROM auth_admin WHERE id=1").rowcount
            db.execute("DELETE FROM auth_sessions")
        if not removed:
            raise ValueError("No administrator is configured")

    def login(self, password: str) -> str | None:
        """Verify the password with persistent lockout and issue an opaque session."""
        now = time.time()
        with sqlite3.connect(self.path, timeout=30) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT salt, password_hash, failed_attempts, locked_until FROM auth_admin WHERE id=1").fetchone()
            if row is None or row[3] > now:
                return None
            actual = self._hash_password(password, row[0])
            if not secrets.compare_digest(actual, row[1]):
                attempts = row[2] + 1
                db.execute("UPDATE auth_admin SET failed_attempts=?, locked_until=? WHERE id=1",
                           (attempts if attempts < 5 else 0, now + 300 if attempts >= 5 else 0))
                return None
            db.execute("UPDATE auth_admin SET failed_attempts=0, locked_until=0 WHERE id=1")
            db.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
            token = secrets.token_urlsafe(32)
            db.execute("INSERT INTO auth_sessions VALUES (?, ?)", (self._hash_token(token), now + 43200))
            return token

    def valid_session(self, token: str) -> bool:
        with sqlite3.connect(self.path) as db:
            return db.execute("SELECT 1 FROM auth_sessions WHERE token_hash=? AND expires_at>?",
                              (self._hash_token(token), time.time())).fetchone() is not None

    def logout(self, token: str) -> None:
        with sqlite3.connect(self.path) as db:
            db.execute("DELETE FROM auth_sessions WHERE token_hash=?", (self._hash_token(token),))

    def create_key(self, name: str) -> tuple[str, str]:
        name = name.strip()
        if not name or len(name) > 100:
            raise ValueError("Client name must contain 1 to 100 characters")
        token = "pai_" + secrets.token_urlsafe(32)
        key_id = uuid.uuid4().hex
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO auth_keys (id, name, token_hash, created_at) VALUES (?, ?, ?, ?)",
                       (key_id, name, self._hash_token(token), time.time()))
        return key_id, token

    def find_key(self, token: str) -> tuple[str, str] | None:
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT id, name FROM auth_keys WHERE token_hash=? AND revoked_at IS NULL",
                             (self._hash_token(token),)).fetchone()
        return tuple(row) if row else None

    def list_keys(self) -> list[dict]:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                "SELECT id, name, created_at, revoked_at FROM auth_keys ORDER BY created_at DESC"
            )]

    def revoke_key(self, key_id: str) -> bool:
        with sqlite3.connect(self.path) as db:
            return db.execute("UPDATE auth_keys SET revoked_at=? WHERE id=? AND revoked_at IS NULL",
                              (time.time(), key_id)).rowcount == 1

    def enforcement(self) -> bool:
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT value FROM auth_options WHERE name='enforce_keys'").fetchone()
        return bool(row and row[0] == "1")

    def set_enforcement(self, enabled: bool) -> None:
        if enabled and not self.configured():
            raise ValueError("Configure the administrator before enforcing API keys")
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT OR REPLACE INTO auth_options VALUES ('enforce_keys', ?)",
                       ("1" if enabled else "0",))

    def record_request(self, client: tuple[str | None, str] | None, method: str, path: str,
                       status: int, model: str | None, input_tokens: int | None,
                       output_tokens: int | None, latency_ms: float,
                       actor_type: str | None = None) -> None:
        """Persist request metadata, never request or response content."""
        with sqlite3.connect(self.path) as db:
            db.execute(
                "INSERT INTO request_metrics (created_at, client_id, client_name, method, path, status, model, input_tokens, output_tokens, latency_ms, actor_type) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), client[0] if client else None, client[1] if client else None,
                 method, path, status, model, input_tokens, output_tokens, latency_ms, actor_type),
            )
            db.execute(
                "DELETE FROM request_metrics WHERE id <= "
                "(SELECT id FROM request_metrics ORDER BY id DESC LIMIT 1 OFFSET ?)",
                (MAX_REQUEST_METRICS,),
            )

    def recent_requests(self, limit: int = 500) -> list[dict]:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                "SELECT created_at, client_id, client_name, method, path, status, model, input_tokens, output_tokens, latency_ms, actor_type FROM request_metrics ORDER BY id DESC LIMIT ?",
                (limit,),
            )]


_store: Optional[AuthStore] = None


def init_auth_store(path: str) -> AuthStore:
    """Initialize the store using the server's existing database path."""
    global _store
    _store = AuthStore(path)
    return _store


def get_auth_store() -> AuthStore:
    if _store is None:
        raise RuntimeError("Authentication store has not been initialized")
    return _store


def _prompt_password(prompt: str = "Administrator password (minimum 12 characters): ") -> str:
    """Read and validate a new password interactively."""
    first = getpass.getpass(prompt)
    second = getpass.getpass("Confirm password: ")
    if first != second:
        raise SystemExit("Passwords do not match")
    if not 12 <= len(first) <= 1024:
        raise SystemExit("Administrator password must contain 12 to 1024 characters")
    return first


def main(argv: Optional[list[str]] = None) -> None:
    """Create or reset the admin password interactively on the server host."""
    parser = argparse.ArgumentParser(description="Manage the local PAI administrator credential.")
    parser.add_argument("--db", default="jobs.db",
                        help="Path to the server database (default: jobs.db in the working directory)")
    parser.add_argument("--reset-admin", action="store_true",
                        help="Clear the stored password and sessions, then set a new one")
    args = parser.parse_args(argv)

    if args.reset_admin:
        if not Path(args.db).exists():
            raise SystemExit(f"Database not found: {args.db}")
        store = AuthStore(args.db)
        if store.configured():
            store.reset_admin()
            print("Stored administrator credential and sessions removed.")
        first = _prompt_password()
        store.setup(first)
        print("Administrator configured. Restart the server to clear in-memory sessions.")
        return

    try:
        AuthStore(args.db).setup(_prompt_password())
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print("Administrator configured.")


if __name__ == "__main__":
    main()
