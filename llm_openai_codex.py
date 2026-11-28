import base64
import hashlib
import importlib.metadata
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from enum import Enum
from typing import Optional

import click
import llm
from llm import AsyncModel, Model, Options, hookimpl

# De facto plugin API: other plugins import from this module and the llm
# changelog explicitly keeps its classes stable for them. Sharing the class
# (instead of cloning it) keeps WebSearch instances interchangeable between
# core OpenAI models and codex/ models, since llm validates server-side
# tools with isinstance against the model's declared classes.
from llm.default_plugins.openai_models import WebSearch
from llm.parts import (
    AttachmentPart,
    ReasoningPart,
    StreamEvent,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from llm.utils import simplify_usage_dict
import openai
from pydantic import ConfigDict, Field, field_validator


PLUGIN_NAME = "llm-openai-codex"
# %-style template for click.version_option and `llm codex status`.
VERSION_MESSAGE = (
    "%(package)s RSkel v%(version)s -- OpenAI via a Codex "
    "subscription, https://github.com/rdslw/llm-openai-codex"
)


def _plugin_version():
    # The version comes from pyproject.toml, through the installed metadata.
    try:
        return importlib.metadata.version(PLUGIN_NAME)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _version_line():
    return VERSION_MESSAGE % {"package": PLUGIN_NAME, "version": _plugin_version()}


# --- Plugin-owned Codex auth ---

REFRESH_URL = "https://auth.openai.com/oauth/token"
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
# Refresh when the access token expires within this window. Tokens that live
# less than twice the window refresh at half their lifetime instead, so they
# cannot cause a refresh on every call.
REFRESH_SKEW_SECONDS = 2 * 60 * 60
CODEX_BASE_URL = "https://chatgpt.com/backend-api/codex"
SESSION_ID_HEADER = "session-id"
CHATGPT_BACKEND_BASE_URL = "https://chatgpt.com/backend-api"
LOGIN_COMMAND_HELP = "`llm codex login [--device-code]`"
AUTH_RECOVERY_MESSAGE = f"Run {LOGIN_COMMAND_HELP} or `llm codex import`."
AUTH_MISSING_MESSAGE = (
    f"No llm-openai-codex auth found. {AUTH_RECOVERY_MESSAGE}"
)
# Auto-refreshing borrowed auth rotates the refresh_token shared with Codex CLI
# (confirmed: the token endpoint always issues a new one), which invalidates a
# concurrently-running CLI session — recoverable on its next start. Warn so the
# user knows to restart it.
BORROWED_REFRESH_WARNING = (
    "Refreshed shared Codex CLI auth; its refresh token was rotated. "
    "Restart any running Codex CLI session."
)
SHORT_LIFETIME_WARNING = (
    "Access token lifetime is %.1f hours, shorter than twice the "
    f"{REFRESH_SKEW_SECONDS // 3600}-hour refresh window; "
    "it refreshes at half its lifetime."
)
SCP_REIMPORT_HELP = "Repeat `llm codex import --path HOST:` to update it."
REDIRECT_URI = "http://localhost:1455/auth/callback"
DEVICE_REDIRECT_URI = "https://auth.openai.com/deviceauth/callback"
DEVICE_VERIFICATION_URL = "https://auth.openai.com/codex/device"
DEVICE_USER_CODE_URL = "https://auth.openai.com/api/accounts/deviceauth/usercode"
DEVICE_TOKEN_URL = "https://auth.openai.com/api/accounts/deviceauth/token"


class BorrowKeyError(Exception):
    pass


@dataclass
class AuthContext:
    path: Path
    data: dict
    read_only: bool = False

    @property
    def tokens(self):
        return self.data.get("tokens") or {}

    @property
    def label(self):
        if self.read_only:
            return "Codex CLI borrowed auth"
        return "plugin-owned auth"

    @property
    def name(self):
        if self.read_only:
            return "Codex CLI auth"
        return "Plugin-owned auth"

    def missing_access_token_message(self):
        return (
            f"{self.name} at {self.path} does not contain an access token. "
            f"{AUTH_RECOVERY_MESSAGE}"
        )


def get_codex_key(refresh=True):
    """
    Return (access_token, account_id) from ChatGPT OAuth credentials.

    Plugin-owned auth is preferred; Codex CLI auth is a borrowed fallback.
    Refreshable credentials auto-refresh in place near expiry; SCP snapshots,
    and every source with refresh=False, are used unchanged until expiry.
    """
    auth = _resolve_auth()
    tokens = _valid_auth_tokens(auth, refresh=refresh)
    return tokens["access_token"], tokens.get("account_id")


def _auth_path():
    override = os.environ.get("LLM_OPENAI_CODEX_AUTH_FILE")
    if override:
        return Path(override)
    return llm.user_dir() / "auth-codex.json"


def _codex_cli_auth_path():
    codex_home = os.environ.get("CODEX_HOME")
    if codex_home:
        return Path(codex_home) / "auth.json"
    return Path.home() / ".codex" / "auth.json"


def _resolve_auth():
    plugin_path = _auth_path()
    if plugin_path.exists():
        return AuthContext(
            path=plugin_path,
            data=_read_auth(plugin_path),
        )

    codex_cli_path = _codex_cli_auth_path()
    if codex_cli_path.exists():
        return AuthContext(
            path=codex_cli_path,
            data=_read_auth(codex_cli_path),
            read_only=True,
        )

    raise BorrowKeyError(
        f"{AUTH_MISSING_MESSAGE} No Codex CLI auth fallback found. "
        f"Plugin auth path: {plugin_path}. Codex CLI auth path: {codex_cli_path}. "
    )


def _valid_auth_tokens(auth, refresh=True):
    tokens = auth.tokens
    if not tokens.get("access_token"):
        raise BorrowKeyError(auth.missing_access_token_message())

    _ensure_account_id(auth.data, persist_path=None if auth.read_only else auth.path)

    exp = _jwt_exp(tokens["access_token"])
    if _is_scp_snapshot(auth.data):
        if exp is None or time.time() < exp:
            return tokens
        raise BorrowKeyError(
            "SCP-imported auth is a non-refreshable access-token snapshot and "
            f"has expired. {SCP_REIMPORT_HELP}"
        )
    if not refresh:
        if exp is None or time.time() < exp:
            return tokens
        raise BorrowKeyError(f"{auth.name} at {auth.path} has an expired access token.")

    lifetime = _token_lifetime(tokens["access_token"])
    skew = min(REFRESH_SKEW_SECONDS, lifetime / 2) if lifetime else REFRESH_SKEW_SECONDS
    if exp is not None and time.time() < (exp - skew):
        return tokens

    # Refresh in place for both sources. Near expiry only, so a borrowed
    # rotation rarely collides with a live Codex CLI session.
    if auth.read_only:
        click.echo(BORROWED_REFRESH_WARNING, err=True)
    _refresh_auth(auth.data, auth.path)
    return auth.tokens


def _read_auth(path, missing_message=None, source_label=None):
    path = Path(path)
    display_path = source_label or path
    if not path.exists():
        raise BorrowKeyError(missing_message or AUTH_MISSING_MESSAGE)
    try:
        with path.open() as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise BorrowKeyError(f"Invalid JSON in auth file {display_path}: {e}") from None
    except (OSError, UnicodeError) as e:
        raise BorrowKeyError(f"Could not read auth file {display_path}: {e}") from None
    if not isinstance(data, dict):
        raise BorrowKeyError(
            f"Invalid auth data in {display_path}: expected a JSON object."
        )
    if data.get("auth_mode") != "chatgpt":
        raise BorrowKeyError(
            f"Expected auth_mode 'chatgpt', got '{data.get('auth_mode')}'. "
            f"Auth file: {display_path}. "
            "This library only supports ChatGPT OAuth tokens."
        )
    if "tokens" in data and not isinstance(data["tokens"], dict):
        raise BorrowKeyError(
            f"Invalid auth data in {display_path}: expected 'tokens' to be a "
            "JSON object."
        )
    return data


def _write_auth(path, data):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _jwt_payload(token):
    try:
        payload_b64 = token.split(".")[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_b64))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _jwt_time_claim(token, name):
    payload = _jwt_payload(token)
    if payload:
        value = payload.get(name)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            return value
    return None


def _jwt_exp(token):
    return _jwt_time_claim(token, "exp")


def _token_lifetime(token, issued_at=None):
    "Return exp minus iat (else issued_at) in seconds, or None if unknown."
    exp = _jwt_exp(token)
    issued_at = _jwt_time_claim(token, "iat") or issued_at
    if exp is None or issued_at is None or exp <= issued_at:
        return None
    return exp - issued_at


def _warn_if_short_lifetime(token, issued_at=None):
    lifetime = _token_lifetime(token, issued_at)
    if lifetime and lifetime < 2 * REFRESH_SKEW_SECONDS:
        click.echo(SHORT_LIFETIME_WARNING % (lifetime / 3600), err=True)


def _account_id_from_token(token):
    payload = _jwt_payload(token)
    if not payload:
        return None
    account_id = payload.get("chatgpt_account_id")
    if account_id:
        return account_id
    auth_claims = payload.get("https://api.openai.com/auth")
    if isinstance(auth_claims, dict) and auth_claims.get("chatgpt_account_id"):
        return auth_claims["chatgpt_account_id"]
    organizations = payload.get("organizations")
    if isinstance(organizations, list) and organizations:
        organization_id = organizations[0].get("id")
        if isinstance(organization_id, str) and organization_id:
            return organization_id
    organization_id = payload.get("organization_id")
    if isinstance(organization_id, str) and organization_id:
        return organization_id
    return None


def _ensure_account_id(data, persist_path=None):
    tokens = data.get("tokens") or {}
    if tokens.get("account_id"):
        return tokens["account_id"]
    account_id = None
    for token_key in ("id_token", "access_token"):
        token = tokens.get(token_key)
        if token:
            account_id = _account_id_from_token(token)
            if account_id:
                break
    if account_id:
        tokens["account_id"] = account_id
        data["tokens"] = tokens
        if persist_path is not None:
            _write_auth(persist_path, data)
    return account_id


def _now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_auth_data(tokens, login_type):
    data = {
        "auth_mode": "chatgpt",
        "login_type": login_type,
        "tokens": tokens,
        "last_refresh": _now_iso(),
    }
    _ensure_account_id(data)
    return data


def _is_scp_snapshot(data):
    return data.get("login_type") == "scp"


def _refresh(refresh_token):
    payload = {
        "client_id": CLIENT_ID,
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
    }
    status, data = _post_json_status(REFRESH_URL, payload)
    if 200 <= status < 300:
        return data

    error_code = _error_code(data)
    if error_code in (
        "refresh_token_expired",
        "refresh_token_reused",
        "refresh_token_invalidated",
    ):
        raise BorrowKeyError(
            f"Refresh token is no longer valid ({error_code}). "
            f"{AUTH_RECOVERY_MESSAGE}"
        ) from None

    raise BorrowKeyError(
        f"Token refresh failed (HTTP {status}): {json.dumps(data)}"
    ) from None


def _refresh_auth(data, auth_path=None):
    if _is_scp_snapshot(data):
        raise BorrowKeyError(
            "SCP-imported auth is a non-refreshable access-token snapshot. "
            f"{SCP_REIMPORT_HELP}"
        )
    tokens = data.get("tokens") or {}
    refresh_token = tokens.get("refresh_token")
    if not refresh_token:
        raise BorrowKeyError(
            f"No refresh token available. {AUTH_RECOVERY_MESSAGE}"
        )
    new_tokens = _refresh(refresh_token)
    for token_key in ("access_token", "id_token", "refresh_token"):
        if new_tokens.get(token_key):
            tokens[token_key] = new_tokens[token_key]
    data["tokens"] = tokens
    data["last_refresh"] = _now_iso()
    _ensure_account_id(data)
    if auth_path is not None:
        _write_auth(auth_path, data)
    _warn_if_short_lifetime(tokens.get("access_token"), issued_at=time.time())
    return data


def _scp_replacement_error(auth_path, reason):
    return BorrowKeyError(
        f"Plugin-owned auth already exists at {auth_path} and cannot be safely "
        f"replaced by an SCP snapshot because {reason}. Inspect it with "
        "`llm codex status` and remove it with `llm codex logout` only if "
        "replacement is intended."
    )


def _auth_file_state(auth_path):
    try:
        stat = auth_path.stat()
    except FileNotFoundError:
        return None
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _check_scp_replacement(auth_path):
    "Return None for expired auth, else the expiry a newer SCP snapshot must beat."
    try:
        existing = _read_auth(auth_path)
    except BorrowKeyError:
        raise _scp_replacement_error(
            auth_path, "the existing auth could not be validated"
        ) from None
    tokens = existing.get("tokens") or {}
    if tokens.get("refresh_token"):
        raise _scp_replacement_error(auth_path, "it contains a refresh token")
    exp = _jwt_exp(tokens.get("access_token"))
    if exp is None:
        raise _scp_replacement_error(
            auth_path, "its access-token expiry cannot be decoded"
        )
    if time.time() >= exp:
        return None
    if not _is_scp_snapshot(existing):
        raise _scp_replacement_error(auth_path, "its access token has not expired")
    return exp


def _read_scp_auth(target):
    remote_source = f"{target}.codex/auth.json"
    with tempfile.TemporaryDirectory(prefix="llm-openai-codex-import-") as temp_dir:
        downloaded_path = Path(temp_dir) / "auth.json"
        try:
            subprocess.run(
                ["scp", "-q", "--", remote_source, str(downloaded_path)],
                check=True,
            )
        except FileNotFoundError:
            raise BorrowKeyError(
                "Could not run scp because the system `scp` executable was not found."
            ) from None
        except subprocess.CalledProcessError as e:
            raise BorrowKeyError(
                f"scp failed while copying {remote_source} (exit status {e.returncode})."
            ) from None
        except OSError as e:
            raise BorrowKeyError(f"Could not run scp: {e}.") from None
        return _read_auth(
            downloaded_path,
            missing_message=f"scp did not download auth from {remote_source}.",
            source_label=remote_source,
        )


def _import_codex_auth(path=None):
    auth_path = _auth_path()
    is_scp = path is not None and str(path).endswith(":")
    initial_auth_state = _auth_file_state(auth_path)
    replaced = None
    older_than = None
    if initial_auth_state is not None and is_scp:
        older_than = _check_scp_replacement(auth_path)
        replaced = "older SCP snapshot" if older_than else "expired non-refreshable auth"
    elif initial_auth_state is not None:
        raise BorrowKeyError(
            f"Plugin-owned auth already exists at {auth_path}. "
            "Run `llm codex logout` before importing Codex CLI auth."
        )
    if is_scp:
        source_path = str(path)
        data = _read_scp_auth(source_path)
    else:
        source_path = Path(path) if path else _codex_cli_auth_path()
        scp_syntax_hint = ""
        if path is not None and ":" in str(path):
            scp_syntax_hint = (
                " Remote imports only support `HOST:` or `USER@HOST:` and "
                "always read `~/.codex/auth.json`; arbitrary remote paths are "
                "not supported."
            )
        data = _read_auth(
            source_path,
            missing_message=(
                f"No Codex CLI auth found at {source_path}. "
                f"{AUTH_RECOVERY_MESSAGE}{scp_syntax_hint}"
            ),
        )
    tokens = dict(data.get("tokens") or {})
    if not tokens.get("access_token"):
        raise BorrowKeyError(f"No access token found in {source_path}.")
    login_type = "scp" if is_scp else "import"
    if is_scp:
        tokens.pop("refresh_token", None)
    if older_than is not None and (_jwt_exp(tokens["access_token"]) or 0) <= older_than:
        raise _scp_replacement_error(
            auth_path, "the downloaded snapshot does not expire later"
        )
    plugin_data = _normalize_auth_data(tokens, login_type)
    if is_scp and _auth_file_state(auth_path) != initial_auth_state:
        raise BorrowKeyError(
            f"Plugin-owned auth at {auth_path} changed while scp was running; "
            "the downloaded snapshot was not installed. Inspect the current "
            "auth with `llm codex status` before trying again."
        )
    _write_auth(auth_path, plugin_data)
    if not is_scp:
        # No issued_at: an imported token can be old, only `iat` is reliable.
        _warn_if_short_lifetime(tokens["access_token"])
    if replaced:
        click.echo(f"Replaced {replaced} at {auth_path}")
    return auth_path, plugin_data


def _post_json_status(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        # TODO: decide what User-Agent to send in urllib requests (auth, models,
        # usage). Empty suppresses the Python-urllib default that Cloudflare blocks.
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            body = resp.read()
            data = json.loads(body) if body else {}
            return status, data
    except urllib.error.HTTPError as e:
        error_body = e.read().decode(errors="replace")
        try:
            error_data = json.loads(error_body)
        except Exception:
            error_data = {"error": error_body}
        return e.code, error_data
    except urllib.error.URLError as e:
        raise BorrowKeyError(f"Request to {url} failed: {e}") from None


def _error_code(data):
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, str):
        return error
    if isinstance(error, dict):
        return error.get("code") or error.get("type")
    return data.get("code") if isinstance(data, dict) else None


def _pkce_pair():
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode()).digest()
    code_challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
    return code_verifier, code_challenge


def _exchange_authorization_code(code, code_verifier, redirect_uri=REDIRECT_URI):
    payload = {
        "grant_type": "authorization_code",
        "code": code,
        "client_id": CLIENT_ID,
        "code_verifier": code_verifier,
    }
    if redirect_uri:
        payload["redirect_uri"] = redirect_uri
    status, data = _post_json_status(REFRESH_URL, payload)
    if 200 <= status < 300:
        return data
    raise BorrowKeyError(
        f"Authorization code exchange failed (HTTP {status}): {json.dumps(data)}"
    ) from None


def _browser_login():
    code_verifier, code_challenge = _pkce_pair()
    state = secrets.token_urlsafe(32)
    result = {}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            query = urllib.parse.parse_qs(parsed.query)
            if parsed.path != "/auth/callback":
                self.send_error(404)
                return
            if query.get("state", [""])[0] != state:
                result["error"] = "OAuth state did not match."
            elif query.get("error"):
                result["error"] = query.get("error_description", query["error"])[0]
            else:
                result["code"] = query.get("code", [""])[0]
                if not result["code"]:
                    result["error"] = "OAuth callback did not include a code."

            status = 400 if result.get("error") else 200
            body = (
                "Login failed. Return to your terminal."
                if result.get("error")
                else "Login complete. Return to your terminal."
            )
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, format, *args):
            return

    try:
        server = HTTPServer(("127.0.0.1", 1455), CallbackHandler)
    except OSError as e:
        raise BorrowKeyError(f"Could not start OAuth callback server: {e}") from None
    server.timeout = 30  # wake periodically so the deadline below is enforced
    params = {
        "response_type": "code",
        "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI,
        "scope": "openid profile email offline_access",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
    }
    url = "https://auth.openai.com/oauth/authorize?" + urllib.parse.urlencode(params)
    click.echo("Open this URL to log in:")
    click.echo(url)
    webbrowser.open(url)
    # Stray requests (favicon, browser preflight) get a 404 in the handler
    # and must not abort the wait for the real callback.
    deadline = time.monotonic() + 600
    while not result and time.monotonic() < deadline:
        server.handle_request()
    server.server_close()
    if result.get("error"):
        raise BorrowKeyError(result["error"])
    if not result.get("code"):
        raise BorrowKeyError("Timed out waiting for OAuth callback.")
    return _exchange_authorization_code(result["code"], code_verifier)


def _device_code_login():
    click.echo(
        "Before continuing, double-check that you have enabled device code "
        "authorization for Codex in ChatGPT Security Settings."
    )
    status, start = _post_json_status(DEVICE_USER_CODE_URL, {"client_id": CLIENT_ID})
    if status == 404:
        raise BorrowKeyError(
            "Device-code login is not enabled for this Codex auth server. "
            "Use `llm codex login` for browser login."
        )
    if not 200 <= status < 300:
        raise BorrowKeyError(f"Device-code request failed with status {status}: {start}")
    device_auth_id = start.get("device_auth_id")
    user_code = start.get("user_code")
    interval = int(start.get("interval") or 5)
    if not device_auth_id or not user_code:
        raise BorrowKeyError(
            "Device-code start response did not include device_auth_id and user_code."
        )
    click.echo(f"Open {DEVICE_VERIFICATION_URL}")
    click.echo(f"Enter code: {user_code}")
    started = time.monotonic()
    max_wait = 15 * 60
    while True:
        elapsed = time.monotonic() - started
        if elapsed >= max_wait:
            raise BorrowKeyError("Device-code login timed out after 15 minutes.")
        time.sleep(min(interval, max_wait - elapsed))
        status, poll = _post_json_status(
            DEVICE_TOKEN_URL,
            {"device_auth_id": device_auth_id, "user_code": user_code},
        )
        if status in (403, 404):
            continue
        if not 200 <= status < 300:
            raise BorrowKeyError(f"Device-code login failed with status {status}: {poll}")
        error = poll.get("error") or poll.get("status")
        if error == "slow_down":
            interval += 5
            continue
        authorization_code = poll.get("authorization_code")
        code_verifier = poll.get("code_verifier")
        if authorization_code and code_verifier:
            return _exchange_authorization_code(
                authorization_code,
                code_verifier,
                redirect_uri=DEVICE_REDIRECT_URI,
            )
        if error:
            raise BorrowKeyError(f"Device-code login failed: {error}")
        raise BorrowKeyError("Device-code token response was not recognized.")


# --- Fetch available models from the Codex endpoint ---

# In the order of the discovery response, so that `llm models` lists the
# models in the same order with and without discovery.
DEFAULT_MODELS = [
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-6.1-terra",
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
]
MODELS_CACHE_TTL = 24 * 60 * 60  # seconds


def _fetch_codex_models():
    """
    Fetch the list of available models from the Codex endpoint.
    Returns a list of model slug strings, or None when auth or the fetch fails.
    Never refreshes: discovery runs in every llm process that loads models,
    and a refresh there would rotate the refresh token as a hidden side effect.
    """
    try:
        token, account_id = get_codex_key(refresh=False)
    except BorrowKeyError:
        return None

    headers = {"Authorization": f"Bearer {token}"}
    if account_id:
        headers["ChatGPT-Account-ID"] = account_id
    # TODO: decide what User-Agent to send in urllib requests (auth, models,
    # usage). Empty suppresses the Python-urllib default that Cloudflare blocks.
    headers["User-Agent"] = ""

    req = urllib.request.Request(
        f"{CODEX_BASE_URL}/models?client_version=1.0.0",
        headers=headers,
    )

    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        return [
            m["slug"]
            for m in data.get("models", [])
            if m.get("supported_in_api") and m.get("visibility") == "list"
        ]
    except Exception:
        return None


def _models_cache_path():
    return llm.user_dir() / "codex_models.json"


def _cached_codex_models():
    """
    Return the discovered model list, fetching at most once per MODELS_CACHE_TTL.

    A stale cache still beats no data when the fetch fails; returns None only
    when there is no cache and the fetch fails too.
    """
    path = _models_cache_path()
    cached = None
    try:
        data = json.loads(path.read_text())
        if isinstance(data.get("models"), list):
            cached = data["models"]
            if time.time() - data.get("fetched_at", 0) < MODELS_CACHE_TTL:
                return cached
    except Exception:
        pass
    models = _fetch_codex_models()
    if models is None:
        return cached
    try:
        path.write_text(json.dumps({"fetched_at": time.time(), "models": models}))
    except OSError:
        pass
    return models


def _model_names_for_registration():
    """
    Return discovered models plus known hidden/fallback model slugs.

    Discovery can omit plan-specific models that are still callable, so register
    DEFAULT_MODELS too; unavailable models will fail at request time.
    """
    return list(dict.fromkeys([*(_cached_codex_models() or []), *DEFAULT_MODELS]))


def _request_json(url, headers):
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        error_body = e.read().decode(errors="replace")
        raise BorrowKeyError(f"Request failed (HTTP {e.code}): {error_body}") from None
    except urllib.error.URLError as e:
        raise BorrowKeyError(f"Request failed: {e}") from None


def _usage_headers():
    token, account_id = get_codex_key()
    # TODO: decide what User-Agent to send in urllib requests (auth, models,
    # usage). Empty suppresses the Python-urllib default that Cloudflare blocks.
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "",
    }
    if account_id:
        headers["ChatGPT-Account-ID"] = account_id
    return headers


def _fetch_usage():
    return _request_json(f"{CHATGPT_BACKEND_BASE_URL}/wham/usage", _usage_headers())


def _window_from_payload(window):
    if not window:
        return None
    used_percent = window.get("used_percent")
    try:
        used_percent = float(used_percent)
    except (TypeError, ValueError):
        return None
    return {
        "used_percent": used_percent,
        "window_minutes": _window_minutes(window.get("limit_window_seconds")),
        "resets_at": window.get("reset_at"),
    }


def _window_minutes(seconds):
    try:
        seconds = int(seconds)
    except (TypeError, ValueError):
        return None
    if seconds <= 0:
        return None
    return int(round(seconds / 60))


def _duration_label(minutes, fallback):
    if not minutes:
        return fallback
    if minutes % (60 * 24 * 7) == 0:
        weeks = minutes // (60 * 24 * 7)
        return "weekly" if weeks == 1 else f"{weeks}w"
    if minutes % (60 * 24) == 0:
        days = minutes // (60 * 24)
        return f"{days}d"
    if minutes % 60 == 0:
        hours = minutes // 60
        return f"{hours}h"
    return f"{minutes}m"


def _capitalize_first(value):
    return value[:1].upper() + value[1:] if value else value


def _reset_label(resets_at, now=None):
    if resets_at is None:
        return None
    now = now or datetime.now().astimezone()
    try:
        # Format reset times in the same timezone used for "now"; otherwise
        # tests and CI runners in UTC can disagree with a user's local display.
        reset = datetime.fromtimestamp(int(resets_at), timezone.utc).astimezone(
            now.tzinfo
        )
    except (OSError, TypeError, ValueError):
        return None
    if reset.date() == now.date():
        return reset.strftime("%H:%M")
    day = reset.strftime("%d").lstrip("0") or "0"
    return f"{reset.strftime('%H:%M')} on {day} {reset.strftime('%b')}"


def _limit_bar(percent_remaining, width=20):
    ratio = max(0.0, min(1.0, percent_remaining / 100.0))
    filled = min(width, round(ratio * width))
    return "[" + ("█" * filled) + ("░" * (width - filled)) + "]"


def _format_usage_window(label, window, now=None):
    remaining = max(0.0, min(100.0, 100.0 - window["used_percent"]))
    text = f"{label}: {_limit_bar(remaining)} {remaining:.0f}% left"
    reset = _reset_label(window.get("resets_at"), now=now)
    if reset:
        text += f" (resets {reset})"
    return text


def _format_credits(credits):
    if not credits or not credits.get("has_credits"):
        return None
    if credits.get("unlimited"):
        return "Credits: Unlimited"
    balance = credits.get("balance")
    if balance in (None, ""):
        return None
    try:
        balance = str(round(float(balance)))
    except (TypeError, ValueError):
        balance = str(balance)
    return f"Credits: {balance} credits"


def _rate_limit_reached_text(value):
    if not value:
        return None
    if isinstance(value, dict):
        value = value.get("type") or value.get("kind")
    if not isinstance(value, str) or not value:
        return None
    return value.replace("_", " ").capitalize()


def _rate_limit_warning(payload, rate_limit):
    reached_text = _rate_limit_reached_text(payload.get("rate_limit_reached_type"))
    if reached_text:
        return reached_text
    if rate_limit and rate_limit.get("limit_reached") is True:
        return "Rate limit reached"
    return None


def _format_usage(payload, now=None):
    lines = [
        "Codex usage details: https://chatgpt.com/codex/settings/usage",
    ]
    plan_type = payload.get("plan_type")
    account = payload.get("account")
    account_email = (
        payload.get("account_email")
        or payload.get("email")
        or (account.get("email") if isinstance(account, dict) else None)
    )
    if account_email and plan_type:
        lines.append(f"Account: {account_email} ({_capitalize_first(plan_type)})")
    rate_limit = payload.get("rate_limit") or {}
    warning = _rate_limit_warning(payload, rate_limit)
    if warning:
        lines.append(f"Rate limit: {warning}")
    primary = _window_from_payload(rate_limit.get("primary_window"))
    if primary:
        label = (
            f"{_capitalize_first(_duration_label(primary.get('window_minutes'), '5h'))} "
            "limit"
        )
        lines.append(_format_usage_window(label, primary, now=now))
    secondary = _window_from_payload(rate_limit.get("secondary_window"))
    if secondary:
        label = (
            f"{_capitalize_first(_duration_label(secondary.get('window_minutes'), 'weekly'))} "
            "limit"
        )
        lines.append(_format_usage_window(label, secondary, now=now))
    credits_line = _format_credits(payload.get("credits"))
    if credits_line:
        lines.append(credits_line)
    if len(lines) <= (2 if account_email and plan_type else 1):
        lines.append("No usage limit data returned.")
    return "\n".join(lines)


# --- LLM Plugin ---


class ReasoningEffortEnum(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    xhigh = "xhigh"
    max = "max"


class ReasoningSummaryEnum(str, Enum):
    auto = "auto"
    concise = "concise"
    detailed = "detailed"


class VerbosityEnum(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class WebSearchContextSizeEnum(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class ServiceTierEnum(str, Enum):
    auto = "auto"
    default = "default"
    flex = "flex"
    scale = "scale"
    priority = "priority"
    fast = "fast"
    ultrafast = "ultrafast"


class CodexOptions(Options):
    model_config = ConfigDict(extra="allow")

    service_tier: Optional[ServiceTierEnum] = Field(
        description=(
            "Processing tier: auto, default, flex, scale, priority, fast, or "
            "ultrafast. fast is an alias for priority (Fast mode, higher credit "
            "consumption). Availability depends on the model and account."
        ),
        default=None,
    )
    max_output_tokens: Optional[int] = Field(
        description="Upper bound for tokens in the response.",
        ge=0,
        default=None,
    )
    temperature: Optional[float] = Field(
        description=(
            "Sampling temperature, between 0 and 2. Higher values make output "
            "more random, lower values more focused."
        ),
        ge=0,
        le=2,
        default=None,
    )
    top_p: Optional[float] = Field(
        description="Nucleus sampling: only consider tokens in the top_p probability mass.",
        ge=0,
        le=1,
        default=None,
    )
    reasoning_effort: Optional[ReasoningEffortEnum] = Field(
        description=(
            "Reasoning effort level: low, medium, high, xhigh, or max. "
            "Supported levels depend on the model."
        ),
        default=None,
    )
    reasoning_summary: Optional[ReasoningSummaryEnum] = Field(
        description="Reasoning summary level: auto, concise, or detailed.",
        default=None,
    )
    verbosity: Optional[VerbosityEnum] = Field(
        description="Controls output verbosity: low, medium, or high.",
        default=None,
    )
    web_search: Optional[bool] = Field(
        description="Enable OpenAI's server-side web_search tool.",
        default=None,
    )
    web_search_live: Optional[bool] = Field(
        description=(
            "Use live internet access for web_search instead of the cached "
            "index. Maps to the tool's external_web_access flag."
        ),
        default=None,
    )
    web_search_context_size: Optional[WebSearchContextSizeEnum] = Field(
        description="web_search context size: low, medium, or high.",
        default=None,
    )
    prompt_cache_key: Optional[str] = Field(
        description=(
            "Prompt cache key (printable ASCII), sent as the session-id "
            "header. Defaults to the LLM conversation ID. Use the same value "
            "on separate prompts to share a cached prefix between "
            "conversations. llm -c does not keep it; repeat it on each "
            "continued prompt."
        ),
        default=None,
    )

    @field_validator("prompt_cache_key")
    @classmethod
    def _validate_prompt_cache_key(cls, value):
        # The key is an HTTP header value: the HTTP client cannot encode
        # non-ASCII text, and control characters (CR/LF) break the request.
        if value is not None and not (
            value and value == value.strip() and value.isascii() and value.isprintable()
        ):
            raise ValueError(
                "must be printable ASCII text without leading or trailing spaces"
            )
        return value


class _SharedCodexResponses:
    needs_key = None  # We get the key from plugin-owned Codex auth

    def __init__(self, model_name):
        self.model_id = "codex/" + model_name
        self.model_name = model_name
        self.can_stream = True
        self.supports_schema = True
        self.supports_tools = True
        self.attachment_types = {
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/gif",
        }
        self.Options = CodexOptions

    def __str__(self):
        return f"OpenAI Codex: {self.model_id}"

    @property
    def supported_server_side_tools(self):
        # Bare ServerSideTool accepts raw provider specs, e.g.
        # -T 'ServerSideTool({"type": "..."})', for Codex server tools this
        # plugin does not know about yet.
        return (WebSearch, llm.ServerSideTool)

    def _get_client_kwargs(self, client_class):
        token, account_id = get_codex_key()
        headers = {
            "User-Agent": (
                f"{client_class.__name__}/Python {openai.__version__} "
                f"{PLUGIN_NAME}/{_plugin_version()}"
            )
        }
        if account_id:
            headers["ChatGPT-Account-ID"] = account_id
        return {
            "api_key": token,
            "base_url": CODEX_BASE_URL,
            "default_headers": headers,
        }

    def set_usage(self, response, usage):
        if not usage:
            return
        # Shallow copy: the caller's dict is part of response_json.
        usage = dict(usage)
        input_tokens = usage.pop("input_tokens", None)
        output_tokens = usage.pop("output_tokens", None)
        usage.pop("total_tokens", None)
        response.set_usage(
            input=input_tokens, output=output_tokens, details=simplify_usage_dict(usage)
        )

    def _build_input(self, prompt):
        """
        Translate prompt.messages into (input_items, instructions).

        prompt.messages is the canonical full input chain since llm 0.32 —
        it already carries prior conversation history, so conversation must
        not be walked separately. The most recent system message is hoisted
        into instructions.
        """
        items = []
        instructions = None
        for message in prompt.messages:
            if message.role == "system":
                text = "".join(
                    part.text for part in message.parts if isinstance(part, TextPart)
                )
                if text:
                    instructions = text
                continue
            text_bits = []
            attachment_items = []
            tool_call_items = []
            tool_result_items = []
            reasoning_items = []
            for part in message.parts:
                if isinstance(part, TextPart):
                    text_bits.append(part.text)
                elif isinstance(part, AttachmentPart) and part.attachment:
                    attachment_items.append(_attachment(part.attachment))
                elif isinstance(part, ToolCallPart):
                    # Server-side tool calls ran inside OpenAI's
                    # infrastructure; replaying them as client
                    # function_call items would be rejected.
                    if part.server_executed:
                        continue
                    tool_call_items.append(
                        {
                            "type": "function_call",
                            "call_id": part.tool_call_id,
                            "name": part.name,
                            "arguments": json.dumps(part.arguments),
                        }
                    )
                elif isinstance(part, ToolResultPart):
                    if part.server_executed:
                        continue
                    tool_result_items.append(
                        {
                            "type": "function_call_output",
                            "call_id": part.tool_call_id,
                            "output": part.output,
                        }
                    )
                elif isinstance(part, ReasoningPart):
                    metadata = (part.provider_metadata or {}).get("openai") or {}
                    encrypted = metadata.get("encrypted_content")
                    reasoning_id = metadata.get("id")
                    if encrypted or reasoning_id:
                        # Round-trip the prior reasoning item so the model
                        # can pick up its chain of thought mid-tool-loop;
                        # we run stateless (store: False) so the API keeps
                        # nothing server-side.
                        item = {"type": "reasoning"}
                        if reasoning_id:
                            item["id"] = reasoning_id
                        if encrypted:
                            item["encrypted_content"] = encrypted
                        item["summary"] = metadata.get("summary") or []
                        reasoning_items.append(item)
            # Reasoning items must precede the assistant message or
            # function call they belonged to.
            items.extend(reasoning_items)
            if message.role == "tool":
                items.extend(tool_result_items)
                continue
            if message.role == "user":
                if attachment_items:
                    content = []
                    if text_bits:
                        content.append(
                            {"type": "input_text", "text": "".join(text_bits)}
                        )
                    content.extend(attachment_items)
                    items.append({"role": "user", "content": content})
                elif text_bits:
                    items.append({"role": "user", "content": "".join(text_bits)})
            elif message.role == "assistant":
                if text_bits:
                    items.append(
                        {"role": "assistant", "content": "".join(text_bits)}
                    )
                items.extend(tool_call_items)
        return items, instructions

    def _build_kwargs(self, prompt, conversation=None):
        input_items, instructions = self._build_input(prompt)
        kwargs = {
            "model": self.model_name,
            "input": input_items,
            "store": False,
            "stream": True,
            "instructions": (
                instructions or prompt.system or "You are a helpful assistant."
            ),
            # Stateless mode: ask for encrypted reasoning items so they can
            # be round-tripped on the next turn via provider_metadata.
            "include": ["reasoning.encrypted_content"],
        }
        for option in ("max_output_tokens", "temperature", "top_p"):
            value = getattr(prompt.options, option, None)
            if value is not None:
                kwargs[option] = value

        service_tier = getattr(prompt.options, "service_tier", None)
        if service_tier is not None:
            service_tier = ServiceTierEnum(service_tier).value
            kwargs["service_tier"] = (
                "priority" if service_tier == "fast" else service_tier
            )

        reasoning = {}
        reasoning_summary = getattr(prompt.options, "reasoning_summary", None)
        if not getattr(prompt, "hide_reasoning", False):
            # Codex models are all reasoning models; request visible
            # summaries unless the caller passed hide_reasoning / -R.
            if reasoning_summary is not None and hasattr(reasoning_summary, "value"):
                reasoning_summary = reasoning_summary.value
            reasoning["summary"] = reasoning_summary or "auto"
        reasoning_effort = getattr(prompt.options, "reasoning_effort", None)
        if reasoning_effort is not None:
            if hasattr(reasoning_effort, "value"):
                reasoning_effort = reasoning_effort.value
            reasoning["effort"] = reasoning_effort
        if reasoning:
            kwargs["reasoning"] = reasoning

        text = {}
        verbosity = getattr(prompt.options, "verbosity", None)
        if verbosity is not None:
            text["verbosity"] = verbosity

        server_side_tools = [
            tool
            for tool in (prompt.tools or [])
            if isinstance(tool, llm.ServerSideTool)
        ]
        server_side_specs = [tool.tool_spec(self) for tool in server_side_tools]
        tool_defs = []
        if getattr(prompt.options, "web_search", None) and not any(
            spec.get("type") == "web_search" for spec in server_side_specs
        ):
            # Option-based web_search predates server-side tool support and
            # is kept for backwards compatibility and per-model defaults;
            # an explicit WebSearch tool instance wins over it.
            web_search_tool = {"type": "web_search"}
            live = getattr(prompt.options, "web_search_live", None)
            if live is not None:
                web_search_tool["external_web_access"] = live
            context_size = getattr(prompt.options, "web_search_context_size", None)
            if context_size is not None:
                web_search_tool["search_context_size"] = context_size
            tool_defs.append(web_search_tool)
        tool_defs.extend(server_side_specs)
        if prompt.tools:
            for tool in prompt.tools:
                if isinstance(tool, llm.ServerSideTool):
                    continue
                if not getattr(tool, "name", None):
                    continue
                parameters = tool.input_schema or {
                    "type": "object",
                    "properties": {},
                }
                tool_defs.append(
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description or None,
                        "parameters": parameters,
                        "strict": False,
                    }
                )
        if tool_defs:
            kwargs["tools"] = tool_defs
        if self.supports_schema and prompt.schema:
            # Without "strict": False the backend validates the schema in
            # strict mode and rejects LLM schemas, which do not set
            # additionalProperties: false. LLM's own Responses models send
            # the same.
            text["format"] = {
                "type": "json_schema",
                "name": "output",
                "schema": prompt.schema,
                "strict": False,
            }
        if text:
            kwargs["text"] = text

        extras = getattr(prompt.options, "__pydantic_extra__", None) or {}
        for key, value in extras.items():
            if value is not None and key not in kwargs:
                kwargs[key] = value

        # The Codex backend takes the prompt cache key from the session-id
        # header (it echoes the header value as prompt_cache_key); without the
        # header it assigns a random key per request, so no request reuses
        # the cached prefix of an earlier one. Codex CLI sends its thread ID
        # as header and body field; the LLM conversation ID takes that role.
        # Response.reply() and model.prompt(messages=...) have no conversation
        # and do not carry the earlier options, so they send no key unless
        # the caller passes prompt_cache_key. This is intentional for now; a
        # key derived from a hash of the stable request prefix would give
        # them cache hits too, if that becomes necessary.
        cache_key = getattr(prompt.options, "prompt_cache_key", None) or getattr(
            conversation, "id", None
        )
        if cache_key:
            kwargs["prompt_cache_key"] = cache_key
            # Merge, so that an extra_headers extra option is kept.
            kwargs["extra_headers"] = {
                **(kwargs.get("extra_headers") or {}),
                SESSION_ID_HEADER: cache_key,
            }

        # Server-side tool hooks run last, on the complete baseline request,
        # in list order (e.g. WebSearch appends its include entries).
        for tool in server_side_tools:
            tool.prepare_request(self, kwargs)
        return kwargs

    def _new_stream_state(self):
        return {
            # Reasoning item ids whose text already streamed as deltas, so
            # the .done / output_item.done fallbacks do not repeat it.
            "reasoning_streamed": set(),
            # Reasoning item id -> the StreamEvent yielded at
            # output_item.done, so the refresh after response.completed can
            # target the part that event resolved to.
            "reasoning_done": {},
            # Function-call item ids whose tool name already streamed at
            # output_item.added, so output_item.done emits only the args.
            "tool_name_streamed": set(),
            # web_search_call item id -> the StreamEvents yielded at
            # output_item.done, so response.completed can refresh their
            # chunks with the final payload's values.
            "web_search_done": {},
        }

    @staticmethod
    def _item_data(item):
        if hasattr(item, "model_dump"):
            return item.model_dump()
        if isinstance(item, dict):
            return item
        return getattr(item, "__dict__", {}) or {}

    def _handle_event(self, event, response, state):
        """Translate one Responses API stream event into StreamEvents.

        Function-call tool names stream early, at output_item.added, so a
        pending tool call is visible before its arguments finish
        generating; output_item.done then emits only the arguments.
        """
        et = getattr(event, "type", None)
        if et == "response.output_text.delta":
            return [StreamEvent(type="text", chunk=event.delta or "")]

        if et == "response.output_item.added":
            data = self._item_data(event.item)
            item_id = data.get("id")
            tool_id = data.get("call_id")
            name = data.get("name")
            if (
                data.get("type") == "function_call"
                and item_id
                and tool_id
                and name
            ):
                state["tool_name_streamed"].add(item_id)
                return [
                    StreamEvent(
                        type="tool_call_name", chunk=name, tool_call_id=tool_id
                    )
                ]
            return []

        if et in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ):
            item_id = getattr(event, "item_id", None)
            if item_id:
                state["reasoning_streamed"].add(item_id)
            return [StreamEvent(type="reasoning", chunk=event.delta or "")]

        if et in (
            "response.reasoning_summary_text.done",
            "response.reasoning_text.done",
        ):
            item_id = getattr(event, "item_id", None)
            text = getattr(event, "text", None) or ""
            if text and item_id not in state["reasoning_streamed"]:
                if item_id:
                    state["reasoning_streamed"].add(item_id)
                return [StreamEvent(type="reasoning", chunk=text)]
            return []

        if et == "response.output_item.done":
            data = self._item_data(event.item)
            return self._output_item_done_events(data, response, state)

        if et in ("response.completed", "response.incomplete", "response.failed"):
            response_json = event.response.model_dump()
            usage = response_json.get("usage")
            if usage:
                # Per-item token breakdown keyed by item IDs; it grows with
                # the conversation and repeats the totals kept in
                # input_tokens_details. Neither the log nor the usage keeps it.
                usage.pop("attribution", None)
            response.response_json = response_json
            self.set_usage(response, usage)
            if et == "response.failed":
                error = getattr(event.response, "error", None)
                message = getattr(error, "message", None) or "Codex response failed."
                raise llm.ModelError(message)
            if et == "response.completed":
                self._refresh_web_search_events(
                    response.response_json, state["web_search_done"]
                )
                return self._reasoning_refresh_events(
                    response.response_json, state["reasoning_done"]
                )
            return []

        if et == "error":
            raise llm.ModelError(
                getattr(event, "message", None) or "Codex stream returned an error."
            )
        return []

    def _output_item_done_events(self, data, response, state):
        item_type = data.get("type")
        if item_type == "function_call":
            # A missing call id gets a synthesized unique tc_ id from llm.
            tool_id = data.get("call_id") or data.get("id") or None
            name = data.get("name") or "unknown_tool"
            arguments = data.get("arguments") or "{}"
            try:
                parsed = json.loads(arguments)
            except Exception:
                parsed = arguments
            response.add_tool_call(
                llm.ToolCall(
                    tool_call_id=tool_id,
                    name=name,
                    arguments=parsed,
                )
            )
            events = []
            if data.get("id") not in state["tool_name_streamed"]:
                events.append(
                    StreamEvent(
                        type="tool_call_name", chunk=name, tool_call_id=tool_id
                    )
                )
            events.append(
                StreamEvent(
                    type="tool_call_args", chunk=arguments, tool_call_id=tool_id
                )
            )
            return events
        if item_type == "reasoning":
            item_id = data.get("id")
            reasoning_event = self._reasoning_event(
                data,
                include_text=item_id not in state["reasoning_streamed"],
            )
            if item_id:
                state["reasoning_done"][item_id] = reasoning_event
            return [reasoning_event]
        if item_type == "web_search_call":
            events = self._web_search_events(data)
            item_id = data.get("id")
            if item_id:
                state["web_search_done"][item_id] = events
            return events
        return []

    def _reasoning_event(self, data, include_text=True):
        """
        StreamEvent carrying a reasoning item's opaque id, encrypted_content
        and summary, echoed back on the next request by _build_input so the
        model can resume its prior chain of thought across tool calls.
        """
        metadata = {
            key: data[key]
            for key in ("id", "encrypted_content", "summary")
            if data.get(key)
        }
        text = ""
        if include_text:
            for field_name in ("summary", "content"):
                for part in data.get(field_name) or []:
                    part_text = (
                        part.get("text") if isinstance(part, dict) else None
                    )
                    if part_text:
                        text += part_text
        return StreamEvent(
            type="reasoning",
            chunk=text,
            redacted=include_text and not text,
            provider_metadata={"openai": metadata} if metadata else None,
        )

    def _reasoning_refresh_events(self, response_json, reasoning_done):
        """
        Metadata-only reasoning events rebuilt from the final payload.

        response.completed carries a different ciphertext of the same
        reasoning than output_item.done (OpenAI encrypts per event).
        Re-emitting the metadata from the final payload, aimed at the
        already-resolved part_index, makes the stored part and
        response_json agree on one blob.
        """
        events = []
        for item in (response_json or {}).get("output") or []:
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            prior = reasoning_done.get(item.get("id"))
            if prior is None or prior.part_index is None:
                continue
            metadata = {
                key: item[key]
                for key in ("id", "encrypted_content", "summary")
                if item.get(key)
            }
            if metadata:
                events.append(
                    StreamEvent(
                        type="reasoning",
                        chunk="",
                        part_index=prior.part_index,
                        message_index=prior.message_index,
                        provider_metadata={"openai": metadata},
                    )
                )
        return events

    def _refresh_web_search_events(self, response_json, done_events):
        """
        Replace streamed web_search payloads with their final values.

        OpenAI can send incomplete action/results on output_item.done and
        the complete item on response.completed. Yielded StreamEvent
        objects are stored by reference, so updating their chunks here
        corrects the assembled parts without emitting duplicate events
        (same approach as llm core's _refresh_server_tool_events).

        The Codex backend currently returns an empty output list in
        response.completed, which makes this a no-op there; it is kept for
        parity with llm core and as insurance against backend changes.
        """
        for item in (response_json or {}).get("output") or []:
            if not isinstance(item, dict) or item.get("type") != "web_search_call":
                continue
            prior_events = done_events.get(item.get("id"))
            if not prior_events:
                continue
            final_events = {
                event.type: event for event in self._web_search_events(item)
            }
            for prior in prior_events:
                final = final_events.get(prior.type)
                if final is not None:
                    prior.chunk = final.chunk

    def _web_search_events(self, data):
        """
        server_executed events for a web_search_call output item so the
        search is recorded in the message parts without entering the
        locally-executable tool call list. The events are retained in
        stream state so _refresh_web_search_events can update them with
        the final payload after response.completed.
        """
        tool_id = data.get("id")
        results = data.get("results") or []
        return [
            StreamEvent(
                type="tool_call_name",
                chunk="web_search",
                tool_call_id=tool_id,
                server_executed=True,
            ),
            StreamEvent(
                type="tool_call_args",
                chunk=json.dumps(data.get("action") or {}),
                tool_call_id=tool_id,
                server_executed=True,
            ),
            StreamEvent(
                type="tool_result",
                chunk=(
                    json.dumps(results)
                    if results
                    else (data.get("status") or "completed")
                ),
                tool_call_id=tool_id,
                server_executed=True,
                tool_name="web_search",
            ),
        ]


class CodexResponsesModel(_SharedCodexResponses, Model):
    def execute(self, prompt, stream, response, conversation):
        client = openai.OpenAI(**self._get_client_kwargs(openai.OpenAI))
        kwargs = self._build_kwargs(prompt, conversation)
        state = self._new_stream_state()
        for event in client.responses.create(**kwargs):
            yield from self._handle_event(event, response, state)


class AsyncCodexResponsesModel(_SharedCodexResponses, AsyncModel):
    async def execute(self, prompt, stream, response, conversation):
        client = openai.AsyncOpenAI(**self._get_client_kwargs(openai.AsyncOpenAI))
        kwargs = self._build_kwargs(prompt, conversation)
        state = self._new_stream_state()
        async for event in await client.responses.create(**kwargs):
            for stream_event in self._handle_event(event, response, state):
                yield stream_event


def _attachment(attachment):
    url = attachment.url
    if not url:
        base64_content = attachment.base64_content()
        url = f"data:{attachment.resolve_type()};base64,{base64_content}"
    return {"type": "input_image", "image_url": url, "detail": "low"}


def _redact(token):
    if not token:
        return ""
    if len(token) <= 14:
        return token[:4] + "..."
    return token[:8] + "..." + token[-6:]


def _exp_status(token):
    exp = _jwt_exp(token)
    if exp is None:
        return "unknown"
    iso = datetime.fromtimestamp(exp, timezone.utc).replace(microsecond=0).isoformat()
    hours = (exp - time.time()) / 3600
    return f"{iso} ({hours:.1f} hours remaining)"


def _account_info_from_tokens(tokens):
    """Return (email, plan) extracted from JWT claims; no API calls.

    Prefers access_token (fresher); falls back to id_token. JWT claims remain
    readable even when the token is expired - we never verify signatures here.
    """
    for token_key in ("access_token", "id_token"):
        token = tokens.get(token_key)
        if not token:
            continue
        payload = _jwt_payload(token) or {}
        email = payload.get("email")
        profile = payload.get("https://api.openai.com/profile")
        if not email and isinstance(profile, dict):
            email = profile.get("email")
        auth_claims = payload.get("https://api.openai.com/auth")
        plan = (
            auth_claims.get("chatgpt_plan_type")
            if isinstance(auth_claims, dict)
            else None
        )
        if email or plan:
            return email, plan
    return None, None


@click.group()
@click.version_option(package_name=PLUGIN_NAME, message=VERSION_MESSAGE)
def codex():
    "Manage llm-openai-codex authentication."


@codex.command()
@click.option("--device-code", is_flag=True, help="Use device-code login.")
def login(device_code):
    "Authenticate with ChatGPT OAuth and store plugin-owned tokens."
    try:
        tokens = _device_code_login() if device_code else _browser_login()
        login_type = "chatgptDeviceCode" if device_code else "chatgpt"
        data = _normalize_auth_data(tokens, login_type)
        auth_path = _auth_path()
        _write_auth(auth_path, data)
    except BorrowKeyError as e:
        raise click.ClickException(str(e)) from None
    click.echo(f"Saved llm-openai-codex auth to {auth_path}")
    _warn_if_short_lifetime(tokens.get("access_token"), issued_at=time.time())


@codex.command(short_help="Delete plugin auth locally; no HTTP API request.")
def logout():
    "Delete plugin-owned authentication; local rm only, no HTTP API request."
    auth_path = _auth_path()
    if auth_path.exists():
        auth_path.unlink()
        click.echo(f"Deleted {auth_path}")
    elif _codex_cli_auth_path().exists():
        raise click.ClickException(
            "Cannot logout from borrowed Codex CLI auth. "
            f"Codex CLI auth path: {_codex_cli_auth_path()}. "
            "Use Codex CLI to manage that file, or create plugin-owned auth with "
            f"{LOGIN_COMMAND_HELP}."
        )
    else:
        click.echo(f"No llm-openai-codex auth found at {auth_path}")


@codex.command()
def status():
    "Show authentication status; exit 1 when the credentials are not usable."
    click.echo(_version_line())
    try:
        auth = _resolve_auth()
        _ensure_account_id(auth.data, persist_path=None if auth.read_only else auth.path)
    except BorrowKeyError as e:
        raise click.ClickException(str(e)) from None
    # Refresh like any token user, but still show the stored state on failure.
    # The exit code is that of a prompt's credential step: 1 when it would fail.
    old_access_token = auth.tokens.get("access_token")
    refresh_error = None
    try:
        _valid_auth_tokens(auth)
    except BorrowKeyError as e:
        refresh_error = e
    tokens = auth.tokens
    click.echo(f"Auth source: {auth.label}")
    click.echo(f"Auth file: {auth.path}")
    email, plan = _account_info_from_tokens(tokens)
    if email or plan:
        suffix = f" ({_capitalize_first(plan)})" if plan else ""
        click.echo(f"Account: {email or ''}{suffix}")
    click.echo(f"auth_mode: {auth.data.get('auth_mode') or ''}")
    login_type = auth.data.get("login_type")
    if login_type:
        click.echo(f"login_type: {login_type}")
    elif auth.read_only:
        click.echo("login_type: (borrowed, not set by Codex CLI)")
    click.echo(f"account_id: {tokens.get('account_id') or ''}")
    refreshable = bool(tokens.get("refresh_token")) and not _is_scp_snapshot(auth.data)
    click.echo(f"refreshable: {'yes' if refreshable else 'no'}")
    click.echo(f"access_token: {_redact(tokens.get('access_token'))}")
    click.echo(f"access_token exp: {_exp_status(tokens.get('access_token'))}")
    lifetime = _token_lifetime(tokens.get("access_token"))
    lifetime_text = f"{lifetime / 3600:.1f} hours" if lifetime else "unknown"
    click.echo(f"access_token lifetime: {lifetime_text}")
    if tokens.get("access_token") != old_access_token:
        click.echo(f"Refreshed Codex auth at {auth.path}")
    # id_token exp intentionally not shown: id_token is OIDC identity-only
    # (consumed at sign-in for profile claims, never sent to APIs). Its
    # useful claims surface in the `Account:` line above.
    if refresh_error:
        raise click.ClickException(str(refresh_error))


@codex.command()
def usage():
    "Show Codex usage limits and credits."
    try:
        payload = _fetch_usage()
    except BorrowKeyError as e:
        raise click.ClickException(str(e)) from None
    click.echo(_format_usage(payload))


@codex.command(
    short_help="Refresh plugin or borrowed CLI auth in place (not SCP ones)."
)
def refresh():
    "Refresh the access token (borrowed Codex CLI auth refreshes in place too)."
    try:
        auth = _resolve_auth()
        if auth.read_only:
            click.echo(BORROWED_REFRESH_WARNING, err=True)
        _refresh_auth(auth.data, auth.path)
    except BorrowKeyError as e:
        raise click.ClickException(str(e)) from None
    click.echo(f"Refreshed Codex auth at {auth.path}")


@codex.command(
    name="import",
    short_help="Copy local or remote Codex auth into plugin owned storage.",
)
@click.option(
    "--path",
    "path",
    type=click.Path(dir_okay=False),
    help="Local Codex auth.json path, or an SSH target ending in ':' for SCP.",
)
def import_(path):
    "Import ChatGPT OAuth tokens from a local or remote Codex auth.json."
    try:
        auth_path, _ = _import_codex_auth(path)
    except BorrowKeyError as e:
        raise click.ClickException(str(e)) from None
    click.echo(f"Imported Codex CLI auth to {auth_path}")


@hookimpl
def register_commands(cli):
    cli.add_command(codex)


@hookimpl
def register_models(register, model_aliases=None):
    model_names = _model_names_for_registration()
    for model_name in model_names:
        register(
            CodexResponsesModel(model_name),
            AsyncCodexResponsesModel(model_name),
        )
