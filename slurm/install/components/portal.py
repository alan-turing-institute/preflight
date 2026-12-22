"""The web portal component: Open OnDemand (OOD) with its login, the cluster file and our jobs app.

Component interface (see the installer): `NAME`, `enabled`, `files`, `packages`, `refusals`, `post_install`, plus
`apt_sources`. Modes (site `[portal] mode`): `install` sets up OOD end to end; `existing` writes only the cluster
file and links our app into a portal that is already there; `off` disables the component.

Every install detail below cites the OOD documentation (https://osc.github.io/ood-documentation/latest/, v4.2) or the
v4.2.5 source (github.com/OSC/ondemand, tag v4.2.5; paths are relative to the repository root). Secrets (the OIDC client
secret, the cookie passphrase, the Dex users and their password hashes, an LDAP bind password) never live in this
repository or the site file: the site file names root-only files and `files` reads them when it renders.
"""

from __future__ import annotations

import base64
import hashlib
import html
import importlib
import ipaddress
import json
import os
import re
import socket
import ssl
import stat
import urllib.error
import urllib.request
import uuid
from http import HTTPStatus
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import render
from render import FILE_MODE, SECRET_MODE, TEMPLATES, FileSpec
from site_config import (
    GITHUB_OFFER_HEADER,
    SIGN_IN_HEADER,
    AuthMode,
    MetricsMode,
    PortalMode,
)

if TYPE_CHECKING:
    from site_config import Site

NAME = "portal"

TEMPLATE_DIR = TEMPLATES / "portal"
SECRETS_DIR = Path("/etc/gpujobs/portal")  # default home of the root-only secret files
PORTAL_YML = "/etc/ood/config/ood_portal.yml"
CLUSTER_DIR = "/etc/ood/config/clusters.d"
SSL_DIR = Path("/etc/ood/ssl")
SELF_SIGNED_CERT = SSL_DIR / "portal.crt"
SELF_SIGNED_KEY = SSL_DIR / "portal.key"
CA_TRUST_COPY = "/usr/local/share/ca-certificates/gpujobs-portal.crt"
APP_NAME = "gpujobs"
APP_LINK = f"/var/www/ood/apps/sys/{APP_NAME}"
APP_SOURCE = Path("slurm") / "ood_app"  # under site.install_dir; the tools component installs it
UPDATE_OOD_PORTAL = "/opt/ood/ood-portal-generator/sbin/update_ood_portal"  # ondemand-dex postinst, line 3
NGINX_STAGE = "/opt/ood/nginx_stage/sbin/nginx_stage"
DEX_UNIT = "ondemand-dex"
DEX_SERVICE_FILE = f"/etc/systemd/system/{DEX_UNIT}.service"
# Sorted after ondemand's /etc/systemd/system/apache2.service.d/ood-portal.conf ('z' > 'o' in systemd.unit(5) order).
APACHE_DEX_DROPIN = "/etc/systemd/system/apache2.service.d/zz-gpujobs-dex.conf"
SECRET_FILE_MODE_MASK = stat.S_IRWXG | stat.S_IRWXO

# Sign-in mode `proxy`: the shared key the trusted reverse proxy adds to every request, and the Apache variable that
# carries the Linux user to OOD (`user_env`, ood_portal_example.yml; read by mod_ood_proxy/lib/pun_proxy.lua:20).
PROXY_KEY_HEADER = "X-Frontdoor-Key"
PROXY_USER_ENV = "GPUJOBS_PORTAL_USER"
# Sign-in mode `ssh` (D19): the relay (slurm/portal_relay.py) names the account that opened each connection in this
# header, next to the key; Apache takes the name only from a request that carries the key.
SSH_USER_HEADER = "X-Gpujobs-User"
RELAY_SOCKET = "/run/gpujobs-portal.sock"
RELAY_UNITS = ("gpujobs-portal-relay.socket", "gpujobs-portal-relay.service")

# GitHub beside the local accounts (D63). Dex names its password database "local" (server.LocalConnector); the other id is
# ours, and also names the icon in Dex's own style sheet (dex-btn-icon--github).
LOCAL_CONNECTOR = "local"
GITHUB_CONNECTOR = "github"
GITHUB_NAME = "GitHub"
GITHUB_API = "https://api.github.com"
GITHUB_TIMEOUT_S = 30
DEX_URI = "/dex"  # Open OnDemand's default `dex_uri` (view.rb): Dex is served under the portal's own address
# From a sign-in to a Linux user, looked up at every request as www-data: lines of `"IDENTITY" user`, the format of Open
# OnDemand's own ood_auth_map.mapfile. That tool starts Ruby each time, 90 ms a request against 3 ms (2026-12-22).
USER_MAP = "/etc/gpujobs/portal_users.map"
USER_MAP_AWK = "/etc/gpujobs/portal_users.awk"
NOT_REGISTERED_TEMPLATE = "not_registered.html"
NOT_REGISTERED = "gpujobs-not-registered.html"  # in OOD's public folder, which needs no sign-in
PUBLIC_ROOT = Path("/var/www/ood/public")
DEX_WEB = "/usr/share/ondemand-dex/web"
DEX_WEB_COPY = "gpujobs-dex"  # under /run: Dex's pages with the GitHub button, made afresh at each start
SIGN_IN_PAGE_SED = "/etc/gpujobs/sign_in_page.sed"
RESOLV_CONF = Path("/etc/resolv.conf")

# Package repository: docs "1. Install Software", Ubuntu 24.04 tab. Its release .deb
# (https://apt.osc.edu/ondemand/4.2/ondemand-release-web_4.2.0-noble_all.deb) carries exactly these two source lines
# and keys: ondemand-web.gpg (3D4C D7E7 D4BC 4526 3AC1 1388 C2AD B19A FD77 5498) and nodesource.gpg (6F71 F525 2828
# 41EE DAF8 51B4 2F59 B5F9 9B1B E0B4); the node source is needed because `ondemand` depends on nodejs 22.
# The .asc files in templates/portal are those keys, armored.
OOD_KEYRING = "/usr/share/keyrings/gpujobs-ondemand-web.asc"
NODE_KEYRING = "/usr/share/keyrings/gpujobs-nodesource.asc"
OOD_LIST = "/etc/apt/sources.list.d/gpujobs-ondemand-web.list"
NODE_LIST = "/etc/apt/sources.list.d/gpujobs-nodesource.list"

# Dex's built-in account, dex.rb:257-261 (generated only by `update_ood_portal --insecure` when no users are given).
DEFAULT_EMAIL = "ood@localhost"
DEFAULT_USER_ID = "08a8684b-db88-4b73-90a9-3cd1661f5466"
DEFAULT_HASH = "$2a$10$2b2cU8CPhOTaGrs1HRQuAueS7JTT5ZHsHSzYiFPm1leZck7Mc8T4W"

# Per mode: required and optional keys of [portal.auth_settings]; any other key is refused (typos must not pass).
_COMMON_OPTIONAL = {"crypto_passphrase_file"}
_AUTH_KEYS: dict[AuthMode, tuple[set[str], set[str]]] = {
    AuthMode.OIDC: (
        {"issuer", "client_id", "client_secret_file"},
        {"remote_user_claim", "scope", "user_map_match"} | _COMMON_OPTIONAL,
    ),
    AuthMode.DEX_LDAP: (
        {"host", "user_base_dn"},
        {"bind_dn", "bind_pw_file", "user_filter", "username_attr", "email_attr", "root_ca", "start_tls"}
        | _COMMON_OPTIONAL,
    ),
    AuthMode.DEX_LOCAL: (
        {"users_file"},
        {"github_client_id", "github_client_secret_file", "github_host", "github_root_ca"} | _COMMON_OPTIONAL,
    ),
    AuthMode.PROXY: ({"user", "key_file"}, set()),
    AuthMode.SSH: ({"key_file"}, set()),
}

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_HOST_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$")
_PATH_RE = re.compile(r"^/[A-Za-z0-9._/@+-]+$")
_ID_RE = re.compile(r"^[A-Za-z0-9._:@-]+$")
_URL_RE = re.compile(r"^https://[A-Za-z0-9.-]+(:[0-9]+)?(/[A-Za-z0-9._~/-]*)?$")
_SCOPE_RE = re.compile(r"^[A-Za-z0-9._:-]+( [A-Za-z0-9._:-]+)*$")
_MATCH_RE = re.compile(r"^[^\"\\\r\n]+$")
_TOKEN_RE = re.compile(r"^\S{16,}$")
_SECRET_RE = re.compile(r"^[^\s\"']+$")
_UNIX_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
_BCRYPT_RE = re.compile(r"^\$2[aby]\$[0-9]{2}\$[./A-Za-z0-9]{53}$")
_LDAP_VALUE_RE = re.compile(r"^[^\x00-\x1f]+$")
_LDAP_HOST_RE = re.compile(r"^[A-Za-z0-9.-]+:[0-9]+$")
_GITHUB_LOGIN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
_GITHUB_ID_RE = re.compile(r"^[1-9][0-9]{0,18}$")
_GITHUB_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]+$")  # no `$`: Dex expands environment variables in connector settings
_HOST_PORT_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?(:[0-9]+)?$")
# One person's entry in the users file: who they are, then one or both ways to sign in.
_PERSON_KEYS = {"username", "email"}
_PASSWORD_KEYS = {"hash", "userID"}
_GITHUB_KEYS = {"github_login", "github_id"}
_USER_SHAPES = tuple(_PERSON_KEYS | ways for ways in (_PASSWORD_KEYS, _GITHUB_KEYS, _PASSWORD_KEYS | _GITHUB_KEYS))


def enabled(site: Site) -> bool:
    return site.portal.mode in (PortalMode.INSTALL, PortalMode.EXISTING)


def _installing(site: Site) -> bool:
    return site.portal.mode is PortalMode.INSTALL


def _dex(site: Site) -> bool:
    return site.portal.auth in (AuthMode.DEX_LDAP, AuthMode.DEX_LOCAL)


def _tls_on(site: Site) -> bool:
    """Every mode serves https except `ssh`, where Apache answers only the relay on the loopback and each person's ssh
    connection is the encryption."""
    return site.portal.auth is not AuthMode.SSH


def _self_signed(site: Site) -> bool:
    return _tls_on(site) and site.portal.tls_cert is None and site.portal.tls_key is None


def _github(site: Site) -> bool:
    """Whether people may sign in with GitHub beside Dex's local accounts."""
    return site.portal.auth is AuthMode.DEX_LOCAL and "github_client_id" in site.portal.auth_settings


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _quote(value: Any) -> str:
    """A YAML scalar. JSON strings are valid YAML double-quoted scalars, so no YAML library is needed."""
    return json.dumps(value)


def _yaml(value: Any, indent: int) -> list[str]:
    """Block-style YAML lines for a nested dict/list of scalars, each line indented by `indent` spaces."""
    pad = " " * indent
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if item == []:  # a bare `key:` would be null, which OOD reads as "not set": its default account (dex.rb:252)
                lines.append(f"{pad}{key}: []")
            elif isinstance(item, dict | list):
                lines.append(f"{pad}{key}:")
                lines.extend(_yaml(item, indent + 2))
            else:
                lines.append(f"{pad}{key}: {_quote(item)}")
    else:
        for item in value:
            if isinstance(item, dict):
                first, *rest = _yaml(item, indent + 2)
                lines.append(f"{pad}- {first.lstrip()}")
                lines.extend(rest)
            else:
                lines.append(f"{pad}- {_quote(item)}")
    return lines


def _check_mode(path: Path, what: str, problems: list[str]) -> bool:
    """Only the installer's own user (root, under sudo) may own and read a secret file: a 0600 file a normal user owns
    is that user's secret, not root's."""
    try:
        info = path.stat()
    except OSError:
        problems.append(f"{what} {path} does not exist or cannot be read")
        return False
    if info.st_mode & SECRET_FILE_MODE_MASK or info.st_uid != os.geteuid():
        problems.append(f"{what} {path} must be root-only: run `sudo chown root: {path} && sudo chmod 0600 {path}`")
        return False
    return True


def _secret(path_text: str, what: str, pattern: re.Pattern[str], problems: list[str]) -> str | None:
    """The stripped content of a root-only secret file, or None with the reason recorded."""
    path = Path(path_text)
    if not _PATH_RE.match(path_text):
        problems.append(f"{what}: {path_text!r} is not an absolute path of plain characters")
        return None
    if not _check_mode(path, what, problems):
        return None
    text = _read(path)
    if not text or not pattern.match(text):
        problems.append(f"{what} {path} is empty or has an unusable value (the value is not shown)")
        return None
    return text


def _passphrase(settings: dict[str, str], problems: list[str]) -> str | None:
    # update_ood_portal needs oidc_crypto_passphrase for every OIDC/Dex login (docs "OpenID Connect" and
    # "OpenID Connect with Dex": "now requires oidc_crypto_passphrase"; view.rb:128-134 raises without it).
    path = settings.get("crypto_passphrase_file", str(SECRETS_DIR / "crypto_passphrase"))
    value = _secret(path, "cookie passphrase file", _TOKEN_RE, problems)
    if value is None:
        problems.append(f"create it with: openssl rand -hex 32 | sudo install -m 0600 /dev/stdin {path}")
    return value


def _users(path_text: str, problems: list[str]) -> list[dict[str, str]]:
    """The people from the root-only JSON file: a list of {"username", "email"} plus {"hash", "userID"} for a password,
    {"github_login", "github_id"} for a GitHub account, or both."""
    path = Path(path_text)
    if not _PATH_RE.match(path_text) or not _check_mode(path, "users file", problems):
        return []
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        problems.append(f"users file {path} is not valid JSON (a list of username/email/hash/userID objects)")
        return []
    if not isinstance(raw, list) or not raw:
        problems.append(
            f"users file {path} must hold a non-empty JSON list; with no users Dex would fall back to ood@localhost"
        )
        return []
    users: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, entry in enumerate(raw):
        where = f"users file entry {i}"
        if (
            not isinstance(entry, dict)
            or set(entry) not in _USER_SHAPES
            or not all(isinstance(v, str) for v in entry.values())
        ):
            problems.append(f"{where} must have exactly the string keys {', '.join(sorted(_PERSON_KEYS))}, with "
                            f"{', '.join(sorted(_PASSWORD_KEYS))} for a password and {', '.join(sorted(_GITHUB_KEYS))} for GitHub")
            continue
        local, _, domain = entry["email"].partition("@")
        if entry["email"].lower() == DEFAULT_EMAIL:
            problems.append(f"{where} is Dex's default account (ood@localhost / password); remove it")
            continue
        if not _UNIX_USER_RE.match(local) or not domain or not _HOST_RE.match(domain):
            problems.append(f"{where}: email must be <unix user>@<domain>; the part before @ becomes the Linux user")
            continue
        found = [*(_password_problems(entry) if "hash" in entry else []), *(_github_problems(entry) if "github_id" in entry else [])]
        if found:
            problems.extend(f"{where}{reason}" for reason in found)
            continue
        if not _ID_RE.match(entry["username"]) or entry["email"].lower() in seen:
            problems.append(f"{where}: username has unusable characters, or the email is listed twice")
            continue
        # What Dex will say about a person decides which Linux user they are, so no two people may share any of it.
        identities = {entry["email"].lower(), *(i for way in _identities(entry) for i in way)}
        if identities & seen:
            problems.append(f"{where}: its userID or GitHub account already signs in as another user")
            continue
        seen |= identities
        users.append(entry)
    return users


def _password_problems(entry: dict[str, str]) -> list[str]:
    if entry["userID"].lower() == DEFAULT_USER_ID or entry["hash"] == DEFAULT_HASH:
        return [" is Dex's default account (ood@localhost / password); remove it"]
    if not _BCRYPT_RE.match(entry["hash"]):
        return [": hash must be a bcrypt hash ($2a$/$2b$/$2y$, 60 characters), not a password"]
    try:
        uuid.UUID(entry["userID"])
    except ValueError:
        return [": userID must be a UUID"]
    return []


def _github_problems(entry: dict[str, str]) -> list[str]:
    if _GITHUB_LOGIN_RE.match(entry["github_login"]) and _GITHUB_ID_RE.match(entry["github_id"]):
        return []
    return [": github_login must be a GitHub user name and github_id that account's number"]


def linux_user(entry: dict[str, str]) -> str:
    """The Linux user an entry signs in as: the part of its email before `@`. Its `username` is only a display name."""
    return str(entry.get("email") or "").partition("@")[0]


def names_user(entry: dict[str, str], user: str) -> bool:
    """Whether an entry is `user`'s, by the Linux user it signs in as or by its display name."""
    return user in (linux_user(entry), entry.get("username"))


def with_page_user(entries: list[dict[str, str]], user: str, domain: str, sign_in: dict[str, str] | None) -> list[dict[str, str]]:
    """The people with `user`'s way to sign in set from `sign_in` ({"hash"} or {"github_login", "github_id"}), or `user`
    removed when it is None. A user already listed keeps the other way, the userID (Dex's subject), so a new password is
    the same person, and the email, which is what they type beside the password. A new one is `user@domain`. ValueError
    when `user` is only the display name of someone else's entry: their password must not become `user`'s, nor be removed."""
    if other := next((e for e in entries if names_user(e, user) and linux_user(e) != user), None):
        raise ValueError(f"the entry named {user} signs in as Linux user {linux_user(other)} ({other.get('email')}); "
                         "correct its username in the users file first")
    kept = [e for e in entries if not names_user(e, user)]
    if sign_in is None:
        return kept
    old = next((e for e in entries if names_user(e, user)), {})
    new = {"email": f"{user}@{domain}", **old, "username": user, **sign_in}
    if "hash" in new:
        new["userID"] = old.get("userID") or str(uuid.uuid4())
    return [*kept, new]


def page_users_problems(path: Path) -> list[str]:
    """Why the Dex users file at `path` could not be applied (the checks `files` makes), empty when it can."""
    problems: list[str] = []
    _users(str(path), problems)
    return problems


def _check_keys(site: Site, problems: list[str]) -> None:
    required, optional = _AUTH_KEYS[site.portal.auth]
    given = set(site.portal.auth_settings)
    if unknown := sorted(given - required - optional):
        problems.append(f"[portal.auth_settings] has unknown key(s) for auth {site.portal.auth}: {', '.join(unknown)}")
    if missing := sorted(required - given):
        problems.append(f"[portal.auth_settings] needs {', '.join(missing)} for auth {site.portal.auth}")


def _oidc_block(site: Site, problems: list[str]) -> list[str]:
    s = site.portal.auth_settings
    issuer, client_id = s.get("issuer", ""), s.get("client_id", "")
    claim, scope = s.get("remote_user_claim", "preferred_username"), s.get("scope", "openid profile email")
    # Plain HTTP is never configured for logins: the issuer must be https (docs "OpenID Connect" example).
    if not _URL_RE.match(issuer):
        problems.append("auth_settings.issuer must be an https:// URL of plain characters")
    if not _ID_RE.match(client_id):
        problems.append("auth_settings.client_id has unusable characters")
    if not re.match(r"^[A-Za-z0-9_.:-]+$", claim) or not _SCOPE_RE.match(scope):
        problems.append("auth_settings.remote_user_claim or scope has unusable characters")
    secret = _secret(s.get("client_secret_file", ""), "client secret file", _SECRET_RE, problems)
    block = {
        "oidc_uri": "/oidc",
        "oidc_provider_metadata_url": f"{issuer.rstrip('/')}/.well-known/openid-configuration",
        "oidc_client_id": client_id,
        "oidc_client_secret": secret or "",
        "oidc_remote_user_claim": claim,
        "oidc_scope": scope,
        # docs "OpenID Connect" example: logout through the provider.
        "logout_redirect": f"/oidc?logout=https%3A%2F%2F{site.portal.server_name}",
    }
    # User mapping, docs "Setup User Mapping": REMOTE_USER (from the claim above) maps to the Linux user; the default
    # user_map_match '.*' takes it unchanged; a site whose claim is an email sets a lua pattern here.
    if match := s.get("user_map_match"):
        if _MATCH_RE.match(match):
            block["user_map_match"] = match
        else:
            problems.append("auth_settings.user_map_match has quotes, backslashes or newlines")
    return _yaml(block, 0)


def _ldap_block(site: Site, problems: list[str]) -> list[str]:
    s = site.portal.auth_settings
    host = s.get("host", "")
    if not _LDAP_HOST_RE.match(host):
        problems.append("auth_settings.host must be <host>:<port> (use the LDAPS port; plain LDAP is not offered)")
    for key in ("user_base_dn", "bind_dn", "user_filter", "username_attr", "email_attr"):
        if key in s and not _LDAP_VALUE_RE.match(s[key]):
            problems.append(f"auth_settings.{key} has control characters")
    config: dict[str, Any] = {"host": host, "insecureSkipVerify": False}
    if s.get("start_tls", "false").lower() == "true":
        config["startTLS"] = True
    if root_ca := s.get("root_ca"):
        if _PATH_RE.match(root_ca):
            config["rootCA"] = root_ca
        else:
            problems.append("auth_settings.root_ca is not an absolute path of plain characters")
    if bind_dn := s.get("bind_dn"):
        config["bindDN"] = bind_dn
        # docs "Configuring OnDemand Dex for LDAP": a bindPW makes ood_portal.yml root-only (0600), as it is here.
        if pw_file := s.get("bind_pw_file"):
            if pw := _secret(pw_file, "bind password file", re.compile(r"^.+$"), problems):
                config["bindPW"] = pw
        else:
            problems.append("auth_settings.bind_dn needs bind_pw_file")
    username = s.get("username_attr", "uid")
    config["userSearch"] = {
        "baseDN": s.get("user_base_dn", ""),
        "filter": s.get("user_filter", "(objectClass=posixAccount)"),
        "username": username,
        "idAttr": username,
        "emailAttr": s.get("email_attr", "mail"),
        "nameAttr": "gecos",
        "preferredUsernameAttr": username,
    }
    # User mapping: with a connector the claim defaults to preferred_username (view.rb:117), which the connector
    # fills from preferredUsernameAttr, so REMOTE_USER is the LDAP uid and maps to the Linux user of that name
    # (docs "Setup User Mapping", "Remote User"). dex.rb:311 sets the email claim only when there are no connectors.
    return _yaml(
        {
            "oidc_remote_user_claim": "preferred_username",
            "dex": {"connectors": [{"type": "ldap", "id": "ldap", "name": "LDAP", "config": config}]},
        },
        0,
    )


def _local_block(site: Site, problems: list[str]) -> list[str]:
    users = _users(site.portal.auth_settings.get("users_file", ""), problems)
    if not users:
        return []
    # `dex.static_passwords` is read by dex.rb:252-270 (entries with `hash` are kept as given, `password` would be
    # hashed) and used only under `update_ood_portal --insecure` (dex.rb:41-46); see post_install.
    # Someone signed in but not on the list gets our page, with a way to sign out, not OOD's bare error (pun_proxy.lua:27).
    # Without GitHub too: a session from when it was offered lasts as long as any, and its identity maps to nobody.
    refused = {"map_fail_uri": f"/public/{NOT_REGISTERED}"}
    passwords = [{k: v for k, v in u.items() if k not in _GITHUB_KEYS} for u in users if "hash" in u]
    if _github(site):
        return _yaml(refused | _github_block(site, users, passwords, problems), 0)
    if without := [u["username"] for u in users if "hash" not in u]:
        problems.append(f"{', '.join(without)} can sign in only with GitHub: set auth_settings.github_client_id and "
                        "github_client_secret_file, or give them a password (portal-user add USER)")
    if stray := sorted(k for k in site.portal.auth_settings if k.startswith("github_")):
        problems.append(f"auth_settings has {', '.join(stray)} but no github_client_id")
    # User mapping, docs "Setup User Mapping" > "Dex Automatic Configuration": with no connectors the email claim is
    # used and user_map_match becomes ^([^@]+)@.*$ (dex.rb:311-314), so alice@localhost is the Linux user alice.
    return _yaml(refused | {"dex": {"static_passwords": passwords}}, 0)


def _github_block(site: Site, users: list[dict[str, str]], passwords: list[dict[str, str]], problems: list[str]) -> dict[str, Any]:
    """GitHub accounts beside the local passwords (D63).

    - With a connector OOD would take `preferred_username`, which Dex leaves out for local passwords and which GitHub lets
      someone else take after a rename. `sub` is used instead: the connector and the account's permanent number
      (`_subject`), mapped to a Linux user by a list, so an account that is not on it gets nothing.
    - The password form stays the first page (OIDCAuthRequestParams, Dex's `connector_id`), as before GitHub was added,
      and carries a GitHub button (`_dex_systemd_files`).
    """
    s = site.portal.auth_settings
    if not _ID_RE.match(s["github_client_id"]):
        problems.append("auth_settings.github_client_id has unusable characters")
    config: dict[str, Any] = {
        "clientID": s["github_client_id"],
        "clientSecret": _secret(s.get("github_client_secret_file", ""), "GitHub client secret file", _GITHUB_SECRET_RE, problems) or "",
        "redirectURI": f"https://{site.portal.server_name}{DEX_URI}/callback",
    }
    if host := s.get("github_host"):  # GitHub Enterprise
        config["hostName"] = host
        if not _HOST_PORT_RE.match(host):
            problems.append("auth_settings.github_host must be a host name, with :port if it is not 443")
    if root_ca := s.get("github_root_ca"):
        config["rootCA"] = root_ca
        if not host or not _PATH_RE.match(root_ca) or not Path(root_ca).is_file():  # Dex would start without GitHub
            problems.append("auth_settings.github_root_ca must be an existing file with a plain absolute path, for a github_host")
    # What the jobs page is told about each request; `RequestHeader` runs after the sign-in (mod_headers, fixups).
    header_lines = [f"RequestHeader unset {SIGN_IN_HEADER}", f"RequestHeader unset {GITHUB_OFFER_HEADER}"]
    for user in users:
        if "github_id" not in user:
            continue
        by_password, by_github = _identities(user)
        header_lines.append(_header_line(SIGN_IN_HEADER, GITHUB_CONNECTOR, by_github))
        if by_password:
            header_lines.append(_header_line(GITHUB_OFFER_HEADER, user["github_login"], by_password))
    return {
        "oidc_remote_user_claim": "sub",
        "user_map_cmd": f"/usr/bin/awk -f {USER_MAP_AWK} {USER_MAP}",
        "custom_location_directives": header_lines,
        "dex": {
            "static_passwords": passwords,
            "connectors": [{"type": "github", "id": GITHUB_CONNECTOR, "name": GITHUB_NAME, "config": config}],
            "frontend": {"dir": f"/run/{DEX_WEB_COPY}",
                         "extra": {"loginTitle": f"Sign in with your password, or with {GITHUB_NAME} below."}},
        },
    }


def _header_line(header: str, value: str, identities: list[str]) -> str:
    listed = ", ".join(f"'{identity}'" for identity in identities)
    return f'RequestHeader set {header} "{value}" "expr=%{{REMOTE_USER}} in {{ {listed} }}"'


def _subject(user_id: str, connector: str) -> str:
    """Dex's `sub` claim: the account's id and the connector's as a protobuf message (dex server/internal/types.proto,
    IDTokenSubject, fields 1 and 2), base64url without padding. Checked against ondemand-dex 2.45.1 on 2026-12-22."""
    fields = [(1, user_id.encode()), (2, connector.encode())]
    # tag byte = field number << 3 | 2 (length-delimited); every id here is far below 128 bytes, so its length is one byte
    return base64.urlsafe_b64encode(b"".join(bytes([n << 3 | 2, len(v)]) + v for n, v in fields)).rstrip(b"=").decode()


def _identities(user: dict[str, str]) -> tuple[list[str], list[str]]:
    """What REMOTE_USER can be for this person: (signed in by password, by GitHub). The email is what a session opened
    before GitHub was added carries: it stays valid, and no new sign-in can produce it (a `sub` has no `@`)."""
    return ([user["email"], _subject(user["userID"], LOCAL_CONNECTOR)] if "hash" in user else [],
            [_subject(user["github_id"], GITHUB_CONNECTOR)] if "github_id" in user else [])


def _user_map(users: list[dict[str, str]]) -> str:
    lines = ["# Rendered by slurm/install/components/portal.py from the portal's users file; do not edit by hand."]
    for user in users:
        by_password, by_github = _identities(user)
        lines += [f'"{identity}" {linux_user(user)}' for identity in [*by_password, *by_github]]
    return "\n".join(lines) + "\n"


class GithubError(Exception):
    """GitHub could not say who an account is; the message says why."""


def github_account(site: Site, name: str) -> dict[str, str]:
    """The users-file keys of GitHub user `name`: the login as GitHub writes it and the account's permanent number."""
    if not _github(site):
        raise GithubError("this site has no GitHub sign-in: set portal.auth_settings.github_client_id and "
                          "github_client_secret_file first")
    if not _GITHUB_LOGIN_RE.match(name):
        raise GithubError(f"{name!r} is not a GitHub user name")
    s = site.portal.auth_settings
    api = f"https://{s['github_host']}/api/v3" if "github_host" in s else GITHUB_API
    request = urllib.request.Request(f"{api}/users/{name}", headers={"Accept": "application/vnd.github+json", "User-Agent": "gpujobs"})
    try:
        context = ssl.create_default_context(cafile=s.get("github_root_ca"))
        with urllib.request.urlopen(request, timeout=GITHUB_TIMEOUT_S, context=context) as response:
            found = json.loads(response.read())
        account = {"github_login": str(found["login"]), "github_id": str(found["id"])}
    except urllib.error.HTTPError as exc:
        raise GithubError(f"GitHub has no user {name}" if exc.code == HTTPStatus.NOT_FOUND
                          else f"GitHub answered {exc.code} for user {name}") from exc
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise GithubError(f"cannot look up {name} at {api}: {exc}") from exc
    if found.get("type") != "User" or _github_problems(account):
        raise GithubError(f"{name} is not a person's GitHub account (type {found.get('type')})")
    return account


def _proxy_block(site: Site, problems: list[str]) -> list[str]:
    """Open OnDemand with no sign-in: every request is served as one Linux user, and only a request carrying the
    proxy's key gets in.

    Why this shape (all from the v4.2.5 source on this machine):
    - The generator uses the full vhost template only when `auth` is non-empty (view.rb `auth?`, application.rb
      `generate`), so the key check is the `auth` list; the template puts it inside every OOD `<Location>`. The same two
      lines guard `/` too, so the public assets are not served without the key either.
    - mod_ood_proxy takes the user from `r.user`, or from the Apache variable `OOD_USER_ENV` names (pun_proxy.lua:20,
      nginx.lua:22, node_proxy.lua:12), and maps it with the default `.*` user map. `SetEnv` of a constant therefore
      serves everyone as that user without a login module.
    - `dex: false` keeps the generator from enabling Dex when the `ondemand-dex` package is installed (application.rb
      `Dex.installed? && dex.enabled?`).
    - The key check is `_key_expr`'s.
    """
    s = site.portal.auth_settings
    user = s.get("user", "")
    if not _UNIX_USER_RE.match(user):
        problems.append("auth_settings.user must be the Linux user name every request is served as")
    if not site.portal.allow_from:
        problems.append(
            "auth proxy serves everyone who reaches the portal as one user: set portal.allow_from to the proxy's "
            "address, e.g. allow_from = [\"192.0.2.8/32\"]"
        )
    has_key = _key_expr(s.get("key_file", ""), problems)
    gate = [f'Require expr "{has_key}"', f"RequestHeader unset {PROXY_KEY_HEADER}"]
    return _yaml(
        {
            "user_env": PROXY_USER_ENV,
            "dex": False,
            "auth": gate,
            "custom_vhost_directives": [f"SetEnv {PROXY_USER_ENV} {user}", '<Location "/">', *gate, "</Location>"],
        },
        0,
    )


def _key_expr(key_file: str, problems: list[str]) -> str:
    """The Apache expression that is true only for a request carrying the key in `key_file`.

    Apache cannot compare in constant time, so it compares the SHA-1 of the header: an attacker controls the header, not
    its hash, so how long the comparison takes says nothing about the key. Only the digest is ever written to the config.
    """
    key = _secret(key_file, "key file", _TOKEN_RE, problems)
    if key is None:
        problems.append(f"create it with: openssl rand -hex 32 | sudo install -m 0600 /dev/stdin {key_file or '<path>'}")
    digest = hashlib.sha1((key or "").encode()).hexdigest()  # Apache expressions offer sha1/md5 only
    return f"sha1(req('{PROXY_KEY_HEADER}')) == '{digest}'"


def _ssh_block(site: Site, problems: list[str]) -> list[str]:
    """Open OnDemand with no sign-in page, reached only through each person's own ssh forward to the relay (D19).

    The relay (slurm/portal_relay.py) adds the key and the name of the account that opened the connection, which the
    kernel reports and the person cannot choose. Apache serves a request only with the key (the `proxy` mode's gate)
    and takes the user from the relay's header only when that key is there, through the same `user_env` variable
    `proxy` sets to a constant. Both headers are removed before the apps see the request.
    """
    s = site.portal.auth_settings
    if not site.portal.allow_from:
        problems.append(
            "auth ssh: Apache must answer only the relay: set portal.allow_from = [\"127.0.0.0/8\"]"
        )
    if site.portal.tls_cert is not None or site.portal.tls_key is not None:
        problems.append("auth ssh serves plain http to the relay (each ssh connection is the encryption): "
                        "leave portal.tls_cert and portal.tls_key unset")
    if site.portal.server_name != "localhost":
        problems.append("auth ssh: set portal.server_name = \"localhost\", the host every forwarded browser asks for "
                        "(the relay refuses any other)")
    has_key = _key_expr(s.get("key_file", ""), problems)
    # mod_setenvif: $1 is the parenthesised match, SetEnvIfExpr included; the pattern is portal_relay.py's USER_RE
    name = (f"SetEnvIfExpr \"{has_key} && req('{SSH_USER_HEADER}') =~ /^([a-z_][a-z0-9_-]{{0,31}})$/\" "
            f"{PROXY_USER_ENV}=$1")
    gate = [f'Require expr "{has_key}"', f"RequestHeader unset {PROXY_KEY_HEADER}", f"RequestHeader unset {SSH_USER_HEADER}"]
    return _yaml(
        {
            # The browser's host is localhost:<the port each person forwards>, which OOD's rewrite would send to
            # http://localhost:80 (ood-portal.conf.erb:86-92, measured 301 in the harness). use_rewrites also governs
            # the https redirect and the maintenance page (:48, :94), neither used here.
            "use_rewrites": False,
            "user_env": PROXY_USER_ENV,
            "dex": False,
            "auth": gate,
            "custom_vhost_directives": [name, '<Location "/">', *gate, "</Location>"],
        },
        0,
    )


def _login_lines(site: Site, problems: list[str]) -> str:
    """The YAML that makes the portal ask for a sign-in (or, for `proxy`, not to): cookie passphrase, session, `auth`."""
    if site.portal.auth is AuthMode.PROXY:
        return "\n".join(_proxy_block(site, problems))
    if site.portal.auth is AuthMode.SSH:
        return "\n".join(_ssh_block(site, problems))
    passphrase = _passphrase(site.portal.auth_settings, problems)
    return (
        f"oidc_crypto_passphrase: {_quote(passphrase or '')}\n{_session_lines(site)}"
        'auth:\n  - "AuthType openid-connect"\n  - "Require valid-user"'
    )


def _tls(site: Site, problems: list[str]) -> tuple[Path, Path]:
    cert, key = site.portal.tls_cert, site.portal.tls_key
    if not _tls_on(site) or _self_signed(site):
        return SELF_SIGNED_CERT, SELF_SIGNED_KEY
    if cert is None or key is None:
        problems.append(
            "set both portal.tls_cert and portal.tls_key, or neither (a self-signed pair is then generated)"
        )
        return SELF_SIGNED_CERT, SELF_SIGNED_KEY
    for path in (cert, key):
        if not _PATH_RE.match(str(path)) or not path.is_file():
            problems.append(f"TLS file {path} is not an existing file with a plain absolute path")
    return cert, key


def _server_name(site: Site, problems: list[str]) -> str:
    name = site.portal.server_name
    if not name or not _HOST_RE.match(name):
        problems.append("portal.server_name must be set to the host name (or IP) the portal answers to")
    return name


def _session_lines(site: Site) -> str:
    """One sign-in for `session_days`: mod_auth_openidc keeps the session in an encrypted cookie that survives browser
    restarts (`:persistent`, its expiry is the inactivity timeout), not in Apache's shared memory, which a restart or
    reboot empties (auth_openidc.conf, OIDCSessionType and OIDCCacheType). The cookie is encrypted with the
    site's stable crypto passphrase. 0 keeps OOD's own 8-hour browser session (ood_portal_example.yml)."""
    block: dict[str, Any] = {}
    settings: dict[str, str] = {}
    if site.portal.session_days:
        seconds = site.portal.session_days * 86400
        block |= {"oidc_session_inactivity_timeout": seconds, "oidc_session_max_duration": seconds}
        settings["OIDCSessionType"] = "client-cookie:persistent"
    if _github(site):
        settings["OIDCAuthRequestParams"] = f"connector_id={LOCAL_CONNECTOR}"  # straight to the password form
    if settings:
        block["oidc_settings"] = settings
    return "".join(f"{line}\n" for line in _yaml(block, 0))


def _addresses(host: str) -> set[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Where `host` resolves to from here; empty when it does not."""
    try:
        return {ipaddress.ip_address(info[4][0]) for info in socket.getaddrinfo(host, None)} if host else set()
    except (OSError, ValueError):
        return set()


def _provider_reachable(site: Site, problems: list[str]) -> None:
    """The sign-in provider must be reachable from Apache itself: mod_auth_openidc fetches its metadata and exchanges
    codes from Apache's own process, which `allow_from` confines in both directions (render.ip_filter_lines). Dex is
    reached at the portal's own server name, which can resolve to the proxy in front rather than to this host."""
    if site.portal.auth in (AuthMode.PROXY, AuthMode.SSH) or not site.portal.allow_from:
        return
    host = (urlparse(site.portal.auth_settings.get("issuer", "")).hostname if site.portal.auth is AuthMode.OIDC
            else site.portal.server_name)
    addresses = _addresses(host or "")  # none: nothing to judge (the sign-in itself reports a provider it cannot reach)
    try:
        networks = [ipaddress.ip_network(n, strict=False) for n in site.portal.allow_from]
    except ValueError as exc:
        problems.append(f"portal.allow_from has an entry that is not an IP network: {exc}")
        return
    blocked = sorted(str(a) for a in addresses if not a.is_loopback and not any(a in n for n in networks))
    if blocked:  # one blocked address is enough: the HTTP client may try it first and time out (error 500)
        problems.append(f"Apache cannot reach its sign-in provider at {host} by {', '.join(blocked)}: portal.allow_from "
                        "also limits where Apache connects to; add each such address to allow_from")


def _build_portal_yml(site: Site) -> tuple[str, list[str]]:
    """The ood_portal.yml text and every reason it cannot be applied."""
    problems: list[str] = []
    servername = _server_name(site, problems)
    cert, key = _tls(site, problems)
    _check_keys(site, problems)
    _provider_reachable(site, problems)
    login_lines = _login_lines(site, problems)
    builders = {AuthMode.OIDC: _oidc_block, AuthMode.DEX_LDAP: _ldap_block, AuthMode.DEX_LOCAL: _local_block}
    auth_lines = builders[site.portal.auth](site, problems) if site.portal.auth in builders else []
    # docs "4. Secure Apache httpd": servername plus ssl directives; the HTTP vhost then redirects to https.
    text = Template((TEMPLATE_DIR / "ood_portal.yml").read_text()).substitute(
        servername=_quote(servername),
        root_uri=_quote(f"/pun/sys/{APP_NAME}/"),
        ssl_block="ssl:\n" + "\n".join(_yaml([f'SSLCertificateFile "{cert}"', f'SSLCertificateKeyFile "{key}"'], 2))
        if _tls_on(site) else "# no ssl: plain http to the relay on the loopback (auth ssh)",
        hsts="false" if not _tls_on(site) or _self_signed(site) else "true",
        login_lines=login_lines,
        auth_block="\n".join(auth_lines),
    )
    return text, problems


def _metrics_module() -> Any | None:
    """The metrics component module if the installer has one, else None (the Grafana block is then left out)."""
    candidates = [f"{__package__}.metrics"] if __package__ else []
    for candidate in [*candidates, "metrics"]:
        try:
            return importlib.import_module(candidate)
        except ModuleNotFoundError as exc:
            if exc.name != candidate:
                raise
    return None


def _grafana(site: Site) -> dict[str, Any] | None:
    """OOD's `custom.grafana` block (docs "Customizations" > "Grafana support"), or None."""
    if site.metrics.mode is MetricsMode.OFF:
        return None
    dashboard = getattr(_metrics_module(), "GRAFANA_DASHBOARD", None)
    host = site.metrics.grafana_url or (
        f"http://{site.portal.server_name}:{site.metrics.grafana_port}" if site.portal.server_name else ""
    )
    if not dashboard or not host:
        return None
    return {"host": host, **dashboard}


def _cluster_file(site: Site) -> FileSpec:
    grafana = _grafana(site)
    custom = "\n".join(["  custom:", "    grafana:", *_yaml(grafana, 6)]) if grafana else ""
    template = Template((TEMPLATE_DIR / "cluster.yml").read_text())
    text = template.substitute(title=_quote(site.cluster_name), custom_block=custom)
    return FileSpec(text.rstrip("\n") + "\n", FILE_MODE, "root")


def refusals(site: Site) -> list[str]:
    if not enabled(site):
        return []
    problems: list[str] = []
    if not _NAME_RE.match(site.cluster_name):
        problems.append(f"cluster name {site.cluster_name!r} cannot name a cluster file")
    if _installing(site):
        problems.extend(_build_portal_yml(site)[1])
    return problems


def _dex_systemd_files(site: Site) -> dict[str, FileSpec]:
    """The Dex unit override and Apache drop-in that keep Dex up across reboots, reloads and apt upgrades.

    Two upstream packaging defects in OOD 4.2 otherwise break multi-user Dex sign-in after a reboot or reload:
    1. `/usr/lib/systemd/system/ondemand-dex.service` orders Dex `After=multi-user.target` (which drop-ins cannot
       clear, `man systemd.unit`) with no `Restart=`: any hung late-boot job (e.g. `plymouth-quit-wait.service`) holds
       Dex in `start waiting` while Apache already serves HTTP 500.
    2. `ondemand` ships `/etc/systemd/system/apache2.service.d/ood-portal.conf`, which runs `update_ood_portal --rpm`
       (without `--insecure`) on every Apache start and reload (`ondemand-dex.postinst` runs the same on apt upgrade);
       `application.rb:246-260` has no checksum guard on `/etc/ood/dex/config.yaml`, so for `dex-local` it wipes
       `enablePasswordDB: true` and `staticPasswords` from disk, leaving Dex unable to start (`no connectors specified`).
    """
    local = site.portal.auth is AuthMode.DEX_LOCAL
    # `+` runs ExecStartPre as root (systemd.service(5)) so update_ood_portal can read 0600 ood_portal.yml and repair
    # /etc/ood/dex/config.yaml even if ondemand-dex.postinst clobbered it during an apt upgrade.
    pre_start = (
        f"# Repair /etc/ood/dex/config.yaml if ondemand-dex.postinst ran without --insecure.\n"
        f"ExecStartPre=+{UPDATE_OOD_PORTAL} --rpm --insecure\n"
        if local
        else ""
    )
    if _github(site):
        pre_start += (
            "# Dex's own pages with the GitHub button on the password page, from the installed ones, so a package upgrade is followed.\n"
            "# `-`: without the edit there is no button, and passwords go on working.\n"
            f"RuntimeDirectory={DEX_WEB_COPY}\n"
            f"ExecStartPre=/usr/bin/cp -rT {DEX_WEB} /run/{DEX_WEB_COPY}\n"
            f"ExecStartPre=-/usr/bin/sed -i -f {SIGN_IN_PAGE_SED} /run/{DEX_WEB_COPY}/templates/password.html\n"
        )
    dex_unit = Template((TEMPLATE_DIR / f"{DEX_UNIT}.service").read_text()).substitute(pre_start=pre_start)
    apache_lines = [
        "# Rendered from the site file by slurm/install/components/portal.py; do not edit by hand.",
        f"[Unit]\nWants={DEX_UNIT}.service\nAfter={DEX_UNIT}.service",
    ]
    if local:
        apache_lines.append(
            "[Service]\n"
            "# Override ood-portal.conf so Apache start/reload keeps staticPasswords enabled for dex-local.\n"
            "ExecStartPre=\n"
            f"ExecStartPre=-{UPDATE_OOD_PORTAL} --rpm --insecure\n"
            "ExecReload=\n"
            f"ExecReload=-{UPDATE_OOD_PORTAL} --rpm --insecure\n"
            "ExecReload=/usr/sbin/apachectl graceful"
        )
    return {
        DEX_SERVICE_FILE: FileSpec(dex_unit, FILE_MODE, "root"),
        APACHE_DEX_DROPIN: FileSpec("\n".join(apache_lines) + "\n", FILE_MODE, "root"),
    }


def _github_files(site: Site) -> dict[str, FileSpec]:
    """The user map and its lookup, and the edit that puts the button on the password page."""
    back = f"{DEX_URI}/auth?"
    edit = Template((TEMPLATE_DIR / "sign_in_page.sed").read_text()).substitute(
        prefix=back, prefix_length=len(back), connector=GITHUB_CONNECTOR, name=GITHUB_NAME)
    return {
        USER_MAP: FileSpec(_user_map(_users(site.portal.auth_settings["users_file"], [])), FILE_MODE, "root"),
        USER_MAP_AWK: FileSpec((TEMPLATE_DIR / "user_map.awk").read_text(), FILE_MODE, "root"),
        SIGN_IN_PAGE_SED: FileSpec(edit, FILE_MODE, "root"),
    }


def _dex_reaches(site: Site) -> list[str]:
    """The private addresses Dex needs to sign people in with GitHub: this machine's name servers, and a GitHub
    Enterprise host on the site's own network."""
    servers = re.findall(r"^nameserver\s+([0-9A-Fa-f:.]+)", _read(RESOLV_CONF) or "", re.MULTILINE)
    host = site.portal.auth_settings.get("github_host", "").partition(":")[0]
    found = set().union(*(_addresses(name) for name in [*servers, host]))  # an address "resolves" to itself; nonsense to nothing
    return sorted(str(a) for a in found if not a.is_global and not a.is_loopback)


def files(site: Site) -> dict[str, FileSpec]:
    if not enabled(site):
        return {}
    out: dict[str, FileSpec] = {}
    if _NAME_RE.match(site.cluster_name):  # OOD's Slurm docs: the cluster file is named after slurm's ClusterName
        out[f"{CLUSTER_DIR}/{site.cluster_name}.yml"] = _cluster_file(site)
    if _installing(site):
        text, problems = _build_portal_yml(site)
        if not problems:  # never write a config that is missing a secret, whatever the caller checked
            out[PORTAL_YML] = FileSpec(text, SECRET_MODE, "root")
            if site.portal.auth is AuthMode.DEX_LOCAL:
                refused = Template((TEMPLATE_DIR / NOT_REGISTERED_TEMPLATE).read_text()).substitute(site=html.escape(site.name))
                out[str(PUBLIC_ROOT / NOT_REGISTERED)] = FileSpec(refused, FILE_MODE, "root")
            if _github(site):
                out.update(_github_files(site))
        if _dex(site):
            out.update(_dex_systemd_files(site))
        if filtered := render.ip_filter_lines(site.portal.allow_from):
            # Apache serves the portal; Dex, behind it, listens on loopback only (its unit pins the metrics port there too).
            filters = {"apache2": filtered}
            if _dex(site):  # to reach GitHub, Dex needs the public internet; private networks stay closed to it
                filters[DEX_UNIT] = render.outbound_filter_lines(_dex_reaches(site)) if _github(site) else filtered
            for unit, lines in filters.items():
                out[f"/etc/systemd/system/{unit}.service.d/10-gpujobs.conf"] = FileSpec(
                    "# Rendered from the site file by slurm/install/components/portal.py: [portal] allow_from.\n"
                    f"[Service]\n{lines}", FILE_MODE, "root")
        if site.portal.auth is AuthMode.SSH:
            for unit in RELAY_UNITS:
                text = Template((TEMPLATE_DIR / unit).read_text()).substitute(
                    socket=RELAY_SOCKET, install_dir=site.install_dir,
                    key_file=site.portal.auth_settings.get("key_file", ""),
                )
                out[f"/etc/systemd/system/{unit}"] = FileSpec(text, FILE_MODE, "root")
    return out


#: Where the machine's apt sources are (patched in tests).
APT_DIR = Path("/etc/apt")


def _configured_elsewhere(uri: str, own: str) -> bool:
    """Whether an apt source file other than our `own` one already names `uri`.

    apt refuses one source defined twice with different signing keys ("Conflicting values set for option Signed-By"),
    and every later `apt-get update` on the machine fails: measured on gpu-node-1 on 2026-10-19, where NodeSource
    had been added by hand (`nodesource.sources`). Such a source is then used as it is.
    """
    sources = APT_DIR / "sources.list.d"
    for path in [APT_DIR / "sources.list", *sorted(sources.glob("*.list")), *sorted(sources.glob("*.sources"))]:
        if path.name == Path(own).name:
            continue
        try:
            if uri in path.read_text(encoding="utf-8", errors="replace"):
                return True
        except OSError:
            continue
    return False


def apt_sources(site: Site) -> dict[str, FileSpec]:
    if not _installing(site):
        return {}
    out: dict[str, FileSpec] = {}
    for name, keyring, listing in (("ondemand-web", OOD_KEYRING, OOD_LIST), ("nodesource", NODE_KEYRING, NODE_LIST)):
        line = Template((TEMPLATE_DIR / f"{name}.list").read_text()).substitute(keyring=keyring)
        uri = line.split("] ", 1)[1].split()[0]
        if _configured_elsewhere(uri, listing):
            continue
        out[keyring] = FileSpec((TEMPLATE_DIR / f"{name}.asc").read_text(), FILE_MODE, "root")
        out[listing] = FileSpec(line, FILE_MODE, "root")
    return out


def packages(site: Site) -> list[str]:
    if not _installing(site):
        return []
    # `ondemand` pulls apache2, the per-user nginx, passenger and nodejs 22 (Packages index, apt.osc.edu 4.2 noble);
    # `ondemand-dex` depends on libapache2-mod-auth-openidc, which the plain OIDC mode needs directly.
    # python-is-python3: Passenger starts Python apps through nginx_stage/bin/python:11-14, which runs
    # `python` when the app has no bin/python, and Ubuntu 24.04 has no `python` without this package.
    names = ["apt-transport-https", "ca-certificates", "ondemand", "python-is-python3"]
    names += [DEX_UNIT] if _dex(site) else []
    names += ["libapache2-mod-auth-openidc"] if site.portal.auth is AuthMode.OIDC else []
    names += ["openssl"] if _self_signed(site) else []
    return names


def post_install(site: Site) -> list[list[str]]:
    link = ["ln", "-sfT", str(site.install_dir / APP_SOURCE), APP_LINK]
    if not _installing(site):
        return [link] if enabled(site) else []
    steps: list[list[str]] = []
    if _self_signed(site):
        san = f"IP:{site.portal.server_name}" if _is_ip(site.portal.server_name) else f"DNS:{site.portal.server_name}"
        script = (TEMPLATE_DIR / "self_signed.sh").read_text()
        steps.append(
            ["sh", "-c", script, "sh", str(SELF_SIGNED_CERT), str(SELF_SIGNED_KEY), site.portal.server_name, san]
        )
        # mod_auth_openidc fetches the provider metadata from this very host over https (view.rb:137-139 gives the
        # Dex issuer an https scheme), so the self-signed certificate must be trusted by the host (docs
        # "4. Secure Apache httpd", step 2 "Update CA (Dex Users only)", Ubuntu & Debian tab).
        steps.append(["install", "-m", "0644", str(SELF_SIGNED_CERT), CA_TRUST_COPY])
        steps.append(["update-ca-certificates"])
    # packaging/deb/postinst:17-23 enables rewrite, lua, headers, proxy, proxy_http, proxy_wstunnel but not ssl; the
    # auth_openidc.load file ships with libapache2-mod-auth-openidc (packages.ubuntu.com, noble filelist).
    if _tls_on(site):
        steps.append(["a2enmod", "ssl"])
    if site.portal.auth not in (AuthMode.PROXY, AuthMode.SSH):
        steps.append(["a2enmod", "auth_openidc"])
    # --force: replace ood-portal.conf even if its checksum differs (the old file is backed up first,
    # application.rb:213-218). --insecure is what makes Dex use the users in ood_portal.yml at all
    # (application.rb:354, dex.rb:41-46); without it Dex's password database stays off. It is passed only for the
    # local-users mode, and `files`/`refusals` have already guaranteed the default account is not in the list.
    update = [UPDATE_OOD_PORTAL, "--force"]
    steps.append([*update, "--insecure"] if site.portal.auth is AuthMode.DEX_LOCAL else update)
    if not _github(site):
        # a site that no longer offers GitHub; with it off nothing reads these
        steps.append(["rm", "-f", USER_MAP, USER_MAP_AWK, SIGN_IN_PAGE_SED])
    if not _dex(site):
        # Clean up our Dex unit override and Apache drop-in if the machine was previously configured for Dex.
        steps.append(["rm", "-f", DEX_SERVICE_FILE, APACHE_DEX_DROPIN])
    steps.append(["systemctl", "daemon-reload"])  # unit overrides and drop-ins
    if _dex(site):
        steps += [["systemctl", "enable", DEX_UNIT], ["systemctl", "restart", DEX_UNIT]]
    elif site.portal.auth in (AuthMode.PROXY, AuthMode.SSH):
        # A machine switched from a Dex login still has Dex running, with a login nobody uses any more.
        # Dex exits non-zero when stopped, which leaves the unit "failed" (harness, 2026-10-19); reset-failed clears it.
        stop = f"systemctl disable --now {DEX_UNIT}; systemctl reset-failed {DEX_UNIT} 2>/dev/null || true"
        steps.append(["sh", "-c", f"if systemctl cat {DEX_UNIT} >/dev/null 2>&1; then {stop}; fi"])
    steps += [["systemctl", "enable", "apache2"], ["systemctl", "restart", "apache2"]]
    if site.portal.auth is AuthMode.SSH:
        socket_unit, service_unit = RELAY_UNITS
        # try-restart: a relay already running swaps to the new code; otherwise the socket starts it on first use
        steps += [["systemctl", "enable", socket_unit], ["systemctl", "restart", socket_unit],
                  ["systemctl", "try-restart", service_unit]]
    # Each user's running web server keeps the environment Apache gave it at start, including OOD_ALLOWED_HOSTS
    # (the server name): after a rename the dashboard refused every page with "Blocked hosts" (measured 2026-10-19).
    # Stopping them all makes the next request start one with the current settings; jobs are not touched.
    steps += [[NGINX_STAGE, "nginx_clean", "--force"], link]
    return steps


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True
