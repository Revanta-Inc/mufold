"""Minimal zero-dependency S3 SigV4 client for Cloudflare R2 (bucket ``mu-fold``)."""

from __future__ import annotations

import datetime
import hashlib
import hmac
import mimetypes
import os
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import httpx

DEFAULT_BUCKET = "mu-fold"
DEFAULT_PREFIX = "v1/accuracy"
DEFAULT_PUBLIC_URL = "https://mufold.revanta.bio/v1/accuracy"
_REGION = "auto"
_SERVICE = "s3"
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


@dataclass(frozen=True, slots=True)
class R2Config:
    """Connection parameters for S3-compatible R2 storage."""

    endpoint: str
    access_key_id: str
    secret_access_key: str
    bucket: str = DEFAULT_BUCKET
    prefix: str = DEFAULT_PREFIX
    region: str = _REGION

    def __repr__(self) -> str:
        return (
            f"R2Config(endpoint={self.endpoint!r}, bucket={self.bucket!r}, "
            f"prefix={self.prefix!r}, region={self.region!r})"
        )


def _parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_r2_config(
    *,
    env_file: Path | None = None,
    bucket: str = DEFAULT_BUCKET,
    prefix: str = DEFAULT_PREFIX,
) -> R2Config:
    """Load R2 credentials from environment variables, falling back to ``env_file`` if provided."""
    file_env = _parse_dotenv(env_file) if env_file is not None else {}

    def get(name: str) -> str:
        value = os.environ.get(name) or file_env.get(name, "")
        if not value:
            raise RuntimeError(f"missing required R2 credential {name!r}; set it in the environment or pass --env-file")
        return value

    return R2Config(
        endpoint=get("AWS_ENDPOINT_URL_S3").rstrip("/"),
        access_key_id=get("AWS_ACCESS_KEY_ID"),
        secret_access_key=get("AWS_SECRET_ACCESS_KEY"),
        bucket=bucket,
        prefix=prefix.strip("/"),
    )


def try_load_r2_config(
    *,
    env_file: Path | None = None,
    bucket: str = DEFAULT_BUCKET,
    prefix: str = DEFAULT_PREFIX,
) -> R2Config | None:
    """Return an ``R2Config`` if credentials are available, otherwise ``None``."""
    try:
        return load_r2_config(env_file=env_file, bucket=bucket, prefix=prefix)
    except RuntimeError:
        return None


def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_headers(
    cfg: R2Config,
    method: str,
    canonical_uri: str,
    *,
    query: dict[str, str] | None = None,
    payload_sha256: str = _EMPTY_SHA256,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    now = datetime.datetime.now(datetime.UTC)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    host = urllib.parse.urlparse(cfg.endpoint).netloc

    params = query or {}
    canonical_qs = "&".join(
        f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(v, safe='-_.~')}" for k, v in sorted(params.items())
    )

    headers_to_sign: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_sha256,
        "x-amz-date": amz_date,
    }
    if extra_headers:
        for k, v in extra_headers.items():
            headers_to_sign[k.lower()] = v.strip()

    sorted_keys = sorted(headers_to_sign)
    canonical_headers = "".join(f"{k}:{headers_to_sign[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)
    canonical_request = "\n".join(
        (method, canonical_uri, canonical_qs, canonical_headers, signed_headers, payload_sha256)
    )

    scope = f"{date_stamp}/{cfg.region}/{_SERVICE}/aws4_request"
    string_to_sign = "\n".join(
        (
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        )
    )
    k_date = _sign(f"AWS4{cfg.secret_access_key}".encode(), date_stamp)
    k_region = _sign(k_date, cfg.region)
    k_service = _sign(k_region, _SERVICE)
    k_signing = _sign(k_service, "aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    auth = (
        f"AWS4-HMAC-SHA256 Credential={cfg.access_key_id}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    req_headers = {k: v for k, v in headers_to_sign.items() if k != "host"}
    req_headers["Authorization"] = auth
    url = f"{cfg.endpoint}{canonical_uri}" + (f"?{canonical_qs}" if canonical_qs else "")
    return url, req_headers


def _full_key(cfg: R2Config, rel_key: str) -> str:
    clean = rel_key.lstrip("/")
    return f"{cfg.prefix}/{clean}" if cfg.prefix else clean


def _object_uri(cfg: R2Config, rel_key: str) -> str:
    quoted = urllib.parse.quote(_full_key(cfg, rel_key), safe="/-_.~")
    return f"/{cfg.bucket}/{quoted}"


def r2_put_file(
    cfg: R2Config,
    rel_key: str,
    local_path: Path,
    *,
    content_type: str | None = None,
    client: httpx.Client | None = None,
) -> str:
    """Upload ``local_path`` to ``{bucket}/{prefix}/{rel_key}`` and return its SHA-256 hex digest."""
    data = local_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    ctype = content_type or mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
    if local_path.suffix == ".bcif":
        ctype = "application/octet-stream"
    elif local_path.suffix == ".a3m":
        ctype = "text/plain; charset=utf-8"
    elif local_path.suffix == ".json":
        ctype = "application/json"

    url, headers = _sigv4_headers(
        cfg,
        "PUT",
        _object_uri(cfg, rel_key),
        payload_sha256=digest,
        extra_headers={"content-type": ctype},
    )
    owned = client is None
    http = client or httpx.Client(timeout=120.0)
    try:
        resp = http.put(url, content=data, headers=headers)
        resp.raise_for_status()
    finally:
        if owned:
            http.close()
    return digest


def r2_get_bytes(cfg: R2Config, rel_key: str, *, client: httpx.Client | None = None) -> bytes:
    """Download ``{bucket}/{prefix}/{rel_key}`` via SigV4."""
    url, headers = _sigv4_headers(cfg, "GET", _object_uri(cfg, rel_key))
    owned = client is None
    http = client or httpx.Client(timeout=120.0)
    try:
        resp = http.get(url, headers=headers)
        resp.raise_for_status()
        return resp.content
    finally:
        if owned:
            http.close()


def r2_list_keys(cfg: R2Config, subprefix: str = "", *, client: httpx.Client | None = None) -> list[str]:
    """List keys under ``{prefix}/{subprefix}`` (returned relative to ``cfg.prefix``)."""
    prefix = _full_key(cfg, subprefix)
    if subprefix.endswith("/") and not prefix.endswith("/"):
        prefix += "/"
    elif not subprefix and cfg.prefix:
        prefix = f"{cfg.prefix}/"

    owned = client is None
    http = client or httpx.Client(timeout=60.0)
    keys: list[str] = []
    token: str | None = None
    strip_prefix = f"{cfg.prefix}/" if cfg.prefix else ""
    try:
        while True:
            params: dict[str, str] = {"list-type": "2", "prefix": prefix}
            if token is not None:
                params["continuation-token"] = token
            url, headers = _sigv4_headers(cfg, "GET", f"/{cfg.bucket}", query=params)
            resp = http.get(url, headers=headers)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            ns = {"s3": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
            key_path = "s3:Contents/s3:Key" if ns else "Contents/Key"
            for el in root.findall(key_path, ns):
                if el.text:
                    keys.append(el.text.removeprefix(strip_prefix))
            trunc_el = root.find("s3:IsTruncated" if ns else "IsTruncated", ns)
            if trunc_el is None or (trunc_el.text or "").lower() != "true":
                break
            next_el = root.find("s3:NextContinuationToken" if ns else "NextContinuationToken", ns)
            token = next_el.text if next_el is not None else None
            if not token:
                break
    finally:
        if owned:
            http.close()
    return keys


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download_bundle_file(
    rel_key: str,
    dest: Path,
    *,
    base_url: str = DEFAULT_PUBLIC_URL,
    r2_cfg: R2Config | None = None,
    expected_sha256: str | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Fetch ``rel_key`` from public HTTPS (or R2 SigV4 fallback), verify SHA-256, and move into ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    owned = client is None
    http = client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        data: bytes | None = None
        if base_url:
            url = f"{base_url.rstrip('/')}/{rel_key.lstrip('/')}"
            try:
                resp = http.get(url)
                resp.raise_for_status()
                data = resp.content
            except httpx.HTTPError:
                if r2_cfg is None:
                    raise
        if data is None:
            if r2_cfg is None:
                raise RuntimeError(f"cannot fetch {rel_key!r}: no base_url or r2_cfg supplied")
            data = r2_get_bytes(r2_cfg, rel_key, client=http)
    finally:
        if owned:
            http.close()

    actual = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {rel_key}: expected {expected_sha256}, got {actual}")

    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp_dir:
        tmp = Path(tmp_dir) / dest.name
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest
