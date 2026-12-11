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
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx

DEFAULT_BUCKET, DEFAULT_PREFIX = "mu-fold", "v1/accuracy"
DEFAULT_PUBLIC_URL = "https://mufold.revanta.bio/v1/accuracy"
DEFAULT_BENCHMARKS_PREFIX, DEFAULT_BENCHMARKS_URL = "v1/benchmarks", "https://mufold.revanta.bio/v1/benchmarks"
_REGION, _SERVICE, _EMPTY_SHA256 = "auto", "s3", hashlib.sha256(b"").hexdigest()
_CTYPES = {
    ".parquet": "application/vnd.apache.parquet", ".bcif": "application/octet-stream",
    ".a3m": "text/plain; charset=utf-8", ".json": "application/json",
}


@dataclass(frozen=True, slots=True)
class R2Config:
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


@contextmanager
def _http_client(
    client: httpx.Client | None, *, timeout: float = 120.0, follow_redirects: bool = False
) -> Generator[httpx.Client]:
    if client is not None:
        yield client
    else:
        with httpx.Client(timeout=timeout, follow_redirects=follow_redirects) as http:
            yield http


def _parse_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    return {
        k.strip(): v.strip().strip('"').strip("'")
        for raw in path.read_text(encoding="utf-8").splitlines()
        if (ln := raw.strip()) and not ln.startswith("#") and "=" in ln
        for k, v in (ln.split("=", 1),)
    }


def load_r2_config(
    *, env_file: Path | None = None, bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX
) -> R2Config:
    fenv = _parse_dotenv(env_file) if env_file is not None else {}

    def get(name: str) -> str:
        if val := os.environ.get(name) or fenv.get(name, ""):
            return val
        raise RuntimeError(f"missing required R2 credential {name!r}; set it in the environment or pass --env-file")

    return R2Config(
        endpoint=get("AWS_ENDPOINT_URL_S3").rstrip("/"), access_key_id=get("AWS_ACCESS_KEY_ID"),
        secret_access_key=get("AWS_SECRET_ACCESS_KEY"), bucket=bucket, prefix=prefix.strip("/"),
    )


def try_load_r2_config(
    *, env_file: Path | None = None, bucket: str = DEFAULT_BUCKET, prefix: str = DEFAULT_PREFIX
) -> R2Config | None:
    try:
        return load_r2_config(env_file=env_file, bucket=bucket, prefix=prefix)
    except RuntimeError:
        return None


def _sigv4_headers(
    cfg: R2Config, method: str, uri: str, *, query: dict[str, str] | None = None,
    payload_sha256: str = _EMPTY_SHA256, extra_headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    now = datetime.datetime.now(datetime.UTC)
    amz_date, stamp = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    q = urllib.parse.quote
    qs = "&".join(f"{q(k, safe='-_.~')}={q(v, safe='-_.~')}" for k, v in sorted((query or {}).items()))
    hdrs = {
        "host": urllib.parse.urlparse(cfg.endpoint).netloc,
        "x-amz-content-sha256": payload_sha256, "x-amz-date": amz_date,
        **{k.lower(): v.strip() for k, v in (extra_headers or {}).items()},
    }
    keys = sorted(hdrs)
    signed = ";".join(keys)
    canon = "\n".join((method, uri, qs, "".join(f"{k}:{hdrs[k]}\n" for k in keys), signed, payload_sha256))
    scope = f"{stamp}/{cfg.region}/{_SERVICE}/aws4_request"
    sts = f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{hashlib.sha256(canon.encode()).hexdigest()}"
    k = f"AWS4{cfg.secret_access_key}".encode()
    for part in (stamp, cfg.region, _SERVICE, "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    auth = f"AWS4-HMAC-SHA256 Credential={cfg.access_key_id}/{scope}, SignedHeaders={signed}, Signature={sig}"
    req = {hk: hv for hk, hv in hdrs.items() if hk != "host"} | {"Authorization": auth}
    return f"{cfg.endpoint}{uri}" + (f"?{qs}" if qs else ""), req


def _full_key(cfg: R2Config, rel_key: str) -> str:
    clean = rel_key.lstrip("/")
    return f"{cfg.prefix}/{clean}" if cfg.prefix else clean


def _object_uri(cfg: R2Config, rel_key: str) -> str:
    return f"/{cfg.bucket}/{urllib.parse.quote(_full_key(cfg, rel_key), safe='/-_.~')}"


def _guess_content_type(name: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    return _CTYPES.get(Path(name).suffix.lower()) or mimetypes.guess_type(name)[0] or "application/octet-stream"


def r2_put_bytes(
    cfg: R2Config, rel_key: str, data: bytes, *, content_type: str | None = None, client: httpx.Client | None = None
) -> None:
    url, headers = _sigv4_headers(
        cfg, "PUT", _object_uri(cfg, rel_key),
        payload_sha256=hashlib.sha256(data).hexdigest(),
        extra_headers={"content-type": _guess_content_type(rel_key, content_type)},
    )
    with _http_client(client) as http:
        http.put(url, content=data, headers=headers).raise_for_status()


def r2_put_file(
    cfg: R2Config, rel_key: str, local_path: Path, *,
    content_type: str | None = None, client: httpx.Client | None = None,
) -> None:
    ctype = _guess_content_type(local_path.name, content_type)
    r2_put_bytes(cfg, rel_key, local_path.read_bytes(), content_type=ctype, client=client)


def _r2_get(cfg: R2Config, rel_key: str, *, allow_404: bool, client: httpx.Client | None) -> bytes | None:
    url, headers = _sigv4_headers(cfg, "GET", _object_uri(cfg, rel_key))
    with _http_client(client) as http:
        resp = http.get(url, headers=headers)
        if allow_404 and resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.content


def r2_get_bytes(cfg: R2Config, rel_key: str, *, client: httpx.Client | None = None) -> bytes:
    data = _r2_get(cfg, rel_key, allow_404=False, client=client)
    assert data is not None
    return data


def r2_get_bytes_optional(cfg: R2Config, rel_key: str, *, client: httpx.Client | None = None) -> bytes | None:
    return _r2_get(cfg, rel_key, allow_404=True, client=client)


def r2_list_keys(cfg: R2Config, subprefix: str = "", *, client: httpx.Client | None = None) -> list[str]:
    prefix = _full_key(cfg, subprefix)
    if (subprefix.endswith("/") and not prefix.endswith("/")) or (not subprefix and cfg.prefix):
        prefix = f"{prefix.rstrip('/')}/"
    strip, keys, token = (f"{cfg.prefix}/" if cfg.prefix else ""), [], None
    with _http_client(client, timeout=60.0) as http:
        while True:
            params = {"list-type": "2", "prefix": prefix} | ({"continuation-token": token} if token else {})
            url, headers = _sigv4_headers(cfg, "GET", f"/{cfg.bucket}", query=params)
            resp = http.get(url, headers=headers)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            ns = f"{{{root.tag.split('}')[0].strip('{')}}}" if "}" in root.tag else ""
            keys.extend(el.text.removeprefix(strip) for el in root.findall(f"{ns}Contents/{ns}Key") if el.text)
            trunc, nxt = root.find(f"{ns}IsTruncated"), root.find(f"{ns}NextContinuationToken")
            token = nxt.text if nxt is not None else None
            if trunc is None or (trunc.text or "").lower() != "true" or not token:
                break
    return keys


def download_bundle_file(
    rel_key: str, dest: Path, *, base_url: str = DEFAULT_PUBLIC_URL,
    r2_cfg: R2Config | None = None, client: httpx.Client | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _http_client(client, follow_redirects=True) as http:
        data: bytes | None = None
        if base_url:
            try:
                resp = http.get(f"{base_url.rstrip('/')}/{rel_key.lstrip('/')}")
                resp.raise_for_status()
                data = resp.content
            except httpx.HTTPError:
                if r2_cfg is None:
                    raise
        if data is None:
            if r2_cfg is None:
                raise RuntimeError(f"cannot fetch {rel_key!r}: no base_url or r2_cfg supplied")
            data = r2_get_bytes(r2_cfg, rel_key, client=http)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp_dir:
        tmp = Path(tmp_dir) / dest.name
        tmp.write_bytes(data)
        tmp.replace(dest)
    return dest
