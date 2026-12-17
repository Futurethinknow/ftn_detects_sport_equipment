"""S3 helpers: downloadsport equipment source images, upload generated assets.

Source keys are normalised from full URLs, ``s3://`` URIs, the local
backup prefix and plain keys. Uploads go under ``cfg.s3_output_prefix`` in the
output bucket.
"""

from __future__ import annotations

import io
import logging
import mimetypes
import os
import urllib.parse
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

from .config import SportEquipmentConfig

logger = logging.getLogger(__name__)

_client = None

_S3_URL_PREFIXES = ("https://s3.amazonaws.com/", "http://s3.amazonaws.com/", "https://s3.", "http://s3.")
_LOCAL_S3_BACKUP_PREFIX = "/home/levent/s3backup/"

# Errors that mean the file itself is bad and will never load.
PERMANENT_IMAGE_ERROR_MARKERS = (
    "cannot identify image file",
    "image file is truncated",
    "truncated file read",
    "marker missing",
    "broken data stream",
    "nosuchkey",
    "not found",
    "404",
)


def get_client(cfg: SportEquipmentConfig):
    global _client
    if _client is None:
        import boto3
        from botocore.config import Config as BotoConfig

        kwargs = {
            "region_name": cfg.aws_region,
            "config": BotoConfig(
                connect_timeout=10,
                read_timeout=60,
                max_pool_connections=int(os.getenv("SPORT_EQUIPMENT_S3_MAX_POOL", "16")),
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        }
        if cfg.aws_access_key_id:
            kwargs["aws_access_key_id"] = cfg.aws_access_key_id
            kwargs["aws_secret_access_key"] = cfg.aws_secret_access_key
        _client = boto3.client("s3", **kwargs)
    return _client


def normalize_source_key(image_path: str, bucket: str) -> str:
    """Normalise a source ``save_image`` value into an S3 object key."""
    key = urllib.parse.unquote(str(image_path or "").strip())

    if key.startswith(_LOCAL_S3_BACKUP_PREFIX):
        key = key[len(_LOCAL_S3_BACKUP_PREFIX):]

    if key.startswith("s3://"):
        parsed = urllib.parse.urlparse(key)
        if parsed.netloc == bucket:
            key = parsed.path.lstrip("/")
    elif any(key.startswith(prefix) for prefix in _S3_URL_PREFIXES):
        parsed = urllib.parse.urlparse(key)
        path_parts = parsed.path.lstrip("/").split("/", 1)
        if len(path_parts) == 2 and path_parts[0] == bucket:
            key = path_parts[1]
        else:
            key = parsed.path.lstrip("/")
        key = key.split("?", 1)[0]

    if key.startswith("./"):
        key = key[2:]

    return key


def is_permanent_image_error(error: BaseException) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in PERMANENT_IMAGE_ERROR_MARKERS)


def download_source_image(cfg: SportEquipmentConfig, save_image: str, destination: Path) -> Path:
    """Download onesport equipment image to ``destination`` (extension taken from the key).

    Raises ``ValueError`` for corrupt files and ``botocore`` errors for missing keys.
    """
    key = normalize_source_key(save_image, cfg.s3_source_bucket)
    response = get_client(cfg).get_object(Bucket=cfg.s3_source_bucket, Key=key)
    data = response["Body"].read()

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise ValueError(f"cannot identify image file ({key}): {error}") from error

    suffix = Path(key).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".avif"}:
        suffix = ".jpg"
    destination = destination.with_suffix(suffix)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return destination


def upload_file(cfg: SportEquipmentConfig, local_path, s3_key: str) -> Optional[str]:
    """Upload ``local_path`` to the output bucket; returns the key or None when the file is missing."""
    local_path = Path(str(local_path))
    if not local_path.is_file():
        return None
    content_type = mimetypes.guess_type(local_path.name)[0] or "application/octet-stream"
    get_client(cfg).upload_file(
        str(local_path),
        cfg.s3_output_bucket,
        s3_key,
        ExtraArgs={"ContentType": content_type},
    )
    return s3_key


def asset_key(cfg: SportEquipmentConfig, image_id: int, filename: str, subfolder: str = "") -> str:
    parts = [cfg.s3_output_prefix.strip("/"), str(image_id)]
    if subfolder:
        parts.append(subfolder)
    parts.append(filename)
    return "/".join(parts)
