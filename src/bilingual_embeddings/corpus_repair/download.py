"""Download pre-trained FastText word vectors from fasttext.cc.

Vectors are cached under ``$BASE_DIR/models/fasttext/`` by default, where
``BASE_DIR`` defaults to ``~/nlp_resources``.
"""

import os
from pathlib import Path
import gzip
import hashlib
import logging
import shutil
import urllib.request

logger = logging.getLogger(__name__)

FASTTEXT_BASE_URL = (
    "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl"
)

def _default_cache_dir() -> Path:
    base_dir = Path(os.environ.get("BASE_DIR", "~/nlp_resources")).expanduser()
    return base_dir / "models" / "fasttext"


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    """Simple text progress reporter for ``urllib.request.urlretrieve``."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded / total_size * 100)
        mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        print(
            f"\r  {mb:.1f} / {total_mb:.1f} MB ({pct:.0f}%)",
            end="", flush=True,
        )
    else:
        mb = downloaded / (1024 * 1024)
        print(f"\r  {mb:.1f} MB downloaded", end="", flush=True)


def download_fasttext_vectors(
    lang_code: str,
    output_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Download ``cc.{lang_code}.300.bin.gz`` and decompress it.

    Args:
        lang_code: ISO 639 language code (e.g. ``'hi'``, ``'bho'``).
        output_dir: Directory to store the ``.bin`` file.  Defaults to
            ``$BASE_DIR/models/fasttext/`` with ``BASE_DIR`` defaulting to
            ``~/nlp_resources``.
        force: Re-download even if the file already exists.

    Returns:
        Path to the uncompressed ``.bin`` file.
    """
    if output_dir is None:
        output_dir = _default_cache_dir()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bin_name = f"cc.{lang_code}.300.bin"
    gz_name = f"{bin_name}.gz"

    bin_path = output_dir / bin_name
    gz_path = output_dir / gz_name

    if bin_path.exists() and not force:
        logger.info("FastText vectors already cached: %s", bin_path)
        return bin_path

    url = f"{FASTTEXT_BASE_URL}/{gz_name}"
    logger.info("Downloading %s ...", url)

    try:
        urllib.request.urlretrieve(url, str(gz_path), reporthook=_progress_hook)
        print()  # newline after progress
    except Exception as e:
        gz_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download {url}: {e}\n"
            "You can download manually and pass --src-emb / --tgt-emb."
        ) from e

    # Decompress
    logger.info("Decompressing %s ...", gz_path)
    with gzip.open(gz_path, 'rb') as f_in, open(bin_path, 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)

    # Remove compressed file to save space
    gz_path.unlink(missing_ok=True)

    logger.info("FastText vectors ready: %s", bin_path)
    return bin_path


def ensure_fasttext_vectors(
    lang_code: str,
    emb_path: str | None = None,
    download: bool = False,
) -> str | None:
    """Return path to FastText vectors, optionally downloading them.

    Args:
        lang_code: Language code.
        emb_path: Explicit path provided by user.  If it exists, it is
            returned directly.
        download: If *True* and vectors are not found, download them.

    Returns:
        Path string, or *None* if vectors are unavailable.
    """
    # User-provided path takes priority
    if emb_path and Path(emb_path).exists():
        return emb_path

    # Check cache
    cached = _default_cache_dir() / f"cc.{lang_code}.300.bin"
    if cached.exists():
        return str(cached)

    if download:
        path = download_fasttext_vectors(lang_code)
        return str(path)

    return None
