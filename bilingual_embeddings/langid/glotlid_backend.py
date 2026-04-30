"""GlotLID-compatible backend loaded from local files or Hugging Face cache."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


class GlotLIDFastText:
    """Small compatibility wrapper for the GlotLID FastText model.

    The upstream GlotLID project is repository/Hugging Face based rather than
    a normal PyPI dependency. This wrapper keeps ``LanguageIdentifier`` usable
    when the external ``glotlid`` Python package is not installed.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        repo_id: str = "cis-lmu/glotlid",
        filename: str = "model.bin",
        cache_dir: Optional[str] = None,
    ):
        try:
            import fasttext
        except ImportError as exc:
            raise ImportError(
                "GlotLID fallback requires fasttext. Install the langid extra "
                "or run: pip install fasttext-wheel"
            ) from exc

        resolved_path = self._resolve_model_path(
            model_path=model_path,
            repo_id=repo_id,
            filename=filename,
            cache_dir=cache_dir,
        )
        self.model = fasttext.load_model(str(resolved_path))

    @staticmethod
    def _resolve_model_path(
        model_path: Optional[str],
        repo_id: str,
        filename: str,
        cache_dir: Optional[str],
    ) -> Path:
        if model_path:
            path = Path(model_path).expanduser()
            if path.exists():
                return path
            raise FileNotFoundError(f"GlotLID model not found: {path}")

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "GlotLID fallback needs huggingface_hub to fetch/cache the model. "
                "Install the langid extra or pass --model-path explicitly."
            ) from exc

        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=cache_dir,
            )
        )

    def predict(self, text: str):
        labels, scores = self.model.predict(text.replace("\n", " "), k=1)
        label = labels[0].replace("__label__", "") if labels else "unk"
        score = float(scores[0]) if scores else 0.0
        return {"label": label, "score": score}
