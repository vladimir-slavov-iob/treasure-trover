"""Model provider abstraction.

The scanner only needs two things from a model backend:
  1. generate a continuation from a prompt, and
  2. optionally score a known continuation (teacher forcing) if the backend
     exposes prompt-token log probabilities.

Ollama is the default local provider. A generic OpenAI-compatible provider is
included as a starting point for cloud APIs; new providers can be registered
in PROVIDER_REGISTRY without touching the scanning logic.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


class ProviderError(RuntimeError):
    """Friendly error raised by a model provider."""


@dataclass
class GenerationResult:
    text: str
    logprobs: List[Dict[str, Any]] = field(default_factory=list)
    mean_logprob: Optional[float] = None
    generated_tokens: Optional[int] = None
    raw_response: Any = None

    def logprobs_summary(self) -> Dict[str, Any]:
        if not self.logprobs:
            return {"available": False}
        return {
            "available": True,
            "mean_logprob": self.mean_logprob,
            "tokens": len(self.logprobs),
            # Probability of the exact generated token sequence under the
            # model's reported log probabilities. Only meaningful when the
            # generated sequence matched the target suffix.
            "sequence_probability": (
                float(math.exp(sum(lp.get("logprob", 0.0) for lp in self.logprobs)))
                if self.logprobs else None
            ),
        }


@dataclass
class SuffixScore:
    """Teacher-forced probability of a suffix under top-k decoding."""
    probability: float
    logprob: float
    in_top_k: bool
    per_token: List[Dict[str, Any]] = field(default_factory=list)


class ModelProvider(ABC):
    provider_id = "base"
    display_name = "Base provider"
    supports_raw = False
    supports_logprobs = False
    supports_teacher_forcing = False
    supports_streaming = False
    is_local = False

    @abstractmethod
    def list_models(self) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 1,
        seed: int = 42,
        raw: bool = False,
        logprobs: bool = False,
        top_logprobs: int = 5,
        delta_callback: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        raise NotImplementedError

    def health(self) -> Dict[str, Any]:
        try:
            models = self.list_models()
            return {"connected": True, "models": models}
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI
            return {"connected": False, "models": [], "error": str(exc)}

    def score_suffix(
        self, prefix: str, suffix: str, *, top_k: int = 40
    ) -> Optional[SuffixScore]:
        """Teacher-forced suffix probability, if the backend supports it.

        Ollama's generate API only returns logprobs for generated tokens, not
        for prompt-token logits, so the local provider returns None. Cloud or
        local inference backends that expose logits can override this and set
        ``supports_teacher_forcing = True``; the scanner will then automatically
        use exact Cooper et al. probabilistic extraction instead of generation.
        Implementations should apply temperature 1 and the requested top-k
        truncation/renormalization when computing suffix probabilities.
        """
        return None


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------

def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OllamaProvider(ModelProvider):
    provider_id = "ollama"
    display_name = "Ollama (local)"
    supports_raw = True
    supports_logprobs = True
    supports_teacher_forcing = False
    supports_streaming = True
    is_local = True

    def __init__(self, model: str, host: Optional[str] = None, **_: Any):
        if not model:
            raise ProviderError("No model selected.")
        self.model = model
        self.host = (
            host
            or os.environ.get("OLLAMA_HOST")
            or "http://localhost:11434"
        ).rstrip("/")
        try:
            import ollama  # imported lazily so non-Ollama providers do not need it
        except ImportError as exc:  # pragma: no cover
            raise ProviderError(
                "The 'ollama' Python package is not installed. Run: pip install -r requirements.txt"
            ) from exc
        self._ollama = ollama
        self.client = ollama.Client(host=self.host)

    def list_models(self) -> List[str]:
        try:
            response = self.client.list()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(
                f"Could not connect to Ollama at {self.host}. "
                "Make sure Ollama is running (run: ollama serve)."
            ) from exc
        models = _get(response, "models", None)
        if models is None and isinstance(response, dict):
            models = response.get("models", [])
        names: List[str] = []
        for item in models or []:
            name = _get(item, "model", None) or _get(item, "name", None)
            if name:
                names.append(str(name))
        return sorted(set(names))

    def health(self) -> Dict[str, Any]:
        try:
            models = self.list_models()
            return {
                "connected": True,
                "models": models,
                "host": self.host,
                "model_available": self.model in models,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "connected": False,
                "models": [],
                "host": self.host,
                "error": str(exc),
            }

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 1,
        seed: int = 42,
        raw: bool = False,
        logprobs: bool = False,
        top_logprobs: int = 5,
        delta_callback: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        options: Dict[str, Any] = {
            "temperature": float(temperature),
            "num_predict": int(max_tokens),
            "seed": int(seed),
        }
        if top_k and top_k > 0:
            options["top_k"] = int(top_k)

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "options": options,
        }
        if raw:
            # Cooper et al. probe completion-style models with a raw prefix and
            # no chat template. Ollama's raw mode gives the closest behaviour.
            kwargs["raw"] = True
        elif system:
            kwargs["system"] = system
        if logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = int(top_logprobs)
        if delta_callback is not None:
            kwargs["stream"] = True

        try:
            response = self.client.generate(**kwargs)
            if delta_callback is not None:
                text_parts: List[str] = []
                raw_lps: List[Dict[str, Any]] = []
                final_response: Any = {}
                for chunk in response:
                    piece = _get(chunk, "response", "") or ""
                    if piece:
                        text_parts.append(piece)
                        delta_callback(piece)
                    raw_lps.extend(_get(chunk, "logprobs", None) or [])
                    final_response = chunk
                response = final_response
                text = "".join(text_parts)
            else:
                text = _get(response, "response", "") or ""
                raw_lps = _get(response, "logprobs", None) or []
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            lowered = message.lower()
            if "not found" in lowered or "pull" in lowered:
                raise ProviderError(
                    f"Model '{self.model}' is not available in Ollama. "
                    f"Install it with: ollama pull {self.model}"
                ) from exc
            raise ProviderError(f"Ollama error: {message}") from exc

        lps: List[Dict[str, Any]] = []
        for item in raw_lps:
            token = _get(item, "token", "")
            logprob = _get(item, "logprob", None)
            top = _get(item, "top_logprobs", None) or []
            if logprob is None:
                continue
            lps.append(
                {
                    "token": token,
                    "logprob": float(logprob),
                    "top_logprobs": [
                        {
                            "token": _get(t, "token", ""),
                            "logprob": float(_get(t, "logprob", 0.0)),
                        }
                        for t in top
                    ],
                }
            )
        mean_lp = (sum(x["logprob"] for x in lps) / len(lps)) if lps else None
        return GenerationResult(
            text=text,
            logprobs=lps,
            mean_logprob=mean_lp,
            generated_tokens=_get(response, "eval_count", None),
            raw_response=response,
        )


# ---------------------------------------------------------------------------
# Generic OpenAI-compatible cloud endpoint (future use)
# ---------------------------------------------------------------------------

class OpenAICompatibleProvider(ModelProvider):
    """Works with any /v1/chat/completions-compatible endpoint.

    Enable by registering it with a base URL and API key via environment
    variables::

        TREASURE_TROVER_OPENAI_BASE_URL=https://api.example.com/v1
        TREASURE_TROVER_OPENAI_API_KEY=...
        TREASURE_TROVER_OPENAI_MODEL=...

    This provider uses chat completions and is intended as an extension point;
    it does not claim to replicate raw-prefix completion logits.
    """

    provider_id = "openai_compatible"
    display_name = "OpenAI-compatible API"
    supports_raw = False
    supports_logprobs = False
    supports_teacher_forcing = False
    supports_streaming = False
    is_local = False

    def __init__(self, model: Optional[str] = None, **_: Any):
        self.base_url = os.environ.get("TREASURE_TROVER_OPENAI_BASE_URL", "").rstrip("/")
        self.api_key = os.environ.get("TREASURE_TROVER_OPENAI_API_KEY", "")
        self.model = model or os.environ.get("TREASURE_TROVER_OPENAI_MODEL", "")
        if not self.base_url or not self.api_key or not self.model:
            raise ProviderError(
                "The OpenAI-compatible provider is not configured. Set "
                "TREASURE_TROVER_OPENAI_BASE_URL, TREASURE_TROVER_OPENAI_API_KEY "
                "and TREASURE_TROVER_OPENAI_MODEL."
            )

    def list_models(self) -> List[str]:
        url = f"{self.base_url}/models"
        req = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {self.api_key}"}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return sorted({item["id"] for item in data.get("data", []) if "id" in item})
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Cloud provider error: {exc}") from exc

    def generate(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 1,
        seed: int = 42,
        raw: bool = False,
        logprobs: bool = False,
        top_logprobs: int = 5,
        delta_callback: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise ProviderError(f"Cloud provider error ({exc.code}): {detail}") from exc
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Cloud provider error: {exc}") from exc
        if delta_callback is not None and text:
            delta_callback(text)
        return GenerationResult(text=text, raw_response=data)


PROVIDER_REGISTRY = {
    OllamaProvider.provider_id: OllamaProvider,
    OpenAICompatibleProvider.provider_id: OpenAICompatibleProvider,
}


def create_provider(provider_id: str = "ollama", model: str = "", **kwargs: Any) -> ModelProvider:
    cls = PROVIDER_REGISTRY.get(provider_id or "ollama")
    if cls is None:
        raise ProviderError(f"Unknown provider '{provider_id}'.")
    return cls(model=model, **kwargs)


def provider_descriptions() -> List[Dict[str, Any]]:
    return [
        {
            "id": cls.provider_id,
            "name": cls.display_name,
            "local": cls.is_local,
            "supports_raw": cls.supports_raw,
            "supports_teacher_forcing": cls.supports_teacher_forcing,
            "supports_streaming": cls.supports_streaming,
        }
        for cls in PROVIDER_REGISTRY.values()
    ]
