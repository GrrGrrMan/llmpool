from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

from llmpool.types import PrivacyBlockedError, PrivacyLevel, ProviderConfig, Sensitivity

T = TypeVar("T", bound=BaseModel)

ALLOWED_PRIVACY_BY_SENSITIVITY: dict[Sensitivity, frozenset[PrivacyLevel]] = {
    "public": frozenset({"zdr", "no_train", "trains"}),
    "personal": frozenset({"zdr", "no_train"}),
    "restricted": frozenset({"zdr"}),
}

_HARD_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:sk|nvapi)-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bxox[bpars]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{16,}"),
    re.compile(r"(?i)([?&](?:api[_-]?key|token|access[_-]?token|secret|key|sig)=)[^&\s\"'#]+"),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4_RE = re.compile(
    r"(?<![\d.vV])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)
_CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_SECRET_PLACEHOLDER = "[REDACTED_SECRET]"


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def collect_env_secrets(providers: Mapping[str, ProviderConfig], *, min_len: int = 8) -> tuple[str, ...]:
    """Collect active API key values so llmpool can never accidentally send its own secrets."""
    unique: set[str] = set()
    for provider in providers.values():
        key = (provider.api_key or "").strip()
        if len(key) >= min_len:
            unique.add(key)
    # Longest first avoids partial prefix replacements
    return tuple(sorted(unique, key=len, reverse=True))


@dataclass(slots=True)
class RedactionSession:
    """Reversible per-call placeholder vault for PII (hard secrets are never restored)."""

    _value_to_token: dict[str, str] = field(default_factory=dict)
    _token_to_value: dict[str, str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)
    secrets_redacted: int = 0
    pii_redacted: int = 0

    def _token_for(self, value: str, label: str) -> str:
        existing = self._value_to_token.get(value)
        if existing is not None:
            return existing
        norm_label = re.sub(r"[^A-Z0-9_]", "_", label.upper()).strip("_") or "PII"
        next_idx = self._counters.get(norm_label, 0) + 1
        self._counters[norm_label] = next_idx
        token = f"{{{{{norm_label}_{next_idx}}}}}"
        self._value_to_token[value] = token
        self._token_to_value[token] = value
        self.pii_redacted += 1
        return token

    def scrub_text(
        self,
        text: str,
        *,
        env_secrets: tuple[str, ...] = (),
        custom_terms: Mapping[str, str] | None = None,
        scrub_pii: bool = False,
        block_on_secret: bool = False,
    ) -> str:
        if not text:
            return text

        out = text

        # 1. Exact configured .env secrets (unconditional)
        for secret in env_secrets:
            if secret in out:
                if block_on_secret:
                    raise PrivacyBlockedError("Request blocked: contains an active provider secret from .env")
                self.secrets_redacted += out.count(secret)
                out = out.replace(secret, _SECRET_PLACEHOLDER)

        # 2. Pattern-based hard secrets (unconditional)
        for pattern in _HARD_SECRET_PATTERNS:
            def _sub_secret(match: re.Match[str]) -> str:
                if block_on_secret:
                    raise PrivacyBlockedError("Request blocked: detected a credential/secret pattern in prompt")
                self.secrets_redacted += 1
                if match.lastindex:
                    return f"{match.group(1)}{_SECRET_PLACEHOLDER}"
                return _SECRET_PLACEHOLDER

            out = pattern.sub(_sub_secret, out)

        # 3. Caller-supplied KB dictionary (longest match first, case-insensitive)
        if custom_terms:
            for term in sorted(custom_terms, key=len, reverse=True):
                if not term or len(term) < 2:
                    continue
                label = custom_terms[term]
                term_re = re.compile(re.escape(term), re.IGNORECASE)

                def _sub_term(match: re.Match[str], _lbl: str = label) -> str:
                    return self._token_for(match.group(0), _lbl)

                out = term_re.sub(_sub_term, out)

        # 4. Generic PII patterns (emails, Luhn-valid cards, IPv4s)
        if scrub_pii:
            out = _EMAIL_RE.sub(lambda m: self._token_for(m.group(0), "EMAIL"), out)

            def _sub_card(match: re.Match[str]) -> str:
                raw = match.group(0)
                digits = re.sub(r"\D", "", raw)
                if _luhn_valid(digits):
                    return self._token_for(raw, "CARD")
                return raw

            out = _CARD_CANDIDATE_RE.sub(_sub_card, out)
            out = _IPV4_RE.sub(lambda m: self._token_for(m.group(0), "IP"), out)

        return out

    def scrub_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        env_secrets: tuple[str, ...] = (),
        custom_terms: Mapping[str, str] | None = None,
        scrub_pii: bool = False,
        block_on_secret: bool = False,
    ) -> list[dict[str, Any]]:
        """Return a deep-copied message list with text parts scrubbed (images left intact)."""
        cleaned: list[dict[str, Any]] = []
        for msg in messages:
            new_msg = copy.deepcopy(msg)
            content = new_msg.get("content")
            if isinstance(content, str):
                new_msg["content"] = self.scrub_text(
                    content,
                    env_secrets=env_secrets,
                    custom_terms=custom_terms,
                    scrub_pii=scrub_pii,
                    block_on_secret=block_on_secret,
                )
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and str(part.get("type", "")).lower() == "text":
                        part["text"] = self.scrub_text(
                            str(part.get("text", "")),
                            env_secrets=env_secrets,
                            custom_terms=custom_terms,
                            scrub_pii=scrub_pii,
                            block_on_secret=block_on_secret,
                        )
            cleaned.append(new_msg)
        return cleaned

    def rehydrate_text(self, text: str) -> str:
        """Restore reversible PII tokens locally (hard secrets are never restored)."""
        if not self._token_to_value or not text:
            return text
        out = text
        for token, original in self._token_to_value.items():
            if token in out:
                out = out.replace(token, original)
        return out

    def _rehydrate_obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.rehydrate_text(value)
        if isinstance(value, list):
            return [self._rehydrate_obj(item) for item in value]
        if isinstance(value, dict):
            return {k: self._rehydrate_obj(v) for k, v in value.items()}
        return value

    def rehydrate_model(self, model: T) -> T:
        if not self._token_to_value:
            return model
        data = model.model_dump()
        restored = self._rehydrate_obj(data)
        return type(model).model_validate(restored)