from __future__ import annotations

import json
import math
import re
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*?</(?:think|thinking)\s*>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_FENCE_BLOCK_RE = re.compile(r"(`{3,})(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n\s*\1", re.DOTALL)
_DATA_URI_RE = re.compile(r"^data:image/[^;]+;base64,", re.IGNORECASE)


def strip_think_tags(text: str) -> str:
    """Remove <think>/<thinking> reasoning blocks, including truncated unclosed tags."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def strip_markdown_fences(text: str) -> str:
    """Extract content from a fenced block when present, otherwise return trimmed text."""
    stripped = text.strip()
    if not stripped:
        return ""

    # Prefer extracting the first fenced block if it contains plausible JSON or wraps the whole reply
    matches = list(_FENCE_BLOCK_RE.finditer(stripped))
    if matches:
        for match in matches:
            inner = match.group(2).strip()
            if inner.startswith(("{", "[")):
                return inner
        return matches[0].group(2).strip()

    # Fallback: handle single-line fence like ```json {"a": 1} ```
    if stripped.startswith("```") and stripped.endswith("```") and len(stripped) >= 6:
        inner = stripped[3:-3].strip()
        if inner.lower().startswith("json"):
            rest = inner[4:].lstrip()
            if rest.startswith(("{", "[")):
                return rest
        return inner

    return stripped


def _extract_balanced_json(text: str) -> str | None:
    """Find the first syntactically balanced {...} or [...] substring respecting strings/escapes."""
    start = -1
    open_ch = ""
    close_ch = ""
    for idx, ch in enumerate(text):
        if ch in ("{", "["):
            start = idx
            open_ch = ch
            close_ch = "}" if ch == "{" else "]"
            break
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_json_text(text: str, *, strip_think: bool = True) -> str:
    """Clean model output down to the most likely JSON payload string."""
    cleaned = strip_think_tags(text) if strip_think else text.strip()
    cleaned = strip_markdown_fences(cleaned)
    if not cleaned:
        return ""

    if cleaned.startswith(("{", "[")):
        try:
            json.loads(cleaned)
            return cleaned
        except json.JSONDecodeError:
            balanced = _extract_balanced_json(cleaned)
            return balanced if balanced is not None else cleaned

    balanced = _extract_balanced_json(cleaned)
    return balanced if balanced is not None else cleaned


def estimate_tokens(text: str) -> int:
    """Conservative zero-dependency token estimate (~3.5 chars/token)."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.5)


def has_vision_content(messages: list[dict[str, Any]]) -> bool:
    """Return True if any message contains an image block."""
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            part_type = str(part.get("type", "")).lower()
            if part_type in ("image_url", "input_image", "image"):
                return True
    return False


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    *,
    image_token_estimate: int = 1024,
) -> int:
    """Estimate total prompt tokens across OpenAI-format text or multimodal messages."""
    total = 2  # Assistant reply priming overhead
    for msg in messages:
        total += 4  # Role / framing overhead
        role = msg.get("role")
        if isinstance(role, str):
            total += 1
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    total += estimate_tokens(str(part))
                    continue
                part_type = str(part.get("type", "")).lower()
                if part_type == "text":
                    total += estimate_tokens(str(part.get("text", "")))
                elif part_type in ("image_url", "input_image", "image"):
                    total += image_token_estimate
                else:
                    total += estimate_tokens(json.dumps(part, ensure_ascii=False))
        elif content is not None:
            total += estimate_tokens(str(content))
    return total


def build_prompt_preview(messages: list[dict[str, Any]], *, max_chars: int = 240) -> str:
    """Compact safe preview for optional debug logging (masks base64 image payloads)."""
    snippets: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "?"))
        content = msg.get("content")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type", "")).lower()
                if ptype == "text":
                    parts.append(str(part.get("text", "")))
                elif ptype == "image_url":
                    img = part.get("image_url", {})
                    url = img.get("url", "") if isinstance(img, dict) else str(img)
                    parts.append("[image:data]" if _DATA_URI_RE.match(url) else f"[image:{url[:48]}]")
                else:
                    parts.append(f"[{ptype}]")
            text = " ".join(parts)
        else:
            text = str(content or "")
        compact = " ".join(text.split())
        snippets.append(f"{role}: {compact}")

    joined = " | ".join(snippets)
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 3] + "..."