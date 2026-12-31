from llmpool.sanitize import (
    build_prompt_preview,
    estimate_messages_tokens,
    estimate_tokens,
    extract_json_text,
    has_vision_content,
    strip_think_tags,
)


def test_strip_think_tags_closed_and_unclosed() -> None:
    raw = '<think>step 1\nstep 2</think>\n{"ok": true}'
    assert strip_think_tags(raw) == '{"ok": true}'

    truncated = '<thinking>still reasoning forever {"partial": 1}'
    assert strip_think_tags(truncated) == ""


def test_extract_json_text_handles_fences_and_preamble() -> None:
    raw = '<think>hm</think>\nSure, here is the JSON:\n```json\n{"price": 45, "rank": "2Rx8"}\n```\nHope this helps.'
    assert extract_json_text(raw) == '{"price": 45, "rank": "2Rx8"}'


def test_extract_json_text_handles_balanced_braces_in_strings() -> None:
    raw = 'Result: {"note": "contains {curly} and \\"quotes\\"", "items": [1, 2]} done.'
    assert extract_json_text(raw) == '{"note": "contains {curly} and \\"quotes\\"", "items": [1, 2]}'


def test_estimate_tokens_and_vision_detection() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 35) == 10

    text_msgs = [{"role": "user", "content": "hello world"}]
    assert has_vision_content(text_msgs) is False
    assert estimate_messages_tokens(text_msgs) > 5

    vision_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read the RAM sticker"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ],
        }
    ]
    assert has_vision_content(vision_msgs) is True
    assert estimate_messages_tokens(vision_msgs) >= 1024
    preview = build_prompt_preview(vision_msgs)
    assert "[image:data]" in preview
    assert "AAAA" not in preview