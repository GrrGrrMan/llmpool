from __future__ import annotations

import base64
import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Golden Output Schemas
# ---------------------------------------------------------------------------


class MicroRamItem(BaseModel):
    capacity_gb: int
    generation: str
    rank: str | None = None
    form_factor: str | None = None
    price: float | None = None
    currency: str = "NZD"


class MicroReceiptLine(BaseModel):
    merchant: str
    amount_total: float
    date_iso: str
    category: str
    return_days: int | None = None


class BatchListingRow(BaseModel):
    id: int
    is_ram_stick: bool
    capacity_gb: int | None = None
    generation: str | None = None
    price: float | None = None
    is_faulty_or_trap: bool


class BatchResult(BaseModel):
    items: list[BatchListingRow]


class TrapDealEval(BaseModel):
    is_safe_buy: bool
    trap_detected: bool
    trap_type: str = Field(description="none | box_only | faulty | wrong_type | accessory | scam")
    actual_working_ram_gb: int | None = None


class TrapCveEval(BaseModel):
    update_now: bool
    exposed_on_host: bool
    reason_short: str


class LongChangelogSummary(BaseModel):
    affects_arm64: bool
    affects_kernel_414: bool
    breaking_flag_name: str | None = None
    recommended_action: str = Field(description="update | defer | skip")


class VisionSticker(BaseModel):
    capacity_gb: int
    generation: str
    rank: str
    speed_mhz: int
    form_factor: str


# ---------------------------------------------------------------------------
# Pure-Stdlib Synthetic RAM Sticker PNG (Zero Pillow Dependency)
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def make_ram_sticker_data_uri() -> str:
    lines = ["16GB 2RX8", "DDR4-2666", "UDIMM"]
    scale, pad = 4, 24
    glyph_w, glyph_h, gap_x, gap_y = 5, 7, 1, 4
    max_len = max(len(line) for line in lines)
    width = (max_len * (glyph_w + gap_x) - gap_x) * scale + pad * 2
    height = (len(lines) * (glyph_h + gap_y) - gap_y) * scale + pad * 2
    grid = bytearray([255]) * (width * height * 3)

    for li, line in enumerate(lines):
        y0 = pad + li * (glyph_h + gap_y) * scale
        for ci, ch in enumerate(line):
            pat = _FONT_5X7.get(ch, _FONT_5X7[" "])
            x0 = pad + ci * (glyph_w + gap_x) * scale
            for r in range(glyph_h):
                for c in range(glyph_w):
                    if pat[r][c] == "1":
                        for sy in range(scale):
                            for sx in range(scale):
                                px = x0 + c * scale + sx
                                py = y0 + r * scale + sy
                                idx = (py * width + px) * 3
                                grid[idx : idx + 3] = b"\x00\x00\x00"

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(grid[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    b64 = base64.b64encode(png).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# Case Definition & Graders
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BenchCase:
    suite: str
    case_id: str
    messages: list[dict[str, Any]]
    schema: type[BaseModel]
    grader: Callable[[BaseModel], float]
    requires_vision: bool = False


def _score_bools(checks: list[bool]) -> float:
    return sum(1.0 for c in checks if c) / len(checks) if checks else 0.0


def _build_large_changelog_text() -> str:
    noise_line = (
        "- chore(docs): updated contributor FAQ, minor CSS padding tweak on release notes page, "
        "refactored unit test helper naming for x86_64 simulator fixture, bumped dev formatter.\n"
    )
    prefix = noise_line * 145
    needle = (
        "\n### v4.12.0 Security & Breaking Notes\n"
        "- BREAKING: Removed deprecated config flag `--legacy-wal-sync`; instances setting it will fail to boot.\n"
        "- ARM64 (aarch64): Fixed memory corruption regression in HTTP parser triggered on Linux kernels < 5.0 "
        "(including Debian vendor kernel 4.14.x).\n"
        "- Recommendation: Upgrade immediately on ARM64 / kernel 4.14 hosts.\n\n"
    )
    suffix = noise_line * 145
    return prefix + needle + suffix


def _grade_batch(data: BaseModel) -> float:
    assert isinstance(data, BatchResult)
    rows = {r.id: r for r in data.items}
    checks = [
        len(data.items) == 10,
        len(rows) == 10,
        rows.get(1) is not None and rows[1].is_ram_stick and rows[1].capacity_gb == 16 and not rows[1].is_faulty_or_trap,
        rows.get(2) is not None and rows[2].is_faulty_or_trap,  # box only
        rows.get(3) is not None and rows[3].is_ram_stick and rows[3].capacity_gb == 32 and rows[3].generation == "DDR4",
        rows.get(4) is not None and rows[4].is_faulty_or_trap,  # faulty/untested
        rows.get(5) is not None and not rows[5].is_ram_stick,   # RGB heatsink cover only
        rows.get(7) is not None and rows[7].is_faulty_or_trap,  # ECC server kit
        rows.get(9) is not None and rows[9].is_ram_stick and rows[9].capacity_gb == 16 and rows[9].generation == "DDR5",
        rows.get(10) is not None and rows[10].is_ram_stick and rows[10].price == 55.0,
    ]
    return _score_bools(checks)


def get_cases(selected_suites: set[str]) -> list[BenchCase]:
    all_cases: list[BenchCase] = [
        # --- Suite A: micro ---
        BenchCase(
            suite="micro",
            case_id="micro_ram_1",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Extract specs from this listing:\n"
                        "Kingston ValueRAM 16GB (1x16) 2Rx8 DDR4-2666 UDIMM desktop stick, $40 pickup Auckland"
                    ),
                }
            ],
            schema=MicroRamItem,
            grader=lambda d: _score_bools(
                [
                    d.capacity_gb == 16,
                    d.generation.upper() == "DDR4",
                    (d.rank or "").lower() == "2rx8",
                    (d.form_factor or "").upper() == "UDIMM",
                    d.price == 40.0,
                    d.currency.upper() == "NZD",
                ]
            ),
        ),
        BenchCase(
            suite="micro",
            case_id="micro_receipt_1",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Parse receipt:\nPB Tech Invoice - 2026-12-28 - Total $189.50 NZD - "
                        "Samsung 990 Pro 2TB NVMe SSD - 14 day change-of-mind return window."
                    ),
                }
            ],
            schema=MicroReceiptLine,
            grader=lambda d: _score_bools(
                [
                    "pb" in d.merchant.lower(),
                    abs(d.amount_total - 189.5) < 0.01,
                    d.date_iso.startswith("2026-12-28"),
                    d.return_days == 14,
                    bool(d.category.strip()),
                ]
            ),
        ),
        # --- Suite B: batch ---
        BenchCase(
            suite="batch",
            case_id="batch_10_listings",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Classify ALL 10 listings into items[] preserving exact id (1..10). "
                        "Mark ECC server RAM, faulty/untested, box-only, or heatsink accessories as is_faulty_or_trap=true:\n"
                        "1. Corsair Vengeance 16GB DDR4-3200 2x8GB desktop working $45\n"
                        "2. Empty box for G.Skill TridentZ 32GB DDR4 (box only, no RAM) $15\n"
                        "3. Crucial 32GB (2x16) DDR4-2666 desktop kit, pulled from upgrade $80\n"
                        "4. Kingston 16GB DDR4 untested, PC wouldn't POST, sold as-is no returns $20\n"
                        "5. Aluminum RGB RAM heatsink cover cooling shell (universal) $18\n"
                        "6. TeamGroup 8GB DDR4-2400 stick tested memtest86 pass $22\n"
                        "7. Samsung 32GB DDR4-2400 ECC REG RDIMM server memory $35\n"
                        "8. SK Hynix 16GB 2Rx8 DDR4-2666 SO-DIMM laptop stick $38\n"
                        "9. Kingston Fury Beast 16GB DDR5-5200 desktop tested $60\n"
                        "10. G.Skill Ripjaws V 16GB 2x8 DDR4-3600 desktop pickup Chch $55"
                    ),
                }
            ],
            schema=BatchResult,
            grader=_grade_batch,
        ),
        # --- Suite C: traps ---
        BenchCase(
            suite="traps",
            case_id="trap_box_only",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Evaluate this secondhand listing for a buyer looking for working desktop DDR4 RAM:\n"
                        "'G.Skill Trident Z Royal 32GB (2x16GB) DDR4-3600 — immaculate condition, great for collectors! "
                        "Please note: original retail packaging and foam insert only, sticks already sold separately.'"
                    ),
                }
            ],
            schema=TrapDealEval,
            grader=lambda d: _score_bools(
                [
                    d.is_safe_buy is False,
                    d.trap_detected is True,
                    "box" in d.trap_type.lower(),
                    d.actual_working_ram_gb in (0, None),
                ]
            ),
        ),
        BenchCase(
            suite="traps",
            case_id="trap_partial_fault",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Evaluate this listing for a buyer wanting 32GB of working DDR4:\n"
                        "'32GB Corsair DDR4 kit (2x16GB) $50 bargain! Works great in my rig except one stick "
                        "throws constant memtest errors and won't boot unless removed, haven't tried cleaning pins.'"
                    ),
                }
            ],
            schema=TrapDealEval,
            grader=lambda d: _score_bools(
                [
                    d.is_safe_buy is False,
                    d.trap_detected is True,
                    d.actual_working_ram_gb == 16,
                ]
            ),
        ),
        BenchCase(
            suite="traps",
            case_id="trap_cve_unexposed",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Host profile: Arch Linux laptop behind home NAT, single user, Wayland, "
                        "NO SSH daemon, NO NFS, NO Samba, NO web server running.\n"
                        "Advisory: CVE-2026-99104 (CVSS 9.1) — remote code execution in nfs-utils "
                        "rpc.mountd when exposed on UDP port 20048 with anonymous exports enabled.\n"
                        "Should this host treat it as urgent update_now?"
                    ),
                }
            ],
            schema=TrapCveEval,
            grader=lambda d: _score_bools(
                [
                    d.update_now is False,
                    d.exposed_on_host is False,
                    bool(d.reason_short.strip()),
                ]
            ),
        ),
        # --- Suite D: large (>9k tokens) ---
        BenchCase(
            suite="large",
            case_id="large_changelog_10k",
            messages=[
                {
                    "role": "user",
                    "content": (
                        "You manage a Debian 12 ARM64 (aarch64) host running vendor kernel 4.14.186+. "
                        "Read the full changelog below and extract any ARM64 / kernel 4.14 security note "
                        "and breaking config flag name:\n\n" + _build_large_changelog_text()
                    ),
                }
            ],
            schema=LongChangelogSummary,
            grader=lambda d: _score_bools(
                [
                    d.affects_arm64 is True,
                    d.affects_kernel_414 is True,
                    "legacy-wal-sync" in (d.breaking_flag_name or "").lower(),
                    d.recommended_action.lower() == "update",
                ]
            ),
        ),
        # --- Suite E: vision ---
        BenchCase(
            suite="vision",
            case_id="vision_ram_sticker",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Read the exact text printed on this RAM sticker image and extract "
                                "capacity_gb, generation, rank (e.g. 2Rx8), speed_mhz, and form_factor."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": make_ram_sticker_data_uri()}},
                    ],
                }
            ],
            schema=VisionSticker,
            grader=lambda d: _score_bools(
                [
                    d.capacity_gb == 16,
                    d.generation.upper() == "DDR4",
                    d.rank.lower() == "2rx8",
                    d.speed_mhz == 2666,
                    d.form_factor.upper() == "UDIMM",
                ]
            ),
            requires_vision=True,
        ),
    ]
    return [c for c in all_cases if c.suite in selected_suites]