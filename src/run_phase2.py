"""Phase 2 dual-rail ternary parity and 1450 B CRC32 frame benchmark (zero floats)."""

from __future__ import annotations

import json
import struct
from typing import Dict, List, Sequence, Tuple

U64_MASK = (1 << 64) - 1
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1
Q16_ONE = 65_536
MTU_LIMIT = 1450
FRAME_MAGIC = b"SWB1"
FRAME_HEADER = struct.Struct("<4sHHII")
RECORD_HEADER = struct.Struct("<H")


def crc32_ieee(data: bytes) -> int:
    """Tableless bitwise IEEE 802.3 CRC32 matching crates/ternary_oracle."""
    crc = 0xFFFF_FFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            mask = -(crc & 1) & 0xFFFF_FFFF
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask)
    return (~crc) & 0xFFFF_FFFF


def saturating_mul_q16(a: int, b: int) -> int:
    shifted = (a * b) >> 16
    if shifted > I32_MAX:
        return I32_MAX
    if shifted < I32_MIN:
        return I32_MIN
    return shifted


def contract_real_popcnt(
    r_pos_a: int,
    r_neg_a: int,
    i_pos_a: int,
    i_neg_a: int,
    r_pos_b: int,
    r_neg_b: int,
    i_pos_b: int,
    i_neg_b: int,
) -> int:
    fault_a = (r_pos_a & r_neg_a) | (i_pos_a & i_neg_a)
    fault_b = (r_pos_b & r_neg_b) | (i_pos_b & i_neg_b)
    if fault_a or fault_b:
        raise ValueError("Invalid dual-rail bit-plane state")
    rr_pos = (r_pos_a & r_pos_b).bit_count() + (r_neg_a & r_neg_b).bit_count()
    rr_neg = (r_pos_a & r_neg_b).bit_count() + (r_neg_a & r_pos_b).bit_count()
    ii_pos = (i_pos_a & i_pos_b).bit_count() + (i_neg_a & i_neg_b).bit_count()
    ii_neg = (i_pos_a & i_neg_b).bit_count() + (i_neg_a & i_pos_b).bit_count()
    return (rr_pos - rr_neg) - (ii_pos - ii_neg)


def run_oracle_parity() -> Dict[str, object]:
    seed = 0x1234_5678_9ABC_DEF0
    vals = (-1, 0, 1)
    for idx in range(64):
        r_pa = r_na = i_pa = i_na = 0
        r_pb = r_nb = i_pb = i_nb = 0
        expected = 0
        for lane in range(64):
            seed = (seed * 6_364_136_223_846_793_005 + 1) & U64_MASK
            ar = vals[(seed >> 10) % 3]
            ai = vals[(seed >> 14) % 3]
            br = vals[(seed >> 18) % 3]
            bi = vals[(seed >> 22) % 3]
            bit = 1 << lane
            if ar > 0:
                r_pa |= bit
            elif ar < 0:
                r_na |= bit
            if ai > 0:
                i_pa |= bit
            elif ai < 0:
                i_na |= bit
            if br > 0:
                r_pb |= bit
            elif br < 0:
                r_nb |= bit
            if bi > 0:
                i_pb |= bit
            elif bi < 0:
                i_nb |= bit
            expected += ar * br - ai * bi
        got = contract_real_popcnt(r_pa, r_na, i_pa, i_na, r_pb, r_nb, i_pb, i_nb)
        if got != expected:
            raise AssertionError(f"Seed {idx} mismatch: {got} != {expected}")

    assert saturating_mul_q16(Q16_ONE, Q16_ONE) == Q16_ONE
    assert saturating_mul_q16(I32_MAX, Q16_ONE * 4) == I32_MAX
    assert saturating_mul_q16(I32_MIN, Q16_ONE * 4) == I32_MIN
    assert crc32_ieee(b"123456789") == 0xCBF4_3926
    return {"seeds_checked": 64, "crc32_vector_ok": True, "q16_saturation_ok": True}


def pack_frames(records: Sequence[bytes], mtu: int = MTU_LIMIT) -> List[bytes]:
    frames: List[bytes] = []
    chunk: List[bytes] = []
    chunk_bytes = FRAME_HEADER.size

    def flush() -> None:
        nonlocal chunk, chunk_bytes
        if not chunk:
            return
        payload = b"".join(RECORD_HEADER.pack(len(r)) + r for r in chunk)
        digest = crc32_ieee(payload)
        header = FRAME_HEADER.pack(FRAME_MAGIC, len(chunk), len(payload), digest, 0)
        frames.append(header + payload)
        chunk = []
        chunk_bytes = FRAME_HEADER.size

    for rec in records:
        framed_len = RECORD_HEADER.size + len(rec)
        if FRAME_HEADER.size + framed_len > mtu:
            raise ValueError("Single record exceeds MTU ceiling")
        if chunk and chunk_bytes + framed_len > mtu:
            flush()
        chunk.append(rec)
        chunk_bytes += framed_len

    flush()
    return frames


def scan_frame_header(frame: bytes) -> Tuple[int, int, int]:
    magic, count, payload_len, digest, _reserved = FRAME_HEADER.unpack_from(frame, 0)
    if magic != FRAME_MAGIC:
        raise ValueError("Bad frame magic")
    if FRAME_HEADER.size + payload_len != len(frame):
        raise ValueError("Frame length mismatch")
    return count, payload_len, digest


def run_frame_benchmark() -> Dict[str, object]:
    records = [
        (
            f'{{"id":"n{i:04d}","axis":{i % 9},"ring":{i % 5},'
            f'"gate":"OK","hz":{256 + (i % 5) * 64},"seed":{i * 2654435761 & 0xFFFF}}}'
        ).encode("ascii")
        for i in range(1000)
    ]
    frames = pack_frames(records, mtu=MTU_LIMIT)
    max_frame = max(len(f) for f in frames)
    payload_total = sum(len(r) for r in records)
    wire_total = sum(len(f) for f in frames)
    eff_milli = (payload_total * 1000) // wire_total

    header_records = 0
    for frame in frames:
        cnt, plen, digest = scan_frame_header(frame)
        header_records += cnt
        assert crc32_ieee(frame[FRAME_HEADER.size : FRAME_HEADER.size + plen]) == digest

    tampered = bytearray(frames[0])
    tampered[-1] ^= 0x01
    _, t_plen, t_digest = scan_frame_header(bytes(tampered))
    tamper_rejected = crc32_ieee(bytes(tampered[FRAME_HEADER.size : FRAME_HEADER.size + t_plen])) != t_digest

    assert max_frame <= MTU_LIMIT
    assert header_records == 1000
    assert eff_milli >= 900
    assert tamper_rejected

    return {
        "records": header_records,
        "frames": len(frames),
        "max_frame_bytes": max_frame,
        "wire_efficiency_milli": eff_milli,
        "tamper_rejected": tamper_rejected,
    }


def main() -> None:
    report = {
        "oracle_parity": run_oracle_parity(),
        "frame_benchmark": run_frame_benchmark(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
