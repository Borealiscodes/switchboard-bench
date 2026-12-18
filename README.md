# switchboard-bench

A small, deterministic benchmark comparing field-weighted lexical retrieval (`BM25F` + ordered-bigram proximity + `RRF`) against constrained node/edge routing on small quantized language models.

## Rules

1. **Plain Names Only:** Functions are named for what they compute (`bm25f_score`, `check_edge`, `verify_spans`, `verify_bitplanes`). Display palettes, audio output, and accessibility readouts stay downstream in read-only views (Phase 4).
2. **Zero Binary Media in Git:** Source and small JSONL fixtures only (`< 100 KB` target). No audio, PDFs, images, or compiled binaries in history.
3. **Zero-Float Core (`FP_OPS = 0`):** Integer routing thresholds, saturating `Q16.16` scaling (`1.0 = 65536`), step budgets, and dual-rail bit-plane checks use integer arithmetic only.
4. **Phase Gating:** Phase 2 unlocks only after a Phase 1 router beats `bm25f_prox_rrf` by at least `+5.0` percentage points on combined `P@1` and `UNESTABLISHED` F1.

## Layout

```text
switchboard-bench/
├── README.md
├── .github/workflows/ci.yml
├── data/
│   └── fixtures.jsonl             # Synthetic routing & distractor test cases
├── src/
│   ├── bm25f_rrf.py               # Python stdlib BM25F + bigram proximity + RRF (k=60)
│   ├── abstention_gate.py         # Verbatim span/ID check, step budget & UNESTABLISHED gate
│   ├── run_phase1.py              # Phase 1 falsification runner (stdlib + optional torch)
│   └── run_phase2.py              # Phase 2 wire framing & bit-plane parity runner
├── crates/
│   └── ternary_oracle/
│       ├── Cargo.toml             # Zero external crates
│       └── src/lib.rs             # #![no_std], #![forbid(unsafe_code)], no float arithmetic
└── tests/
    └── test_phase1_stdlib.py      # Offline stdlib unittest suite (0 extra packages)
```

## Phases

- **Phase 1 (Routing & Abstention):** Compare `unigram_bm25`, `bm25f_prox_rrf` (with and without discrete tag weights), and optional constrained `Qwen2.5-0.5B-Instruct` (`BF16`, `INT8`, ternary `PTQ`/`QAT`) on `K = 8` and `K = 32` candidate sets, translation seams, non-commuting rule order conflicts (`[A, B] != 0`), and `|E_out \ E_src| == 0`.
- **Phase 2 (Oracle & Framing):** Dual-rail ternary bit-plane parity (`(r_pos & r_neg) | (i_pos & i_neg) == 0`) across Rust and Python, plus CRC32-checked header scans coalesced under `1450 B`.
- **Phase 3 (Optional Workstation Consumer):** Read-only span gating before/after external desktop research notebooks on sensitive vs. non-sensitive corpora.
- **Phase 4 (Read-Only Accessible Views):** Polite `role="status"` updates, 5-cell Unicode Braille bars (`U+2800`–`U+28FF`), zero strobe/shake, and audio capped at `<= 680 Hz` without altering `SHA-256` receipts.

## Quick Start (Termux / Offline)

```bash
python3 -m unittest discover -s tests -v
python3 src/run_phase1.py --fixtures data/fixtures.jsonl --stdlib-only
```

## License

MIT
