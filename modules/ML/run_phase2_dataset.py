"""CLI that builds the Phase 2 dataset without revealing final-test targets.

Dataset v2 (8 năm, rổ VN30):

    python -m modules.ML.run_phase2_dataset --universe VN30 --lookback-days 2920 \
        --validation-days 250 --final-test-days 250 --skip-short-history \
        --output-dir models/phase2_v2
"""

import argparse
from pathlib import Path

from modules.ML.phase2_config import Phase2DatasetConfig
from modules.ML.phase2_dataset import build_phase2_dataset
from modules.api.stock_api import get_time_vn


def universe_symbols(group: str) -> tuple:
    """Thành phần hiện tại của rổ (vd. VN30) từ vnstock.

    Lưu ý survivorship bias: đây là danh mục tại thời điểm chạy, không phải danh mục
    lịch sử; metadata ghi rõ nguồn để không diễn giải kết quả như rổ point-in-time.
    """
    from vnstock import Listing

    raw = Listing(source="VCI").symbols_by_group(group.upper())
    values = raw.tolist() if hasattr(raw, "tolist") else list(raw)
    symbols = tuple(sorted({str(s).strip().upper() for s in values if str(s).strip()}))
    if not symbols:
        raise ValueError(f"không lấy được danh mục {group}")
    return symbols


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="FPT,VCB,HPG,PNJ,SHS")
    parser.add_argument("--universe", default="", help="vd. VN30; ghi đè --symbols")
    parser.add_argument("--lookback-days", type=int, default=1100)
    parser.add_argument("--validation-days", type=int, default=125)
    parser.add_argument("--final-test-days", type=int, default=125)
    parser.add_argument("--split-mode", choices=("per_symbol_rows", "market_dates"),
                        default="per_symbol_rows")
    parser.add_argument("--skip-short-history", action="store_true")
    parser.add_argument("--output-dir", default="models/phase2")
    args = parser.parse_args()
    if args.universe:
        symbols = universe_symbols(args.universe)
    else:
        symbols = tuple(s.strip().upper() for s in args.symbols.split(",") if s.strip())
    config = Phase2DatasetConfig(
        symbols=symbols, lookback_days=args.lookback_days,
        validation_days=args.validation_days, final_test_days=args.final_test_days,
        split_mode=args.split_mode,
    )
    extra = {}
    if args.universe:
        extra = {
            "universe": args.universe.upper(),
            "universe_source": "vnstock Listing(source=VCI).symbols_by_group",
            "universe_fetched_at": get_time_vn(),
            "universe_note": "danh mục hiện tại, không point-in-time: có survivorship bias, "
                             "kết quả nên coi là cận trên",
        }
    dataset, audit, metadata = build_phase2_dataset(
        config, Path(args.output_dir), skip_short_history=args.skip_short_history,
        extra_metadata=extra,
    )
    print("===== PHASE 2 DATASET =====")
    print(f"Universe: {args.universe or 'custom'} ({len(symbols)} mã)")
    print(f"Included: {len(metadata['included_symbols'])} mã")
    if metadata["skipped_symbols"]:
        print(f"Skipped: {metadata['skipped_symbols']}")
    print(f"Rows: {len(dataset)}")
    print(f"Rows by split: {metadata['rows_by_split']}")
    print(f"SHA256: {metadata['dataset_sha256']}")
    print("Final-test targets: MASKED")
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()
