"""CLI: cổng train-CV so với baseline tần suất nhãn theo mã; không đọc validation.

    python -m modules.ML.research.classifiers.run_train_cv_gate xgboost --dataset models/phase2_v2/phase2_dataset.csv \
        --output-dir models/phase2_v2_gate
"""

import argparse
import json
from pathlib import Path

from modules.ML.research.classifiers.evaluation import train_cv_gate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("logistic", "xgboost"))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--feature-set", choices=("all", "compact"), default="all",
                        help="all = mặc định cho v2. compact được chọn trên cửa sổ v1, nay nằm trong validation/final v2 nên không còn chưa thấy")
    parser.add_argument("--phase3-lock", default="models/phase3/phase3_locked_config.json")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    columns = None
    if args.feature_set == "compact":
        columns = json.loads(Path(args.phase3_lock).read_text(encoding="utf-8"))["feature_columns"]
    report = train_cv_gate(Path(args.dataset), Path(args.output_dir), args.model, columns=columns)
    print(f"===== TRAIN-CV GATE {args.model.upper()} ({args.feature_set}) =====")
    for fold in report["cv_folds"]:
        print(
            f"Fold {fold['fold']}: log_loss={fold['log_loss']:.4f} "
            f"prior={fold['symbol_prior_log_loss']:.4f} "
            f"skill={fold['log_loss_skill_vs_symbol_prior']:+.2%} "
            f"bal_acc={fold['balanced_accuracy']:.2%} prior_bal_acc={fold['symbol_prior_balanced_accuracy']:.2%}"
        )
    print(f"Mean skill vs symbol prior: {report['mean_log_loss_skill_vs_symbol_prior']:+.2%}")
    print(f"Gate: {'PASSED' if report['gate_passed'] else 'REJECTED ' + str(report['rejection_reasons'])}")
    print("Validation read: NO | Final test read: NO")


if __name__ == "__main__":
    main()
