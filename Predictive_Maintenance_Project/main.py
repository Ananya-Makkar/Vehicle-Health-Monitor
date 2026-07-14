"""
main.py
-------
Entry point for the Predictive Maintenance CLI pipeline.

Usage
-----
  python main.py                          # full pipeline (default dataset)
  python main.py --dataset ai4i2020
  python main.py --dataset custom --file data/my_data.csv
  python main.py --tune                   # with hyperparameter tuning
  python main.py --no-cv                  # skip cross-validation
  python main.py --skip-train             # load saved models & report only
"""

import argparse
import sys
from pathlib import Path

import config
from src.logger import get_logger
from src.data_loader import DataLoader
from src.preprocessing import preprocess_pipeline
from src.feature_engineering import engineer_features
from src.train import train_all_models, select_best_model
from src.evaluate import generate_full_report
from src.utils import set_seed, dataframe_summary

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Predictive Maintenance for Autonomous Vehicles — ML Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=config.DATASET_NAME,
        choices=["ai4i2020", "nasa_cmapss", "azure", "custom"],
        help="Dataset to use.",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a custom CSV file (used when --dataset custom).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        default=False,
        help="Enable GridSearchCV hyperparameter tuning.",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        default=False,
        help="Skip cross-validation.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        default=False,
        help="Skip training and load saved models (for report-only runs).",
    )
    parser.add_argument(
        "--no-feature-eng",
        action="store_true",
        default=False,
        help="Disable feature engineering step.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_STATE,
        help="Global random seed.",
    )
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute the full ML pipeline."""
    set_seed(args.seed)

    logger.info("=" * 70)
    logger.info("  Predictive Maintenance for Autonomous Vehicles")
    logger.info("  Dataset : %s", args.dataset)
    logger.info("  Tune    : %s | CV : %s | Seed : %d",
                args.tune, not args.no_cv, args.seed)
    logger.info("=" * 70)

    # ── 1. Load data ──────────────────────────────────────────────────────
    loader = DataLoader(
        dataset_name=args.dataset,
        custom_path=args.file if args.dataset == "custom" else None,
    )
    raw_df = loader.load()

    summary = dataframe_summary(raw_df)
    logger.info("Dataset summary: shape=%s, nulls=%d, duplicates=%d",
                summary["shape"], sum(summary["null_counts"].values()),
                summary["duplicate_rows"])

    # ── 2. Preprocess ─────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(
        raw_df,
        dataset_name=args.dataset,
    )

    # ── 3. Feature engineering ────────────────────────────────────────────
    if not args.no_feature_eng:
        X_train = engineer_features(X_train)
        X_test  = engineer_features(X_test)
        # Align columns (test may lack rolling columns if fewer rows)
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    logger.info("Feature matrix shape after engineering: %s", X_train.shape)

    # ── 4. Train models ───────────────────────────────────────────────────
    if args.skip_train:
        logger.info("--skip-train set; loading persisted models.")
        from src.utils import load_object
        from src.train import build_model
        trained_results = {}
        for name, path in config.MODEL_PATHS.items():
            if path.exists():
                trained_results[name] = {"model": load_object(path), "training_time": 0.0}
    else:
        trained_results = train_all_models(
            X_train,
            y_train,
            tune_hyperparams=args.tune,
            save_models=True,
            run_cv=not args.no_cv,
        )

    if not trained_results:
        logger.error("No models trained or loaded. Exiting.")
        sys.exit(1)

    # ── 5. Select best model ──────────────────────────────────────────────
    best_name, best_model, best_score = select_best_model(
        trained_results, X_test, y_test,
        metric=config.BEST_MODEL_METRIC,
        save_best=True,
    )
    logger.info("🏆 Best model: '%s'  (%s = %.4f)", best_name, config.BEST_MODEL_METRIC, best_score)

    # ── 6. Generate full report ───────────────────────────────────────────
    all_metrics = generate_full_report(
        trained_results,
        best_name,
        X_test,
        y_test,
        feature_names=list(X_test.columns),
    )

    # ── 7. Print comparison table ─────────────────────────────────────────
    comp_df = all_metrics.get("comparison_df")
    if comp_df is not None:
        print("\n" + "=" * 70)
        print("  MODEL COMPARISON")
        print("=" * 70)
        print(comp_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].to_string())
        print("=" * 70 + "\n")

    # ── 8. Demo prediction ────────────────────────────────────────────────
    logger.info("Running demo prediction on the first test row…")
    try:
        from src.predict import MaintenancePredictor
        predictor = MaintenancePredictor()
        if predictor.is_ready():
            # Use raw X_test (un-scaled, un-encoded) — predictor handles it
            # For demo, just pass the processed test row directly
            demo_row = X_test.iloc[[0]].copy()
            prob = predictor._model.predict_proba(demo_row)[:, 1][0] \
                   if hasattr(predictor._model, "predict_proba") else 0.0
            from src.utils import compute_risk_level, estimate_rul
            logger.info(
                "Demo — failure probability: %.3f | risk: %s | RUL: %.0f cycles",
                prob, compute_risk_level(prob), estimate_rul(prob),
            )
    except Exception as exc:
        logger.warning("Demo prediction skipped: %s", exc)

    logger.info("✅ Pipeline complete. Reports saved to: %s", config.REPORTS_DIR)
    logger.info("   Run 'streamlit run app/streamlit_app.py' for the interactive dashboard.")


if __name__ == "__main__":
    run_pipeline(parse_args())
