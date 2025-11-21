import argparse
import os
import pandas as pd
from experiment_predictor import predict_model_on_external_data_multi

def main():
    parser = argparse.ArgumentParser(description="Run predictions with codonPrime model across multiple runs")
    parser.add_argument("--base_run_dir", required=True,
                        help="Base directory containing multiple trained run folders (e.g., run_0 to run_4)")
    parser.add_argument("--input_csv", required=True,
                        help="Path to CSV file with external sequences")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory to save predictions (defaults to base_run_dir/../predict_<dataset>/)")
    parser.add_argument("--dataset_name", default="external",
                        help="Name for the dataset (used in output file naming)")
    parser.add_argument("--model_name", default="CodonPrime",
                        help="Model name to determine normalization method (CodonPrime or Pridict)")
    parser.add_argument("--gpu_index", type=int, default=0,
                        help="GPU index to use (default: 0; fallback to CPU if not available)")
    parser.add_argument("--return_all", action="store_true",
                        help="If set, returns full prediction and metrics dataframe")

    args = parser.parse_args()

    df_external = pd.read_csv(args.input_csv)

    result = predict_model_on_external_data_multi(
        df_external=df_external,
        base_run_dir=args.base_run_dir,
        dataset_name=args.dataset_name,
        model_name=args.model_name,
        gpu_index=args.gpu_index,
        return_all=args.return_all
    )

    if args.return_all:
        result_df, merged_preds_df, metrics_df = result
    else:
        result_df = result

    # Save predictions
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        output_path = os.path.join(args.out_dir, f"predictions_{args.dataset_name}.csv")
    else:
        output_path = os.path.join(
            os.path.dirname(args.base_run_dir),
            f"predict_{args.dataset_name}",
            f"predictions_{args.dataset_name}.csv"
        )
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    result_df.to_csv(output_path, index=False)
    print(f"[✔] Predictions saved to: {output_path}")

    # Optionally save metrics
    if args.return_all:
        metrics_path = output_path.replace(".csv", "_metrics.csv")
        merged_preds_path = output_path.replace(".csv", "_raw_preds.csv")
        metrics_df.to_csv(metrics_path, index=False)
        merged_preds_df.to_csv(merged_preds_path, index=False)
        print(f"[✔] Metrics saved to: {metrics_path}")
        print(f"[✔] Raw predictions saved to: {merged_preds_path}")

if __name__ == "__main__":
    main()


