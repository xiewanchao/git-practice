from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Inputs
CSV_PATH = Path(r"c:\Users\xiewanchao\Desktop\Code\git-practice\sglang0109.csv")
OUTPUT_DIR = CSV_PATH.parent

# Read data
_df = pd.read_csv(CSV_PATH)

# Ensure numeric types
_df["mean_input_tokens"] = pd.to_numeric(_df["mean_input_tokens"], errors="coerce")
_df["concurrent_requests"] = pd.to_numeric(_df["concurrent_requests"], errors="coerce")
_df["results_ttft_s_mean"] = pd.to_numeric(_df["results_ttft_s_mean"], errors="coerce")
_df["results_inter_token_latency_s_mean"] = pd.to_numeric(
    _df["results_inter_token_latency_s_mean"], errors="coerce"
)
_df["results_end_to_end_latency_s_mean"] = pd.to_numeric(
    _df["results_end_to_end_latency_s_mean"], errors="coerce"
)

_df = _df.sort_values(["mean_input_tokens", "folder_name", "concurrent_requests"])

# Plot settings
CONCURRENCY_ORDER = [1, 8, 16, 24]
UCM_ORDER = [
    "ucm_0",
    "ucm_10",
    "ucm_20",
    "ucm_30",
    "ucm_40",
    "ucm_50",
    "ucm_60",
    "ucm_70",
    "ucm_80",
    "ucm_90",
    "ucm_100",
]
EXTRA_ORDER = ["hicachefile", "recalculation", "rehicache"]
PLOT_ORDER = UCM_ORDER + EXTRA_ORDER

LABEL_MAP = {name: f"unifiedcache {name.split('_')[1]}%" for name in UCM_ORDER}
LABEL_MAP.update(
    {
        "hicachefile": "hicachefile 80%",
        "recalculation": "recalculation",
        "rehicache": "hicachefile",
    }
)

_df = _df[_df["folder_name"].isin(PLOT_ORDER)].copy()


def plot_metric(metric_col: str, title_prefix: str, filename_prefix: str, ylabel: str) -> None:
    for tokens in sorted(_df["mean_input_tokens"].dropna().unique()):
        subset = _df[_df["mean_input_tokens"] == tokens]

        plt.figure(figsize=(9, 6))
        label_points = []
        for name in PLOT_ORDER:
            line_df = subset[subset["folder_name"] == name]
            line_df = line_df.set_index("concurrent_requests").reindex(CONCURRENCY_ORDER)
            plt.plot(
                CONCURRENCY_ORDER,
                line_df[metric_col],
                marker="o",
                label=LABEL_MAP[name],
            )
            # Keep for potential future labeling logic
            if len(CONCURRENCY_ORDER) > 0:
                y_last = line_df[metric_col].iloc[-1]
                if pd.notna(y_last):
                    label_points.append((LABEL_MAP[name], y_last))

        plt.title(f"{title_prefix} vs Concurrent Requests (mean_input_tokens={int(tokens)})")
        plt.xlabel("concurrent_requests")
        plt.ylabel(ylabel)
        plt.xticks(CONCURRENCY_ORDER)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.legend(title="hit rate", fontsize=8, ncol=2, loc="upper left")

        plt.tight_layout()

        out_file = OUTPUT_DIR / f"{filename_prefix}_mean_input_tokens_{int(tokens)}.png"
        plt.savefig(out_file, dpi=200)
        plt.close()


# TTFT
plot_metric(
    metric_col="results_ttft_s_mean",
    title_prefix="TTFT",
    filename_prefix="ttft",
    ylabel="results_ttft_s_mean",
)

# TBT
plot_metric(
    metric_col="results_inter_token_latency_s_mean",
    title_prefix="TBT (Inter-token latency)",
    filename_prefix="tbt",
    ylabel="results_inter_token_latency_s_mean",
)

# ETE
plot_metric(
    metric_col="results_end_to_end_latency_s_mean",
    title_prefix="ETE (End-to-end latency)",
    filename_prefix="ete",
    ylabel="results_end_to_end_latency_s_mean",
)

print("done")
