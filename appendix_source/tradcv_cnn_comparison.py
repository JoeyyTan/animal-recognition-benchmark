# %%
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.patches import Patch

# Consume the submitted experimental CSVs without changing them.
source_results_path = Path("../results")
# Save regenerated comparison tables and figures separately.
results_path = Path("../verification/results")
results_path.mkdir(parents=True, exist_ok=True)

# %%
traditional_test = pd.read_csv(
    source_results_path / "traditional_test_results.csv"
)

cnn_test = pd.read_csv(
    source_results_path / "cnn_test_results.csv"
)

display(traditional_test)
display(cnn_test)

# %%
traditional_test["method"] = "SIFT-BoW-SVM"
cnn_test["method"] = "CNN"

metric_columns = [
    "dataset",
    "method",
    "accuracy",
    "precision",
    "recall",
    "f1"
]

comparison_df = pd.concat(
    [
        traditional_test[metric_columns],
        cnn_test[metric_columns]
    ],
    ignore_index=True
)

comparison_df = comparison_df.sort_values(
    ["dataset", "method"]
).reset_index(drop=True)

display(comparison_df)

# %%
comparison_df.to_csv(
    results_path / "final_method_comparison.csv",
    index=False
)

# %%
# Overall classification performance
metrics = ["accuracy", "precision", "recall", "f1"]

metric_titles = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

axes = axes.flatten()

for i, metric in enumerate(metrics):

    data = comparison_df.pivot(
        index="dataset",
        columns="method",
        values=metric
    )

    data = data[["SIFT-BoW-SVM", "CNN"]] * 100

    data.plot(
        kind="bar",
        ax=axes[i],
        color=["#4C78A8", "#F58518"],
        width=0.6,
        rot=0
    )

    axes[i].set_title(metric_titles[i])
    axes[i].set_ylabel("Score (%)")
    axes[i].set_xlabel("")
    axes[i].set_ylim(0, 60)
    axes[i].grid(axis="y", alpha=0.3)

    for container in axes[i].containers:
        axes[i].bar_label(
            container,
            fmt="%.1f%%",
            padding=3
        )

plt.tight_layout()

plt.savefig(
    results_path / "final_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
improvement_results = []

for dataset_name in comparison_df["dataset"].unique():

    subset = comparison_df[
        comparison_df["dataset"] == dataset_name
    ]

    traditional = subset[
        subset["method"] == "SIFT-BoW-SVM"
    ].iloc[0]

    cnn = subset[
        subset["method"] == "CNN"
    ].iloc[0]

    for metric in metrics:

        absolute = cnn[metric] - traditional[metric]

        relative = absolute / traditional[metric]

        improvement_results.append({
            "dataset": dataset_name,
            "metric": metric,
            "traditional_score": traditional[metric],
            "cnn_score": cnn[metric],
            "absolute_improvement_pp": absolute * 100,
            "relative_improvement_pct": relative * 100
        })

improvement_df = pd.DataFrame(improvement_results)

display(improvement_df.round(4))

# %%
improvement_df.to_csv(
    results_path / "method_performance_improvements.csv",
    index=False
)

# %%
cnn_all_results = pd.read_csv(
    source_results_path / "cnn_hyperparameter_results.csv"
)

cnn_val = cnn_all_results[
    cnn_all_results["experiment"] == "epochs_40"
].copy().reset_index(drop=True)

cnn_val.to_csv(
    results_path / "cnn_best_configurations.csv",
    index=False
)

display(cnn_val)

# %%
# Analyse validation to test generalisation
traditional_val = pd.read_csv(
    source_results_path / "traditional_best_configurations.csv"
)

cnn_val = pd.read_csv(
    results_path / "cnn_best_configurations.csv"
)

traditional_val["method"] = "SIFT-BoW-SVM"
cnn_val["method"] = "CNN"

validation_df = pd.concat(
    [
        traditional_val[metric_columns],
        cnn_val[metric_columns]
    ],
    ignore_index=True
)

display(validation_df)

# %%
generalisation_df = validation_df.merge(
    comparison_df,
    on=["dataset", "method"],
    suffixes=("_val", "_test"),
    validate="one_to_one"
)

generalisation_df["accuracy_gap_pp"] = (
    generalisation_df["accuracy_val"] -
    generalisation_df["accuracy_test"]
) * 100

generalisation_df["f1_gap_pp"] = (
    generalisation_df["f1_val"] -
    generalisation_df["f1_test"]
) * 100

display(
    generalisation_df[
        [
            "dataset",
            "method",
            "f1_val",
            "f1_test",
            "accuracy_gap_pp",
            "f1_gap_pp"
        ]
    ].round(4)
)

# %%
generalisation_df.to_csv(
    results_path / "generalisation_comparison.csv",
    index=False
)

# %%
fig, ax = plt.subplots(figsize=(10, 5))

data = generalisation_df.pivot(
    index="dataset",
    columns="method",
    values="f1_gap_pp"
)

data = data[["SIFT-BoW-SVM", "CNN"]]

data.plot(
    kind="bar",
    ax=ax,
    color=["#4C78A8", "#F58518"],
    width=0.6,
    rot=0
)

ax.set_title("Validation-to-Test Generalisation Gap")
ax.set_ylabel("Macro F1 Gap (Percentage Points)")
ax.set_xlabel("")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Method")

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=3)

ax.margins(y=0.15)

plt.tight_layout()

plt.savefig(
    results_path / "generalisation_gap_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
# Class-Level Performance Comparison
for file in sorted(source_results_path.glob("*classification*")):
    print(file.name)

# %%
report_files = [
    ("Animals-10", "SIFT-BoW-SVM",
     "animals10_traditional_classification_report.csv"),

    ("Animals-10", "CNN",
     "animals10_cnn_classification_report.csv"),

    ("Oxford-IIIT Pet", "SIFT-BoW-SVM",
     "pets_traditional_classification_report.csv"),

    ("Oxford-IIIT Pet", "CNN",
     "pets_cnn_classification_report.csv")
]

class_reports = []

for dataset_name, method, filename in report_files:

    report = pd.read_csv(
        source_results_path / filename,
        index_col=0
    )

    # Remove aggregate metrics
    report = report.drop(
        index=["accuracy", "macro avg", "weighted avg"],
        errors="ignore"
    )

    report.index.name = "category"
    report = report.reset_index()

    report["dataset"] = dataset_name
    report["method"] = method

    class_reports.append(report)

class_comparison_df = pd.concat(
    class_reports,
    ignore_index=True
)

display(class_comparison_df)

# %%
class_improvement_df = class_comparison_df.pivot(
    index=["dataset", "category"],
    columns="method",
    values="f1-score"
).reset_index()

class_improvement_df["improvement_pp"] = (
    class_improvement_df["CNN"] -
    class_improvement_df["SIFT-BoW-SVM"]
) * 100

assert len(class_improvement_df) == 20

assert class_improvement_df[
    ["CNN", "SIFT-BoW-SVM"]
].notna().all().all()

display(
    class_improvement_df.sort_values(
        ["dataset", "improvement_pp"],
        ascending=[True, False]
    ).round(4)
)

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax, dataset_name in zip(
    axes,
    ["Animals-10", "Oxford-IIIT Pet"]
):

    data = class_improvement_df[
        class_improvement_df["dataset"] == dataset_name
    ].copy()

    data = data.set_index("category")
    data = data[["SIFT-BoW-SVM", "CNN"]] * 100
    data = data.sort_values("CNN")

    data.plot(
        kind="barh",
        ax=ax,
        color=["#4C78A8", "#F58518"],
        width=0.75
    )

    ax.set_title(dataset_name)
    ax.set_xlabel("F1-score (%)")
    ax.set_ylabel("")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

plt.tight_layout()

plt.savefig(
    results_path / "class_level_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
class_comparison_df.to_csv(
    results_path / "class_level_comparison.csv",
    index=False
)

class_improvement_df.to_csv(
    results_path / "class_level_improvements.csv",
    index=False
)

# %%
# Confusion Matrix and Error Analysis
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

animals10_traditional_cm = pd.read_csv(
    source_results_path / "animals10_traditional_confusion_matrix.csv",
    index_col=0
)

pets_traditional_cm = pd.read_csv(
    source_results_path / "pets_traditional_confusion_matrix.csv",
    index_col=0
)

display(animals10_traditional_cm)
display(pets_traditional_cm)

# %%
animals10_cnn_predictions = pd.read_csv(
    source_results_path / "animals10_cnn_test_predictions.csv"
)

pets_cnn_predictions = pd.read_csv(
    source_results_path / "pets_cnn_test_predictions.csv"
)

animals10_cnn_cm = confusion_matrix(
    animals10_cnn_predictions["true_label"],
    animals10_cnn_predictions["predicted_label"],
    labels=range(10)
)

pets_cnn_cm = confusion_matrix(
    pets_cnn_predictions["true_label"],
    pets_cnn_predictions["predicted_label"],
    labels=range(10)
)

# %%
animals10_classes = (
    animals10_cnn_predictions
    .drop_duplicates("true_label")
    .sort_values("true_label")["true_category"]
    .tolist()
)

pets_classes = (
    pets_cnn_predictions
    .drop_duplicates("true_label")
    .sort_values("true_label")["true_category"]
    .tolist()
)

# Align traditional matrices with CNN category order
animals10_traditional_cm = animals10_traditional_cm.loc[
    animals10_classes, animals10_classes
]

pets_traditional_cm = pets_traditional_cm.loc[
    pets_classes, pets_classes
]

fig, axes = plt.subplots(2, 2, figsize=(18, 15))

matrices = [
    (
        animals10_traditional_cm.to_numpy(),
        animals10_classes,
        "Animals-10 — Traditional CV"
    ),
    (
        animals10_cnn_cm,
        animals10_classes,
        "Animals-10 — CNN"
    ),
    (
        pets_traditional_cm.to_numpy(),
        pets_classes,
        "Oxford-IIIT Pet — Traditional CV"
    ),
    (
        pets_cnn_cm,
        pets_classes,
        "Oxford-IIIT Pet — CNN"
    )
]

for ax, (cm, classes, title) in zip(axes.flatten(), matrices):

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    )

    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
        im_kw={"vmin": 0, "vmax": 100},
        values_format="d"
    )

    ax.set_title(title)

plt.tight_layout()

plt.savefig(
    results_path / "confusion_matrix_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
error_results = []

for cm, classes, title in matrices:

    for i in range(len(classes)):
        for j in range(len(classes)):

            # Exclude correct classifications
            if i != j:

                error_results.append({
                    "configuration": title,
                    "true_category": classes[i],
                    "predicted_category": classes[j],
                    "error_count": int(cm[i, j])
                })

error_df = pd.DataFrame(error_results)

top_errors_df = (
    error_df
    .sort_values("error_count", ascending=False)
    .groupby("configuration", sort=False)
    .head(5)
    .reset_index(drop=True)
)

display(top_errors_df)

# %%
error_df.to_csv(
    results_path / "all_classification_errors.csv",
    index=False
)

top_errors_df.to_csv(
    results_path / "top_classification_errors.csv",
    index=False
)

pd.DataFrame(
    animals10_cnn_cm,
    index=animals10_classes,
    columns=animals10_classes
).to_csv(
    results_path / "animals10_cnn_confusion_matrix.csv"
)

pd.DataFrame(
    pets_cnn_cm,
    index=pets_classes,
    columns=pets_classes
).to_csv(
    results_path / "pets_cnn_confusion_matrix.csv"
)

# %%
# Computational Efficiency and Model Complexity
traditional_timing = traditional_test[
    ["dataset", "method", "training_time"]
].copy()

cnn_timing = cnn_val[
    ["dataset", "method", "training_time"]
].copy()

timing_df = pd.concat(
    [traditional_timing, cnn_timing],
    ignore_index=True
)

timing_df["timing_scope"] = timing_df["method"].map({
    "SIFT-BoW-SVM": "SVM fitting only",
    "CNN": "Training and validation"
})

display(timing_df)

# %%
timing_df.to_csv(
    results_path / "computational_efficiency_comparison.csv",
    index=False
)

# %%
# Final Experimental Summary
final_summary_df = generalisation_df[
    [
        "dataset",
        "method",
        "accuracy_val",
        "accuracy_test",
        "f1_val",
        "f1_test",
        "f1_gap_pp"
    ]
].copy()

final_summary_df = final_summary_df.merge(
    timing_df,
    on=["dataset", "method"],
    validate="one_to_one"
)

display(final_summary_df.round(4))

final_summary_df.to_csv(
    results_path / "final_experimental_summary.csv",
    index=False
)

# %%
expected_files = [
    "final_method_comparison.csv",
    "final_performance_comparison.png",
    "method_performance_improvements.csv",
    "generalisation_comparison.csv",
    "generalisation_gap_comparison.png",
    "class_level_comparison.csv",
    "class_level_improvements.csv",
    "class_level_performance_comparison.png",
    "confusion_matrix_comparison.png",
    "all_classification_errors.csv",
    "top_classification_errors.csv",
    "animals10_cnn_confusion_matrix.csv",
    "pets_cnn_confusion_matrix.csv",
    "computational_efficiency_comparison.csv",
    "final_experimental_summary.csv"
]

for filename in expected_files:
    exists = (results_path / filename).exists()
    status = "OK" if exists else "MISSING"
    print(f"{status:<10} {filename}")

print(
    "\nTotal:",
    sum((results_path / f).exists() for f in expected_files),
    "/",
    len(expected_files)
)

# %%
df = pd.read_csv(results_path / "class_level_improvements.csv")

fig, axes = plt.subplots(
    1, 2, figsize=(10, 4.5), sharex=True
)

datasets = ["Animals-10", "Oxford-IIIT Pet"]

for ax, dataset in zip(axes, datasets):

    data = df[df["dataset"] == dataset].copy()
    data = data.sort_values("improvement_pp")

    # Format category names
    categories = (
        data["category"]
        .str.replace("_", " ")
        .str.title()
    )

    # Positive and negative improvements
    colours = [
        "#477BA8" if value >= 0 else "#D97757"
        for value in data["improvement_pp"]
    ]

    bars = ax.barh(
        categories,
        data["improvement_pp"],
        color=colours,
        edgecolor="black",
        linewidth=0.4,
        height=0.65
    )

    # Reference line at zero
    ax.axvline(0, color="black", linewidth=0.8)

    # Add numerical labels
    ax.bar_label(
        bars,
        labels=[
            f"{v:+.1f}" for v in data["improvement_pp"]
        ],
        padding=3,
        fontsize=8
    )

    ax.set_title(dataset, fontsize=12)
    ax.set_xlabel("F1-score difference (pp)")
    ax.set_xlim(-12, 40)

    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)

# Shared legend
legend_elements = [
    Patch(facecolor="#477BA8", label="CNN better"),
    Patch(facecolor="#D97757", label="Traditional CV better")
]

fig.legend(
    handles=legend_elements,
    loc="lower center",
    ncol=2,
    frameon=False
)

plt.tight_layout(rect=[0, 0.09, 1, 1])

plt.savefig(
    results_path / "class_level_improvement_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

