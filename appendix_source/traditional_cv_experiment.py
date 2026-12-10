# %% [markdown]
# ## Experimenting with Different Hyperparameters for Traditional CV 

# %% [markdown]
# Reuse most codes from traditional_cv.ipynb

# %%
# Importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import cv2
import pickle
from pathlib import Path


random.seed(42)
np.random.seed(42)
cv2.setRNGSeed(42)

# %%
animals10_splits = Path("../dataset/splits/animals10/")
animals10_train = pd.read_csv(animals10_splits / "train.csv")
animals10_val = pd.read_csv(animals10_splits / "val.csv")
animals10_test = pd.read_csv(animals10_splits / "test.csv")

pets_splits = Path("../dataset/splits/oxford-IIIt/")
pets_train = pd.read_csv(pets_splits / "train.csv")
pets_val = pd.read_csv(pets_splits / "val.csv")
pets_test = pd.read_csv(pets_splits / "test.csv")

sift = cv2.SIFT_create()

# Reusable SIFT function
def extract_sift_descriptors(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to load image: {image_path}")

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray_image, None)

    return descriptors

# Reusable bow
def create_bow_histogram(descriptors, kmeans):

    if descriptors is None or len(descriptors) == 0:
        return np.zeros(kmeans.n_clusters)

    visual_words = kmeans.predict(descriptors)

    histogram = np.bincount(visual_words, minlength=kmeans.n_clusters)
    histogram = histogram / histogram.sum()

    return histogram

# %%
# Read the submitted descriptor caches, but never write to them.
source_cache_path = Path("../dataset/cache")
cache_path = Path("../verification/cache")
cache_path.mkdir(parents=True, exist_ok=True)

# %%
# Load existing or new descriptors
def load_or_extract_descriptors(df, cache_filename):
    original_cache_file = source_cache_path / cache_filename
    cache_file = (
        original_cache_file if original_cache_file.exists()
        else cache_path / cache_filename
    )

    if cache_file.exists():
        print(f"Loading cached descriptors: {cache_filename}")

        with open(cache_file, "rb") as f:
            descriptors = pickle.load(f)

    # Save descriptors if it doesn't exist 
    
    else:
        print(f"Extracting descriptors: {cache_filename}")

        descriptors = []

        for image_path in df["image_path"]:
            descriptor = extract_sift_descriptors(image_path)
            descriptors.append(descriptor)

        with open(cache_file, "wb") as f:
            pickle.dump(descriptors, f)

        print(f"Cache saved: {cache_filename}")

    return descriptors

# %%
animals10_train_descriptors = load_or_extract_descriptors(
    animals10_train, "animals10_train.pkl"
)

animals10_val_descriptors = load_or_extract_descriptors(
    animals10_val, "animals10_val.pkl"
)

pets_train_descriptors = load_or_extract_descriptors(
    pets_train, "pets_train.pkl"
)

pets_val_descriptors = load_or_extract_descriptors(
    pets_val, "pets_val.pkl"
)

# %%
from sklearn.cluster import KMeans

def build_visual_vocabulary(train_descriptors, k):
    # Combine descriptors
    all_train_descriptors = np.vstack(
        [d for d in train_descriptors if d is not None and len(d) > 0]
    )

    np.random.seed(42)

    sampled_indices = np.random.choice(
        all_train_descriptors.shape[0],
        size=50000,
        replace=False
    )
    sampled_descriptors = all_train_descriptors[sampled_indices]

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,
        max_iter=300,
    )

    kmeans.fit(sampled_descriptors)

    return kmeans

# %%
# Generate BoW features 
def generate_bow_features(descriptor_list, kmeans):
    bow_features = []

    for descriptors in descriptor_list:
        histogram = create_bow_histogram(descriptors, kmeans)
        bow_features.append(histogram)

    return np.array(bow_features)

# %%
# SVM and evaluation
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import time

def train_evaluate_svm(X_train, y_train, X_val, y_val,
                       C=1.0, kernel="rbf", gamma="scale"):

    svm = SVC(
        C=C,
        kernel=kernel,
        gamma=gamma
    )

    # Train SVM + record training time
    start_time = time.perf_counter()
    svm.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time

    # Predict validation labels
    y_val_pred = svm.predict(X_val)

    results = {
        "C": C,
        "kernel": kernel,
        "gamma": gamma,
        "accuracy": accuracy_score(y_val, y_val_pred),
        "precision": precision_score(
            y_val, y_val_pred, average="macro", zero_division=0
        ),
        "recall": recall_score(
            y_val, y_val_pred, average="macro", zero_division=0
        ),
        "f1": f1_score(
            y_val, y_val_pred, average="macro", zero_division=0
        ),
        "training_time": training_time
    }

    return svm, results

# %% [markdown]
# ### Experiments

# %%
vocabulary_sizes = [50, 100, 200]

experiment_results = []

animals10_bow_cache = {}
pets_bow_cache = {}

# %%
# 1st experiment
# Prepare labels
y_animals10_train = animals10_train["label"].to_numpy()
y_animals10_val = animals10_val["label"].to_numpy()

for k in vocabulary_sizes:

    print(f"Running Animals-10 experiment: K={k}")

    # build visual vocabulary
    kmeans = build_visual_vocabulary(
        animals10_train_descriptors, k
    )

    # generate BoW features
    X_train = generate_bow_features(
        animals10_train_descriptors, kmeans
    )

    X_val = generate_bow_features(
        animals10_val_descriptors, kmeans
    )

    # cache vocabulary and feature matrices
    animals10_bow_cache[k] = {
        "kmeans": kmeans,
        "X_train": X_train,
        "X_val": X_val
    }

    # train and evaluate SVM
    svm, results = train_evaluate_svm(
        X_train,
        y_animals10_train,
        X_val,
        y_animals10_val,
        C=1.0,
        kernel="rbf",
        gamma="scale"
    )

    # experiment information
    results["dataset"] = "Animals-10"
    results["experiment"] = "vocabulary_size"
    results["k"] = k

    # append results
    experiment_results.append(results)

    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['f1']:.4f}")
    print("-" * 40)

# %%
y_pets_train = pets_train["label"].to_numpy()
y_pets_val = pets_val["label"].to_numpy()

for k in vocabulary_sizes:

    print(f"Running Oxford-IIIT Pet experiment: K={k}")

    # build visual vocabulary
    kmeans = build_visual_vocabulary(
        pets_train_descriptors, k
    )

    # generate BoW features
    X_train = generate_bow_features(
        pets_train_descriptors, kmeans
    )

    X_val = generate_bow_features(
        pets_val_descriptors, kmeans
    )

    # cache vocabulary and feature matrices
    pets_bow_cache[k] = {
        "kmeans": kmeans,
        "X_train": X_train,
        "X_val": X_val
    }

    # train and evaluate SVM
    svm, results = train_evaluate_svm(
        X_train,
        y_pets_train,
        X_val,
        y_pets_val,
        C=1.0,
        kernel="rbf",
        gamma="scale"
    )

    # experiment information
    results["dataset"] = "Oxford-IIIT Pet"
    results["experiment"] = "vocabulary_size"
    results["k"] = k

    # append results
    experiment_results.append(results)

    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['f1']:.4f}")
    print("-" * 40)

# %%
results_df = pd.DataFrame(experiment_results)
display(results_df)

# %%
# 2nd experiment
C_values = [0.1, 10.0]

datasets = [
    (
        "Animals-10",
        animals10_bow_cache,
        y_animals10_train,
        y_animals10_val
    ),
    (
        "Oxford-IIIT Pet",
        pets_bow_cache,
        y_pets_train,
        y_pets_val
    )
]

for dataset_name, bow_cache, y_train, y_val in datasets:

    # reuse existing BoW features k = 100
    X_train = bow_cache[100]["X_train"]
    X_val = bow_cache[100]["X_val"]

    for C in C_values:

        print(f"Running {dataset_name}: C={C}")

        # train and evaluate SVM
        svm, results = train_evaluate_svm(
            X_train,
            y_train,
            X_val,
            y_val,
            C=C,
            kernel="rbf",
            gamma="scale"
        )

        # experiment information
        results["dataset"] = dataset_name
        results["experiment"] = "svm_regularisation"
        results["k"] = 100

        # append results
        experiment_results.append(results)

        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Macro F1: {results['f1']:.4f}")
        print("-" * 40)

# %%
results_df = pd.DataFrame(experiment_results)
display(results_df)

# %%
# 3rd experiment
kernel_values = ["linear", "poly"]

for dataset_name, bow_cache, y_train, y_val in datasets:

    # reuse existing BoW features k = 100
    X_train = bow_cache[100]["X_train"]
    X_val = bow_cache[100]["X_val"]

    for kernel in kernel_values:

        print(f"Running {dataset_name}: kernel={kernel}")

        # Train and evaluate SVM
        svm, results = train_evaluate_svm(
            X_train,
            y_train,
            X_val,
            y_val,
            C=1.0,
            kernel=kernel,
            gamma="scale"
        )

        # experiment information
        results["dataset"] = dataset_name
        results["experiment"] = "svm_kernel"
        results["k"] = 100

        # append results
        experiment_results.append(results)

        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Macro F1: {results['f1']:.4f}")
        print("-" * 40)

# %%
results_df = pd.DataFrame(experiment_results)
display(results_df)

# %%
combined_configs = [
    (200, 10.0, "rbf"),
    (200, 1.0, "poly"),
    (100, 10.0, "poly"),
    (200, 10.0, "poly")
]

for k, C, kernel in combined_configs:

    print(f"Running Oxford-IIIT Pet: K={k}, C={C}, kernel={kernel}")

    X_train = pets_bow_cache[k]["X_train"]
    X_val = pets_bow_cache[k]["X_val"]

    svm, results = train_evaluate_svm(
        X_train,
        y_pets_train,
        X_val,
        y_pets_val,
        C=C,
        kernel=kernel,
        gamma="scale"
    )

    results["dataset"] = "Oxford-IIIT Pet"
    results["experiment"] = "combined"
    results["k"] = k

    experiment_results.append(results)

    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['f1']:.4f}")
    print("-" * 40)

# %%
results_df = pd.DataFrame(experiment_results)
display(results_df)

# %%
results_df = pd.DataFrame(experiment_results)

ranked_results = results_df.sort_values(
    by=["dataset", "f1"],
    ascending=[True, False]
)

display(ranked_results)

# %%
best_results = (
    ranked_results
    .groupby("dataset")
    .head(1)
    .reset_index(drop=True)
)

display(best_results)

# %% [markdown]
# ### Evaluate on test set

# %%
animals10_test_descriptors = load_or_extract_descriptors(
    animals10_test, "animals10_test.pkl"
)

pets_test_descriptors = load_or_extract_descriptors(
    pets_test, "pets_test.pkl"
)

y_animals10_test = animals10_test["label"].to_numpy()
y_pets_test = pets_test["label"].to_numpy()

# %%
X_animals10_test = generate_bow_features(
    animals10_test_descriptors,
    animals10_bow_cache[100]["kmeans"]
)

X_pets_test = generate_bow_features(
    pets_test_descriptors,
    pets_bow_cache[200]["kmeans"]
)

# %%
print("Animals-10:", X_animals10_test.shape)
print("Oxford-IIIT Pet:", X_pets_test.shape)

print("Animals-10 labels:", y_animals10_test.shape)
print("Oxford labels:", y_pets_test.shape)

# %%
# animals10 final eval
animals10_final_svm, animals10_test_results = train_evaluate_svm(
    animals10_bow_cache[100]["X_train"],
    y_animals10_train,
    X_animals10_test,
    y_animals10_test,
    C=1.0,
    kernel="rbf",
    gamma="scale"
)

animals10_test_results["dataset"] = "Animals-10"
animals10_test_results["k"] = 100
animals10_test_results["split"] = "test"

# %%
# oxford final eval
pets_final_svm, pets_test_results = train_evaluate_svm(
    pets_bow_cache[200]["X_train"],
    y_pets_train,
    X_pets_test,
    y_pets_test,
    C=1.0,
    kernel="rbf",
    gamma="scale"
)

pets_test_results["dataset"] = "Oxford-IIIT Pet"
pets_test_results["k"] = 200
pets_test_results["split"] = "test"

# %%
test_results_df = pd.DataFrame([
    animals10_test_results,
    pets_test_results
])

display(test_results_df)

# %%
y_animals10_test_pred = animals10_final_svm.predict(
    X_animals10_test
)

y_pets_test_pred = pets_final_svm.predict(
    X_pets_test
)

# %%
animals10_class_names = (
    animals10_train[["label", "category"]]
    .drop_duplicates()
    .sort_values("label")["category"]
    .tolist()
)

pets_class_names = (
    pets_train[["label", "category"]]
    .drop_duplicates()
    .sort_values("label")["category"]
    .tolist()
)

# %%
from sklearn.metrics import classification_report, confusion_matrix

print("Animals-10 — Test Classification Report")

print(classification_report(
    y_animals10_test,
    y_animals10_test_pred,
    labels=np.arange(len(animals10_class_names)),
    target_names=animals10_class_names,
    zero_division=0
))

# %%
from sklearn.metrics import ConfusionMatrixDisplay

# Save new figures and CSVs away from the submitted results.
results_path = Path("../verification/results")
results_path.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_animals10_test,
    y_animals10_test_pred,
    labels=np.arange(len(animals10_class_names)),
    display_labels=animals10_class_names,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("Animals-10 — Traditional CV Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    results_path / "animals10_traditional_test_cm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
print("Oxford-IIIT Pet — Test Classification Report")

print(classification_report(
    y_pets_test,
    y_pets_test_pred,
    labels=np.arange(len(pets_class_names)),
    target_names=pets_class_names,
    zero_division=0
))

# %%
fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_pets_test,
    y_pets_test_pred,
    labels=np.arange(len(pets_class_names)),
    display_labels=pets_class_names,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("Oxford-IIIT Pet — Traditional CV Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    results_path / "pets_traditional_test_cm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
results_df.to_csv(
    results_path / "traditional_hyperparameter_results.csv",
    index=False
)

best_results.to_csv(
    results_path / "traditional_best_configurations.csv",
    index=False
)

test_results_df.to_csv(
    results_path / "traditional_test_results.csv",
    index=False
)
# Export the same test predictions used for the displayed classification reports.
for y_true, y_pred, class_names, prefix in (
    (y_animals10_test, y_animals10_test_pred, animals10_class_names, "animals10"),
    (y_pets_test, y_pets_test_pred, pets_class_names, "pets")
):
    labels = np.arange(len(class_names))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        results_path / f"{prefix}_traditional_classification_report.csv"
    )

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        results_path / f"{prefix}_traditional_confusion_matrix.csv"
    )

# %%
df = pd.read_csv(results_path / "traditional_hyperparameter_results.csv")

# One-factor-at-a-time comparisons
vocabulary = df[df["experiment"] == "vocabulary_size"]

regularisation = df[
    (df["k"] == 100) & (df["kernel"] == "rbf")
]

kernels = df[
    (df["k"] == 100) & (df["C"] == 1)
]

fig, axes = plt.subplots(
    1, 3, figsize=(10, 3.2), sharey=True
)

experiments = [
    (vocabulary, "k", [50, 100, 200], "Vocabulary Size (K)"),
    (regularisation, "C", [0.1, 1.0, 10.0], "Regularisation (C)"),
    (kernels, "kernel", ["linear", "poly", "rbf"], "SVM Kernel")
]

for ax, (data, parameter, order, title) in zip(axes, experiments):

    pivot = data.pivot(
        index=parameter,
        columns="dataset",
        values="f1"
    ).reindex(order)

    (pivot * 100).plot(
        kind="bar",
        ax=ax,
        width=0.75,
        color=["#477BA8", "#E6A15C"],
        edgecolor="black",
        linewidth=0.4,
        legend=False
    )

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("")
    ax.set_ylim(0, 55)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Validation Macro F1 (%)")
axes[2].set_xticklabels(["Linear", "Poly", "RBF"])

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    ncol=2,
    frameon=False
)

plt.tight_layout(rect=[0, 0.12, 1, 1])

plt.savefig(
    results_path / "traditional_hyperparameter_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

