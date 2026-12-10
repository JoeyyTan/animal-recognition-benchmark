# %% [markdown]
# ## Traditional Computer Vision

# %% [markdown]
# ### (1) Animals-10 Dataset

# %%
# Importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import cv2
from pathlib import Path

random.seed(42)
np.random.seed(42)
cv2.setRNGSeed(42)

print("OpenCV version:", cv2.__version__)

# %%
animals10_splits = Path("../dataset/splits/animals10/")

animals10_train = pd.read_csv(animals10_splits / "train.csv")
animals10_val = pd.read_csv(animals10_splits / "val.csv")
animals10_test = pd.read_csv(animals10_splits / "test.csv")

print("Training:", animals10_train.shape)
display(animals10_train.head())

print("Validation:", animals10_val.shape)

print("Testing:", animals10_test.shape)
# display(animals10_test.head())

# %% [markdown]
# ### SIFT Feature Extraction

# %%
# Initialise SIFT (Scale-Invariant Feature Transform)
sift = cv2.SIFT_create()

# %%
# Trying SIFT for one image
sample = animals10_train.iloc[0]
image_path = sample["image_path"]
category = sample["category"]

image = cv2.imread(image_path)
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
keypoints, descriptors = sift.detectAndCompute(gray_image, None)

image_with_keypoints = cv2.drawKeypoints(
    image,
    keypoints,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axes[0].set_title(f"Original Image — {category}")
axes[0].axis("off")

axes[1].imshow(cv2.cvtColor(image_with_keypoints, cv2.COLOR_BGR2RGB))
axes[1].set_title(f"SIFT Keypoints (N={len(keypoints)})")
axes[1].axis("off")

plt.tight_layout()
# plt.savefig("../results/sift_keypoints.png", dpi=300, bbox_inches="tight")
plt.show()

print("Number of keypoints:", len(keypoints))
print("Descriptor shape:", descriptors.shape)

# %%
# Reusable SIFT function
def extract_sift_descriptors(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to load image: {image_path}")

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray_image, None)

    return descriptors

# %%
animals10_train_descriptors = []

for i in animals10_train["image_path"]:
    descriptors = extract_sift_descriptors(i)
    animals10_train_descriptors.append(descriptors)

# %%
descriptor_counts = []

for descriptors in animals10_train_descriptors:
    if descriptors is not None:
        descriptor_counts.append(descriptors.shape[0])

print("Total descriptors:", sum(descriptor_counts))
print("Average descriptors per image:", np.mean(descriptor_counts))
print("Min descriptors:", min(descriptor_counts))
print("Max descriptors:", max(descriptor_counts))

# Combine all training SIFT descriptors into one matrix
all_train_descriptors = np.vstack(animals10_train_descriptors)
print("Combined descriptor shape:", all_train_descriptors.shape)

# %% [markdown]
# ### K-means

# %%
# Sample descriptors for k-means
np.random.seed(42)

sampled_indices = np.random.choice(
    all_train_descriptors.shape[0],
    size=50000,
    replace=False
)

sampled_descriptors = all_train_descriptors[sampled_indices]
print(sampled_descriptors.shape)

# %%
from sklearn.cluster import KMeans

# Initialise k-means
kmeans = KMeans(
    n_clusters=100,
    random_state=42,
    n_init=10,
    max_iter=300
)

kmeans.fit(sampled_descriptors)

# Retrieve cluster centres
visual_vocabulary = kmeans.cluster_centers_

print(visual_vocabulary.shape)

# %% [markdown]
# ### BoW (Bag of Words) Histogram

# %%
# Reusable bow
def create_bow_histogram(descriptors, kmeans):

    # Handle images without descriptors
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(kmeans.n_clusters)

    # Assign descriptors to visual words
    visual_words = kmeans.predict(descriptors)

    # Construct frequency histogram
    histogram = np.bincount(
        visual_words,
        minlength=kmeans.n_clusters
    )

    # L1 normalisation
    histogram = histogram / histogram.sum()

    return histogram

# %%
animals10_train_bow = []

for descriptors in animals10_train_descriptors:
    histogram = create_bow_histogram(descriptors, kmeans)
    animals10_train_bow.append(histogram)

X_train = np.array(animals10_train_bow)
y_train = animals10_train["label"].to_numpy()

print(X_train.shape)
print(y_train.shape)

# %%
# Extract SIFT descriptors for validation images
animals10_val_descriptors = []

for image_path in animals10_val["image_path"]:
    descriptors = extract_sift_descriptors(image_path)
    animals10_val_descriptors.append(descriptors)

# Generate BoW features for validation images
animals10_val_bow = []

for descriptors in animals10_val_descriptors:
    histogram = create_bow_histogram(descriptors, kmeans)
    animals10_val_bow.append(histogram)

X_val = np.array(animals10_val_bow)
y_val = animals10_val["label"].to_numpy()

print(X_val.shape)
print(y_val.shape)

# %% [markdown]
# ### SVM Classification

# %%
from sklearn.svm import SVC

# Initialise SVM classifier
svm = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)

# Train the classifier
svm.fit(X_train, y_train)

# Predict validation labels
y_val_pred = svm.predict(X_val)

print("Number of predictions:", len(y_val_pred))
print("First 10 predictions:", y_val_pred[:10])
print("First 10 actual labels:", y_val[:10])

# %% [markdown]
# ### Baseline Performance Evaluation

# %%
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

accuracy = accuracy_score(y_val, y_val_pred)

precision = precision_score(
    y_val, y_val_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_val, y_val_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_val, y_val_pred, average="macro", zero_division=0
)

print(f"Validation accuracy: {accuracy:.4f}")
print(f"Macro precision: {precision:.4f}")
print(f"Macro recall: {recall:.4f}")
print(f"Macro F1-score: {f1:.4f}")

# %%
class_names = (
    animals10_train[["label", "category"]]
    .drop_duplicates()
    .sort_values("label")["category"]
    .tolist()
)

print(classification_report(
    y_val,
    y_val_pred,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
))

from sklearn.metrics import ConfusionMatrixDisplay

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_val,
    y_val_pred,
    labels=np.arange(len(class_names)),
    display_labels=class_names,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("Animals-10 — SIFT + BoW + SVM Baseline")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### (2) Oxford-IIIT Dataset

# %%
pets_splits = Path("../dataset/splits/oxford-IIIt/")

pets_train = pd.read_csv(pets_splits / "train.csv")
pets_val = pd.read_csv(pets_splits / "val.csv")
pets_test = pd.read_csv(pets_splits / "test.csv")

print("Training:", pets_train.shape)
display(pets_train.head())

print("Validation:", pets_val.shape)

print("Testing:", pets_test.shape)
# display(pets_test.head())

# %%
pets_train_descriptors = []

for i in pets_train["image_path"]:
    descriptors = extract_sift_descriptors(i)
    pets_train_descriptors.append(descriptors)

# %%
pets_descriptor_counts = []

for descriptors in pets_train_descriptors:
    if descriptors is not None:
        pets_descriptor_counts.append(descriptors.shape[0])

print("Total descriptors:", sum(pets_descriptor_counts))
print("Average descriptors per image:", np.mean(pets_descriptor_counts))
print("Min descriptors:", min(pets_descriptor_counts))
print("Max descriptors:", max(pets_descriptor_counts))

# Combine all training SIFT descriptors into one matrix
pets_all_train_descriptors = np.vstack(pets_train_descriptors)
print("Combined descriptor shape:", pets_all_train_descriptors.shape)

# %%
# Sample oxford descriptors for k-means
np.random.seed(42)

pets_sampled_indices = np.random.choice(
    pets_all_train_descriptors.shape[0],
    size=50000,
    replace=False
)

pets_sampled_descriptors = pets_all_train_descriptors[pets_sampled_indices]

print(pets_sampled_descriptors.shape)

# %%
# oxford k-means
pets_kmeans = KMeans(
    n_clusters=100,
    random_state=42,
    n_init=10,
    max_iter=300
)

pets_kmeans.fit(pets_sampled_descriptors)

pets_visual_vocabulary = pets_kmeans.cluster_centers_

print(pets_visual_vocabulary.shape)

# %%
pets_train_bow = []

for descriptors in pets_train_descriptors:
    histogram = create_bow_histogram(descriptors, pets_kmeans)
    pets_train_bow.append(histogram)

X_pets_train = np.array(pets_train_bow)
y_pets_train = pets_train["label"].to_numpy()

print(X_pets_train.shape)
print(y_pets_train.shape)

# %%
# Extract SIFT descriptors for validation images
pets_val_descriptors = []

for image_path in pets_val["image_path"]:
    descriptors = extract_sift_descriptors(image_path)
    pets_val_descriptors.append(descriptors)

# Generate BoW features for validation images
pets_val_bow = []

for descriptors in pets_val_descriptors:
    histogram = create_bow_histogram(descriptors, pets_kmeans)
    pets_val_bow.append(histogram)

# Convert to NumPy arrays
X_pets_val = np.array(pets_val_bow)
y_pets_val = pets_val["label"].to_numpy()

print(X_pets_val.shape)
print(y_pets_val.shape)

# %%
pets_svm = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale"
)

# Train the classifier
pets_svm.fit(X_pets_train, y_pets_train)

# Predict validation labels
y_pets_val_pred = pets_svm.predict(X_pets_val)

print("Number of predictions:", len(y_pets_val_pred))
print("First 10 predictions:", y_pets_val_pred[:10])
print("First 10 actual labels:", y_pets_val[:10])

# %%
pets_accuracy = accuracy_score(y_pets_val, y_pets_val_pred)

pets_precision = precision_score(
    y_pets_val, y_pets_val_pred, average="macro", zero_division=0
)

pets_recall = recall_score(
    y_pets_val, y_pets_val_pred, average="macro", zero_division=0
)

pets_f1 = f1_score(
    y_pets_val, y_pets_val_pred, average="macro", zero_division=0
)

print(f"Validation accuracy: {pets_accuracy:.4f}")
print(f"Macro precision: {pets_precision:.4f}")
print(f"Macro recall: {pets_recall:.4f}")
print(f"Macro F1-score: {pets_f1:.4f}")

# %%
pets_class_names = (
    pets_train[["label", "category"]]
    .drop_duplicates()
    .sort_values("label")["category"]
    .tolist()
)

print(classification_report(
    y_pets_val,
    y_pets_val_pred,
    labels=np.arange(len(pets_class_names)),
    target_names=pets_class_names,
    zero_division=0
))

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_pets_val,
    y_pets_val_pred,
    labels=np.arange(len(pets_class_names)),
    display_labels=pets_class_names,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("Oxford-IIIT Pet — SIFT + BoW + SVM Baseline")
plt.tight_layout()
plt.show()

