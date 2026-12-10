# %% [markdown]
# ## Dataset Configuration

# %%
# Import libraries
from pathlib import Path
import hashlib
import random
import numpy as np
import pandas as pd 

# Same as dataset_exploration
import sys
sys.path.insert(0, str(Path("../dataset/animals10/raw").resolve()))

from translate import translate

# animals10 dataset
animals10_dataset = Path("../dataset/animals10/raw/raw-img/")

animals10_cat = []

for folder in sorted(animals10_dataset.iterdir()):
    if folder.is_dir():
        animals10_cat.append(folder.name)

# oxfordIIIt dataset
oxfordIIIt_dataset = Path("../dataset/oxford-IIIt/raw")

selected_oxfordIIIt_dataset = [
    "shiba_inu",
    "pug",
    "samoyed",
    "beagle",
    "chihuahua",
    "Sphynx",
    "British_Shorthair",
    "Bengal",
    "Maine_Coon",
    "Siamese"
]

random.seed(42)
np.random.seed(42)

# %% [markdown]
# ## Oxford-IIIt Pet Official Dataset Partitions
#
# trainval.txt: training and validation
#
# test.txt: testing

# %%
oxford_trainval = oxfordIIIt_dataset / "annotations" / "trainval.txt"
oxford_test =  oxfordIIIt_dataset / "annotations" / "test.txt"

pets_trainval_counts = {}
pets_test_counts = {}

with open(oxford_trainval, "r") as f:
    for line in f:
        columns = line.split()
        image_name = columns[0]
        breed = image_name.rsplit("_", 1)[0]

        if breed in selected_oxfordIIIt_dataset:
            pets_trainval_counts[breed] = pets_trainval_counts.get(breed, 0) + 1

for breed, count in pets_trainval_counts.items():
    print(f"{breed}: {count}")

print("Total trainval images:", sum(pets_trainval_counts.values()))
print("\n")

with open(oxford_test, "r") as f:
    for line in f:
        columns = line.split()
        image_name = columns[0]
        breed = image_name.rsplit("_", 1)[0]
        
        if breed in selected_oxfordIIIt_dataset:
            pets_test_counts[breed] = pets_test_counts.get(breed, 0) + 1

for breed, count in pets_test_counts.items():
    print(f"{breed}: {count}")

print("Total test images:", sum(pets_test_counts.values()))

# %% [markdown]
# ## Dataset Records

# %%
# animals10 as df
animals10_records = []

for label, category in enumerate(animals10_cat):

    category_path = animals10_dataset / category
    english_label = translate[category]

    for file in sorted(category_path.iterdir()):

        if file.is_file() and file.suffix.lower() in [".jpg", ".jpeg", ".png"]:

            animals10_records.append({
                "image_path": str(file),
                "category": english_label,
                "label": label
            })

animals10_df = pd.DataFrame(animals10_records)

print(animals10_df.shape)
animals10_df.head()

# %%
# oxford-IIIt as df
pets_records = []
pets_label_mapping = {}

for label, category in enumerate(selected_oxfordIIIt_dataset):
    pets_label_mapping[category] = label

# print(pets_label_mapping)

with open(oxford_trainval, "r") as f:
    for line in f:
        columns = line.split()
        image_name = columns[0]
        breed = image_name.rsplit("_", 1)[0]

        if breed in selected_oxfordIIIt_dataset:
            image_path = oxfordIIIt_dataset / "images" / f"{image_name}.jpg"
            label = pets_label_mapping[breed]

            pets_records.append({
                "image_path": str(image_path),
                "category": breed,
                "label": label,
                "partition": "trainval"
            })

with open(oxford_test, "r") as f:
    for line in f:
        columns = line.split()
        image_name = columns[0]
        breed = image_name.rsplit("_", 1)[0]

        if breed in selected_oxfordIIIt_dataset:
            image_path = oxfordIIIt_dataset / "images" / f"{image_name}.jpg"
            label = pets_label_mapping[breed]

            pets_records.append({
                "image_path": str(image_path),
                "category": breed,
                "label": label,
                "partition": "test"
            })

pets_df = pd.DataFrame(pets_records)

print(pets_df.shape)
pets_df.head()
        

# %% [markdown]
# ## Check for Data Duplication 

# %%
# Check missing image files
animals10_missing = []

for i in animals10_df["image_path"]:
    if Path(i).exists():
        continue
    else:
        animals10_missing.append(i)

print("Number of missing animals:", len(animals10_missing))

pets_missing = []

for i in pets_df["image_path"]:
    if Path(i).exists():
        continue
    else:
        pets_missing.append(i)

print("Number of missing pets:", len(pets_missing))

# %%
# Check for identical image path
animals10_duplicates = animals10_df["image_path"].duplicated().sum()

pets_duplicates = pets_df["image_path"].duplicated().sum()

print("Animals duplicate paths:", animals10_duplicates)
print("Pets duplicate paths:", pets_duplicates)

# %% [markdown]
# ## Balanced Sampling for Each Dataset

# %%
# Balance sampling for Animals-10
# Each class 199 images 
animals10_balanced = animals10_df.groupby("category").sample(
    n=199,
    random_state=42
)

animals10_balanced = animals10_balanced.reset_index(drop=True)

print(animals10_balanced.shape)
print(animals10_balanced["category"].value_counts())

# %%
# Balance sampling for Oxford-IIIt, keep original partition
# Each class 199 images
pets_trainval_df = pets_df[pets_df["partition"] == "trainval"]
pets_test_df = pets_df[pets_df["partition"] == "test"]

# Sample 99 images per breed from trainval
pets_trainval_balanced = pets_trainval_df.groupby("category").sample(
    n=99,
    random_state=42
)

# Combine balanced trainval and original test
pets_balanced = pd.concat(
    [pets_trainval_balanced, pets_test_df],
    ignore_index=True
)

print(pets_balanced.shape)
print(pets_balanced["category"].value_counts())
print(pets_balanced["partition"].value_counts())

# %% [markdown]
# ## Training, Validation, Testing Splits 
#
# Per class: 80 training, 19 validation, 100 testing

# %%
from sklearn.model_selection import train_test_split

# trainval and test
animals10_trainval, animals10_test = train_test_split(
    animals10_balanced,
    test_size=1000,
    random_state=42,
    stratify=animals10_balanced["category"]
)

# training and validation
animals10_train, animals10_val = train_test_split(
    animals10_trainval,
    test_size=190,
    random_state=42,
    stratify=animals10_trainval["category"]
)

print("Training:", len(animals10_train))
print("Validation:", len(animals10_val))
print("Testing:", len(animals10_test))

# %%
# Preserve the official test partition
pets_test = pets_test_df.copy()

# training and validation
pets_train, pets_val = train_test_split(
    pets_trainval_balanced,
    test_size=190,
    random_state=42,
    stratify=pets_trainval_balanced["category"]
)

print("Training:", len(pets_train))
print("Validation:", len(pets_val))
print("Testing:", len(pets_test))

# %% [markdown]
# ## Save Partitions for Each Dataset

# %%
# Keep the submitted partitions untouched; save reproducibility checks separately.
splits_path = Path("../verification/splits")

animals10_splits_path = splits_path / "animals10"
pets_splits_path = splits_path / "oxford-IIIt"

animals10_splits_path.mkdir(parents=True, exist_ok=True)
pets_splits_path.mkdir(parents=True, exist_ok=True)

# %%
# Hash image bytes after sampling and splitting: this cannot affect RNG order.
# Match the image_hash schema of the authoritative partition CSVs.
for partition in (
    animals10_train, animals10_val, animals10_test,
    pets_train, pets_val, pets_test
):
    partition["image_hash"] = partition["image_path"].map(
        lambda image_path: hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    )

# Save animals
animals10_train.to_csv(animals10_splits_path / "train.csv", index=False)
animals10_val.to_csv(animals10_splits_path / "val.csv", index=False)
animals10_test.to_csv(animals10_splits_path / "test.csv", index=False)

# Save pets
pets_train.to_csv(pets_splits_path / "train.csv", index=False)
pets_val.to_csv(pets_splits_path / "val.csv", index=False)
pets_test.to_csv(pets_splits_path / "test.csv", index=False)

