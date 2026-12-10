# %% [markdown]
# ## (1) Animals-10 Dataset
#
# https://www.kaggle.com/datasets/alessiocorrado99/animals10
#
# 10 classes: Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep Spider, Squirrel

# %%
# Download dataset
# Use the supplied local copy when it is already present.
from pathlib import Path

destination = Path("../dataset/animals10/raw")

if destination.exists():
    path = None
    print("Using existing Animals-10 dataset:", destination.resolve())
else:
    import kagglehub

    path = kagglehub.dataset_download("alessiocorrado99/animals10")
    print("Path to dataset files:", path)

# %%
import shutil

if path is not None:
    source = Path(path)
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print("Dataset copied successfully!")

print("Dataset location:", destination.resolve())

# %%
import sys

sys.path.insert(0, str(Path("../dataset/animals10/raw").resolve()))

from translate import translate

# Confirm number of categories and their folder name
dataset_animals10 = Path("../dataset/animals10/raw/raw-img/")

animals10_cat = []
animals10_labels = []

for folder in sorted(dataset_animals10.iterdir()):
    if folder.is_dir():
        animals10_cat.append(folder.name)

print("Number of categories:", len(animals10_cat))

for category in animals10_cat:
    english_label = translate[category]
    animals10_labels.append(english_label)

    print(f"Italian: {category} - English: {english_label}")

# %%
# Calculate number of images in each category
animals10_counts = {}

for category in animals10_cat:

    # Get the category folder path
    category_path = dataset_animals10 / category

    count = 0

    # Count image in each catgory
    for file in category_path.iterdir():
        if file.is_file() and file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            count += 1

    english_label = translate[category]
    animals10_counts[english_label] = count

for category, count in animals10_counts.items():
    print(f"{category}: {count}")

total_images = sum(animals10_counts.values())

print("total:", total_images)

# %%
# Visualize
import matplotlib.pyplot as plt

categories = animals10_counts.keys()
counts = animals10_counts.values()

plt.figure(figsize=(12, 5))
plt.bar(categories, counts)

plt.xlabel("Animal category")
plt.ylabel("Number of images")
plt.title("Animals-10 Class Distribution")
plt.tight_layout()
plt.show()

# %%
# Display sample images
import random
from PIL import Image

random.seed(42)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle("Animals-10 Sample Images", fontsize=16)

for category, ax in zip(animals10_cat, axes.flat):

    category_path = dataset_animals10 / category

    image_files = sorted([
        file for file in category_path.iterdir()
        if file.is_file() and file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    image = Image.open(random.choice(image_files)).convert("RGB")

    ax.imshow(image)
    ax.set_title(translate[category])
    ax.axis("off")

plt.tight_layout()
plt.show()

# %%
# Check image dimension
widths = []
heights = []

for category in animals10_cat:
    category_path = dataset_animals10 / category

    for file in category_path.iterdir():
        if file.is_file() and file.suffix.lower() in [".jpg", ".jpeg", ".png"]:

            with Image.open(file) as image:
                width, height = image.size

                widths.append(width)
                heights.append(height)

# Width statistics
print("Image width:")
print("Minimum:", min(widths))
print("Maximum:", max(widths))
print("Average:", round(sum(widths) / len(widths), 2))

# Height statistics
print("\nImage height:")
print("Minimum:", min(heights))
print("Maximum:", max(heights))
print("Average:", round(sum(heights) / len(heights), 2))

print("\nTotal images inspected:", len(widths))

# %%
# Investigate image colour modes
colour_modes = {}

for category in animals10_cat:
    category_path = dataset_animals10 / category

    for file in category_path.iterdir():
        if file.is_file() and file.suffix.lower() in [".jpg", ".jpeg", ".png"]:

            with Image.open(file) as image:
                mode = image.mode

                colour_modes[mode] = colour_modes.get(mode, 0) + 1

print(colour_modes)

# %%
# Check for corrupted images
corrupted_images = []

for category in animals10_cat:
    category_path = dataset_animals10 / category

    for file in category_path.iterdir():
        if file.is_file() and file.suffix.lower() in [".jpg", ".jpeg", ".png"]:

            try:
                with Image.open(file) as image:
                    image.load()

            except (OSError, ValueError):
                corrupted_images.append(file)

print("Number of corrupted images:", len(corrupted_images))
print("Corrupted images:", corrupted_images)

# %% [markdown]
# ## (2) Oxford-lllT Pet
#
# https://www.robots.ox.ac.uk/~vgg/data/pets/
#
# 10 classes: shiba_inu, pug, samoyed, beagle, cihuahua, Sphynx, British_Shorthair, Bengal, Maine_Coon, Siamese

# %%
dataset_pets = Path("../dataset/oxford-IIIt/raw")
annotation_path = dataset_pets / "annotations" / "list.txt"

# Instead of using all 37 breeds, I will select 10 instead
selected_pets_cat = [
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

pets_counts = {}

with open(annotation_path, "r") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue

        columns = line.split()
        image_name = columns[0]
        # Split underscore for breed
        breed = image_name.rsplit("_", 1)[0]

        if breed in selected_pets_cat:
            pets_counts[breed] = pets_counts.get(breed, 0) + 1

for breed, count in pets_counts.items():
    print(f"{breed}: {count}")

print("total:", sum(pets_counts.values()))

# %%
# Check annotation consistency across all selected breeds
images_path = dataset_pets / "images"

annotated_images = set()

with open(annotation_path, "r") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue

        image_name = line.split()[0]
        breed = image_name.rsplit("_", 1)[0]

        if breed in selected_pets_cat:
            annotated_images.add(image_name)

actual_images = set()

for breed in selected_pets_cat:
    for file in images_path.glob(f"{breed}_*.jpg"):
        actual_images.add(file.stem)

extra_images = actual_images - annotated_images
missing_images = annotated_images - actual_images

print("Annotated images:", len(annotated_images))
print("Actual images:", len(actual_images))

print("Extra images:", extra_images)
print("Missing images:", missing_images)

# %%
# Visualize
categories = pets_counts.keys()
counts = pets_counts.values()

plt.figure(figsize=(12, 5))
plt.bar(categories, counts)

plt.xlabel("Pet category")
plt.ylabel("Number of images")
plt.title("Oxford-IIIT Pet Class Distribution")
plt.tight_layout()
plt.show()

# %%
# Display sample images
random.seed(42)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle("Oxford-IIIT Pet Sample Images", fontsize=16)

for breed, ax in zip(selected_pets_cat, axes.flat):

    image_files = sorted([
        file for file in images_path.glob(f"{breed}_*.jpg")
        if file.stem in annotated_images
    ])

    image = Image.open(random.choice(image_files)).convert("RGB")

    ax.imshow(image)
    ax.set_title(breed)
    ax.axis("off")

plt.tight_layout()
plt.show()

# %%
# Check image dimensions
pets_widths = []
pets_heights = []

for breed in selected_pets_cat:

    image_files = sorted(images_path.glob(f"{breed}_*.jpg"))

    for file in image_files:

        # Only include annotated images
        if file.stem not in annotated_images:
            continue

        with Image.open(file) as image:
            width, height = image.size

            pets_widths.append(width)
            pets_heights.append(height)

print("Image width:")
print("Minimum:", min(pets_widths))
print("Maximum:", max(pets_widths))
print("Average:", round(sum(pets_widths) / len(pets_widths), 2))

print("\nImage height:")
print("Minimum:", min(pets_heights))
print("Maximum:", max(pets_heights))
print("Average:", round(sum(pets_heights) / len(pets_heights), 2))

print("\nTotal images inspected:", len(pets_widths))

# %%
pets_colour_modes = {}

for breed in selected_pets_cat:
    image_files = sorted(images_path.glob(f"{breed}_*.jpg"))

    for file in image_files:

        # Exclude the unannotated image
        if file.stem not in annotated_images:
            continue

        with Image.open(file) as image:
            mode = image.mode

            pets_colour_modes[mode] = pets_colour_modes.get(mode, 0) + 1

print(pets_colour_modes)
print("Total:", sum(pets_colour_modes.values()))

# %%
# Check for corrupted images
pets_corrupted_images = []

for breed in selected_pets_cat:
    image_files = sorted(images_path.glob(f"{breed}_*.jpg"))

    for file in image_files:

        if file.stem not in annotated_images:
            continue

        try:
            with Image.open(file) as image:
                image.load()

        except (OSError, ValueError):
            pets_corrupted_images.append(file)

print("Number of corrupted images:", len(pets_corrupted_images))
print("Corrupted images:", pets_corrupted_images)

