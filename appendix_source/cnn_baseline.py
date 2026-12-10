# %% [markdown]
# ## CNN Baseline Model

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import time

from copy import deepcopy
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# %%
# Animals-10
animals10_splits = Path("../dataset/splits/animals10/")

animals10_train = pd.read_csv(animals10_splits / "train.csv")
animals10_val = pd.read_csv(animals10_splits / "val.csv")
animals10_test = pd.read_csv(animals10_splits / "test.csv")

# Oxford-IIIT Pet
pets_splits = Path("../dataset/splits/oxford-IIIt/")

pets_train = pd.read_csv(pets_splits / "train.csv")
pets_val = pd.read_csv(pets_splits / "val.csv")
pets_test = pd.read_csv(pets_splits / "test.csv")

# %%
print("Animals-10:")
print("Train:", animals10_train.shape)
print("Validation:", animals10_val.shape)
print("Test:", animals10_test.shape)

print("\nOxford-IIIT Pet:")
print("Train:", pets_train.shape)
print("Validation:", pets_val.shape)
print("Test:", pets_test.shape)

# %%
# Image Preprocessing and Transformations
IMAGE_SIZE = 64

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# %%
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

# %%
# Custom Dataset Class
class AnimalDataset(Dataset):

    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Retrieve image path and label
        image_path = self.df.iloc[idx]["image_path"]
        label = int(self.df.iloc[idx]["label"])

        # Load image and convert to RGB
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # Apply transformations
        if self.transform is not None:
            image = self.transform(image)

        return image, label

# %%
animals10_train_dataset = AnimalDataset(
    animals10_train,
    transform=train_transform
)

image, label = animals10_train_dataset[0]

print("Dataset size:", len(animals10_train_dataset))
print("Image shape:", image.shape)
print("Label:", label)
print("Data type:", image.dtype)

# %%
# Dataset Objects and DataLoaders
# Animals-10
animals10_val_dataset = AnimalDataset(
    animals10_val, transform=eval_transform
)

animals10_test_dataset = AnimalDataset(
    animals10_test, transform=eval_transform
)

# Oxford-IIIT Pet
pets_train_dataset = AnimalDataset(
    pets_train, transform=train_transform
)

pets_val_dataset = AnimalDataset(
    pets_val, transform=eval_transform
)

pets_test_dataset = AnimalDataset(
    pets_test, transform=eval_transform
)

# %%
BATCH_SIZE = 32

# Data loaders
# Animals-10
animals10_train_loader = DataLoader(
    animals10_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

animals10_val_loader = DataLoader(
    animals10_val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

animals10_test_loader = DataLoader(
    animals10_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Oxford-IIIT Pet
pets_train_loader = DataLoader(
    pets_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

pets_val_loader = DataLoader(
    pets_val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

pets_test_loader = DataLoader(
    pets_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# %%
images, labels = next(iter(animals10_train_loader))

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)

print("Training batches:", len(animals10_train_loader))
print("Validation batches:", len(animals10_val_loader))
print("Test batches:", len(animals10_test_loader))

# %%
# CNN Architecture
class Net(nn.Module):

    def __init__(self, hidden_size=40, num_classes=10, dropout=0.1):
        super(Net, self).__init__()

        # 1st convolution layer
        # Input: 3 x 64 x 64
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)

        # 2nd convolution layer
        # Input: 16 x 32 x 32
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)

        # 3rd convolution layer
        # Input: 32 x 32 x 32
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # 4th convolution layer
        # Input: 64 x 16 x 16
        self.conv4 = nn.Conv2d(64, 96, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(96)

        # Pooling layers
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((2, 2))

        # Fully connected layers
        self.fc1 = nn.Linear(96 * 2 * 2, hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_size, num_classes)

        # Kaiming weight initialisation
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv3.weight, nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv4.weight, nonlinearity="relu")

    def forward(self, x):

        # 1st convolution block
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 2nd convolution block
        x = F.relu(self.bn2(self.conv2(x)))

        # 3rd convolution block
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # 4th convolution block
        x = self.avg_pool(F.relu(self.bn4(self.conv4(x))))

        # Flatten feature maps
        x = torch.flatten(x, start_dim=1)

        # Fully connected layer
        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        # Output class logits
        x = self.fc2(x)

        return x

# %%
# Set random seeds for reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Select available hardware
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Device:", device)

# %%
model = Net(
    hidden_size=40,
    num_classes=10,
    dropout=0.1
).to(device)

print(model)

total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", total_params)

# %%
# Training and Validation
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:

        # Move data to device
        images = images.to(device)
        labels = labels.to(device)

        # Reset gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Record loss
        running_loss += loss.item() * images.size(0)

        # Record correct predictions
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy

# %%
def evaluate_model(model, dataloader, criterion, device):
    model.eval()

    running_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in dataloader:

            images = images.to(device)
            labels = labels.to(device)

            # Forward propagation
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    results = {
        "loss": running_loss / len(all_labels),
        "accuracy": accuracy_score(
            all_labels, all_predictions
        ),
        "precision": precision_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        ),
        "recall": recall_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        ),
        "f1": f1_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        )
    }

    return results, all_labels, all_predictions

# %%
# animals10 baseline
EPOCHS = 20
LEARNING_RATE = 0.001
HIDDEN_SIZE = 40
DROPOUT = 0.1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

animals10_model = Net(
    hidden_size=HIDDEN_SIZE,
    num_classes=10,
    dropout=DROPOUT
).to(device)

criterion = nn.CrossEntropyLoss()

animals10_optimizer = optim.Adam(
    animals10_model.parameters(),
    lr=LEARNING_RATE
)

animals10_history = []

# %%
best_val_f1 = -1.0
best_epoch = 0
best_model_state = None

start_time = time.perf_counter()

for epoch in range(EPOCHS):

    epoch_start = time.perf_counter()

    # Training
    train_loss, train_accuracy = train_one_epoch(
        animals10_model,
        animals10_train_loader,
        criterion,
        animals10_optimizer,
        device
    )

    # Validation
    val_results, _, _ = evaluate_model(
        animals10_model,
        animals10_val_loader,
        criterion,
        device
    )

    # Record learning history
    animals10_history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_results["loss"],
        "val_accuracy": val_results["accuracy"],
        "val_precision": val_results["precision"],
        "val_recall": val_results["recall"],
        "val_f1": val_results["f1"],
        "epoch_time": time.perf_counter() - epoch_start
    })

    # Preserve the best validation model
    if val_results["f1"] > best_val_f1:
        best_val_f1 = val_results["f1"]
        best_epoch = epoch + 1
        best_model_state = deepcopy(
            animals10_model.state_dict()
        )

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.4f} | "
        f"Val Loss: {val_results['loss']:.4f} | "
        f"Val Acc: {val_results['accuracy']:.4f} | "
        f"Val F1: {val_results['f1']:.4f}"
    )

animals10_training_time = time.perf_counter() - start_time

# Restore the best validation model
animals10_model.load_state_dict(best_model_state)

print(f"\nBest epoch: {best_epoch}")
print(f"Best validation F1: {best_val_f1:.4f}")
print(f"Total time: {animals10_training_time:.2f} seconds")

# %%
animals10_history_df = pd.DataFrame(animals10_history)
display(animals10_history_df)

# %%
def train_cnn(model, train_loader, val_loader,
              criterion, optimizer, device, epochs):

    history = []
    best_val_f1 = -1.0
    best_epoch = 0
    best_model_state = None

    start_time = time.perf_counter()

    for epoch in range(epochs):

        epoch_start = time.perf_counter()

        # Training
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Validation
        val_results, _, _ = evaluate_model(
            model, val_loader, criterion, device
        )

        # Record learning history
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_results["loss"],
            "val_accuracy": val_results["accuracy"],
            "val_precision": val_results["precision"],
            "val_recall": val_results["recall"],
            "val_f1": val_results["f1"],
            "epoch_time": time.perf_counter() - epoch_start
        })

        # Save best validation checkpoint
        if val_results["f1"] > best_val_f1:
            best_val_f1 = val_results["f1"]
            best_epoch = epoch + 1
            best_model_state = deepcopy(model.state_dict())

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_results['loss']:.4f} | "
            f"Val Acc: {val_results['accuracy']:.4f} | "
            f"Val F1: {val_results['f1']:.4f}"
        )

    training_time = time.perf_counter() - start_time

    # Restore best model
    model.load_state_dict(best_model_state)

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation F1: {best_val_f1:.4f}")
    print(f"Total time: {training_time:.2f} seconds")

    return model, history, best_epoch, training_time

# %%
# oxford-IIIT pet baseline
# Reset random seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Initialise a fresh CNN
pets_model = Net(
    hidden_size=HIDDEN_SIZE,
    num_classes=10,
    dropout=DROPOUT
).to(device)

# Initialise optimiser
pets_optimizer = optim.Adam(
    pets_model.parameters(),
    lr=LEARNING_RATE
)

# %%
pets_model, pets_history, pets_best_epoch, pets_training_time = train_cnn(
    model=pets_model,
    train_loader=pets_train_loader,
    val_loader=pets_val_loader,
    criterion=criterion,
    optimizer=pets_optimizer,
    device=device,
    epochs=EPOCHS
)

# %%
pets_history_df = pd.DataFrame(pets_history)
display(pets_history_df)

# %%
# Submitted CSVs and figures are read-only; send new outputs to verification.
results_path = Path("../verification/results")
results_path.mkdir(parents=True, exist_ok=True)

animals10_history_df.to_csv(
    results_path / "animals10_cnn_baseline_history.csv",
    index=False
)

pets_history_df.to_csv(
    results_path / "pets_cnn_baseline_history.csv",
    index=False
)

# %%
# Never replace the original baseline or experimental checkpoints.
cache_path = Path("../verification/cache")
cache_path.mkdir(parents=True, exist_ok=True)

torch.save(
    animals10_model.state_dict(),
    cache_path / "animals10_cnn_baseline.pth"
)

torch.save(
    pets_model.state_dict(),
    cache_path / "pets_cnn_baseline.pth"
)

# %%
animals10_best = animals10_history_df.loc[
    animals10_history_df["val_f1"].idxmax()
].copy()

pets_best = pets_history_df.loc[
    pets_history_df["val_f1"].idxmax()
].copy()

animals10_best["dataset"] = "Animals-10"
pets_best["dataset"] = "Oxford-IIIT Pet"

cnn_baseline_results = pd.DataFrame([
    animals10_best,
    pets_best
]).reset_index(drop=True)

cnn_baseline_results.to_csv(
    results_path / "cnn_baseline_results.csv",
    index=False
)

display(cnn_baseline_results)

# %% [markdown]
# ## CNN Hyperparameters Experiment

# %%
# Compare one hyperparameter at a time against the 20-epoch baseline.
# The settings tested below are preserved in their experiment loops.
cnn_experiment_results = []
cnn_experiment_histories = {}

# %%
baseline_datasets = [
    ("Animals-10", animals10_history_df, animals10_training_time),
    ("Oxford-IIIT Pet", pets_history_df, pets_training_time)
]

for dataset_name, history_df, training_time in baseline_datasets:

    # Retrieve best validation epoch
    best = history_df.loc[history_df["val_f1"].idxmax()]

    cnn_experiment_results.append({
        "dataset": dataset_name,
        "experiment": "baseline",
        "learning_rate": 0.001,
        "hidden_size": 40,
        "dropout": 0.1,
        "batch_size": 32,
        "epochs": 20,
        "best_epoch": int(best["epoch"]),
        "accuracy": best["val_accuracy"],
        "precision": best["val_precision"],
        "recall": best["val_recall"],
        "f1": best["val_f1"],
        "training_time": training_time
    })

cnn_experiment_histories[("Animals-10", "baseline")] = (
    animals10_history_df.copy()
)

cnn_experiment_histories[("Oxford-IIIT Pet", "baseline")] = (
    pets_history_df.copy()
)

cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

# %%
# Reusable CNN 
def run_cnn_experiment(
    dataset_name,
    experiment_name,
    train_dataset,
    val_dataset,
    learning_rate=0.001,
    hidden_size=40,
    dropout=0.1,
    batch_size=32,
    epochs=20
):
    # Reset random seeds
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    # Initialise a fresh model
    model = Net(
        hidden_size=hidden_size,
        num_classes=10,
        dropout=dropout
    ).to(device)

    # Initialise loss function and optimiser
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    # Train model
    model, history, best_epoch, training_time = train_cnn(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        epochs
    )

    # Convert history into DataFrame
    history_df = pd.DataFrame(history)

    # Retrieve best checkpoint metrics
    best = history_df.loc[history_df["val_f1"].idxmax()]

    # Record experiment results
    results = {
        "dataset": dataset_name,
        "experiment": experiment_name,
        "learning_rate": learning_rate,
        "hidden_size": hidden_size,
        "dropout": dropout,
        "batch_size": batch_size,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "accuracy": best["val_accuracy"],
        "precision": best["val_precision"],
        "recall": best["val_recall"],
        "f1": best["val_f1"],
        "training_time": training_time
    }

    return model, results, history_df

# %%
# Learning rate experiment
cnn_datasets = [
    (
        "Animals-10",
        animals10_train_dataset,
        animals10_val_dataset
    ),
    (
        "Oxford-IIIT Pet",
        pets_train_dataset,
        pets_val_dataset
    )
]

# %%
for dataset_name, train_dataset, val_dataset in cnn_datasets:

    for lr in [0.0001, 0.01]:

        experiment_name = f"learning_rate_{lr}"

        print(f"\nRunning {dataset_name}: LR={lr}")
        print("=" * 60)

        model, results, history_df = run_cnn_experiment(
            dataset_name=dataset_name,
            experiment_name=experiment_name,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=lr,
            hidden_size=40,
            dropout=0.1,
            batch_size=32,
            epochs=20
        )

        # Store experimental results
        cnn_experiment_results.append(results)

        # Store learning history
        cnn_experiment_histories[
            (dataset_name, experiment_name)
        ] = history_df

        # Save trained model weights
        torch.save(
            model.state_dict(),
            cache_path / f"{dataset_name}_{experiment_name}.pth"
        )

# %%
cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

# %%
# Hideen layer experiment
for dataset_name, train_dataset, val_dataset in cnn_datasets:

    for hidden_size in [20, 80]:

        experiment_name = f"hidden_size_{hidden_size}"

        print(f"\nRunning {dataset_name}: Hidden size={hidden_size}")
        print("=" * 60)

        model, results, history_df = run_cnn_experiment(
            dataset_name=dataset_name,
            experiment_name=experiment_name,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=0.001,
            hidden_size=hidden_size,
            dropout=0.1,
            batch_size=32,
            epochs=20
        )

        # Store experimental results
        cnn_experiment_results.append(results)

        # Store learning history
        cnn_experiment_histories[
            (dataset_name, experiment_name)
        ] = history_df

        # Save model weights
        torch.save(
            model.state_dict(),
            cache_path / f"{dataset_name}_{experiment_name}.pth"
        )

# %%
cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

# %%
# Dropout experiment
for dataset_name, train_dataset, val_dataset in cnn_datasets:

    for dropout in [0.0, 0.3]:

        experiment_name = f"dropout_{dropout}"

        print(f"\nRunning {dataset_name}: Dropout={dropout}")
        print("=" * 60)

        model, results, history_df = run_cnn_experiment(
            dataset_name=dataset_name,
            experiment_name=experiment_name,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=0.001,
            hidden_size=40,
            dropout=dropout,
            batch_size=32,
            epochs=20
        )

        # Store experimental results
        cnn_experiment_results.append(results)

        # Store learning history
        cnn_experiment_histories[
            (dataset_name, experiment_name)
        ] = history_df

        # Save model weights
        torch.save(
            model.state_dict(),
            cache_path / f"{dataset_name}_{experiment_name}.pth"
        )

# %%
cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

# %%
# Batch size
for dataset_name, train_dataset, val_dataset in cnn_datasets:

    for batch_size in [16, 64]:

        experiment_name = f"batch_size_{batch_size}"

        print(f"\nRunning {dataset_name}: Batch size={batch_size}")
        print("=" * 60)

        model, results, history_df = run_cnn_experiment(
            dataset_name=dataset_name,
            experiment_name=experiment_name,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=0.001,
            hidden_size=40,
            dropout=0.1,
            batch_size=batch_size,
            epochs=20
        )

        # Store experimental results
        cnn_experiment_results.append(results)

        # Store learning history
        cnn_experiment_histories[
            (dataset_name, experiment_name)
        ] = history_df

        # Save model weights
        torch.save(
            model.state_dict(),
            cache_path / f"{dataset_name}_{experiment_name}.pth"
        )

# %%
cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

# %%
# Epoch experiment
for dataset_name, train_dataset, val_dataset in cnn_datasets:

    for epochs in [10, 40]:

        experiment_name = f"epochs_{epochs}"

        print(f"\nRunning {dataset_name}: Epochs={epochs}")
        print("=" * 60)

        model, results, history_df = run_cnn_experiment(
            dataset_name=dataset_name,
            experiment_name=experiment_name,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=0.001,
            hidden_size=40,
            dropout=0.1,
            batch_size=32,
            epochs=epochs
        )

        # Store experimental results
        cnn_experiment_results.append(results)

        # Store learning history
        cnn_experiment_histories[
            (dataset_name, experiment_name)
        ] = history_df

        # Save model weights
        torch.save(
            model.state_dict(),
            cache_path / f"{dataset_name}_{experiment_name}.pth"
        )

# %%
cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

# %%
# CNN Hyperparams Analysis 
cnn_results_df = pd.DataFrame(cnn_experiment_results)

display(
    cnn_results_df.sort_values(
        ["dataset", "f1"],
        ascending=[True, False]
    ).reset_index(drop=True)
)

# %%
hyperparameters = {
    "learning_rate": "Learning Rate",
    "hidden_size": "Hidden Layer Size",
    "dropout": "Dropout",
    "batch_size": "Batch Size",
    "epochs": "Number of Epochs"
}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

axes = axes.flatten()

for i, (param, title) in enumerate(hyperparameters.items()):

    subset = cnn_results_df[
        (cnn_results_df["experiment"] == "baseline") |
        (cnn_results_df["experiment"].str.startswith(f"{param}_"))
    ]

    for dataset_name in cnn_results_df["dataset"].unique():

        data = subset[
            subset["dataset"] == dataset_name
        ].sort_values(param)

        axes[i].plot(
            data[param].astype(str),
            data["f1"] * 100,
            marker="o",
            linewidth=2,
            label=dataset_name
        )

    axes[i].set_title(title)
    axes[i].set_xlabel(title)
    axes[i].set_ylabel("Validation Macro F1 (%)")
    axes[i].grid(alpha=0.3)
    axes[i].legend()

axes[5].axis("off")

plt.tight_layout()

plt.savefig(
    results_path / "cnn_hyperparameter_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
cnn_results_df.to_csv(
    results_path / "cnn_hyperparameter_results.csv",
    index=False
)

all_histories = []

for (dataset_name, experiment_name), history in (
    cnn_experiment_histories.items()
):
    history_copy = history.copy()
    history_copy["dataset"] = dataset_name
    history_copy["experiment"] = experiment_name

    all_histories.append(history_copy)

cnn_all_histories_df = pd.concat(
    all_histories,
    ignore_index=True
)

cnn_all_histories_df.to_csv(
    results_path / "cnn_all_learning_histories.csv",
    index=False
)

# %%
# Final CNN chosen hyperparameters
selected_experiments = {
    "Animals-10": "epochs_40",
    "Oxford-IIIT Pet": "epochs_40"
}

cnn_selected_results = cnn_results_df[
    cnn_results_df.apply(
        lambda row: row["experiment"] ==
        selected_experiments[row["dataset"]],
        axis=1
    )
].copy().reset_index(drop=True)

display(cnn_selected_results)

# %%
final_cnn_models = {}

for _, config in cnn_selected_results.iterrows():

    dataset_name = config["dataset"]
    experiment_name = config["experiment"]

    # Reconstruct the model architecture
    model = Net(
        hidden_size=int(config["hidden_size"]),
        num_classes=10,
        dropout=float(config["dropout"])
    ).to(device)

    # Load the saved checkpoint
    model_path = cache_path / (
        f"{dataset_name}_{experiment_name}.pth"
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    final_cnn_models[dataset_name] = model

    print(f"Loaded: {dataset_name}")
    print(f"Best epoch: {config['best_epoch']}")
    print(f"Validation F1: {config['f1']:.4f}")
    print("-" * 40)

# %%
# Evaluation final on test dataset
cnn_test_loaders = {
    "Animals-10": animals10_test_loader,
    "Oxford-IIIT Pet": pets_test_loader
}

cnn_test_results = []
cnn_test_predictions = {}

criterion = nn.CrossEntropyLoss()

for dataset_name, model in final_cnn_models.items():

    test_loader = cnn_test_loaders[dataset_name]

    results, y_true, y_pred = evaluate_model(
        model,
        test_loader,
        criterion,
        device
    )

    # Record test metrics
    cnn_test_results.append({
        "dataset": dataset_name,
        "method": "CNN",
        "accuracy": results["accuracy"],
        "precision": results["precision"],
        "recall": results["recall"],
        "f1": results["f1"],
        "loss": results["loss"]
    })

    # Confusion matrices
    cnn_test_predictions[dataset_name] = {
        "y_true": y_true,
        "y_pred": y_pred
    }

    print(f"\n{dataset_name}")
    print("=" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

# %%
cnn_test_results_df = pd.DataFrame(cnn_test_results)

display(cnn_test_results_df)

# %%
cnn_test_results_df.to_csv(
    results_path / "cnn_test_results.csv",
    index=False
)

# %%
cnn_class_names = {
    "Animals-10": [
        "dog",
        "horse",
        "elephant",
        "butterfly",
        "chicken",
        "cat",
        "cow",
        "sheep",
        "spider",
        "squirrel"
    ],
    "Oxford-IIIT Pet": [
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
}

# %%
cnn_classification_reports = {}

for dataset_name, predictions in cnn_test_predictions.items():

    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]

    print(f"\n{dataset_name} — CNN Classification Report")
    print("=" * 60)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(10)),
            target_names=cnn_class_names[dataset_name],
            zero_division=0
        )
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(10)),
        target_names=cnn_class_names[dataset_name],
        output_dict=True,
        zero_division=0
    )

    cnn_classification_reports[dataset_name] = (
        pd.DataFrame(report).transpose()
    )

# %%
for dataset_name, predictions in cnn_test_predictions.items():

    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay.from_predictions(
        predictions["y_true"],
        predictions["y_pred"],
        labels=list(range(10)),
        display_labels=cnn_class_names[dataset_name],
        cmap="Blues",
        xticks_rotation=45,
        colorbar=True,
        ax=ax
    )

    ax.set_title(f"{dataset_name} — CNN Test Confusion Matrix")

    plt.tight_layout()

    filename = (
        "animals10_cnn_test_cm.png"
        if dataset_name == "Animals-10"
        else "pets_cnn_test_cm.png"
    )

    plt.savefig(
        results_path / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

# %%
for dataset_name, report_df in cnn_classification_reports.items():

    filename = (
        "animals10_cnn_classification_report.csv"
        if dataset_name == "Animals-10"
        else "pets_cnn_classification_report.csv"
    )

    report_df.to_csv(results_path / filename)

# %%
# Finalise CNN experiment
for dataset_name, predictions in cnn_test_predictions.items():

    predictions_df = pd.DataFrame({
        "true_label": predictions["y_true"],
        "predicted_label": predictions["y_pred"]
    })

    predictions_df["true_category"] = (
        predictions_df["true_label"]
        .map(dict(enumerate(cnn_class_names[dataset_name])))
    )

    predictions_df["predicted_category"] = (
        predictions_df["predicted_label"]
        .map(dict(enumerate(cnn_class_names[dataset_name])))
    )

    predictions_df["correct"] = (
        predictions_df["true_label"] ==
        predictions_df["predicted_label"]
    )

    filename = (
        "animals10_cnn_test_predictions.csv"
        if dataset_name == "Animals-10"
        else "pets_cnn_test_predictions.csv"
    )

    predictions_df.to_csv(
        results_path / filename,
        index=False
    )

# %%
df = pd.read_csv(results_path / "cnn_hyperparameter_results.csv")

experiments = [
    ("learning_rate", [0.0001, 0.001, 0.01], "Learning Rate"),
    ("hidden_size", [20, 40, 80], "Hidden Layer Size"),
    ("dropout", [0.0, 0.1, 0.3], "Dropout"),
    ("batch_size", [16, 32, 64], "Batch Size"),
    ("epochs", [10, 20, 40], "Epochs")
]

fig, axes = plt.subplots(
    2, 3, figsize=(10, 5.5), sharey=True
)

axes = axes.flatten()

for ax, (parameter, order, title) in zip(axes, experiments):

    # Include ONLY baseline and relevant experiments
    data = df[
        (df["experiment"] == "baseline") |
        (df["experiment"].str.startswith(parameter + "_"))
    ]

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
    ax.set_ylim(0, 60)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Validation Macro F1 (%)")
axes[3].set_ylabel("Validation Macro F1 (%)")

# Use the empty subplot for the legend
handles, labels = axes[0].get_legend_handles_labels()

axes[5].axis("off")
axes[5].legend(
    handles, labels,
    loc="center",
    frameon=False
)

plt.tight_layout()

plt.savefig(
    results_path / "cnn_hyperparameter_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
history = pd.read_csv(results_path / "cnn_all_learning_histories.csv")

# Select only the final 40-epoch experiments
selected = history[history["experiment"] == "epochs_40"].copy()

datasets = ["Animals-10", "Oxford-IIIT Pet"]

fig, axes = plt.subplots(
    2, 2, figsize=(8, 5.5),
    sharex=True, sharey="row"
)

for i, dataset in enumerate(datasets):

    data = selected[
        selected["dataset"] == dataset
    ].sort_values("epoch")

    # Ensure we have exactly one record per epoch
    assert data["epoch"].tolist() == list(range(1, 41))

    # Select best checkpoint using validation macro F1
    best_epoch = data.loc[data["val_f1"].idxmax(), "epoch"]

    # Training and validation loss
    axes[0, i].plot(
        data["epoch"], data["train_loss"],
        color="#477BA8", label="Training"
    )

    axes[0, i].plot(
        data["epoch"], data["val_loss"],
        color="#E6A15C", label="Validation"
    )

    axes[0, i].set_title(dataset, fontsize=11)

    # Training and validation accuracy
    axes[1, i].plot(
        data["epoch"], data["train_accuracy"] * 100,
        color="#477BA8"
    )

    axes[1, i].plot(
        data["epoch"], data["val_accuracy"] * 100,
        color="#E6A15C"
    )

    # Mark selected checkpoint
    for ax in axes[:, i]:

        ax.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"Selected checkpoint"
        )

        ax.grid(alpha=0.25, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(1, 40)
        ax.set_xticks([1, 10, 20, 30, 40])

    axes[1, i].set_xlabel("Epoch")
    axes[1, i].set_ylim(0, 100)

axes[0, 0].set_ylabel("Cross-entropy loss")
axes[1, 0].set_ylabel("Accuracy (%)")

# Shared legend
handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=9
)

plt.tight_layout(rect=[0, 0.07, 1, 1])

plt.savefig(
    results_path / "cnn_learning_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
columns = [
    "dataset",
    "epoch",
    "train_loss",
    "val_loss",
    "train_accuracy",
    "val_accuracy",
    "val_f1"
]

for dataset in datasets:

    data = selected[
        selected["dataset"] == dataset
    ].sort_values("epoch")

    best_epoch = data.loc[data["val_f1"].idxmax(), "epoch"]

    print(f"\n{dataset}")
    print(f"Best checkpoint: Epoch {best_epoch}")

    display(
        data[
            data["epoch"].isin(
                [1, 10, 20, best_epoch, 40]
            )
        ][columns].round(4)
    )

