# CNN Hyperparameters Experiment
cnn_experiment_results = []
cnn_experiment_histories = {}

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

cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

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

cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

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

cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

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

cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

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

cnn_results_df = pd.DataFrame(cnn_experiment_results)
display(cnn_results_df)

# CNN Hyperparams Analysis 
cnn_results_df = pd.DataFrame(cnn_experiment_results)

display(
    cnn_results_df.sort_values(
        ["dataset", "f1"],
        ascending=[True, False]
    ).reset_index(drop=True)
)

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
