"""
Artificial Neural Network Practical Assignment
Roll No. 8048 - Hyperparameter Tuning Experiment

Task      : binary classification of the "two moons" dataset (generated with NumPy).
Model     : neural network written from scratch in NumPy
            input(2) -> hidden layer (tanh) -> output (sigmoid), trained with mini-batch SGD.
Tuned     : learning rate, batch size, number of hidden neurons (3 values each = 27 configurations).
Measured  : validation accuracy, test accuracy and training time (seconds) for every configuration.
Libraries : Python, NumPy and Matplotlib only. No scikit-learn.

Run:  python hyperparameter_tuning.py
"""

import csv
import os
import time

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATA_SEED = 8048              # fixed seed for the dataset (roll number)
N_SAMPLES = 6000              # total points in the dataset
NOISE = 0.25                  # amount of noise in the moons
EPOCHS = 60                   # same number of epochs for every configuration
RUN_SEEDS = [0, 1, 2]         # each configuration is trained 3 times and averaged
SHOW_PLOTS = False            # set True to also open the plots on screen

LEARNING_RATES = [0.01, 0.1, 0.5]
BATCH_SIZES = [16, 64, 256]
HIDDEN_NEURONS = [4, 16, 64]

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------------
# 1. Dataset (generated with NumPy)
# ----------------------------------------------------------------------------
def make_moons(n_samples, noise, rng):
    """Two interleaving half circles (class 0 on top, class 1 below)."""
    n0 = n_samples // 2
    n1 = n_samples - n0
    t0 = rng.uniform(0, np.pi, n0)
    t1 = rng.uniform(0, np.pi, n1)
    x0 = np.column_stack([np.cos(t0), np.sin(t0)])
    x1 = np.column_stack([1 - np.cos(t1), 0.5 - np.sin(t1)])
    X = np.vstack([x0, x1]) + rng.normal(0, noise, (n_samples, 2))
    y = np.concatenate([np.zeros(n0), np.ones(n1)])
    order = rng.permutation(n_samples)
    return X[order], y[order].reshape(-1, 1)


def load_data():
    rng = np.random.default_rng(DATA_SEED)
    X, y = make_moons(N_SAMPLES, NOISE, rng)
    n_train = int(0.6 * N_SAMPLES)
    n_val = int(0.2 * N_SAMPLES)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]
    # standardise with training-set statistics only
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    return ((X_train - mean) / std, y_train,
            (X_val - mean) / std, y_val,
            (X_test - mean) / std, y_test)


# ----------------------------------------------------------------------------
# 2. Neural network (NumPy)
# ----------------------------------------------------------------------------
def init_params(n_in, n_hidden, rng):
    W1 = rng.normal(0, np.sqrt(1.0 / n_in), (n_in, n_hidden))
    b1 = np.zeros((1, n_hidden))
    W2 = rng.normal(0, np.sqrt(1.0 / n_hidden), (n_hidden, 1))
    b2 = np.zeros((1, 1))
    return [W1, b1, W2, b2]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def forward(params, X):
    W1, b1, W2, b2 = params
    a1 = np.tanh(X @ W1 + b1)          # hidden layer
    a2 = sigmoid(a1 @ W2 + b2)         # output probability
    return a1, a2


def bce_loss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(params, X, y):
    _, p = forward(params, X)
    return float(np.mean((p >= 0.5) == (y == 1)))


def sgd_step(params, Xb, yb, lr):
    """One mini-batch gradient descent update (back-propagation)."""
    W1, b1, W2, b2 = params
    m = Xb.shape[0]
    a1, a2 = forward(params, Xb)
    dz2 = (a2 - yb) / m                         # gradient of BCE + sigmoid
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0, keepdims=True)
    dz1 = (dz2 @ W2.T) * (1 - a1 ** 2)          # tanh derivative
    dW1 = Xb.T @ dz1
    db1 = dz1.sum(axis=0, keepdims=True)
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2


def train(data, lr, batch_size, n_hidden, seed, epochs=EPOCHS):
    """Train one network. Only the update loop is timed (loss tracking is excluded)."""
    X_train, y_train, X_val, y_val, X_test, y_test = data
    rng = np.random.default_rng(seed)
    params = init_params(X_train.shape[1], n_hidden, rng)
    n = X_train.shape[0]
    train_time = 0.0
    loss_history = []
    for _ in range(epochs):
        order = rng.permutation(n)
        t0 = time.perf_counter()
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            sgd_step(params, X_train[idx], y_train[idx], lr)
        train_time += time.perf_counter() - t0
        loss_history.append(bce_loss(y_train, forward(params, X_train)[1]))
    return {
        "params": params,
        "train_acc": accuracy(params, X_train, y_train),
        "val_acc": accuracy(params, X_val, y_val),
        "test_acc": accuracy(params, X_test, y_test),
        "time": train_time,
        "loss_history": loss_history,
    }


# ----------------------------------------------------------------------------
# 3. Run the experiment (grid of 27 configurations)
# ----------------------------------------------------------------------------
def run_grid(data):
    results = []
    total = len(LEARNING_RATES) * len(BATCH_SIZES) * len(HIDDEN_NEURONS)
    count = 0
    for lr in LEARNING_RATES:
        for bs in BATCH_SIZES:
            for hn in HIDDEN_NEURONS:
                runs = [train(data, lr, bs, hn, seed) for seed in RUN_SEEDS]
                count += 1
                row = {
                    "lr": lr, "batch": bs, "hidden": hn,
                    "train_acc": np.mean([r["train_acc"] for r in runs]),
                    "val_acc": np.mean([r["val_acc"] for r in runs]),
                    "val_std": np.std([r["val_acc"] for r in runs]),
                    "test_acc": np.mean([r["test_acc"] for r in runs]),
                    "time": np.mean([r["time"] for r in runs]),
                }
                results.append(row)
                print(f"[{count:2d}/{total}] lr={lr:<5} batch={bs:<4} hidden={hn:<3} "
                      f"val_acc={row['val_acc']*100:5.1f}%  time={row['time']:.2f}s")
    return results


# ----------------------------------------------------------------------------
# 4. Results table
# ----------------------------------------------------------------------------
def save_table(results):
    ranked = sorted(results, key=lambda r: (-r["val_acc"], r["time"]))
    header = ["Rank", "Learning rate", "Batch size", "Hidden neurons",
              "Train acc (%)", "Val acc (%)", "Val std (%)", "Test acc (%)", "Time (s)"]
    rows = []
    for i, r in enumerate(ranked, 1):
        rows.append([i, r["lr"], r["batch"], r["hidden"],
                     f"{r['train_acc']*100:.1f}", f"{r['val_acc']*100:.1f}",
                     f"{r['val_std']*100:.1f}", f"{r['test_acc']*100:.1f}", f"{r['time']:.2f}"])
    with open(os.path.join(OUT_DIR, "results_table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "results_table.md"), "w") as f:
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "---|" * len(header) + "\n")
        for row in rows:
            f.write("| " + " | ".join(str(c) for c in row) + " |\n")
    print("\n" + " | ".join(header))
    for row in rows:
        print(" | ".join(str(c) for c in row))
    return ranked


def pick_configs(ranked):
    best = ranked[0]
    # best trade-off: the fastest configuration within 1 percentage point of the best accuracy
    close = [r for r in ranked if r["val_acc"] >= best["val_acc"] - 0.01]
    trade = min(close, key=lambda r: r["time"])
    return best, trade


# ----------------------------------------------------------------------------
# 5. Plots
# ----------------------------------------------------------------------------
def finish(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def plot_heatmaps(results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, bs in zip(axes, BATCH_SIZES):
        grid = np.zeros((len(LEARNING_RATES), len(HIDDEN_NEURONS)))
        for i, lr in enumerate(LEARNING_RATES):
            for j, hn in enumerate(HIDDEN_NEURONS):
                r = [x for x in results if x["lr"] == lr and x["batch"] == bs and x["hidden"] == hn][0]
                grid[i, j] = r["val_acc"] * 100
        im = ax.imshow(grid, vmin=70, vmax=100, cmap="viridis")
        ax.set_xticks(range(3)); ax.set_xticklabels(HIDDEN_NEURONS)
        ax.set_yticks(range(3)); ax.set_yticklabels(LEARNING_RATES)
        ax.set_xlabel("Hidden neurons")
        if bs == BATCH_SIZES[0]:
            ax.set_ylabel("Learning rate")
        ax.set_title(f"Batch size {bs}")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center",
                        color="white" if grid[i, j] < 90 else "black", fontsize=11)
    fig.colorbar(im, ax=axes, label="Validation accuracy (%)", shrink=0.9)
    fig.suptitle("Validation accuracy for every configuration")
    plt.savefig(os.path.join(OUT_DIR, "fig2_accuracy_heatmaps.png"), dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


def plot_tradeoff(results, best, trade):
    plt.figure(figsize=(8, 5.5))
    colors = {16: "tab:red", 64: "tab:blue", 256: "tab:green"}
    for bs in BATCH_SIZES:
        sub = [r for r in results if r["batch"] == bs]
        plt.scatter([r["time"] for r in sub], [r["val_acc"] * 100 for r in sub],
                    s=[20 + r["hidden"] for r in sub], c=colors[bs], alpha=0.75,
                    label=f"batch {bs}")
    plt.scatter(best["time"], best["val_acc"] * 100, marker="*", s=350, c="gold",
                edgecolors="black", label="best accuracy", zorder=5)
    plt.scatter(trade["time"], trade["val_acc"] * 100, marker="D", s=120, c="none",
                edgecolors="black", linewidths=2, label="best trade-off", zorder=5)
    plt.xscale("log")
    plt.xlabel("Training time (s, log scale)")
    plt.ylabel("Validation accuracy (%)")
    plt.title("Accuracy vs training time (marker size = hidden neurons)")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    finish("fig3_accuracy_vs_time.png")


def plot_main_effects(results):
    names = [("lr", "Learning rate", LEARNING_RATES),
             ("batch", "Batch size", BATCH_SIZES),
             ("hidden", "Hidden neurons", HIDDEN_NEURONS)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for col, (key, label, values) in enumerate(names):
        accs = [np.mean([r["val_acc"] for r in results if r[key] == v]) * 100 for v in values]
        times = [np.mean([r["time"] for r in results if r[key] == v]) for v in values]
        axes[0, col].bar([str(v) for v in values], accs, color="tab:blue")
        axes[0, col].set_ylim(min(accs) - 5, 100)
        axes[0, col].set_ylabel("Mean validation accuracy (%)")
        axes[0, col].set_title(label)
        axes[1, col].bar([str(v) for v in values], times, color="tab:orange")
        axes[1, col].set_ylabel("Mean training time (s)")
        axes[1, col].set_xlabel(label)
        for i, (a, t) in enumerate(zip(accs, times)):
            axes[0, col].text(i, a + 0.3, f"{a:.1f}", ha="center")
            axes[1, col].text(i, t, f"{t:.2f}", ha="center", va="bottom")
    fig.suptitle("Effect of each hyperparameter (averaged over the other two)")
    finish("fig5_main_effects.png")


def plot_loss_curves(data):
    plt.figure(figsize=(7.5, 5))
    for lr in LEARNING_RATES:
        res = train(data, lr, 64, 16, seed=0)
        plt.plot(range(1, EPOCHS + 1), res["loss_history"], label=f"learning rate {lr}")
    plt.xlabel("Epoch"); plt.ylabel("Training loss (binary cross-entropy)")
    plt.title("Loss curves (batch size 64, 16 hidden neurons)")
    plt.grid(alpha=0.3); plt.legend()
    finish("fig1_loss_curves_learning_rate.png")


def plot_boundary(data, best):
    X_train, y_train, X_val, y_val, X_test, y_test = data
    res = train(data, best["lr"], best["batch"], best["hidden"], seed=0)
    xx, yy = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-3, 3, 300))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = forward(res["params"], grid)[1].reshape(xx.shape)
    plt.figure(figsize=(6.5, 5.5))
    plt.contourf(xx, yy, zz, levels=[0, 0.5, 1], colors=["#cfe3f5", "#f7d6c9"], alpha=0.8)
    plt.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.5)
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test.ravel(), cmap="coolwarm", s=12, edgecolors="none")
    plt.xlim(-3, 3); plt.ylim(-3, 3)
    plt.title(f"Decision boundary of the best configuration\n"
              f"(lr={best['lr']}, batch={best['batch']}, hidden={best['hidden']}) on the test set")
    plt.xlabel("Feature 1 (standardised)"); plt.ylabel("Feature 2 (standardised)")
    finish("fig4_decision_boundary_best.png")


def plot_dataset(data):
    X_train, y_train = data[0], data[1]
    plt.figure(figsize=(6, 5))
    plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train.ravel(), cmap="coolwarm", s=10)
    plt.title("Training data: two moons with noise")
    plt.xlabel("Feature 1 (standardised)"); plt.ylabel("Feature 2 (standardised)")
    finish("fig0_dataset.png")


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    data = load_data()
    print(f"Train/validation/test sizes: {len(data[0])}/{len(data[2])}/{len(data[4])}")
    print(f"Epochs per run: {EPOCHS}, runs per configuration: {len(RUN_SEEDS)}\n")

    results = run_grid(data)
    ranked = save_table(results)
    best, trade = pick_configs(ranked)

    print("\nBEST CONFIGURATION (highest mean validation accuracy)")
    print(f"  learning rate={best['lr']}, batch size={best['batch']}, hidden neurons={best['hidden']}")
    print(f"  validation accuracy={best['val_acc']*100:.1f}%, test accuracy={best['test_acc']*100:.1f}%, "
          f"time={best['time']:.2f}s")
    print("BEST TRADE-OFF (fastest within 1 point of the best validation accuracy)")
    print(f"  learning rate={trade['lr']}, batch size={trade['batch']}, hidden neurons={trade['hidden']}")
    print(f"  validation accuracy={trade['val_acc']*100:.1f}%, test accuracy={trade['test_acc']*100:.1f}%, "
          f"time={trade['time']:.2f}s")

    plot_dataset(data)
    plot_loss_curves(data)
    plot_heatmaps(results)
    plot_tradeoff(results, best, trade)
    plot_boundary(data, best)
    plot_main_effects(results)
    print(f"\nTable and figures saved in the '{OUT_DIR}' folder.")
