import numpy as np

from .data import batches
from .optim import Adam


def cosine_schedule(step, total, warmup=0.05):
    warm = max(1, int(total * warmup))
    if step < warm:
        return (step + 1) / warm
    progress = (step - warm) / max(1, total - warm)
    return 0.5 * (1.0 + np.cos(np.pi * progress))


def train(network, dataset, epochs=40, batch_size=64, lr=3e-3, seed=0,
          imperfections=None, verbose=True, eval_every=5, fixed_device=None):
    rng = np.random.default_rng(seed)
    optimizer = Adam(network, lr=lr)
    steps_per_epoch = int(np.ceil(len(dataset.x_train) / batch_size))
    total_steps = epochs * steps_per_epoch
    step = 0
    history = []

    for epoch in range(epochs):
        losses, accuracies = [], []
        for xb, yb in batches(dataset.x_train, dataset.y_train, batch_size, rng):
            devices = fixed_device if fixed_device is not None else network.sample_devices(imperfections, rng)
            loss, accuracy = network.loss_and_grad(xb, yb, devices, imperfections, rng)
            optimizer.step(cosine_schedule(step, total_steps))
            losses.append(loss)
            accuracies.append(accuracy)
            step += 1

        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_accuracy": float(np.mean(accuracies)),
        }
        if (epoch + 1) % eval_every == 0 or epoch == epochs - 1:
            record["test_accuracy"] = network.evaluate(
                dataset.x_test, dataset.y_test, fixed_device
            )
            if verbose:
                print(
                    f"epoch {epoch + 1:3d}  loss {record['train_loss']:.4f}  "
                    f"train {record['train_accuracy']:.4f}  test {record['test_accuracy']:.4f}"
                )
        history.append(record)

    return history


def monte_carlo_accuracy(network, dataset, imperfections, trials=20, seed=0, calibrate=False):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(trials):
        devices = network.sample_devices(imperfections, rng)
        scores.append(
            network.evaluate(
                dataset.x_test, dataset.y_test, devices, imperfections, rng, calibrate
            )
        )
    scores = np.array(scores)
    return float(scores.mean()), float(scores.std()), scores
