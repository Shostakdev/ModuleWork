import matplotlib.pyplot as plt
import numpy as np
import torch
from src import config


def plot_history(history, title="Model Performance"):
    """Plots Training/Validation Loss and Accuracy."""
    epochs = range(1, len(history['val_loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title(f'{title} - Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_acc'], label='Val Accuracy', color='green')
    plt.title(f'{title} - Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    plt.show()


def visualize_reconstruction(model, loader, n=5):
    """Plots original vs reconstructed images for Autoencoder."""
    model.eval()
    imgs, _ = next(iter(loader))
    imgs = imgs[:n].to(config.DEVICE)

    with torch.no_grad():
        outputs = model(imgs)

    # Move to CPU for plotting
    imgs = imgs.cpu().numpy()
    outputs = outputs.cpu().numpy()

    plt.figure(figsize=(15, 5))
    for i in range(n):
        # Original
        ax = plt.subplot(2, n, i + 1)
        img = np.transpose(imgs[i], (1, 2, 0)) * 0.5 + 0.5
        plt.imshow(np.clip(img, 0, 1))
        plt.title("Original")
        plt.axis("off")

        # Reconstructed
        ax = plt.subplot(2, n, i + 1 + n)
        rec = np.transpose(outputs[i], (1, 2, 0)) * 0.5 + 0.5
        plt.imshow(np.clip(rec, 0, 1))
        plt.title("Reconstructed")
        plt.axis("off")
    plt.show()