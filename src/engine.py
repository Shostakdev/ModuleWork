import torch
import os
import numpy as np
from tqdm import tqdm
from src import config


class Trainer:
    def __init__(self, model, criterion, optimizer, model_name="model"):
        self.model = model.to(config.DEVICE)
        self.criterion = criterion
        self.optimizer = optimizer
        self.model_name = model_name
        self.best_loss = float('inf')

        if not os.path.exists(config.CHECKPOINT_DIR):
            os.makedirs(config.CHECKPOINT_DIR)

    def fit(self, train_loader, val_loader, epochs=config.EPOCHS):
        """Standard Supervised Training Loop"""
        print(f"[INFO] Starting training session: {self.model_name}")
        history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
        patience_counter = 0

        for epoch in range(epochs):
            # --- Training ---
            self.model.train()
            running_loss = 0.0

            loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=True)
            for imgs, labels in loop:
                imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE)

                self.optimizer.zero_grad()
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()
                loop.set_postfix(loss=loss.item())

            avg_train_loss = running_loss / len(train_loader)

            # --- Validation ---
            val_loss, val_acc = self.evaluate(val_loader)

            # --- Logging ---
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            print(f"   [METRICS] Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

            # --- Early Stopping ---
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                patience_counter = 0
                save_path = os.path.join(config.CHECKPOINT_DIR, f"{self.model_name}_best.pth")
                torch.save(self.model.state_dict(), save_path)
                print(f"   [SAVE] Improvement detected. Model saved.")
            else:
                patience_counter += 1
                if patience_counter >= config.PATIENCE:
                    print("[INFO] Early stopping triggered.")
                    break

        return history

    def evaluate(self, loader):
        """Evaluation loop for classification."""
        self.model.eval()
        loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(config.DEVICE), labels.to(config.DEVICE)
                outputs = self.model(imgs)
                loss += self.criterion(outputs, labels).item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        return loss / len(loader), 100 * correct / total

    def train_autoencoder(self, loader, epochs=10):
        """Unsupervised Training Loop for Autoencoder"""
        print(f"[INFO] Starting Autoencoder training...")

        for epoch in range(epochs):
            self.model.train()
            running_loss = 0.0

            loop = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=True)
            for imgs, _ in loop:
                imgs = imgs.to(config.DEVICE)

                self.optimizer.zero_grad()
                outputs = self.model(imgs)
                loss = self.criterion(outputs, imgs)  # Input is the Target
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()
                loop.set_postfix(loss=loss.item())

            print(f"   [METRICS] Epoch Loss: {running_loss / len(loader):.4f}")