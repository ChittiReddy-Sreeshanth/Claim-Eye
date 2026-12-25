import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.optim import lr_scheduler
import matplotlib.pyplot as plt

def main():
    # -----------------------------
    # Configuration
    # -----------------------------
    data_dir = "data3a"
    train_dir = os.path.join(data_dir, "training")
    val_dir = os.path.join(data_dir, "validation")
    model_save_path = "models/severity_model.pth"

    num_classes = 3  # Minor, Moderate, Major
    batch_size = 8
    num_epochs = 20
    learning_rate = 1e-3

    # -----------------------------
    # Data Augmentation & Normalization
    # -----------------------------
    data_transforms = {
        "training": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
        "validation": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {
        "training": datasets.ImageFolder(train_dir, data_transforms["training"]),
        "validation": datasets.ImageFolder(val_dir, data_transforms["validation"]),
    }

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=0)
        for x in ["training", "validation"]
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ["training", "validation"]}
    class_names = image_datasets["training"].classes
    print(f"Detected severity classes: {class_names}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # -----------------------------
    # Model Setup (ResNet18)
    # -----------------------------
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    # -----------------------------
    # Training Function
    # -----------------------------
    def train_model(model, criterion, optimizer, scheduler, num_epochs=20):
        since = time.time()
        best_model_wts = copy.deepcopy(model.state_dict())
        best_acc = 0.0
        history = {"training_loss": [], "validation_loss": [], "training_acc": [], "validation_acc": []}

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 25)

            for phase in ["training", "validation"]:
                model.train() if phase == "training" else model.eval()
                running_loss, running_corrects = 0.0, 0

                for inputs, labels in dataloaders[phase]:
                    inputs, labels = inputs.to(device), labels.to(device)
                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == "training"):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)
                        if phase == "training":
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)

                if phase == "training":
                    scheduler.step()

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]
                history[f"{phase}_loss"].append(epoch_loss)
                history[f"{phase}_acc"].append(epoch_acc.item())
                print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

                if phase == "validation" and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

        time_elapsed = time.time() - since
        print(f"\nTraining complete in {time_elapsed//60:.0f}m {time_elapsed%60:.0f}s")
        print(f"Best Val Acc: {best_acc:.4f}")

        # Load best model weights
        model.load_state_dict(best_model_wts)

        # Plot Training Curves
        try:
            epochs_range = range(1, len(history['training_acc']) + 1)
            plt.figure(figsize=(12,5))
            # Accuracy
            plt.subplot(1,2,1)
            plt.plot(epochs_range, history['training_acc'], label='Train Acc', marker='o')
            plt.plot(epochs_range, history['validation_acc'], label='Val Acc', marker='o')
            plt.title("Accuracy per Epoch")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.legend()
            plt.grid(True)
            # Loss
            plt.subplot(1,2,2)
            plt.plot(epochs_range, history['training_loss'], label='Train Loss', marker='o')
            plt.plot(epochs_range, history['validation_loss'], label='Val Loss', marker='o')
            plt.title("Loss per Epoch")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"(Skipping plot due to: {e})")

        return model

    # -----------------------------
    # Train + Save Model
    # -----------------------------
    model = train_model(model, criterion, optimizer, scheduler, num_epochs)
    torch.save(model.state_dict(), model_save_path)
    print(f"\nSeverity Model saved at: {model_save_path}")

if __name__ == "__main__":
    main()
