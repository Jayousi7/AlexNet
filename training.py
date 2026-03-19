import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time
import matplotlib.pyplot as plt
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from dataset import get_cifar100_dataloaders
from model import AlexNet


def accuracy(output, target, topk=(1, 5)):
    """Computes the precision@k for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def plot_results(history):
    """Generates and saves a plot of the training history."""
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss', color='blue')
    plt.plot(epochs, history['val_loss'], label='Val Loss', color='red')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_top1_acc'], label='Top-1 Acc', color='green')
    plt.plot(epochs, history['val_top5_acc'], label='Top-5 Acc', color='orange')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    # Save the plot as an image file
    plt.savefig('alexnet_training_curves.png')
    plt.show()


def main():
    # --- 1. Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # The paper used a batch size of 128 [cite: 198]
    # batch_size = 128

    # Load data
    train_loader, test_loader = get_cifar100_dataloaders(
        data_dir='cifar-100',
        num_workers=6  # Adjust based on your CPU cores
    )

    # Initialize model and move to GPU
    model = AlexNet(num_classes=100).to(device)

    # --- 2. Hyperparameters & Optimizer ---
    # Multinomial logistic regression objective [cite: 117]
    criterion = nn.CrossEntropyLoss()

    # SGD with momentum 0.9 and weight decay 0.0005 [cite: 198]
    # Learning rate initialized at 0.01 [cite: 219]
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)

    # Divide learning rate by 10 when validation error stops improving [cite: 218]
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

    # Train for roughly 90 cycles (epochs) [cite: 221]
    num_epochs = 90

    # Initialize a dictionary to track metrics across epochs for visualization
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_top1_acc': [],
        'val_top5_acc': []
    }

    # --- 3. Training Loop ---
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()

        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            if (i + 1) % 100 == 0:
                print(f"Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        # --- 4. Evaluation Loop (10-Crop) ---
        model.eval()
        val_loss = 0.0
        top1_acc = 0.0
        top5_acc = 0.0

        with torch.no_grad():
            for images, labels in test_loader:
                # images shape: (Batch, 10, 3, 32, 32)
                batch_size_val, n_crops, c, h, w = images.size()

                # Reshape to (Batch * 10, 3, 32, 32) to pass through the model
                images = images.view(-1, c, h, w).to(device)
                labels = labels.to(device)

                # Forward pass
                outputs = model(images)  # shape: (Batch * 10, 100)

                # Apply Softmax BEFORE averaging, exactly as described in the paper [cite: 173]
                outputs = F.softmax(outputs, dim=1)

                # Reshape back to (Batch, 10, 100) and average over the 10 crops [cite: 173]
                outputs_avg = outputs.view(batch_size_val, n_crops, -1).mean(1)

                # Compute metrics
                # Note: CrossEntropyLoss normally expects raw logits, but since we averaged softmax probabilities,
                # we use NLLLoss with log applied for the validation loss calculation.
                loss = F.nll_loss(torch.log(outputs_avg + 1e-8), labels)
                val_loss += loss.item()

                acc1, acc5 = accuracy(outputs_avg, labels, topk=(1, 5))
                top1_acc += acc1.item()
                top5_acc += acc5.item()

        # Calculate epoch averages
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        avg_top1 = top1_acc / len(test_loader)
        avg_top5 = top5_acc / len(test_loader)

        epoch_time = time.time() - start_time

        # --- Update History Dictionary ---
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_top1_acc'].append(avg_top1)
        history['val_top5_acc'].append(avg_top5)

        print(f"\n--- Epoch {epoch + 1} Summary ---")
        print(f"Time: {epoch_time:.2f}s")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(f"Val Top-1 Acc: {avg_top1:.2f}% | Val Top-5 Acc: {avg_top5:.2f}%\n")

        # Step the scheduler based on validation loss [cite: 218]
        scheduler.step(avg_val_loss)


    # --- 5. End of Training Routine ---
    print("Training Complete! Saving final model and plotting results...")

    torch.save(model.state_dict(), 'alexnet_final_weights.pth')
    print("Model saved to 'alexnet_final_weights.pth'")

    plot_results(history)


if __name__ == '__main__':
    main()