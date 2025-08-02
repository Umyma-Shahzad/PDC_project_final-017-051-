import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import DigitClassifier
import matplotlib.pyplot as plt

def evaluate_model(show_samples=True):
    # Load the trained model
    model = DigitClassifier()
    model.load_state_dict(torch.load("model_mpi.pth"))
    model.eval() #Sets the model to evaluation mode (disables dropout, batchnorm updates, 

    # Prepare test data
    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    correct = 0
    total = 0
    # Used to store first 16 sample predictions for visualization.
    all_preds = []
    all_labels = []
    all_images = []

    with torch.no_grad(): #Disables gradient computation → improves speed & reduces memory usage during evaluation.
        for data, target in test_loader:
            outputs = model(data)
            _, predicted = torch.max(outputs, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item() #Compares predictions to true labels → adds the number of correct predictions.

            if show_samples and len(all_preds) < 16:
                all_preds.extend(predicted.tolist())
                all_labels.extend(target.tolist())
                all_images.extend(data)

            if len(all_preds) >= 16:
                break

    accuracy = 100 * correct / total
    print(f"\nTest Accuracy: {accuracy:.2f}%")

    if show_samples:
        # Plot 16 predictions
        plt.figure(figsize=(10, 5))
        for i in range(16):
            plt.subplot(2, 8, i+1)
            plt.imshow(all_images[i][0], cmap='gray')
            plt.title(f"Pred: {all_preds[i]}\nTrue: {all_labels[i]}")
            plt.axis('off')
        plt.suptitle("Sample Predictions", fontsize=14)
        plt.tight_layout()
        plt.show()

    return accuracy

# Allow standalone run
if __name__ == "__main__":
    evaluate_model()
