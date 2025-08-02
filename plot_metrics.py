import json
import matplotlib.pyplot as plt
from evaluate import evaluate_model

# --- Load Training Losses ---
with open("loss_log.json", "r") as f:
    losses = json.load(f)

# --- Plot Training Loss ---
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(losses) + 1), losses, marker='o', linestyle='-', color='blue', label="Training Loss")
plt.title("Training Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("loss_plot.png")
plt.show()

# --- Evaluate Model for Accuracy ---
accuracy = evaluate_model()  # This will also print the accuracy

# --- Plot Test Accuracy as a Bar Chart ---
plt.figure(figsize=(4, 5))
plt.bar(["Test Accuracy"], [accuracy], color='green')
plt.ylim(0, 100)
plt.title("Test Accuracy")
plt.ylabel("Accuracy (%)")
plt.tight_layout()
plt.savefig("accuracy_plot.png")
plt.show()
