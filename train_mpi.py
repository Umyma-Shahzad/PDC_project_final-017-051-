# This is an implementation of synchronous data-parallel training using MPI.
# Each worker sees different data but updates the same model in sync.
from model import DigitClassifier
from data_loader import get_data #parallel data loading in mpi
from mpi4py import MPI
import torch
import torch.nn as nn
import torch.optim as optim
import json

# --- MPI Setup ---
#Refers to the global MPI communicator that connects all processes.
comm = MPI.COMM_WORLD
#The ID of this process (starts from 0). Used to split data and perform tasks independently.
rank = comm.Get_rank()
#Total number of MPI processes running
size = comm.Get_size()

# --- Device Setup ---
device = torch.device("cpu")  # You can switch to GPU if needed

# --- Load Data absed on rank ---
train_loader = get_data(rank, size)

# --- Build Model ---
model = DigitClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# --- Function to Average Gradients Across Processes ---
def average_gradients(model):
    for param in model.parameters():
        if param.requires_grad:
            #Allreduce: Collects gradients from all processes, sums them, and broadcasts the sum to all.
            #Average: Each process divides the sum by the number of processes (size), ensuring that all models update with the same gradient.
            comm.Allreduce(MPI.IN_PLACE, param.grad.data.numpy(), op=MPI.SUM)
            param.grad.data /= size

# --- Training Loop ---
epochs = 15
epoch_losses = []

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data) #forward pass
        loss = criterion(output, target) #loss caluclate
        loss.backward() #backward pass

        # Synchronize gradients across all processes
        average_gradients(model)

        optimizer.step() #Updates model parameters using averaged gradients
        total_loss += loss.item() #Adds loss to total for logging.

    print(f"Rank {rank} - Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")
    epoch_losses.append(total_loss)

# --- Save Model and Losses (only on rank 0) ---
if rank == 0:
    torch.save(model.state_dict(), "model_mpi.pth") #model parameters
    print("Model saved as model_mpi.pth")

    # Save training loss to JSON for plotting
    with open("loss_log.json", "w") as f:
        json.dump(epoch_losses, f)
    print("Loss log saved as loss_log.json")


# Each MPI process:
# Gets a portion of the data.
# Builds the same model.
# Trains on its own data.
# Synchronizes gradients with others.
