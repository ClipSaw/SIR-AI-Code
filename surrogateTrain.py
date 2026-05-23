# train_surrogate.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

class AeroSurrogateMLPv1(nn.Module):
    def __init__(self, num_points=100):
        super().__init__()
        
        input_size = num_points * 2  # x and y coordinates
        
        self.model = nn.Sequential(
            # Input layer
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            # Hidden layers
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            
            # Output layer
            nn.Linear(64, 2)  # [Cl, Cd]
        )
    
    def forward(self, coords):
        # coords shape: (batch, 2, num_points)
        # Flatten to (batch, 2*num_points)
        batch_size = coords.size(0)
        coords_flat = coords.view(batch_size, -1)
        
        # Predict [Cl, Cd]
        predictions = self.model(coords_flat)
        return predictions  # (batch, 2)
    pass

# Dataset class
class AirfoilDataset(Dataset):
    
    def __init__(self, data_file):
        data = np.load(data_file)
        
        self.coords = torch.FloatTensor(data['coords'])
        self.cl = torch.FloatTensor(data['cl'])
        self.cd = torch.FloatTensor(data['cd'])
        
        print(f"Loaded {len(self.coords)} training samples")
        print(f"Cl range: [{self.cl.min():.3f}, {self.cl.max():.3f}]")
        print(f"Cd range: [{self.cd.min():.4f}, {self.cd.max():.4f}]")
    
    def __len__(self):
        return len(self.coords)
    
    def __getitem__(self, idx):
        return self.coords[idx], torch.tensor([self.cl[idx], self.cd[idx]])


def train_surrogate(data_file='surrogate_training_data.npz',
                   num_epochs=200,
                   batch_size=16,
                   learning_rate=0.001,
                   save_path='aero_surrogate.pth'):
    
    # Load data
    dataset = AirfoilDataset(data_file)
    
    # Split into train/validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    model = AeroSurrogateMLPv1(num_points=100)
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)
    
    # Training history
    train_losses = []
    val_losses = []
    
    print(f"\n{'='*60}")
    print("Training Surrogate Model")
    print(f"{'='*60}")
    print(f"Training samples: {train_size}")
    print(f"Validation samples: {val_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"{'='*60}\n")
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for coords, targets in train_loader:
            optimizer.zero_grad()
            
            # Forward
            predictions = model(coords)
            loss = criterion(predictions, targets)
            
            # Backward
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for coords, targets in val_loader:
                predictions = model(coords)
                loss = criterion(predictions, targets)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
        
        # Print progress
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}]")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val Loss:   {val_loss:.6f}")
            print(f"  Best Val:   {best_val_loss:.6f}")
            print()
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: {save_path}")
    print(f"{'='*60}\n")
    
    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.title('Surrogate Model Training')
    plt.grid(True, alpha=0.3)
    plt.savefig('surrogate_training_curves.png', dpi=150)
    print("Training curves saved to: surrogate_training_curves.png")
    
    return model


if __name__ == "__main__":
    model = train_surrogate(
        data_file='surrogate_training_data.npz',
        num_epochs=200,
        batch_size=16,
        learning_rate=0.001,
        save_path='aero_surrogate.pth'
    )