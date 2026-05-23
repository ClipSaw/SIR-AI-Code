import torch
import torch.nn as nn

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
