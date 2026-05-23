# AI.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ============================================================================
# Generator and Discriminator
# ============================================================================

class Generator(nn.Module):
    def __init__(self, latent_dim=100, num_points=100):
        super(Generator, self).__init__()
        self.num_points = num_points
        
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            
            nn.Linear(512, num_points * 2),
            nn.Tanh()
        )
    
    def forward(self, z):
        coords = self.model(z)
        return coords.view(z.size(0), 2, self.num_points)


class Discriminator(nn.Module):
    def __init__(self, num_points=100):
        super(Discriminator, self).__init__()
        
        self.model = nn.Sequential(
            nn.Linear(num_points * 2, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def forward(self, coords):
        coords_flat = coords.view(coords.size(0), -1)
        return self.model(coords_flat)


# ============================================================================
# Surrogate Model (for aerodynamic predictions)
# ============================================================================

class AeroSurrogate(nn.Module):
    """MLP that predicts Cl, Cd from airfoil coordinates"""
    def __init__(self, num_points=100):
        super().__init__()
        
        input_size = num_points * 2
        
        self.model = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            
            nn.Linear(128, 2)  # [Cl, Cd]
        )
    
    def forward(self, coords):
        # coords: (batch, 2, num_points)
        batch_size = coords.size(0)
        coords_flat = coords.view(batch_size, -1)
        return self.model(coords_flat)


# ============================================================================
# Loss Functions
# ============================================================================

def compute_geometric_loss(generated_coords):
    """
    Ensure proper airfoil geometry:
    - Trailing edge closure
    - Reasonable thickness (10-26%)
    """
    # Trailing edge gap
    te_gap = torch.abs(generated_coords[:, 1, 0] - generated_coords[:, 1, -1])
    
    # Thickness
    thickness = (torch.max(generated_coords[:, 1, :], dim=1)[0] - 
                 torch.min(generated_coords[:, 1, :], dim=1)[0])
    
    # Penalize if too thin or too thick
    too_thin = torch.clamp(0.10 - thickness, min=0)
    too_thick = torch.clamp(thickness - 0.26, min=0)
    
    return te_gap.mean() + (too_thin + too_thick).mean()


def compute_smoothness_loss(generated_coords):
    """
    Penalize jagged curves using second-order differences (curvature)
    """
    y_coords = generated_coords[:, 1, :]
    
    # First derivative
    first_diff = y_coords[:, 1:] - y_coords[:, :-1]
    
    # Second derivative (curvature)
    second_diff = first_diff[:, 1:] - first_diff[:, :-1]
    
    return torch.mean(second_diff ** 2)


def compute_aerodynamic_loss(generated_coords, surrogate_model, 
                            target_cl=1.5, target_cd=0.02):
    """
    Use surrogate model to predict Cl, Cd and compare to targets
    
    Args:
        generated_coords: (batch, 2, num_points)
        surrogate_model: Trained AeroSurrogate model
        target_cl: Target lift coefficient
        target_cd: Target drag coefficient
    """
    with torch.no_grad():  # Don't backprop through surrogate
        predictions = surrogate_model(generated_coords)
    
    pred_cl = predictions[:, 0]
    pred_cd = predictions[:, 1]
    
    loss_cl = torch.abs(pred_cl - target_cl)
    loss_cd = torch.abs(pred_cd - target_cd)
    
    return (loss_cl + loss_cd).mean()


# ============================================================================
# Training Function
# ============================================================================

def train_gan(generator, discriminator, real_airfoils,
              num_epochs=1000, batch_size=32,
              lambda_geom=1.0, lambda_smooth=0.5, lambda_aero=0.0,
              target_cl=1.5, target_cd=0.02,
              use_surrogate=False, surrogate_path=None):
    """
    Train the GAN
    
    Args:
        generator: Generator model
        discriminator: Discriminator model
        real_airfoils: Training data (N, 2, num_points)
        num_epochs: Number of training epochs
        batch_size: Batch size
        lambda_geom: Weight for geometric loss
        lambda_smooth: Weight for smoothness loss
        lambda_aero: Weight for aerodynamic loss
        target_cl: Target lift coefficient
        target_cd: Target drag coefficient
        use_surrogate: Whether to use surrogate model for aero loss
        surrogate_path: Path to trained surrogate model
    """
    
    # Load surrogate if using aerodynamic loss
    surrogate = None
    if use_surrogate and lambda_aero > 0:
        print("Loading surrogate model...")
        surrogate = AeroSurrogate(num_points=100)
        surrogate.load_state_dict(torch.load(surrogate_path))
        surrogate.eval()
        print("Surrogate loaded!")
    
    # Optimizers
    opt_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    # Loss function
    adversarial_loss = nn.BCELoss()
    
    # Convert to tensor
    real_airfoils = torch.FloatTensor(real_airfoils)
    
    print(f"\n{'='*60}")
    print("Starting GAN Training")
    print(f"{'='*60}")
    print(f"Epochs: {num_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Lambda geom: {lambda_geom}")
    print(f"Lambda smooth: {lambda_smooth}")
    print(f"Lambda aero: {lambda_aero}")
    print(f"Using surrogate: {use_surrogate}")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        
        # ====================================================================
        # Train Discriminator
        # ====================================================================
        opt_D.zero_grad()
        idx = np.random.randint(0, len(real_airfoils), batch_size)
        real_batch = real_airfoils[idx]

        # Get actual batch size (in case it's different)
        actual_batch_size = real_batch.size(0)
        real_labels = torch.ones(actual_batch_size, 1)
        fake_labels = torch.zeros(actual_batch_size, 1)

        real_validity = discriminator(real_batch)
        d_loss_real = adversarial_loss(real_validity, real_labels)

        z = torch.randn(actual_batch_size, 100)  # Use actual_batch_size
        fake_airfoils = generator(z)
        fake_validity = discriminator(fake_airfoils.detach())
        d_loss_fake = adversarial_loss(fake_validity, fake_labels)
        
        # Total discriminator loss
        d_loss = (d_loss_real + d_loss_fake) / 2
        
        d_loss.backward()
        opt_D.step()
        
        # ====================================================================
        # Train Generator
        # ====================================================================
        opt_G.zero_grad()
        z = torch.randn(actual_batch_size, 100)  # Use actual_batch_size
        gen_airfoils = generator(z)

        validity = discriminator(gen_airfoils)
        g_loss_adv = adversarial_loss(validity, real_labels)  # real_labels already has correct size
        
        # Geometric loss
        g_loss_geom = compute_geometric_loss(gen_airfoils)
        
        # Smoothness loss
        g_loss_smooth = compute_smoothness_loss(gen_airfoils)
        
        # Aerodynamic loss (if using surrogate)
        if surrogate is not None and lambda_aero > 0:
            g_loss_aero = compute_aerodynamic_loss(
                gen_airfoils, surrogate, target_cl, target_cd
            )
        else:
            g_loss_aero = torch.tensor(0.0)
        
        # Total generator loss
        g_loss = (g_loss_adv + 
                 lambda_geom * g_loss_geom +
                 lambda_smooth * g_loss_smooth +
                 lambda_aero * g_loss_aero)
        
        g_loss.backward()
        opt_G.step()
        
        # ====================================================================
        # Logging
        # ====================================================================
        if epoch % 50 == 0:
            print(f"Epoch [{epoch}/{num_epochs}]")
            print(f"  D Loss: {d_loss.item():.4f}")
            print(f"  G Loss: {g_loss.item():.4f}")
            print(f"    - Adversarial: {g_loss_adv.item():.4f}")
            print(f"    - Geometric: {g_loss_geom.item():.4f}")
            print(f"    - Smoothness: {g_loss_smooth.item():.4f}")
            if lambda_aero > 0:
                print(f"    - Aerodynamic: {g_loss_aero.item():.4f}")
            print()
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}\n")