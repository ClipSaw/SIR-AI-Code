# training.py - COMPLETE STANDALONE VERSION
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from AI import Generator, Discriminator

def compute_geometric_loss(generated_coords):
    te_gap = torch.abs(generated_coords[:, 1, 0] - generated_coords[:, 1, -1])
    thickness = (torch.max(generated_coords[:, 1, :], dim=1)[0] - 
                 torch.min(generated_coords[:, 1, :], dim=1)[0])
    too_thin = torch.clamp(0.10 - thickness, min=0)
    too_thick = torch.clamp(thickness - 0.26, min=0)
    return te_gap.mean() + (too_thin + too_thick).mean()

def compute_smoothness_loss(generated_coords):
    y_coords = generated_coords[:, 1, :]
    first_diff = y_coords[:, 1:] - y_coords[:, :-1]
    second_diff = first_diff[:, 1:] - first_diff[:, :-1]
    return torch.mean(second_diff ** 2)

def train_gan(generator, discriminator, real_airfoils, num_epochs=3000, batch_size=32,
              lambda_geom=5.0, lambda_smooth=10.0):
    opt_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    adversarial_loss = nn.BCELoss()
    real_airfoils = torch.FloatTensor(real_airfoils)
    
    print("\n" + "="*60)
    print("Starting GAN Training")
    print("="*60 + "\n")
    
    for epoch in range(num_epochs):
        opt_D.zero_grad()
        idx = np.random.randint(0, len(real_airfoils), batch_size)
        real_batch = real_airfoils[idx]
        real_labels = torch.ones(batch_size, 1)
        fake_labels = torch.zeros(batch_size, 1)
        
        real_validity = discriminator(real_batch)
        d_loss_real = adversarial_loss(real_validity, real_labels)
        
        z = torch.randn(batch_size, 100)
        fake_airfoils = generator(z)
        fake_validity = discriminator(fake_airfoils.detach())
        d_loss_fake = adversarial_loss(fake_validity, fake_labels)
        
        d_loss = (d_loss_real + d_loss_fake) / 2
        d_loss.backward()
        opt_D.step()
        
        opt_G.zero_grad()
        z = torch.randn(batch_size, 100)
        gen_airfoils = generator(z)
        
        validity = discriminator(gen_airfoils)
        g_loss_adv = adversarial_loss(validity, real_labels)
        g_loss_geom = compute_geometric_loss(gen_airfoils)
        g_loss_smooth = compute_smoothness_loss(gen_airfoils)
        
        g_loss = g_loss_adv + lambda_geom * g_loss_geom + lambda_smooth * g_loss_smooth
        g_loss.backward()
        opt_G.step()
        
        if epoch % 50 == 0:
            print(f"Epoch [{epoch}/{num_epochs}]")
            print(f"  D Loss: {d_loss.item():.4f}")
            print(f"  G Loss: {g_loss.item():.4f}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60 + "\n")

# MAIN EXECUTION
print("Loading dataset...")
data = np.load('airfoil_dataset.npz')
real_airfoils = data['airfoils']
print(f"Loaded {len(real_airfoils)} airfoils")

print("Initializing models...")
generator = Generator()
discriminator = Discriminator()

train_gan(generator, discriminator, real_airfoils, num_epochs=5000, batch_size=32,
          lambda_geom=5.0, lambda_smooth=10.0)

print("Saving models...")
torch.save(generator.state_dict(), 'generator.pth')
torch.save(discriminator.state_dict(), 'discriminator.pth')
print("Done!")