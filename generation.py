# generation.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from AI import Generator

def generate_airfoils(num_airfoils=100, model_path='generator.pth', 
                     save_path='generated_airfoils.npy'):
    """
    Generate airfoils from trained generator
    
    Args:
        num_airfoils: How many to generate
        model_path: Path to trained generator
        save_path: Where to save generated airfoils
    """
    
    # Load generator
    print("Loading trained generator...")
    generator = Generator()
    generator.load_state_dict(torch.load(model_path))
    generator.eval()
    
    # Generate
    print(f"Generating {num_airfoils} airfoils...")
    with torch.no_grad():
        z = torch.randn(num_airfoils, 100)
        generated = generator(z).numpy()
    
    # Save
    np.save(save_path, generated)
    print(f"Saved to {save_path}")
    
    # Visualize samples
    print("Creating visualization...")
    num_samples = min(16, num_airfoils)
    fig, axes = plt.subplots(4, 4, figsize=(12, 10))
    axes = axes.flatten()
    
    for i in range(num_samples):
        ax = axes[i]
        coords = generated[i]
        
        ax.plot(coords[0, :], coords[1, :], 'b-', linewidth=2)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Airfoil {i+1}')
        ax.set_xlabel('x/c')
        ax.set_ylabel('y/c')
    
    plt.tight_layout()
    plt.savefig('generated_samples.png', dpi=150)
    print("Visualization saved to generated_samples.png")
    
    return generated


def export_to_dat(coords, filename):
    """
    Export single airfoil to .dat format for XFLR5
    
    Args:
        coords: (2, num_points) array
        filename: output filename
    """
    with open(filename, 'w') as f:
        f.write(f'{filename}\n')
        for i in range(coords.shape[1]):
            f.write(f'{coords[0, i]:.6f}  {coords[1, i]:.6f}\n')


def export_best_airfoils(generated_path='generated_airfoils.npy', 
                        num_to_export=20, output_dir='output_airfoils'):
    """
    Export generated airfoils to .dat files for XFLR5
    """
    import os
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load generated airfoils
    generated = np.load(generated_path)
    
    # Export
    for i in range(min(num_to_export, len(generated))):
        filename = os.path.join(output_dir, f'airfoil_{i+1:03d}.dat')
        export_to_dat(generated[i], filename)
    
    print(f"Exported {num_to_export} airfoils to {output_dir}/")


if __name__ == "__main__":
    # Generate airfoils
    generated = generate_airfoils(num_airfoils=100)
    
    # Export for XFLR5
    export_best_airfoils(num_to_export=20)
    
    print("\nDone! Next steps:")
    print("1. Check generated_samples.png")
    print("2. Test .dat files in XFLR5 (in output_airfoils/ folder)")