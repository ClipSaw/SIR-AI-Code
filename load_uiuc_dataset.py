import numpy as np
import requests
import os
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import argparse


# List of well-known airfoils from UIUC database
POPULAR_AIRFOILS = [
    # NACA 4-digit series
    'naca0006', 'naca0009', 'naca0012', 'naca0015', 'naca0018', 'naca0021',
    'naca1408', 'naca1410', 'naca1412',
    'naca2408', 'naca2410', 'naca2412', 'naca2415', 'naca2418',
    'naca4412', 'naca4415', 'naca4418', 'naca4421', 'naca4424',
    'naca6409', 'naca6412',
    
    # NACA 5-digit series
    'naca23012', 'naca23015', 'naca23018', 'naca23021',
    
    # Clark series
    'clarky', 'clarkys', 'clarkyh',
    
    # Eppler series (good for low Re)
    'e168', 'e169', 'e171', 'e174', 'e184', 'e193',
    'e205', 'e207', 'e210', 'e211', 'e214',
    'e220', 'e221', 'e222', 'e223', 'e224',
    'e374', 'e385', 'e387', 'e388', 'e389',
    'e420', 'e423',
    
    # Selig series (low Reynolds number)
    's1210', 's1223', 's2046', 's2048', 's2091',
    's3010', 's3014', 's3021', 's4061', 's4062',
    's6063', 's7055', 's8036', 's9037',
    
    # Wortmann series
    'fx60100', 'fx63137', 'fx66s196',
    
    # Göttingen series
    'goe06', 'goe09', 'goe10', 'goe14', 'goe15',
    'goe225', 'goe228', 'goe417', 'goe420', 'goe423',
    
    # Other popular
    'ah79100c', 'aquilal', 'be50', 'boeing737c',
    'ch10', 'dae11', 'dae21', 'dae31',
    'fx74cl5140', 'gm15', 'ht12', 'ht15',
    'mh60', 'n0012sc', 'rae2822', 'rg15',
    'sd7003', 'sd7032', 'sd7037', 'sd7062',
]



def download_airfoil(airfoil_name, save_dir='airfoils'):
    """
    Download single airfoil from UIUC database
    
    Args:
        airfoil_name: Name of airfoil (e.g., 'naca2412')
        save_dir: Directory to save files
        
    Returns:
        numpy array of coordinates (N, 2) or None if failed
    """
    # Create directory if needed
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f'{airfoil_name}.dat')
    
    # Check if already downloaded
    if os.path.exists(filepath):
        try:
            return load_airfoil_file(filepath)
        except:
            pass  # Re-download if file is corrupted
    
    # Download from UIUC
    url = f'https://m-selig.ae.illinois.edu/ads/coord/{airfoil_name}.dat'
    
    try:
        response = requests.get(url, timeout=10)
        
        if response.status_code == 200:
            # Save file
            with open(filepath, 'w') as f:
                f.write(response.text)
            
            # Parse coordinates
            coords = parse_airfoil_text(response.text)
            
            if coords is not None and len(coords) > 10:
                print(f"✓ Downloaded {airfoil_name}: {len(coords)} points")
                return coords
            else:
                print(f"✗ Failed to parse {airfoil_name}")
                return None
        else:
            print(f"✗ Failed to download {airfoil_name} (HTTP {response.status_code})")
            return None
            
    except Exception as e:
        print(f"✗ Error downloading {airfoil_name}: {e}")
        return None


def parse_airfoil_text(text):
    """Parse airfoil coordinate text into numpy array"""
    lines = text.strip().split('\n')
    coords = []
    
    for line in lines[1:]:  # Skip header line
        line = line.strip()
        if not line:
            continue
        
        parts = line.split()
        if len(parts) == 2:
            try:
                x = float(parts[0])
                y = float(parts[1])
                coords.append([x, y])
            except ValueError:
                continue  # Skip non-numeric lines
    
    if len(coords) > 10:
        return np.array(coords)
    else:
        return None


def load_airfoil_file(filepath):
    """Load airfoil from saved .dat file"""
    with open(filepath, 'r') as f:
        text = f.read()
    return parse_airfoil_text(text)

def resample_airfoil(coords, num_points=100):
    """
    Resample airfoil to fixed number of points using interpolation
    
    Args:
        coords: numpy array (N, 2) - original coordinates
        num_points: target number of points
        
    Returns:
        numpy array (num_points, 2) - resampled coordinates
    """
    if len(coords) < 4:
        return None
    
    # Separate x and y
    x = coords[:, 0]
    y = coords[:, 1]
    
    # Create parameter based on cumulative chord length
    dx = np.diff(x)
    dy = np.diff(y)
    ds = np.sqrt(dx**2 + dy**2)
    s = np.concatenate([[0], np.cumsum(ds)])
    s = s / s[-1]  # Normalize to [0, 1]
    
    # Interpolate
    try:
        fx = interp1d(s, x, kind='cubic', bounds_error=False, fill_value='extrapolate')
        fy = interp1d(s, y, kind='cubic', bounds_error=False, fill_value='extrapolate')
        
        # New parameter values
        s_new = np.linspace(0, 1, num_points)
        x_new = fx(s_new)
        y_new = fy(s_new)
        
        return np.column_stack([x_new, y_new])
        
    except Exception as e:
        print(f"  Resampling failed: {e}")
        return None


def normalize_airfoil(coords):
    """
    Normalize airfoil coordinates
    - X from 0 to 1 (chord)
    - Y centered around 0
    
    Args:
        coords: numpy array (N, 2)
        
    Returns:
        numpy array (N, 2) - normalized
    """
    x = coords[:, 0]
    y = coords[:, 1]
    
    # Normalize x to [0, 1]
    x_min, x_max = x.min(), x.max()
    if x_max - x_min > 1e-6:
        x = (x - x_min) / (x_max - x_min)
    
    # Center y around 0
    y = y - y.mean()
    
    return np.column_stack([x, y])


def coords_to_gan_format(coords):
    """
    Convert (N, 2) coords to (2, N) format for GAN
    
    Args:
        coords: numpy array (N, 2) where each row is [x, y]
        
    Returns:
        numpy array (2, N) where [0] is x-coords, [1] is y-coords
    """
    return coords.T

def create_dataset(num_airfoils=200, num_points=100, save_path='airfoil_dataset.npz'):
    """
    Download and process UIUC airfoils into training dataset
    
    Args:
        num_airfoils: How many airfoils to download
        num_points: Number of points per airfoil
        save_path: Where to save the dataset
        
    Returns:
        numpy array (num_airfoils, 2, num_points)
    """
    print(f"\n{'='*60}")
    print(f"Creating UIUC Airfoil Dataset")
    print(f"{'='*60}")
    print(f"Target airfoils: {num_airfoils}")
    print(f"Points per airfoil: {num_points}")
    print(f"{'='*60}\n")
    
    dataset = []
    airfoil_names = []
    
    # Try to download requested number
    for i, name in enumerate(POPULAR_AIRFOILS):
        if len(dataset) >= num_airfoils:
            break
        
        print(f"[{i+1}/{num_airfoils}] Processing {name}...")
        
        # Download
        coords = download_airfoil(name)
        if coords is None:
            continue
        
        # Resample to fixed number of points
        coords_resampled = resample_airfoil(coords, num_points)
        if coords_resampled is None:
            continue
        
        # Normalize
        coords_normalized = normalize_airfoil(coords_resampled)
        
        # Convert to GAN format (2, N)
        coords_gan = coords_to_gan_format(coords_normalized)
        
        # Validate shape
        if coords_gan.shape == (2, num_points):
            dataset.append(coords_gan)
            airfoil_names.append(name)
        else:
            print(f"  ✗ Invalid shape: {coords_gan.shape}")
    
    # Convert to numpy array
    dataset = np.array(dataset)
    
    print(f"\n{'='*60}")
    print(f"Dataset Creation Complete!")
    print(f"{'='*60}")
    print(f"Total airfoils: {len(dataset)}")
    print(f"Shape: {dataset.shape}")
    print(f"{'='*60}\n")
    
    # Save dataset
    np.savez(save_path, 
             airfoils=dataset,
             names=airfoil_names,
             num_points=num_points)
    
    print(f"Dataset saved to: {save_path}")
    
    return dataset

def visualize_dataset(dataset, num_samples=9):
    """Plot sample airfoils from dataset"""
    num_samples = min(num_samples, len(dataset))
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    axes = axes.flatten()
    
    for i in range(num_samples):
        ax = axes[i]
        coords = dataset[i]
        
        ax.plot(coords[0, :], coords[1, :], 'b-', linewidth=2)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Airfoil {i+1}')
        ax.set_xlabel('x/c')
        ax.set_ylabel('y/c')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    print(f"Sample visualization saved to: dataset_samples.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Download UIUC airfoil dataset')
    parser.add_argument('--num_airfoils', type=int, default=200,
                       help='Number of airfoils to download')
    parser.add_argument('--num_points', type=int, default=100,
                       help='Points per airfoil')
    parser.add_argument('--output', type=str, default='airfoil_dataset.npz',
                       help='Output file path')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualization of samples')
    args = parser.parse_args()
    
    # Create dataset
    dataset = create_dataset(
        num_airfoils=args.num_airfoils,
        num_points=args.num_points,
        save_path=args.output
    )
    
    # Visualize if requested
    if args.visualize:
        print("\nCreating visualization...")
        visualize_dataset(dataset)
    
    print("\n✓ Done!")
    print(f"\nTo load this dataset in your GAN training:")
    print(f"  data = np.load('{args.output}')")
    print(f"  airfoils = data['airfoils']")
    print(f"  print(airfoils.shape)  # ({len(dataset)}, 2, {args.num_points})")


if __name__ == '__main__':
    main()
