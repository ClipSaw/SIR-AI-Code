# xfoil.py
import subprocess
import numpy as np
import os
import matplotlib.pyplot as plt

class XFOILAnalyzer:
    """
    Run XFOIL analysis on airfoils
    """
    
    def __init__(self, reynolds=100000, max_iter=100):
        self.reynolds = reynolds
        self.max_iter = max_iter
    
    def analyze_airfoil(self, coords, alpha):
        """
        Analyze single airfoil at given alpha
        
        Args:
            coords: (2, N) array - [x, y]
            alpha: Angle of attack (degrees)
            
        Returns:
            (Cl, Cd, Cm) or (None, None, None)
        """
        
        # Write coordinates to file
        with open('temp_airfoil.dat', 'w') as f:
            f.write('Temporary Airfoil\n')
            for i in range(coords.shape[1]):
                f.write(f'{coords[0, i]:.6f} {coords[1, i]:.6f}\n')
        
        # XFOIL command script
        commands = f"""LOAD temp_airfoil.dat
PANE
OPER
VISC {self.reynolds}
ITER {self.max_iter}
PACC
polar_output.txt

ALFA {alpha}

QUIT
"""
        
        with open('xfoil_input.txt', 'w') as f:
            f.write(commands)
        
        # Run XFOIL
        try:
            subprocess.run(
                ['xfoil'],
                stdin=open('xfoil_input.txt'),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30
            )
            
            # Parse output
            if os.path.exists('polar_output.txt'):
                with open('polar_output.txt', 'r') as f:
                    lines = f.readlines()
                
                # Find data (skip header lines)
                for line in lines:
                    if line.strip() and not line.startswith('-'):
                        parts = line.split()
                        if len(parts) >= 7:
                            try:
                                cl = float(parts[1])
                                cd = float(parts[2])
                                cm = float(parts[4])
                                return cl, cd, cm
                            except ValueError:
                                continue
            
            return None, None, None
            
        except Exception as e:
            print(f"XFOIL error: {e}")
            return None, None, None
    
    def batch_analyze(self, airfoils, alpha=10):
        """
        Analyze multiple airfoils
        
        Args:
            airfoils: (N, 2, num_points) array
            alpha: Angle of attack
            
        Returns:
            List of dicts with results
        """
        results = []
        
        for i, coords in enumerate(airfoils):
            print(f"Analyzing airfoil {i+1}/{len(airfoils)}...", end=' ')
            
            cl, cd, cm = self.analyze_airfoil(coords, alpha)
            
            if cl is not None:
                cl_cd = cl / cd if cd > 0 else 0
                results.append({
                    'id': i,
                    'cl': cl,
                    'cd': cd,
                    'cm': cm,
                    'cl_cd': cl_cd
                })
                print(f"✓ Cl={cl:.3f}, Cd={cd:.4f}, Cl/Cd={cl_cd:.1f}")
            else:
                print("✗ Failed")
        
        return results


def visualize_results(results, save_path='xfoil_results.png'):
    """
    Create plots of XFOIL analysis results
    """
    if not results:
        print("No results to visualize!")
        return
    
    # Extract data
    cl_values = [r['cl'] for r in results]
    cd_values = [r['cd'] for r in results]
    cl_cd_values = [r['cl_cd'] for r in results]
    ids = [r['id'] for r in results]
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Cl distribution
    axes[0, 0].hist(cl_values, bins=20, edgecolor='black')
    axes[0, 0].set_xlabel('Cl')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title('Lift Coefficient Distribution')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Cd distribution
    axes[0, 1].hist(cd_values, bins=20, edgecolor='black', color='orange')
    axes[0, 1].set_xlabel('Cd')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Drag Coefficient Distribution')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cl vs Cd scatter
    axes[1, 0].scatter(cd_values, cl_values, alpha=0.6)
    axes[1, 0].set_xlabel('Cd')
    axes[1, 0].set_ylabel('Cl')
    axes[1, 0].set_title('Drag Polar')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Cl/Cd distribution
    axes[1, 1].hist(cl_cd_values, bins=20, edgecolor='black', color='green')
    axes[1, 1].set_xlabel('Cl/Cd')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Lift-to-Drag Ratio Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Results visualization saved to {save_path}")


if __name__ == "__main__":
    # Example: Analyze generated airfoils
    print("Loading generated airfoils...")
    generated = np.load('generated_airfoils.npy')
    
    # Analyze first 20
    print("\nAnalyzing with XFOIL...")
    analyzer = XFOILAnalyzer(reynolds=100000)
    results = analyzer.batch_analyze(generated[:20], alpha=10)
    
    # Print summary
    print(f"\n{'='*60}")
    print("Analysis Summary")
    print(f"{'='*60}")
    print(f"Successful analyses: {len(results)}/20")
    
    if results:
        cl_values = [r['cl'] for r in results]
        cd_values = [r['cd'] for r in results]
        cl_cd_values = [r['cl_cd'] for r in results]
        
        print(f"Cl range: [{min(cl_values):.3f}, {max(cl_values):.3f}]")
        print(f"Cd range: [{min(cd_values):.4f}, {max(cd_values):.4f}]")
        print(f"Cl/Cd range: [{min(cl_cd_values):.1f}, {max(cl_cd_values):.1f}]")
        
        # Sort by performance
        results_sorted = sorted(results, key=lambda x: x['cl_cd'], reverse=True)
        print(f"\nTop 5 performers:")
        for i, r in enumerate(results_sorted[:5]):
            print(f"  {i+1}. Airfoil {r['id']}: Cl/Cd={r['cl_cd']:.1f} (Cl={r['cl']:.3f}, Cd={r['cd']:.4f})")
    
    # Visualize
    visualize_results(results)
    
    print("\nDone!")