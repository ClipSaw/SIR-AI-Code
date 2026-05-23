# build_surrogate_dataset.py
import numpy as np
import xfoil as xfl

def build_surrogate_dataset(airfoil_file='airfoil_dataset.npz',
                           reynolds=100000,
                           alpha=10,
                           output_file='surrogate_training_data.npz'):
    print("Loading airfoils...")
    data = np.load(airfoil_file)
    airfoils = data['airfoils']
    names = data.get('names', [f'airfoil_{i}' for i in range(len(airfoils))])
    
    print(f"Analyzing {len(airfoils)} airfoils at Re={reynolds}, α={alpha}°")
    print("This may take 30-60 minutes...\n")
    
    coords_list = []
    cl_list = []
    cd_list = []
    cm_list = []
    success_count = 0
    
    for i, coords in enumerate(airfoils):
        print(f"[{i+1}/{len(airfoils)}] Analyzing {names[i]}...", end=' ')
        
        try:
            # Create XFLR5 airfoil
            foil = xfl.Airfoil(names[i])
            foil.x = coords[0, :].tolist()
            foil.y = coords[1, :].tolist()
            
            # Setup analysis
            polar = xfl.Polar()
            polar.reynolds = reynolds
            polar.mach = 0.0
            polar.ncrit = 5
            
            # Analyze
            analysis = xfl.XFoilAnalysis(foil, polar)
            result = analysis.analyze_alpha(alpha)
            
            if result and hasattr(result, 'CL'):
                coords_list.append(coords)
                cl_list.append(result.CL)
                cd_list.append(result.CD)
                cm_list.append(result.CM)
                success_count += 1
                print(f"Cl={result.CL:.3f}, Cd={result.CD:.4f}")
            else:
                print("No result")
                
        except Exception as e:
            print(f"Error: {e}")
    
    # Save dataset
    np.savez(output_file,
             coords=np.array(coords_list),
             cl=np.array(cl_list),
             cd=np.array(cd_list),
             cm=np.array(cm_list),
             reynolds=reynolds,
             alpha=alpha)
    
    print(f"\n{'='*60}")
    print(f"Dataset created!")
    print(f"Successful analyses: {success_count}/{len(airfoils)}")
    print(f"Saved to: {output_file}")
    print(f"{'='*60}")
    
    return coords_list, cl_list, cd_list

if __name__ == "__main__":
    build_surrogate_dataset(
        airfoil_file='airfoil_dataset.npz',
        reynolds=100000,
        alpha=10,
        output_file='surrogate_training_data.npz'
    )