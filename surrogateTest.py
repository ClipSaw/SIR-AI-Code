# test_surrogate.py
import torch
import numpy as np
from train_surrogate import AeroSurrogateMLPv1

def test_surrogate(model_path='aero_surrogate.pth',
                  data_file='surrogate_training_data.npz'):
    # Load model
    model = AeroSurrogateMLPv1(num_points=100)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # Load test data
    data = np.load(data_file)
    coords = torch.FloatTensor(data['coords'])
    true_cl = data['cl']
    true_cd = data['cd']
    
    # Predict
    with torch.no_grad():
        predictions = model(coords).numpy()
    
    pred_cl = predictions[:, 0]
    pred_cd = predictions[:, 1]
    
    # Compute errors
    cl_error = np.abs(pred_cl - true_cl)
    cd_error = np.abs(pred_cd - true_cd)
    
    print(f"\n{'='*60}")
    print("Surrogate Model Performance")
    print(f"{'='*60}")
    print(f"Cl Mean Absolute Error: {cl_error.mean():.4f}")
    print(f"Cl Max Error: {cl_error.max():.4f}")
    print(f"Cd Mean Absolute Error: {cd_error.mean():.6f}")
    print(f"Cd Max Error: {cd_error.max():.6f}")
    print(f"{'='*60}\n")
    
    # Plot predictions vs actual
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Cl comparison
    ax1.scatter(true_cl, pred_cl, alpha=0.5)
    ax1.plot([true_cl.min(), true_cl.max()], 
             [true_cl.min(), true_cl.max()], 'r--')
    ax1.set_xlabel('True Cl')
    ax1.set_ylabel('Predicted Cl')
    ax1.set_title('Lift Coefficient Prediction')
    ax1.grid(True, alpha=0.3)
    
    # Cd comparison
    ax2.scatter(true_cd, pred_cd, alpha=0.5)
    ax2.plot([true_cd.min(), true_cd.max()], 
             [true_cd.min(), true_cd.max()], 'r--')
    ax2.set_xlabel('True Cd')
    ax2.set_ylabel('Predicted Cd')
    ax2.set_title('Drag Coefficient Prediction')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('surrogate_validation.png', dpi=150)
    print("Validation plot saved to: surrogate_validation.png")

if __name__ == "__main__":
    test_surrogate()