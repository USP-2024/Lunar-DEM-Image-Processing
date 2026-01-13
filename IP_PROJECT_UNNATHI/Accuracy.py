import numpy as np
import math
import matplotlib.pyplot as plt
from skimage.transform import resize
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ------------------------
# Function to compute metrics
# ------------------------
def compare_dems(ref, test, name):
    ref_flat = ref.flatten()
    test_flat = test.flatten()
    rmse = math.sqrt(mean_squared_error(ref_flat, test_flat))
    mae = mean_absolute_error(ref_flat, test_flat)
    r2 = r2_score(ref_flat, test_flat)
    print(f"{name}: RMSE={rmse:.3f}, MAE={mae:.3f}, R²={r2:.3f}")
    return rmse, mae, r2

# Convert errors to normalized accuracy (0-100%)
def errors_to_accuracy(errors):
    max_err = max(errors)
    return [100*(1 - e/max_err) for e in errors]

# ------------------------
# Load DEMs
# ------------------------
lunar_dem = np.load(r"C:\Users\Unnathi\OneDrive\IP LAB\IP_PROJECT_UNNATHI\lunar_dem.npy")
lambertian = np.load(r"C:\Users\Unnathi\OneDrive\IP LAB\IP_PROJECT_UNNATHI\lambertian_dem.npy")
lambertian_clahe = np.load(r"C:\Users\Unnathi\OneDrive\IP LAB\IP_PROJECT_UNNATHI\lambertian_clahe_dem.npy")
hapke = np.load(r"C:\Users\Unnathi\OneDrive\IP LAB\IP_PROJECT_UNNATHI\hapke_dem.npy")
hapke_clahe = np.load(r"C:\Users\Unnathi\OneDrive\IP LAB\IP_PROJECT_UNNATHI\hapke_clahe_dem.npy")

# Print shapes
print("Reference DEM shape:", lunar_dem.shape)
print("Lambertian:", lambertian.shape)
print("Lambertian + CLAHE:", lambertian_clahe.shape)
print("Hapke:", hapke.shape)
print("Hapke + CLAHE:", hapke_clahe.shape)

# ------------------------
# Compare DEMs numerically
# ------------------------
compare_dems(lunar_dem, lambertian, "Lambertian")
compare_dems(lunar_dem, lambertian_clahe, "Lambertian + CLAHE")

# Resize lunar DEM for Hapke comparison
lunar_resized = resize(lunar_dem, hapke.shape, mode='reflect', anti_aliasing=True)
print("Resized lunar DEM shape for Hapke:", lunar_resized.shape)

compare_dems(lunar_resized, hapke, "Hapke")
compare_dems(lunar_resized, hapke_clahe, "Hapke + CLAHE")

# ------------------------
# Prepare for accuracy plot
# ------------------------
models = {
    "Lambertian": lambertian,
    "Lambertian + CLAHE": lambertian_clahe,
    "Hapke": hapke,
    "Hapke + CLAHE": hapke_clahe
}

rmse_list, mae_list, r2_list = [], [], []

for name, dem in models.items():
    # Select reference of matching size
    ref = lunar_resized if dem.shape != lunar_dem.shape else lunar_dem
    rmse, mae, r2 = compare_dems(ref, dem, name)  # also prints values
    rmse_list.append(rmse)
    mae_list.append(mae)
    r2_list.append(r2)

# Convert to accuracy
rmse_acc = errors_to_accuracy(rmse_list)
mae_acc = errors_to_accuracy(mae_list)
r2_acc = [(r + 1)/2*100 for r in r2_list]  # scale R² to 0-100%

# ------------------------
# Plot normalized accuracy
# ------------------------
x = np.arange(len(models))
width = 0.25

plt.figure(figsize=(12,6))
bars1 = plt.bar(x - width, rmse_acc, width, label='RMSE Accuracy')
bars2 = plt.bar(x, mae_acc, width, label='MAE Accuracy')
bars3 = plt.bar(x + width, r2_acc, width, label='R² Accuracy')

plt.xticks(x, list(models.keys()), rotation=15)
plt.ylabel("Accuracy (%)")
plt.title("Normalized Accuracy Comparison of All 4 DEM Models")
plt.ylim(0, 105)
plt.legend()

# Add numerical values on top
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height + 1, f"{height:.1f}", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()
