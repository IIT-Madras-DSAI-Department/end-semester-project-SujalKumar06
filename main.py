import numpy as np
import time
from scipy import stats
from algorithms import (
    load_data_from_csv,
    scale_data,
    add_bias_for_perceptron,
    weighted_f1_score,
    PerceptronOvO,
    SvmOvO,
    knn_predict
)

# ------------------------------------------------------------------
# Main Execution Block
# ------------------------------------------------------------------

if __name__ == "__main__":
    
    # --- 1. Load Data ---
    print("Loading data...")
    X_train, y_train = load_data_from_csv('MNIST_train.csv')
    X_val, y_val = load_data_from_csv('MNIST_validation.csv')
    
    if X_train is None or X_val is None:
        print("Halting due to file loading error.")
        exit()

    print(f"\nTraining data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")

    # --- 2. Preprocessing ---
    print("\nScaling and biasing data for models...")
    X_train_scaled, X_val_scaled = scale_data(X_train, X_val)
    X_train_biased = add_bias_for_perceptron(X_train_scaled)
    X_val_biased = add_bias_for_perceptron(X_val_scaled)
    
    # --- 3. Train Model 1: Perceptron (OvO) with Best Params ---
    print("\n--- Training Model 1: Perceptron (OvO) ---")
    print("Params: lr=0.1, epochs=20")
    start_time = time.time()
    
    perc_ovo = PerceptronOvO(
        n_classes=10, 
        learning_rate=0.1, 
        n_epochs=20
    )
    perc_ovo.fit(X_train_biased, y_train)
    
    y_pred_perc_ovo = perc_ovo.predict(X_val_biased)
    print(f"Perceptron (OvO) training complete. (Time: {time.time() - start_time:.2f}s)")

    # --- 4. Train Model 2: Linear SVM (OvO) with Best Params ---
    print("\n--- Training Model 2: Linear SVM (OvO) ---")
    print("Params: lr=0.001, reg=0.01, epochs=20")
    start_time = time.time()
    
    svm_ovo = SvmOvO(
        n_classes=10, 
        learning_rate=0.001, 
        n_epochs=20, 
        reg_strength=0.01
    )
    svm_ovo.fit(X_train_biased, y_train)
    
    y_pred_svm_ovo = svm_ovo.predict(X_val_biased)
    print(f"Linear SVM (OvO) training complete. (Time: {time.time() - start_time:.2f}s)")
    
    # --- 5. Train Model 3: KNN with Best Param ---
    print("\n--- Training Model 3: K-Nearest Neighbors (k=3) ---")
    print("WARNING: Running KNN on the FULL dataset. This will be VERY slow.")
    start_time = time.time()
    
    y_pred_knn = knn_predict(X_val_scaled, X_train_scaled, y_train, k=3)
    
    print(f"KNN (k=3) prediction complete. (Time: {time.time() - start_time:.2f}s)")

    # --- 6. Create Final Ensemble ---
    print("\n--- Creating Final Ensemble (Perc+SVM+KNN) ---")
    start_time = time.time()
    
    stacked_preds = np.array([y_pred_perc_ovo, y_pred_svm_ovo, y_pred_knn])
    preds_per_sample = stacked_preds.T
    ensemble_preds = stats.mode(preds_per_sample, axis=1, keepdims=False)[0]
    
    f1_ensemble = weighted_f1_score(y_val, ensemble_preds)
    
    # --- Final Result ---
    print(f"\nFinal Ensemble Weighted F1-Score: {f1_ensemble:.4f} (Time: {time.time() - start_time:.2f}s)")