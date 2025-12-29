# -*- coding: utf-8 -*-
"""
Integrated ML Model Comparison Script (with CI for DL Models and SHAP Explanation)

This script trains and evaluates multiple machine learning models for a time-series
classification task. It streamlines the process by:
1.  Unifying data loading and preprocessing.
2.  Training traditional ML models and running deep learning models multiple
    times to establish robust performance metrics.
3.  Calculating and reporting the 95% confidence interval for DL model metrics.
4.  Comparing models to find the one with the highest AUC.
5.  Running SHAP analysis on the best-performing model.
6.  Generating and saving a comprehensive performance comparison table, a unified
    ROC curve plot, and advanced SHAP explanation plots.
"""

import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, QuantileTransformer
from sklearn.metrics import (roc_auc_score, f1_score, accuracy_score,
                             precision_recall_curve, confusion_matrix, roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier

# Imports for advanced augmentation
from imblearn.over_sampling import SMOTE
from scipy.interpolate import CubicSpline

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import os
import shap # Import SHAP

warnings.filterwarnings('ignore')

#%%
# =============================================================================
# 1. CONFIGURATION
# =============================================================================
config = {
    "N_timesteps": 7,
    "test_size": 0.2,
    "val_size": 0.1,
    "random_state": 2023,
    "batch_size": 128,
    "epochs": 150,
    "patience": 20,
    "n_tta": 8, # Number of Test-Time Augmentations
    "n_runs": 10, # Number of times to run DL models for CI calculation
    "intub_data_path": "IntubSample.csv",
    "non_intub_data_path": "NonIntubSample.csv",
    "features_path": "InputFeatures_lstm.csv",
    "output_dir": "model_outputs"
}

# Setup device and output directory
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(config["output_dir"], exist_ok=True)
print(f"Using device: {device}")
print(f"Output directory: '{config['output_dir']}'")

#%%

# =============================================================================
# 2. DATA LOADING AND PREPROCESSING
# =============================================================================
def load_and_preprocess_data(cfg):
    """Loads, merges, reshapes, splits, and scales the data."""
    print("Starting data loading and preprocessing...")
    # Load data
    try:
        raw_data = pd.read_csv(cfg["intub_data_path"])
        raw_data0 = pd.read_csv(cfg["non_intub_data_path"])
        InputFeatures = pd.read_csv(cfg["features_path"])
    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure the data files are in the correct directory.")
        return None

    raw_data1 = pd.concat([raw_data, raw_data0], ignore_index=True)
    raw_data1 = raw_data1.sort_values(by=['ICUSTAY_ID', 'dt_hour']).reset_index(drop=True)

    feature_names = InputFeatures.iloc[:, 2].tolist()
    N_features = len(feature_names)
    
    # Extract features and create 3D array
    raw_data2 = raw_data1[feature_names]
    N_samples = int(len(raw_data2) / cfg["N_timesteps"])
    X = np.array(raw_data2).reshape(N_samples, cfg["N_timesteps"], N_features)

    # Create labels
    y = raw_data1.loc[raw_data1.groupby('ICUSTAY_ID').cumcount() == cfg["N_timesteps"] - 1, 'Intub'].values

    # Split data
    X_train_val, X_test_original, y_train_val, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"], stratify=y
    )
    X_train_original, X_val_original, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=cfg["val_size"], random_state=cfg["random_state"], stratify=y_train_val
    )

    # Scale data
    scaler1 = RobustScaler()
    scaler2 = QuantileTransformer(output_distribution='normal', n_quantiles=1000)

    # Reshape, fit, and transform training data
    X_train_norm = scaler2.fit_transform(scaler1.fit_transform(X_train_original.reshape(-1, N_features))).reshape(X_train_original.shape)
    # Transform validation and test data
    X_val_norm = scaler2.transform(scaler1.transform(X_val_original.reshape(-1, N_features))).reshape(X_val_original.shape)
    X_test_norm = scaler2.transform(scaler1.transform(X_test_original.reshape(-1, N_features))).reshape(X_test_original.shape)

    # Flatten data for traditional models
    X_train_flat = X_train_norm.reshape(X_train_norm.shape[0], -1)
    X_test_flat = X_test_norm.reshape(X_test_norm.shape[0], -1)

    print("Data processing complete.")
    return {
        "X_train": X_train_norm, "X_val": X_val_norm, "X_test": X_test_norm,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "X_train_flat": X_train_flat, "X_test_flat": X_test_flat,
        "X_test_original": X_test_original, # MODIFICATION: Keep original test data for SHAP
        "N_features": N_features,
        "feature_names": feature_names
    }

#%%
# =============================================================================
# 3. ADVANCED DATA & TEST-TIME AUGMENTATION
# =============================================================================
def _time_warp(x, sigma=0.2):
    """Applies time warping to a single time series."""
    n_timesteps = x.shape[0]
    tt = np.arange(n_timesteps)
    knots = np.arange(0, n_timesteps, 3)
    random_points = np.random.normal(loc=1.0, scale=sigma, size=len(knots))
    spline = CubicSpline(knots, knots * random_points, bc_type='natural')
    new_time_indices = np.clip(spline(tt), 0, n_timesteps - 1)
    new_x = np.array([np.interp(new_time_indices, tt, x[:, i]) for i in range(x.shape[1])]).T
    return new_x

def _magnitude_warp(x, sigma=0.2):
    """Applies magnitude warping to a single time series."""
    n_timesteps = x.shape[0]
    tt = np.arange(n_timesteps)
    knots = np.arange(0, n_timesteps, 3)
    random_points = np.random.normal(loc=1.0, scale=sigma, size=len(knots))
    spline = CubicSpline(knots, random_points)
    scaling_factors = spline(tt)[:, np.newaxis]
    return x * scaling_factors

def _jitter(x, sigma=0.03):
    """Adds random noise to a single time series."""
    return x + np.random.normal(loc=0., scale=sigma, size=x.shape)

def augment_time_series_data(X, y):
    """Applies a two-stage augmentation: SMOTE followed by time-series transformations."""
    n_samples, n_timesteps, n_features = X.shape
    X_flat = X.reshape(n_samples, -1)
    smote = SMOTE(random_state=config["random_state"])
    X_resampled_flat, y_resampled = smote.fit_resample(X_flat, y)
    X_resampled = X_resampled_flat.reshape(-1, n_timesteps, n_features)

    n_original_samples = len(y)
    X_synthetic = X_resampled[n_original_samples:]
    X_augmented = []
    for x_sample in X_synthetic:
        choice = np.random.choice(['warp', 'mag_warp', 'jitter', 'none'])
        if choice == 'warp': x_aug = _time_warp(x_sample)
        elif choice == 'mag_warp': x_aug = _magnitude_warp(x_sample)
        elif choice == 'jitter': x_aug = _jitter(x_sample)
        else: x_aug = x_sample
        X_augmented.append(x_aug)

    X_final = np.vstack((X_resampled[:n_original_samples], np.array(X_augmented)))
    return X_final, y_resampled

def test_time_augmentation(model, test_loader, n_augmentations):
    """Performs TTA by averaging predictions on noisy versions of test data."""
    model.eval()
    all_preds = []
    with torch.no_grad():
        for data, _ in test_loader:
            batch_preds = [model(data).cpu().numpy()]
            for _ in range(n_augmentations):
                noise = torch.randn_like(data) * 0.015
                pred_aug = model(data + noise)
                batch_preds.append(pred_aug.cpu().numpy())
            all_preds.extend(np.mean(batch_preds, axis=0))
    return np.array(all_preds)

# =============================================================================
# 4. MODEL ARCHITECTURES & LOSS FUNCTION
# =============================================================================
class AdvancedLoss(nn.Module):
    """Combination of Focal Loss and Label Smoothing BCE."""
    def __init__(self, alpha=2.0, gamma=2.5, label_smoothing=0.02):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss
        smoothed_targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        smooth_bce_loss = F.binary_cross_entropy(inputs, smoothed_targets, reduction='mean')
        return 0.7 * focal_loss.mean() + 0.3 * smooth_bce_loss

class FineTunedLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=512, dropout=0.22):
        super().__init__()
        self.input_projection = nn.Sequential(nn.Linear(input_size, hidden_size), nn.LayerNorm(hidden_size), nn.GELU())
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(hidden_size, hidden_size//2, batch_first=True, bidirectional=True) for _ in range(3)
        ])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(3)])
        self.attention = nn.MultiheadAttention(hidden_size, 16, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(hidden_size)
        self.temporal_attention = nn.Linear(hidden_size, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 4), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size // 4, 1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear)): nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, (nn.LSTM)):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name: nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name: nn.init.orthogonal_(param.data)

    def forward(self, x):
        x = self.input_projection(x)
        residual = x
        for i, lstm in enumerate(self.lstm_layers):
            out, _ = lstm(x)
            x = self.layer_norms[i](out + residual)
            residual = x
        attn_out, _ = self.attention(x, x, x)
        x = self.attention_norm(attn_out + x)
        temporal_weights = F.softmax(self.temporal_attention(x).squeeze(-1), dim=1)
        weighted_avg = torch.sum(x * temporal_weights.unsqueeze(-1), dim=1)
        last_output = x[:, -1, :]
        features = torch.cat([weighted_avg, last_output], dim=1)
        return torch.sigmoid(self.classifier(features).squeeze(-1))

class CNNModel(nn.Module):
    """The original 1D CNN model architecture."""
    def __init__(self, in_channels, num_classes=1, dropout=0.25):
        super().__init__()

        def conv_block(in_c, out_c, kernel_size=3, padding='same'):
            return nn.Sequential(
                nn.Conv1d(in_c, out_c, kernel_size=kernel_size, padding=padding),
                nn.BatchNorm1d(out_c), nn.GELU(), nn.Dropout(dropout)
            )

        self.conv1 = conv_block(in_channels, 128)
        self.conv2 = conv_block(128, 256)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = conv_block(256, 512)

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(512 * 2, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout * 1.5),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        x = x.permute(0, 2, 1) # (batch, features, timesteps)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.pool2(x)
        x = self.conv3(x)

        avg_pool = self.global_avg_pool(x)
        max_pool = self.global_max_pool(x)

        pooled_features = torch.cat([avg_pool, max_pool], dim=1).squeeze(-1)
        return torch.sigmoid(self.classifier(pooled_features).squeeze(-1))

# =============================================================================
# 5. TRAINING & EVALUATION
# =============================================================================
def evaluate_model_performance(y_true, y_pred_proba):
    """Calculates multiple performance metrics for a single run."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * recall * precision / (recall + precision + 1e-8)
    if len(thresholds) < len(f1_scores): f1_scores = f1_scores[:-1]

    best_f1_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_f1_idx]
    y_pred_binary = (y_pred_proba >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()

    return {
        "AUC": roc_auc_score(y_true, y_pred_proba),
        "Accuracy": accuracy_score(y_true, y_pred_binary),
        "F1 Score": f1_scores[best_f1_idx],
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp)
    }

def train_dl_model(model, model_name, data, cfg, run_idx):
    """Handles a single training and evaluation pipeline for a DL model."""
    print(f"\n--- Training {model_name} (Run {run_idx + 1}/{cfg['n_runs']}) ---")
    model.to(device)

    print("Starting data augmentation for this run...")
    X_train_aug, y_train_aug = augment_time_series_data(data["X_train"], data["y_train"])
    train_dataset = TensorDataset(torch.FloatTensor(X_train_aug).to(device), torch.FloatTensor(y_train_aug).to(device))
    val_dataset = TensorDataset(torch.FloatTensor(data["X_val"]).to(device), torch.FloatTensor(data["y_val"]).to(device))
    test_dataset = TensorDataset(torch.FloatTensor(data["X_test"]).to(device), torch.FloatTensor(data["y_test"]).to(device))

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg["batch_size"])
    test_loader = DataLoader(test_dataset, batch_size=cfg["batch_size"])

    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
    criterion = AdvancedLoss()
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-7)

    best_val_auc = 0
    patience_counter = 0
    model_path = os.path.join(cfg["output_dir"], f"{model_name.replace(' ', '_')}_run_{run_idx}.pth")

    for epoch in range(cfg["epochs"]):
        model.train()
        for d_batch, t_batch in train_loader:
            optimizer.zero_grad()
            output = model(d_batch)
            loss = criterion(output, t_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for d_batch, _ in val_loader:
                val_preds.extend(model(d_batch).cpu().numpy())
        val_auc = roc_auc_score(data["y_val"], val_preds)
        scheduler.step()

        if val_auc > best_val_auc:
            best_val_auc, patience_counter = val_auc, 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1

        if patience_counter >= cfg["patience"]:
            print(f"Early stopping at epoch {epoch+1}.")
            break

    print(f"Loading best model from run {run_idx + 1} for final evaluation (TTA)...")
    model.load_state_dict(torch.load(model_path))
    # Return both the predictions and the final model object for SHAP
    predictions = test_time_augmentation(model, test_loader, cfg["n_tta"])
    return predictions, model


# =============================================================================
# 6. SHAP ANALYSIS
# =============================================================================
def find_most_variant_patient(X_data, feature_names):
    """
    Finds patient with highest variance in 'FiO2' and 'RR' over time.
    """
    try:
        fio2_idx = feature_names.index('FiO2')
        rr_idx = feature_names.index('RR')
    except ValueError as e:
        print(f"Warning: A specified feature for patient selection not found: {e}. "
              "Falling back to variance over all features.")
        patient_variances = np.var(X_data, axis=1)
        total_variance_per_patient = np.sum(patient_variances, axis=1)
        return np.argmax(total_variance_per_patient)

    # Extract only the 'FiO2' and 'RR' data
    X_subset = X_data[:, :, [fio2_idx, rr_idx]]
    patient_variances = np.var(X_subset, axis=1)
    total_variance_per_patient = np.sum(patient_variances, axis=1)
    most_variant_idx = np.argmax(total_variance_per_patient)
    return most_variant_idx

def run_shap_analysis(model_name, model_obj, data, cfg, is_dl_model=False):
    """
    Runs an enhanced SHAP analysis, automatically selecting the best explainer
    and generating advanced visualizations for a dynamically selected patient.
    """
    print("\n\n" + "="*65)
    print(f"Running SHAP Analysis on the Best Model: {model_name}")
    print("="*65)

    shap_output_dir = os.path.join(cfg["output_dir"], "shap_outputs")
    os.makedirs(shap_output_dir, exist_ok=True)
    print(f"SHAP plots will be saved to: '{shap_output_dir}'")

    feature_names = data["feature_names"]
    X_test_flat = data["X_test_flat"] # Scaled, flat
    X_test_norm = data["X_test"]      # Scaled, 3D
    X_test_original = data["X_test_original"] # Original, 3D

    shap_values_obj = None
    shap_values_3d = None
    explainer = None

    if is_dl_model:
        # --- Deep Learning Model Path ---
        model_obj.eval()
        background_data = torch.FloatTensor(data["X_train"][:100]).to(device)
        test_data_tensor = torch.FloatTensor(X_test_norm).to(device)

        explainer = shap.DeepExplainer(model_obj, background_data)
        shap_values_3d = explainer.shap_values(test_data_tensor)
        shap_values_agg = np.abs(shap_values_3d).mean(axis=1)
        X_test_for_plot = X_test_norm.mean(axis=1)
        shap_feature_names = feature_names
    else:
        # --- Traditional ML Model Path ---
        shap_feature_names = [f"{feat}_T{i}" for i in range(cfg["N_timesteps"]) for feat in feature_names]
        print(f"Auto-selecting SHAP explainer for model type: {type(model_obj).__name__}...")
        
        explainer = shap.Explainer(model_obj.predict_proba, data["X_train_flat"], feature_names=shap_feature_names)
        shap_values_obj = explainer(X_test_flat)
        
        shap_values_agg = shap_values_obj.values[:,:,1]
        X_test_for_plot = pd.DataFrame(X_test_flat, columns=shap_feature_names)

    # --- 1. Generate and save the Bar Plot ---
    plt.figure()
    shap.summary_plot(shap_values_agg, features=X_test_for_plot, feature_names=shap_feature_names, plot_type="bar", show=False)
    bar_path = os.path.join(shap_output_dir, f"{model_name}_shap_bar_plot.png")
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"SHAP bar plot saved to '{bar_path}'")

    # --- 2. Generate and save the Summary (Beeswarm) Plot ---
    plt.figure()
    shap.summary_plot(shap_values_agg, features=X_test_for_plot, feature_names=shap_feature_names, show=False)
    summary_path = os.path.join(shap_output_dir, f"{model_name}_shap_summary_plot.png")
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"SHAP summary plot saved to '{summary_path}'")

    # --- 3. Select a specific patient for detailed plots ---
    print("\nSelecting patient with the most dynamic FiO2 and RR features...")
    patient_idx = find_most_variant_patient(X_test_original, feature_names)
    print(f"Generating detailed plots for patient index: {patient_idx}...")

    patient_original_features_3d = X_test_original[patient_idx]
    patient_original_features_flat = patient_original_features_3d.flatten()

    if is_dl_model:
        patient_shap_values_3d = shap_values_3d[patient_idx]
        patient_shap_values_flat = patient_shap_values_3d.flatten()
    else:
        patient_shap_values_flat = shap_values_obj.values[patient_idx, :, 1]
        patient_shap_values_3d = patient_shap_values_flat.reshape(cfg["N_timesteps"], data["N_features"])

    # --- 4. Save patient's data to a DataFrame ---
    patient_df = pd.DataFrame({
        'Original Feature Value': patient_original_features_flat,
        'SHAP Value': patient_shap_values_flat
    }, index=shap_feature_names)
    df_path = os.path.join(shap_output_dir, f"{model_name}_patient_{patient_idx}_shap_data.csv")
    patient_df.to_csv(df_path)
    print(f"Patient feature and SHAP data saved to '{df_path}'")

    # --- 5. Generate and save the standard Force Plot as PNG ---
    if is_dl_model:
        force_plot_base_value = explainer.expected_value.cpu().numpy() if isinstance(explainer.expected_value, torch.Tensor) else explainer.expected_value
        force_plot_explanation = shap.Explanation(
            values=patient_shap_values_flat,
            base_values=force_plot_base_value,
            data=patient_original_features_flat,
            feature_names=shap_feature_names
        )
        shap.force_plot(force_plot_explanation, matplotlib=True, show=False)
    else:
        force_plot_base_value = shap_values_obj.base_values[patient_idx, 1]
        force_plot_explanation = shap_values_obj[patient_idx, :, 1]
        force_plot_explanation.data = patient_original_features_flat
        shap.force_plot(force_plot_explanation, matplotlib=True, show=False)

    force_path = os.path.join(shap_output_dir, f"{model_name}_patient_{patient_idx}_force_plot.png")
    plt.savefig(force_path, dpi=300, bbox_inches='tight')
    plt.close('all')
    print(f"SHAP force plot saved to '{force_path}'")

    # --- 6. Generate a SHAP Heatmap ---
    print(f"Generating SHAP heatmap for patient index: {patient_idx}...")
    time_labels = [f'{i} hours ago' for i in range(cfg["N_timesteps"] - 1, 0, -1)] + ['Now']
    
    # MODIFICATION: Slightly lighter colors
    colors = ["#0249D8", "white", "#CC003F"]
    # A nice blue and vermillion
    cmap = LinearSegmentedColormap.from_list("custom_cmap", colors)
    
    fig, ax = plt.subplots(figsize=(max(16, cfg["N_timesteps"]*1.5), max(12, len(feature_names)*0.6)))
    vmax = np.abs(patient_shap_values_3d).max()
    vmin = -vmax
    im = ax.imshow(patient_shap_values_3d.T, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto', interpolation='none')

    # MODIFICATION: Bolder and larger fonts
    font_props_bold_large = {'weight': 'bold', 'size': 22}
    font_props_bold_medium = {'weight': 'bold', 'size': 20}
    font_props_bold_small = {'weight': 'bold', 'size': 16}
    
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Intubation probability", rotation=-90, va="bottom", **font_props_bold_medium)
    cbar.ax.tick_params(labelsize=14)

    ax.set_yticks(np.arange(len(feature_names)))
    ax.set_yticklabels(feature_names, **font_props_bold_medium)
    ax.set_xticks(np.arange(cfg["N_timesteps"]))
    ax.set_xticklabels(time_labels, rotation=45, ha="right", **font_props_bold_medium)

    
    # MODIFICATION: Add grid lines positioned on the boundaries of the color blocks.
    ax.set_xticks(np.arange(cfg["N_timesteps"]+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(feature_names)+1)-.5, minor=True)
    ax.grid(which="minor", color="lightgray", linestyle=':', linewidth=0.5, alpha=0.7)
    #ax.tick_params(which="minor", size=0)
    #ax.tick_params(which="major", visible=False)
    ax.grid(which="major", visible=False)
    
    
      
    for i in range(len(feature_names)):
        for j in range(cfg["N_timesteps"]):
            ax.text(j, i, f'{patient_original_features_3d[j, i]:.2f}', ha="center", va="center", color="black", **font_props_bold_small, zorder=3)

    ax.set_ylabel("Features (Medical variables)", **font_props_bold_large)
    ax.set_xlabel("Time before prediction", **font_props_bold_large)
    fig.tight_layout()
    heatmap_path = os.path.join(shap_output_dir, f"{model_name}_patient_{patient_idx}_heatmap.png")
    plt.savefig(heatmap_path, dpi=300)
    plt.close(fig)
    print(f"SHAP heatmap saved to '{heatmap_path}'")
    

   
    
    # --- 7. Generate the Optimized Waterfall Force Plot ---
    print(f"Generating optimized waterfall plot for patient index: {patient_idx}...")
    base_value = force_plot_base_value
    
    # Consistently use logit space for calculations and convert to probability for display.
    if is_dl_model:
        test_data_tensor_single = torch.FloatTensor(X_test_norm[patient_idx:patient_idx+1]).to(device)
        shap_values_single_3d = explainer.shap_values(test_data_tensor_single)
        final_pred_logit = base_value + shap_values_single_3d.sum()
    else:
        final_pred_logit = shap_values_obj[patient_idx, :, 1].base_values + shap_values_obj[patient_idx, :, 1].values.sum()
        
    #def logit2prob(x): return 1 / (1 + np.exp(-x))
    final_pred_prob = final_pred_logit

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(cfg["N_timesteps"], 1, hspace=0)
    axes = gs.subplots(sharex=True)
    
    # Helper function for new shapes
    def create_chevron_or_pentagon(x_start, width, y_center=0, height=0.8, is_last_in_seq=False, direction='left'):
        # MODIFICATION: Reduced pointiness
        pointiness = height / 80.0
        x_left, x_right = x_start, x_start + width
        if direction == 'left': # Blue, negative SHAP, points left
            verts = [ # Pentagon
                (x_left, y_center + height/2), (x_left, y_center - height/2), (x_right + pointiness, y_center - height/2),
                (x_right, y_center), (x_right + pointiness, y_center + height/2)
            ] if is_last_in_seq else [ # Chevron
                (x_left + pointiness, y_center + height/2), (x_left, y_center), (x_left + pointiness, y_center - height/2),
                (x_right + pointiness, y_center - height/2), (x_right , y_center), (x_right + pointiness, y_center + height/2)
            ]
        else: # Red, positive SHAP, points right
            verts = [ # Pentagon
                (x_left- pointiness, y_center + height/2), (x_left, y_center),(x_left- pointiness, y_center - height/2),
                (x_right , y_center - height/2),  (x_right, y_center + height/2)
            ] if is_last_in_seq else [ # Chevron
                (x_left - pointiness, y_center - height/2), (x_left, y_center), (x_left - pointiness, y_center + height/2),
                (x_right - pointiness, y_center + height/2), (x_right, y_center), (x_right - pointiness, y_center - height/2)
            ]
        return patches.Polygon(verts, closed=True)
    
    for t in range(cfg["N_timesteps"]):
        ax = axes[t]
        ax.set_ylim(-1, 1)
        
        shap_vals_t = patient_shap_values_3d[t, :]
        features_t = patient_original_features_3d[t, :]
        
        top_2_indices = np.argsort(np.abs(shap_vals_t))[-2:]
        
        pos_indices = np.where(shap_vals_t > 0)[0]
        neg_indices = np.where(shap_vals_t < 0)[0]
        
        # Sort positives from smallest to largest to stack them correctly from the left
        sorted_pos = sorted(pos_indices, key=lambda i: shap_vals_t[i])
        # Sort negatives from largest (closest to zero) to smallest (most negative)
        sorted_neg = sorted(neg_indices, key=lambda i: shap_vals_t[i], reverse=True)

        # Plot positive contributions (Red, left of pred line)
        current_logit = final_pred_logit
        for idx, i in enumerate(sorted_pos):
            shap_val = shap_vals_t[i]
            start_logit = current_logit - shap_val
            
            start_prob, end_prob = start_logit, current_logit
            width_prob = end_prob - start_prob

            patch = create_chevron_or_pentagon(start_prob, width_prob, is_last_in_seq=(idx == len(sorted_pos) - 1), direction='right')
            patch.set_facecolor('#FF0055')
            ax.add_patch(patch)
            
            if i in top_2_indices:
                label = f"{feature_names[i]}\n{features_t[i]:.1f}"
                ax.text(start_prob + width_prob/2, 0, label, ha='center', va='center', color='white', fontsize=8, weight='bold')
            current_logit = start_logit

        # Plot negative contributions (Blue, right of pred line)
        current_logit = final_pred_logit
        for idx, i in enumerate(sorted_neg):
            shap_val = shap_vals_t[i] # is negative
            start_logit = current_logit - shap_val
            
            start_prob, end_prob = current_logit, start_logit
            width_prob = end_prob - start_prob

            patch = create_chevron_or_pentagon(start_prob, width_prob, is_last_in_seq=(idx == len(sorted_neg) - 1), direction='left')
            patch.set_facecolor('#0080FF')
            ax.add_patch(patch)

            if i in top_2_indices:
                label = f"{feature_names[i]}\n{features_t[i]:.1f}"
                ax.text(start_prob + width_prob/2, 0, label, ha='center', va='center', color='white', fontsize=8, weight='bold')
            current_logit = start_logit

        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.axvline(final_pred_prob, color='black', linestyle='--', linewidth=1.5)
            
    # Add final decorations
    font_props_bold_large = {'weight': 'bold', 'size': 18}
    font_props_bold_medium = {'weight': 'bold', 'size': 16}
    
    fig.text(0.5, 0.04, 'Intubation probability', ha='center', va='center', **font_props_bold_large)
    fig.text(0.04, 0.5, 'Time before intubation', ha='center', va='center', rotation='vertical', **font_props_bold_large)
    
    axes[0].text(final_pred_prob, 1.5, f'{final_pred_prob*100:.1f}%', ha='center', va='bottom', color='black', 
                fontsize=16, weight='bold', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', boxstyle='round,pad=0.2'))

    for t, ax in enumerate(axes):
        ax.text(-0.02, 0.5, time_labels[t], transform=ax.transAxes, ha='right', va='center', rotation=0, **font_props_bold_medium)

    ax_bottom = axes[-1]
    prob_ticks = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_bottom.set_xticks(prob_ticks)
    ax_bottom.set_xticklabels([f'{p*100:.0f}%' for p in prob_ticks], **font_props_bold_medium)
    ax_bottom.set_xlim(0, 1)

    plt.tight_layout(rect=[0.08, 0.05, 1, 0.98])
    
    waterfall_path = os.path.join(shap_output_dir, f"{model_name}_patient_{patient_idx}_waterfall_plot.png")
    plt.savefig(waterfall_path, dpi=300)
    plt.close(fig)
    print(f"Optimized waterfall plot saved to '{waterfall_path}'")
    
    # --- 8. Generate Per-Timestep Bar Plots (4x2 Grid) ---
    print(f"Generating per-timestep bar plots for patient index: {patient_idx}...")
    fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 24), sharex=True, sharey=True)
    
    axes_flat = axes.flatten()
    for t in range(cfg["N_timesteps"]):
        ax = axes_flat[t]
        shap_vals_t = patient_shap_values_3d[t, :]
        features_t = patient_original_features_3d[t, :]
        
        # MODIFICATION: Remove sorting to keep original feature order
        y_pos = np.arange(len(feature_names))
        
        colors = ['#FF0D57' if s > 0 else '#1E88E5' for s in shap_vals_t]

        
        bars = ax.barh(y_pos, shap_vals_t, color=colors, align='center', zorder=2)
        ax.set_yticks(y_pos)
        
        if t % 3 == 0:
            ax.set_yticklabels(feature_names, fontsize=16, weight='bold')
        
        ax.tick_params(axis='x', labelsize=12, width=2)
        for label in ax.get_xticklabels():
            label.set_fontweight('bold')
        
        #calculate the x axis range to make sure the negative part has enough room.    
        x_min = np.min(shap_vals_t)
        x_max = np.max(shap_vals_t)  
        
        if x_min < 0:
            x_range = x_max - x_min
            x_min_adjusted = x_min - 2 * abs(x_min)
        else:
            x_min_adjusted = 0
            
        ax.set_xlim(x_min_adjusted, x_max * 1.05)
            
        x_min = np.min(shap_vals_t)
        x_max = np.max(shap_vals_t)    
        x_min_rounded = np.floor(x_min * 10) / 10.0
        x_max_rounded = np.ceil(x_max * 10) / 10.0
        
        if x_min_rounded == x_max_rounded:
            if x_max_rounded > 0:
                x_max_rounded += 0.05
            else:
                x_min_rounded -= 0.05
        ax.set_xlim(x_min_rounded, x_max_rounded)        
        
        

        for bar, feat_val in zip(bars, features_t):
            x_pos = bar.get_width()
            text = f'{feat_val:.2f}'
            alignment = 'left' if x_pos >= 0 else 'right'
            
            padding_factor = (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.03
            padding = padding_factor if x_pos >= 0 else -padding_factor
            ax.text(x_pos + padding, bar.get_y() + bar.get_height()/2., text, 
                    ha=alignment, va='center', fontsize=10, zorder=3, weight='bold')

        ax.axvline(0, color='black', linewidth=0.8, zorder=1)
        #ax.grid(color='gray', linestyle='--', linewidth=0.25, zorder=0, alpha=0.3)
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_position(('outward', 5))
        ax.set_title(time_labels[t], fontsize=16, weight='bold', pad=15, y=1.02)
        ax.invert_yaxis()


    for t in range(cfg["N_timesteps"], len(axes_flat)):
        axes_flat[t].set_visible(False)

    fig.supxlabel("Intubation probability", y=0.06, fontsize=18, weight='bold')
    fig.supylabel("Features (Medical variables)", x=0.04, fontsize=18, weight='bold')
    fig.tight_layout(rect=[0.05, 0.07, 1, 0.98])

    bar_plot_path = os.path.join(shap_output_dir, f"{model_name}_patient_{patient_idx}_bar_plots_grid.png")
    plt.savefig(bar_plot_path, dpi=300)
    plt.close(fig)
    print(f"Per-timestep bar plots saved to '{bar_plot_path}'")
    
    

# =============================================================================
# 7. MAIN EXECUTION
# =============================================================================
def main():
    """Main function to run the entire pipeline."""
    data = load_and_preprocess_data(config)
    if data is None: return

    y_test = data["y_test"]
    model_predictions = {}
    performance_results = []
    trained_models = {}

    print("\n--- Training Traditional ML Models (Single Run) ---")
    traditional_models = {
        "LR": LogisticRegression(class_weight='balanced', random_state=config["random_state"], max_iter=2000),
        "DT": DecisionTreeClassifier(class_weight='balanced', random_state=config["random_state"], max_depth=10),
        "RF": RandomForestClassifier(class_weight='balanced', n_estimators=200, random_state=config["random_state"], n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(scale_pos_weight=np.sum(data["y_train"]==0)/np.sum(data["y_train"]==1), use_label_encoder=False, eval_metric='logloss', random_state=config["random_state"], n_estimators=200, n_jobs=-1),
        "EBM": ExplainableBoostingClassifier(random_state=config["random_state"], n_jobs=-1)
    }

    for name, model in traditional_models.items():
        print(f"Training {name}...")
        model.fit(data["X_train_flat"], data["y_train"])
        trained_models[name] = model
        preds = model.predict_proba(data["X_test_flat"])[:, 1]
        model_predictions[name] = preds
        metrics = evaluate_model_performance(y_test, preds)
        performance_results.append({ "Model": name, **metrics })

    # --- Deep Learning Models (Multiple Runs) ---
    dl_models_to_run = {
        "LSTM": (FineTunedLSTMModel, {"input_size": data["N_features"]}),
        "CNN": (CNNModel, {"in_channels": data["N_features"]})
    }

    for name, (model_class, model_kwargs) in dl_models_to_run.items():
        run_metrics = []
        run_predictions = []
        last_run_model = None
        for i in range(config["n_runs"]):
            model_instance = model_class(**model_kwargs)
            preds, trained_model_instance = train_dl_model(model_instance, name, data, config, run_idx=i)
            run_predictions.append(preds)
            run_metrics.append(evaluate_model_performance(y_test, preds))
            if i == config["n_runs"] - 1:
                last_run_model = trained_model_instance
        
        trained_models[name] = last_run_model
        model_predictions[name] = np.mean(run_predictions, axis=0)

        metrics_df = pd.DataFrame(run_metrics)
        mean_metrics = metrics_df.mean()
        std_err = metrics_df.std() / np.sqrt(config["n_runs"])
        ci_margin = 1.96 * std_err

        ci_results = {
            "Model": name,
            "AUC": f"{mean_metrics['AUC']:.4f} ± {ci_margin['AUC']:.4f}",
            "Accuracy": f"{mean_metrics['Accuracy']:.4f} ± {ci_margin['Accuracy']:.4f}",
            "F1 Score": f"{mean_metrics['F1 Score']:.4f} ± {ci_margin['F1 Score']:.4f}",
            "Sensitivity": f"{mean_metrics['Sensitivity']:.4f} ± {ci_margin['Sensitivity']:.4f}",
            "Specificity": f"{mean_metrics['Specificity']:.4f} ± {ci_margin['Specificity']:.4f}"
        }
        performance_results.append(ci_results)

    # --- Compile and Display Final Results ---
    final_results_list = []
    all_model_names = list(traditional_models.keys()) + list(dl_models_to_run.keys())
    for model_name in all_model_names:
        for res in performance_results:
            if res['Model'] == model_name:
                final_results_list.append(res)
                break

    results_df = pd.DataFrame(final_results_list).set_index("Model")

    print("\n\n" + "="*65)
    print("Machine Learning Model Performance Comparison")
    print("="*65)
    print(results_df)

    csv_path = os.path.join(config["output_dir"], "model_performance_comparison.csv")
    results_df.to_csv(csv_path)
    print(f"\nResults table saved to '{csv_path}'")

    # --- Generate ROC Curve Plot ---
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(12, 10))
    for name, preds in model_predictions.items():
        fpr, tpr, _ = roc_curve(y_test, preds)
        auc = roc_auc_score(y_test, preds)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.4f})', lw=2.5)

    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance (AUC = 0.5000)')
    # MODIFICATION: Removed title, bolded and enlarged fonts
    plt.xlabel('False Positive Rate', fontsize=20, weight='bold')
    plt.ylabel('True Positive Rate', fontsize=20, weight='bold')
    plt.xticks(fontsize=16, weight='bold')
    plt.yticks(fontsize=16, weight='bold')
    plt.legend(loc='lower right', fontsize=14)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)

    plot_path = os.path.join(config["output_dir"], "roc_curve_comparison.png")
    plt.savefig(plot_path, dpi=300)
    print(f"ROC curve plot saved to '{plot_path}'")
    plt.show()

    # --- Find Best Model and Run SHAP ---
    def parse_auc(auc_val):
        if isinstance(auc_val, str): return float(auc_val.split(' ')[0])
        return auc_val

    results_df['AUC_float'] = results_df['AUC'].apply(parse_auc)
    best_model_name = results_df['AUC_float'].idxmax()
    best_model_obj = trained_models[best_model_name]
    is_dl = best_model_name in dl_models_to_run

    run_shap_analysis(best_model_name, best_model_obj, data, config, is_dl_model=is_dl)


if __name__ == '__main__':
    main()

