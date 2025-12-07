# -----------------------------------------------------------------------------
# SPDX-License-Identifier: MIT
# This file is part of the RDF project.
# Neural Radiance Field (NeRF) approach to predict Bernstein polynomial coefficients
# Instead of solving for coefficients via least squares, we learn a neural network
# that takes camera pose (position + direction) and predicts the Bernstein coefficients.
# -----------------------------------------------------------------------------

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


# -----------------------------------------------------------------------------
# Positional Encoding (NeRF-style)
# -----------------------------------------------------------------------------

def positional_encoding(x, L=10):
    """
    Apply positional encoding (Fourier features) to input features.
    
    This is a key NeRF technique: encoding coordinates with sinusoidal functions
    at multiple frequencies helps neural networks learn high-frequency details.
    NeRF popularized this for 3D neural fields.
    
    Traditional NeRF uses this for 3D positions (x,y,z) and viewing directions.
    We use it for camera positions and directions.
    
    Args:
        x: Input tensor of shape (..., D)
        L: Number of encoding frequencies
        
    Returns:
        Encoded tensor of shape (..., D * (2*L + 1))
        Each dimension gets encoded as: [x, sin(2πx), cos(2πx), sin(4πx), cos(4πx), ...]
    """
    encodings = [x]
    for l in range(L):
        encodings.append(torch.sin(2.0 ** l * np.pi * x))
        encodings.append(torch.cos(2.0 ** l * np.pi * x))
    return torch.cat(encodings, dim=-1)


# -----------------------------------------------------------------------------
# NeRF Model for Bernstein Coefficient Prediction
# -----------------------------------------------------------------------------

class NeRFBernsteinCoeffs(nn.Module):
    """
    Neural Radiance Field-style model that predicts Bernstein polynomial coefficients
    given a camera pose (position + viewing direction).
    
    WHAT MAKES THIS "NeRF-like":
    ============================
    1. Positional Encoding: Uses Fourier features (sin/cos) like NeRF
    2. View-Dependent: Output depends on camera pose (like NeRF depends on viewing direction)
    3. Deep MLP: 8-layer network with skip connections (same architecture pattern as NeRF)
    4. Continuous Field: Learns continuous mapping from discrete observations
    
    KEY DIFFERENCE FROM TRADITIONAL NeRF:
    ====================================
    - Traditional NeRF: Input = (3D point, viewing direction) → Output = (RGB color, density)
    - This model:      Input = (camera position, camera direction) → Output = (Bernstein coefficients)
    
    So we use NeRF's architectural techniques but apply them to a different problem:
    predicting view-dependent Bernstein polynomial coefficients instead of view-dependent colors.
    
    Architecture:
    - Input: Camera position (3D) + Camera direction (3D) = 6D
    - Positional encoding for both position and direction (NeRF-style)
    - Deep MLP with skip connections (NeRF-style)
    - Output: Bernstein polynomial coefficients (n_func^3 values)
    """
    
    def __init__(
        self,
        n_func: int = 8,
        pos_enc_L: int = 10,
        dir_enc_L: int = 4,
        hidden_dim: int = 256,
        n_layers: int = 8,
        skip_connections: Tuple[int] = (4,),
        device: str = 'cuda'
    ):
        """
        Args:
            n_func: Number of Bernstein basis functions per dimension (degree + 1)
            pos_enc_L: Number of positional encoding frequencies for position
            dir_enc_L: Number of positional encoding frequencies for direction
            hidden_dim: Hidden dimension of MLP
            n_layers: Number of MLP layers
            skip_connections: Layer indices to add skip connections (0-indexed)
            device: Device to run on
        """
        super().__init__()
        
        self.n_func = n_func
        self.n_coeffs = n_func ** 3  # Total number of Bernstein coefficients
        self.pos_enc_L = pos_enc_L
        self.dir_enc_L = dir_enc_L
        self.device = device
        
        # Compute input dimensions after positional encoding
        # Position: 3 * (2*L + 1) = 3 * (2*10 + 1) = 63
        # Direction: 3 * (2*L + 1) = 3 * (2*4 + 1) = 27
        pos_enc_dim = 3 * (2 * pos_enc_L + 1)
        dir_enc_dim = 3 * (2 * dir_enc_L + 1)
        input_dim = pos_enc_dim + dir_enc_dim
        
        # Build MLP layers with skip connections
        self.layers = nn.ModuleList()
        self.skip_connections = skip_connections
        
        # First layer
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        
        # Middle layers
        for i in range(1, n_layers):
            if i in skip_connections:
                # Skip connection: concatenate input with current feature
                self.layers.append(nn.Linear(hidden_dim + input_dim, hidden_dim))
            else:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        # Output layer (no activation)
        self.output_layer = nn.Linear(hidden_dim, self.n_coeffs)
        
        # Store input dim for skip connections
        self.input_dim = input_dim
        
    def forward(self, cam_pos: torch.Tensor, cam_dir: torch.Tensor) -> torch.Tensor:
        """
        Predict Bernstein polynomial coefficients from camera pose.
        
        Args:
            cam_pos: Camera position tensor of shape (B, 3) or (3,)
            cam_dir: Camera direction tensor of shape (B, 3) or (3,) (should be normalized)
            
        Returns:
            Bernstein coefficients tensor of shape (B, n_coeffs) or (n_coeffs,)
        """
        # Handle single sample case
        if cam_pos.dim() == 1:
            cam_pos = cam_pos.unsqueeze(0)
            cam_dir = cam_dir.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Normalize camera direction
        cam_dir = F.normalize(cam_dir, p=2, dim=-1)
        
        # Apply positional encoding (NeRF technique)
        # This helps the network learn high-frequency variations in camera pose
        pos_encoded = positional_encoding(cam_pos, L=self.pos_enc_L)
        dir_encoded = positional_encoding(cam_dir, L=self.dir_enc_L)
        
        # Concatenate encoded features
        x = torch.cat([pos_encoded, dir_encoded], dim=-1)
        x_input = x  # Store for skip connections (NeRF technique)
        
        # Forward through MLP with skip connections (NeRF-style architecture)
        # Skip connections help with gradient flow and learning
        for i, layer in enumerate(self.layers):
            if i in self.skip_connections:
                # Skip connection: concatenate input (like NeRF does)
                x = torch.cat([x, x_input], dim=-1)
            x = layer(x)
            if i < len(self.layers) - 1:  # No ReLU after last hidden layer
                x = F.relu(x, inplace=True)
        
        # Output layer (no activation)
        x = self.output_layer(x)
        
        if squeeze_output:
            x = x.squeeze(0)
            
        return x


# -----------------------------------------------------------------------------
# Training Utilities
# -----------------------------------------------------------------------------

class NeRFBernsteinTrainer:
    """
    Trainer for NeRF-based Bernstein coefficient prediction.
    Can be trained on camera views and their corresponding coefficients
    computed via least squares.
    """
    
    def __init__(
        self,
        model: NeRFBernsteinCoeffs,
        learning_rate: float = 1e-3,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.loss_fn = nn.MSELoss()
        
    def train_step(
        self,
        cam_pos: torch.Tensor,
        cam_dir: torch.Tensor,
        target_coeffs: torch.Tensor,
        weight: Optional[torch.Tensor] = None
    ) -> float:
        """
        Perform a single training step.
        
        Args:
            cam_pos: Camera positions (B, 3)
            cam_dir: Camera directions (B, 3)
            target_coeffs: Target Bernstein coefficients (B, n_coeffs)
            weight: Optional per-sample weights (B,)
            
        Returns:
            Loss value
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Move to device
        cam_pos = cam_pos.to(self.device)
        cam_dir = cam_dir.to(self.device)
        target_coeffs = target_coeffs.to(self.device)
        
        # Forward pass
        pred_coeffs = self.model(cam_pos, cam_dir)
        
        # Compute loss
        if weight is not None:
            weight = weight.to(self.device)
            loss = (weight.unsqueeze(-1) * (pred_coeffs - target_coeffs) ** 2).mean()
        else:
            loss = self.loss_fn(pred_coeffs, target_coeffs)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(
        self,
        cam_pos: torch.Tensor,
        cam_dir: torch.Tensor,
        target_coeffs: torch.Tensor
    ) -> Tuple[float, torch.Tensor]:
        """
        Evaluate model on test data.
        
        Args:
            cam_pos: Camera positions (B, 3)
            cam_dir: Camera directions (B, 3)
            target_coeffs: Target Bernstein coefficients (B, n_coeffs)
            
        Returns:
            (loss, predicted_coeffs)
        """
        self.model.eval()
        with torch.no_grad():
            cam_pos = cam_pos.to(self.device)
            cam_dir = cam_dir.to(self.device)
            target_coeffs = target_coeffs.to(self.device)
            
            pred_coeffs = self.model(cam_pos, cam_dir)
            loss = self.loss_fn(pred_coeffs, target_coeffs)
            
        return loss.item(), pred_coeffs
    
    def save_model(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'n_func': self.model.n_func,
            'pos_enc_L': self.model.pos_enc_L,
            'dir_enc_L': self.model.dir_enc_L,
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {path}")
    
    def train_step_sdf_loss(
        self,
        cam_pos: torch.Tensor,
        cam_dir: torch.Tensor,
        training_points: torch.Tensor,
        target_sdfs: torch.Tensor,
        bp_sdf,
        point_weights: Optional[torch.Tensor] = None
    ) -> float:
        """
        Train using SDF values as ground truth (end-to-end).
        
        This allows the NeRF to learn coefficients that minimize SDF error directly,
        potentially outperforming least squares baseline. The Bernstein basis evaluation
        is fully differentiable, so gradients flow through: SDF prediction → Bernstein
        basis → predicted coefficients → NeRF model.
        
        Args:
            cam_pos: Camera position (1, 3) or (B, 3)
            cam_dir: Camera direction (1, 3) or (B, 3)
            training_points: Points to evaluate SDF at (N, 3)
            target_sdfs: Ground truth SDF values (N,)
            bp_sdf: BPSDF instance for basis evaluation
            point_weights: Optional per-point weights (N,)
            
        Returns:
            Loss value
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Move to device
        cam_pos = cam_pos.to(self.device)
        cam_dir = cam_dir.to(self.device)
        training_points = training_points.to(self.device)
        target_sdfs = target_sdfs.to(self.device)
        
        # Predict coefficients from camera pose
        pred_coeffs = self.model(cam_pos, cam_dir)  # (1, n_coeffs) or (B, n_coeffs)
        
        # Handle single view case
        if pred_coeffs.dim() == 1:
            pred_coeffs = pred_coeffs.unsqueeze(0)
        
        # Evaluate Bernstein basis at training points (DIFFERENTIABLE!)
        phi = bp_sdf.build_basis_function_from_points(training_points)  # (N, n_coeffs)
        
        # Predict SDF values: phi @ coefficients^T
        # phi: (N, n_coeffs), pred_coeffs: (1, n_coeffs)
        pred_sdfs = torch.matmul(phi, pred_coeffs.T).squeeze(-1)  # (N,)
        
        # Compute weighted loss
        if point_weights is not None:
            point_weights = point_weights.to(self.device)
            loss = (point_weights * (pred_sdfs - target_sdfs) ** 2).mean()
        else:
            loss = self.loss_fn(pred_sdfs, target_sdfs)
        
        # Backpropagate through:
        # 1. SDF prediction (matmul)
        # 2. Bernstein basis evaluation
        # 3. NeRF model (coefficient prediction)
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate_sdf_loss(
        self,
        cam_pos: torch.Tensor,
        cam_dir: torch.Tensor,
        test_points: torch.Tensor,
        target_sdfs: torch.Tensor,
        bp_sdf
    ) -> Tuple[float, torch.Tensor]:
        """
        Evaluate model using SDF loss.
        
        Args:
            cam_pos: Camera position (1, 3) or (B, 3)
            cam_dir: Camera direction (1, 3) or (B, 3)
            test_points: Points to evaluate at (N, 3)
            target_sdfs: Ground truth SDF values (N,)
            bp_sdf: BPSDF instance
            
        Returns:
            (loss, predicted_sdfs)
        """
        self.model.eval()
        with torch.no_grad():
            cam_pos = cam_pos.to(self.device)
            cam_dir = cam_dir.to(self.device)
            test_points = test_points.to(self.device)
            target_sdfs = target_sdfs.to(self.device)
            
            pred_coeffs = self.model(cam_pos, cam_dir)
            if pred_coeffs.dim() == 1:
                pred_coeffs = pred_coeffs.unsqueeze(0)
            
            phi = bp_sdf.build_basis_function_from_points(test_points)
            pred_sdfs = torch.matmul(phi, pred_coeffs.T).squeeze(-1)
            
            loss = self.loss_fn(pred_sdfs, target_sdfs)
            
        return loss.item(), pred_sdfs


# -----------------------------------------------------------------------------
# Integration Helper: Generate Training Data from Existing Pipeline
# -----------------------------------------------------------------------------

def generate_training_data_from_views(
    bp_sdf,
    points: torch.Tensor,
    sdfs: torch.Tensor,
    camera_positions: list,
    camera_directions: list,
    focus_radius: float = 0.65,
    focus_weight: float = 150.0,
    frustum_masks: Optional[list] = None
):
    """
    Generate training data by solving for Bernstein coefficients from multiple views.
    
    Args:
        bp_sdf: BPSDF instance
        points: Point cloud (N, 3)
        sdfs: SDF values (N,)
        camera_positions: List of camera positions (each is 3D tensor)
        camera_directions: List of camera directions (each is 3D tensor)
        focus_radius: Focus radius for weighting
        focus_weight: Focus weight
        frustum_masks: Optional list of frustum masks (each is bool tensor of length N)
        
    Returns:
        Dictionary with:
        - 'cam_positions': Stacked camera positions (B, 3)
        - 'cam_directions': Stacked camera directions (B, 3)
        - 'coefficients': Stacked Bernstein coefficients (B, n_coeffs)
    """
    all_cam_pos = []
    all_cam_dir = []
    all_coeffs = []
    
    for i, (cam_pos, cam_dir) in enumerate(zip(camera_positions, camera_directions)):
        frustum_mask = None
        if frustum_masks is not None and i < len(frustum_masks):
            frustum_mask = frustum_masks[i]
        
        # Solve for coefficients using existing method
        weights, _ = bp_sdf.solve_weighted_batch(
            points, sdfs,
            cam_pos,
            focus_radius,
            focus_weight,
            frustum_mask=frustum_mask
        )
        
        all_cam_pos.append(cam_pos.cpu())
        all_cam_dir.append(cam_dir.cpu())
        all_coeffs.append(weights.cpu())
    
    return {
        'cam_positions': torch.stack(all_cam_pos),
        'cam_directions': torch.stack(all_cam_dir),
        'coefficients': torch.stack(all_coeffs)
    }


def generate_training_data_sdf_loss(
    bp_sdf,
    points: torch.Tensor,
    sdfs: torch.Tensor,
    camera_positions: list,
    camera_directions: list,
    focus_radius: float = 0.65,
    frustum_masks: Optional[list] = None,
    near_surface_threshold: float = 0.0075,
    compute_weights: bool = True,
    focus_weight: float = 150.0
):
    """
    Generate training data with SDF values as ground truth for end-to-end training.
    
    Instead of using least squares coefficients as ground truth, this function
    prepares data where the NeRF will learn to predict coefficients that minimize
    SDF prediction error directly. This allows the model to potentially outperform
    the least squares baseline.
    
    Args:
        bp_sdf: BPSDF instance
        points: Point cloud (N, 3)
        sdfs: SDF values (N,)
        camera_positions: List of camera positions (each is 3D tensor)
        camera_directions: List of camera directions (each is 3D tensor)
        focus_radius: Focus radius for weighting points
        frustum_masks: Optional list of frustum masks (each is bool tensor of length N)
        near_surface_threshold: Threshold for near-surface points
        compute_weights: Whether to compute point weights
        focus_weight: Weight for focused points
        
    Returns:
        Dictionary with:
        - 'cam_positions': List of camera positions
        - 'cam_directions': List of camera directions
        - 'points_list': List of point arrays per view (filtered)
        - 'sdfs_list': List of SDF arrays per view (filtered)
        - 'weights_list': Optional list of weight arrays per view
    """
    training_data = {
        'cam_positions': [],
        'cam_directions': [],
        'points_list': [],
        'sdfs_list': [],
        'weights_list': []
    }
    
    for i, (cam_pos, cam_dir) in enumerate(zip(camera_positions, camera_directions)):
        # Get frustum mask if provided
        if frustum_masks is not None and i < len(frustum_masks):
            frustum_mask = frustum_masks[i]
        else:
            # Fallback: use distance-based mask
            d_cam = torch.norm(points - cam_pos, dim=1)
            frustum_mask = d_cam < focus_radius
        
        # Near-surface mask
        mask_near_surface = torch.abs(sdfs) < near_surface_threshold
        
        # Combined mask (points in frustum and near surface)
        active_mask = frustum_mask & mask_near_surface
        
        # Get filtered points and SDFs
        view_points = points[active_mask].clone()
        view_sdfs = sdfs[active_mask].clone()
        
        # Compute optional weights
        view_weights = None
        if compute_weights and len(view_points) > 0:
            # Distance-based weighting (closer to camera = higher weight)
            d_cam_filtered = torch.norm(view_points - cam_pos, dim=1)
            # Higher weight for points closer to camera and closer to surface
            dist_weight = 1.0 / (1.0 + d_cam_filtered / focus_radius)
            surface_weight = 1.0 / (1.0 + torch.abs(view_sdfs) / near_surface_threshold)
            view_weights = dist_weight * surface_weight
            # Normalize to prevent division by zero
            if view_weights.max() > 0:
                view_weights = view_weights / view_weights.max()
        
        training_data['cam_positions'].append(cam_pos.cpu())
        training_data['cam_directions'].append(cam_dir.cpu())
        training_data['points_list'].append(view_points.cpu())
        training_data['sdfs_list'].append(view_sdfs.cpu())
        training_data['weights_list'].append(view_weights.cpu() if view_weights is not None else None)
    
    return training_data

