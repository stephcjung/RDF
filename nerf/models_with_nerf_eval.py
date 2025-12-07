# -----------------------------------------------------------------------------
# SPDX-License-Identifier: MIT
# This file is part of the RDF project.
# Enhanced version that uses NeRF to predict Bernstein polynomial coefficients
# -----------------------------------------------------------------------------

import os
# Force trimesh to not use any OpenGL or display-dependent backends
# Uncomment if running from Google Colab
# os.environ["DISPLAY"] = ""
# os.environ["PYOPENGL_PLATFORM"] = "egl"
# os.environ["TRIMESH_NO_VISUAL"] = "1"
# os.environ["MPLBACKEND"] = "Agg"

import torch
import numpy as np
import glob
import trimesh
import mesh_to_sdf
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import skimage.measure
import time
import argparse
# Added for GIF creation
import imageio.v3 as iio 
from matplotlib.backends.backend_agg import FigureCanvasAgg 

# Import the NeRF model
from nerf_bernstein_coeffs import (
    NeRFBernsteinCoeffs, 
    NeRFBernsteinTrainer,
    generate_training_data_from_views,
    generate_training_data_sdf_loss
)

# Disable LaTeX to avoid potential rendering lag/errors
try:
    plt.rcParams['text.usetex'] = False
except:
    pass


CUR_DIR = os.path.dirname(os.path.abspath(__file__))
# ROOT_DIR points to the parent directory (RDF root) where panda_layer is located
ROOT_DIR = os.path.dirname(CUR_DIR)


# -----------------------------------------------------------------------------
# BPSDF Class (Unchanged from original)
# -----------------------------------------------------------------------------

class BPSDF():
    def __init__(self, n_func, domain_min, domain_max, device):
        self.n_func = n_func
        self.domain_min = domain_min
        self.domain_max = domain_max
        self.device = device


    def binomial_coefficient(self, n, k):
        return torch.exp(torch.lgamma(n + 1) - torch.lgamma(k + 1) - torch.lgamma(n - k + 1))


    def build_bernstein_t(self, t):
        t = torch.clamp(t, min=1e-4, max=1-1e-4)
        n = self.n_func - 1
        i = torch.arange(self.n_func, device=self.device)
        comb = self.binomial_coefficient(torch.tensor(n, device=self.device), i)
        phi = comb * (1 - t).unsqueeze(-1) ** (n - i) * t.unsqueeze(-1) ** i
        return phi


    def build_basis_function_from_points(self, p):
        N = len(p)
        p_norm = (p - self.domain_min) / (self.domain_max - self.domain_min)
        phi_x = self.build_bernstein_t(p_norm[:, 0])
        phi_y = self.build_bernstein_t(p_norm[:, 1])
        phi_z = self.build_bernstein_t(p_norm[:, 2])
        phi_xy = torch.einsum("ij,ik->ijk", phi_x, phi_y).reshape(-1, self.n_func**2)
        phi_xyz = torch.einsum("ij,ik->ijk", phi_xy, phi_z).reshape(-1, self.n_func**3)
        return phi_xyz


    def predict_grid_chunked(self, p, weights, chunk_size=5000):
        n_points = len(p)
        results = []
        with torch.no_grad():
            for i in range(0, n_points, chunk_size):
                chunk = p[i:i+chunk_size]
                phi = self.build_basis_function_from_points(chunk)
                res = torch.matmul(phi, weights)
                results.append(res)
        return torch.cat(results, dim=0)

    # L2 regularization
    def solve_weighted_batch(self, points, sdfs, player_pos, focus_radius, focus_weight,
                            frustum_mask=None):
        d_player = torch.norm(points - player_pos, dim=1)
        W_vec = torch.ones_like(sdfs)
        mask_near_player = d_player < focus_radius
        mask_near_surface = torch.abs(sdfs) < 0.0075
        
        # Start with distance and surface masks
        active_mask = mask_near_player & mask_near_surface
        
        # Add frustum mask if provided
        if frustum_mask is not None:
            active_mask = mask_near_surface & frustum_mask
        
        W_vec[active_mask] = focus_weight
        Phi = self.build_basis_function_from_points(points)
        W_sqrt = torch.sqrt(W_vec).unsqueeze(1)
        Phi_w = Phi * W_sqrt
        y_w   = sdfs.unsqueeze(1) * W_sqrt
        lambda_reg = 1e-4
        I = torch.eye(Phi.shape[1], device=self.device)
        A = torch.matmul(Phi_w.T, Phi_w) + lambda_reg * I
        b = torch.matmul(Phi_w.T, y_w)
        
        try:
            weights = torch.linalg.solve(A, b)
        except:
            weights = torch.linalg.lstsq(A, b).solution
            
        return weights.squeeze(), active_mask.sum().item()


# -----------------------------------------------------------------------------
# LIVE 3D SIMULATION CLASS with NeRF Support
# -----------------------------------------------------------------------------
class LiveSimulation3D:
    def __init__(self, degree=8, use_nerf=False, nerf_model_path=None, train_nerf=False, 
                 nerf_epochs=1000, use_sdf_loss=False): 
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.bp_sdf = BPSDF(degree, -1.0, 1.0, self.device)
        self.use_nerf = use_nerf
        self.degree = degree
        self.use_sdf_loss = use_sdf_loss
        
        print(f"--- Initializing Live 3D Simulation (Degree={degree}) ---")
        if use_nerf:
            method = "SDF loss" if use_sdf_loss else "coefficient matching"
            print(f"--- Using NeRF for Bernstein coefficient prediction ({method}) ---")
        
        self.orbit_radius = 0.8
        self.angle = 0.0
        self.z_angle = 0.0
        self.focus_radius = 0.65
        self.focus_weight = 150.0 
        
        # Create dense grid for train/test split and visualization (48×48×48 = 110,592 points)
        # MUST be created before data loading (data loading uses this grid)
        self.grid_res = 48  # Grid resolution for both train/test split and visualization
        
        # Dense grid: 48×48×48 from -0.9 to 0.9
        x_dense = np.linspace(-0.9, 0.9, self.grid_res)
        y_dense = np.linspace(-0.9, 0.9, self.grid_res)
        z_dense = np.linspace(-0.9, 0.9, self.grid_res)
        grid_x_dense, grid_y_dense, grid_z_dense = np.meshgrid(x_dense, y_dense, z_dense, indexing='ij')
        
        self.grid_points_dense_np = np.stack([grid_x_dense.ravel(), grid_y_dense.ravel(), grid_z_dense.ravel()], axis=1)
        self.grid_points_dense = torch.from_numpy(self.grid_points_dense_np).float().to(self.device)
        
        # Use the same grid for visualization (no separate coarse grid)
        self.grid_points_np = self.grid_points_dense_np
        self.grid_points = self.grid_points_dense
        
        # Load mesh first (needed for grid-based sampling)
        self.gt_mesh_verts, self.gt_mesh_faces = self.load_ground_truth_mesh()
        self.mesh_normalized = None  # Will store normalized mesh for sampling
        
        # Load training and test points using grid-based sampling
        self.points, self.sdfs, self.train_mask, self.test_points_dense, self.test_sdfs_dense = self.load_link1_data_grid_based()
        
        # Initialize NeRF model if requested
        self.nerf_model = None
        self.nerf_trainer = None
        if use_nerf:
            self.nerf_model = NeRFBernsteinCoeffs(
                n_func=degree,
                pos_enc_L=10,
                dir_enc_L=4,
                hidden_dim=256,
                n_layers=8,
                skip_connections=(4,),
                device=self.device
            )
            
            if nerf_model_path and os.path.exists(nerf_model_path):
                print(f"Loading NeRF model from {nerf_model_path}")
                self.nerf_trainer = NeRFBernsteinTrainer(self.nerf_model, device=self.device)
                self.nerf_trainer.load_model(nerf_model_path)
            elif train_nerf:
                print(f"Training NeRF model on multiple views (SDF loss: {self.use_sdf_loss})...")
                self._train_nerf_model(nerf_epochs)
            else:
                print("WARNING: NeRF model not trained and no model path provided!")
                print("Set train_nerf=True or provide nerf_model_path")
                self.use_nerf = False
        
        # Matplotlib Setup for GIF Generation
        plt.ion()
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.fig.canvas = FigureCanvasAgg(self.fig) 
        
        # Initial view angle 
        self.elev = 30
        self.azim = -60+180

    def _train_nerf_model(self, epochs=1000):
        """Train NeRF model on multiple camera views.
        
        Supports two training modes:
        - Coefficient loss: Matches least squares coefficients (baseline)
        - SDF loss: Optimizes directly for SDF accuracy (can outperform baseline)
        """
        print("Generating training data from multiple camera views...")
        
        # Generate multiple camera views around the object
        n_train_views = 32
        angles = np.linspace(0, 2 * np.pi, n_train_views, endpoint=False)
        z_angles = np.linspace(0, 2 * np.pi, n_train_views, endpoint=False)
        
        camera_positions = []
        camera_directions = []
        frustum_masks = []
        
        obj_center = torch.tensor([0.0, 0.0, 0.0], device=self.device)
        
        for ang, zang in zip(angles, z_angles):
            px = float(np.cos(ang) * self.orbit_radius)
            py = float(np.sin(ang) * self.orbit_radius)
            pz = float(np.sin(zang) * 0.4)
            
            cam_pos = torch.tensor([px, py, pz]).float().to(self.device)
            cam_dir = (obj_center - cam_pos)
            cam_dir = cam_dir / torch.norm(cam_dir)
            
            frustum_mask = self.frustum_mask(
                self.points,
                cam_origin=cam_pos,
                cam_dir=cam_dir,
                fov_deg=60.0,
                near=0.01,
                far=0.65
            )
            
            camera_positions.append(cam_pos)
            camera_directions.append(cam_dir)
            frustum_masks.append(frustum_mask)
        
        # Create trainer
        self.nerf_trainer = NeRFBernsteinTrainer(
            self.nerf_model,
            learning_rate=1e-3,
            device=self.device
        )
        
        if self.use_sdf_loss:
            # ===== SDF Loss Training (End-to-End) =====
            print("Using SDF loss for end-to-end training (can outperform baseline)...")
            
            # Generate training data with SDF values
            training_data = generate_training_data_sdf_loss(
                self.bp_sdf,
                self.points,
                self.sdfs,
                camera_positions,
                camera_directions,
                focus_radius=self.focus_radius,
                frustum_masks=frustum_masks,
                near_surface_threshold=0.0075,
                compute_weights=True,
                focus_weight=self.focus_weight
            )
            
            print(f"Generated training data: {len(training_data['cam_positions'])} views")
            
            # Training loop with SDF loss
            batch_size = 4  # Smaller batch for SDF loss (more memory intensive)
            n_samples = len(training_data['cam_positions'])
            
            for epoch in range(epochs):
                indices = torch.randperm(n_samples)
                total_loss = 0.0
                n_batches = 0
                
                for i in range(0, n_samples, batch_size):
                    batch_idx = indices[i:i+batch_size]
                    
                    # Process each view in batch
                    batch_loss = 0.0
                    batch_count = 0
                    
                    for j in batch_idx:
                        j = j.item()
                        # training_data['cam_positions'] is a list, so index with [j] and add batch dimension
                        cam_pos = training_data['cam_positions'][j].unsqueeze(0).to(self.device)
                        cam_dir = training_data['cam_directions'][j].unsqueeze(0).to(self.device)
                        view_points = training_data['points_list'][j].to(self.device)
                        view_sdfs = training_data['sdfs_list'][j].to(self.device)
                        view_weights = training_data['weights_list'][j]
                        if view_weights is not None:
                            view_weights = view_weights.to(self.device)
                        
                        if len(view_points) > 0:
                            loss = self.nerf_trainer.train_step_sdf_loss(
                                cam_pos, cam_dir, view_points, view_sdfs, 
                                self.bp_sdf, view_weights
                            )
                            batch_loss += loss
                            batch_count += 1
                    
                    if batch_count > 0:
                        total_loss += batch_loss / batch_count
                        n_batches += 1
                
                if n_batches > 0:
                    avg_loss = total_loss / n_batches
                    
                    if (epoch + 1) % 100 == 0:
                        # Evaluate on a sample of views
                        eval_losses = []
                        for j in range(min(4, n_samples)):
                            # training_data['cam_positions'] is a list, so index with [j] and add batch dimension
                            cam_pos = training_data['cam_positions'][j].unsqueeze(0).to(self.device)
                            cam_dir = training_data['cam_directions'][j].unsqueeze(0).to(self.device)
                            view_points = training_data['points_list'][j].to(self.device)
                            view_sdfs = training_data['sdfs_list'][j].to(self.device)
                            if len(view_points) > 0:
                                eval_loss, _ = self.nerf_trainer.evaluate_sdf_loss(
                                    cam_pos, cam_dir, view_points, view_sdfs, self.bp_sdf
                                )
                                eval_losses.append(eval_loss)
                        avg_eval_loss = np.mean(eval_losses) if eval_losses else 0.0
                        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.6f}, Eval Loss: {avg_eval_loss:.6f}")
            
        else:
            # ===== Coefficient Loss Training (Baseline Matching) =====
            print("Using coefficient loss (matching least squares baseline)...")
            
            # Generate training data with coefficients
            training_data = generate_training_data_from_views(
                self.bp_sdf,
                self.points,
                self.sdfs,
                camera_positions,
                camera_directions,
                focus_radius=self.focus_radius,
                focus_weight=self.focus_weight,
                frustum_masks=frustum_masks
            )
            
            print(f"Generated training data: {len(training_data['cam_positions'])} views")
            
            # Training loop with coefficient loss
            cam_pos = training_data['cam_positions'].to(self.device)
            cam_dir = training_data['cam_directions'].to(self.device)
            target_coeffs = training_data['coefficients'].to(self.device)
            
            batch_size = 8
            n_samples = len(cam_pos)
            
            for epoch in range(epochs):
                indices = torch.randperm(n_samples)
                total_loss = 0.0
                n_batches = 0
                
                for i in range(0, n_samples, batch_size):
                    batch_idx = indices[i:i+batch_size]
                    batch_pos = cam_pos[batch_idx]
                    batch_dir = cam_dir[batch_idx]
                    batch_coeffs = target_coeffs[batch_idx]
                    
                    loss = self.nerf_trainer.train_step(batch_pos, batch_dir, batch_coeffs)
                    total_loss += loss
                    n_batches += 1
                
                avg_loss = total_loss / n_batches
                
                if (epoch + 1) % 100 == 0:
                    eval_loss, _ = self.nerf_trainer.evaluate(cam_pos, cam_dir, target_coeffs)
                    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_loss:.6f}, Eval Loss: {eval_loss:.6f}")
        
        # Save model
        suffix = "_sdf_loss" if self.use_sdf_loss else "_coeff_loss"
        model_path = os.path.join(CUR_DIR, "output", f"nerf_bernstein_model{suffix}.pth")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.nerf_trainer.save_model(model_path)
        print(f"NeRF model training complete! Saved to {model_path}")

    def load_ground_truth_mesh(self):
        print("--- Loading Ground Truth Link 1 Mesh for Visualization... ---")
        mesh_path = os.path.join(ROOT_DIR, "panda_layer/meshes/visual/link1.stl")
        
        if not os.path.exists(mesh_path):
            mesh_path = glob.glob(os.path.join(ROOT_DIR, "panda_layer/meshes/voxel_128/*link1*.stl"))
            if mesh_path:
                mesh_path = mesh_path[0]
            else:
                print("WARNING: Link 1 mesh not found. Cannot plot ground truth.")
                return [], []

        try:
            mesh = trimesh.load(mesh_path)
            if isinstance(mesh, trimesh.Scene): mesh = list(mesh.geometry.values())[0]
            offset = mesh.bounding_box.centroid
            scale = np.max(np.linalg.norm(mesh.vertices - offset, axis=1))
            mesh.vertices = (mesh.vertices - offset) / scale
            return mesh.vertices, mesh.faces
        except Exception as e:
            print(f"Error loading ground truth mesh: {e}. Cannot plot ground truth.")
            return [], []

    def load_link1_data_grid_based(self, n_train_surface=15000, n_train_inside=5000):
        """
        Load training and test data using grid-based sampling to avoid data leakage.
        
        This method ensures no overlap between training and test points by:
        1. Creating a 48×48×48 grid (110,592 points) from -0.9 to 0.9
        2. Sampling training points ONLY from grid points
        3. Using all remaining grid points as test points
        
        This guarantees zero data leakage since training and test are mutually exclusive
        subsets of the same grid.
        
        Training points: Sampled from 48×48×48 grid points that are:
        - On/near mesh surface (n_train_surface points): |SDF| < 0.0075
        - Inside the mesh (n_train_inside points): SDF < 0
        
        Test points: All remaining grid points (excluding training points)
        - Guaranteed no overlap with training points
        - Complete coverage of the volume
        
        Args:
            n_train_surface: Number of training points near surface
            n_train_inside: Number of training points inside mesh
            
        Returns:
            train_points: Training point coordinates (N_train, 3)
            train_sdfs: Training SDF values (N_train,)
            train_mask: Boolean mask indicating which dense grid points are training points
            test_points: Test point coordinates (N_test, 3)
            test_sdfs: Test SDF values (N_test,)
        """
        print("--- Loading Link 1 Data Points with Grid-Based Train/Test Split... ---")
        mesh_path = os.path.join(ROOT_DIR, "panda_layer/meshes/visual/link1.stl")
        if not os.path.exists(mesh_path):
            mesh_path = glob.glob(os.path.join(ROOT_DIR, "panda_layer/meshes/voxel_128/*link1*.stl"))
            if mesh_path:
                mesh_path = mesh_path[0]
            else:
                print("WARNING: Link 1 mesh not found. Using Dummy Sphere.")
                return self.generate_dummy_sphere_grid_based()

        print(f"Using mesh for SDF sampling: {os.path.basename(mesh_path)}")
        try:
            # Load and normalize mesh
            mesh = trimesh.load(mesh_path)
            if isinstance(mesh, trimesh.Scene): mesh = list(mesh.geometry.values())[0]
            offset = mesh.bounding_box.centroid
            scale = np.max(np.linalg.norm(mesh.vertices - offset, axis=1))
            mesh.vertices = (mesh.vertices - offset) / scale
            self.mesh_normalized = mesh  # Store for later use
            
            print(f"Creating {self.grid_res}×{self.grid_res}×{self.grid_res} grid...")
            print(f"Total grid points: {len(self.grid_points_dense_np)}")
            
            # Compute SDF values for all dense grid points
            print("Computing SDF values for all grid points...")
            sdfs_all_grid = mesh_to_sdf.mesh_to_sdf(mesh, self.grid_points_dense_np)
            
            # Identify points near surface (for training)
            # Use threshold based on near-surface sampling jitter
            near_surface_threshold = 0.0075
            mask_near_surface = np.abs(sdfs_all_grid) < near_surface_threshold
            
            # Identify points inside mesh (SDF < 0)
            mask_inside = sdfs_all_grid < 0
            
            # Sample training points from grid
            print(f"Sampling {n_train_surface} training points near surface...")
            near_surface_indices = np.where(mask_near_surface)[0]
            if len(near_surface_indices) < n_train_surface:
                print(f"WARNING: Only {len(near_surface_indices)} points near surface, using all of them")
                train_surface_indices = near_surface_indices
            else:
                train_surface_indices = np.random.choice(
                    near_surface_indices, size=n_train_surface, replace=False
                )
            
            print(f"Sampling {n_train_inside} training points inside mesh...")
            # For inside points, prioritize those closer to surface for better training
            inside_indices = np.where(mask_inside)[0]
            if len(inside_indices) < n_train_inside:
                print(f"WARNING: Only {len(inside_indices)} points inside mesh, using all of them")
                train_inside_indices = inside_indices
            else:
                # Sample from inside points, giving preference to those closer to surface
                inside_sdfs = sdfs_all_grid[inside_indices]
                # Weight: closer to surface (less negative) = higher weight
                weights = -inside_sdfs  # More negative = lower weight
                weights = weights / weights.sum()  # Normalize
                train_inside_indices = np.random.choice(
                    inside_indices, size=n_train_inside, replace=False, p=weights
                )
            
            # Combine training indices
            train_indices = np.concatenate([train_surface_indices, train_inside_indices])
            train_mask = np.zeros(len(self.grid_points_dense_np), dtype=bool)
            train_mask[train_indices] = True
            
            # Extract training data
            train_points = self.grid_points_dense_np[train_mask]
            train_sdfs = sdfs_all_grid[train_mask]
            
            # Extract test data (all grid points NOT in training set)
            test_mask = ~train_mask
            test_points = self.grid_points_dense_np[test_mask]
            test_sdfs = sdfs_all_grid[test_mask]
            
            print(f"Training points: {len(train_points)}")
            print(f"  - Near surface: {len(train_surface_indices)}")
            print(f"  - Inside mesh: {len(train_inside_indices)}")
            print(f"Test points: {len(test_points)}")
            print(f"Train/test split: {len(train_points)/len(self.grid_points_dense_np)*100:.2f}% train, {len(test_points)/len(self.grid_points_dense_np)*100:.2f}% test")
            
            return (
                torch.from_numpy(train_points).float().to(self.device),
                torch.from_numpy(train_sdfs).float().to(self.device),
                train_mask,
                torch.from_numpy(test_points).float().to(self.device),
                torch.from_numpy(test_sdfs).float().to(self.device)
            )
        except Exception as e:
            print(f"Error loading mesh: {e}. Using Dummy Sphere.")
            return self.generate_dummy_sphere_grid_based()
    
    def load_link1_data(self):
        """Legacy method for backward compatibility - uses old random sampling."""
        print("--- Loading Link 1 Data Points for SDF Fitting... ---")
        mesh_path = os.path.join(ROOT_DIR, "panda_layer/meshes/visual/link1.stl")
        if not os.path.exists(mesh_path):
            mesh_path = glob.glob(os.path.join(ROOT_DIR, "panda_layer/meshes/voxel_128/*link1*.stl"))
            if mesh_path:
                mesh_path = mesh_path[0]
            else:
                print("WARNING: Link 1 mesh not found. Using Dummy Sphere.")
                return self.generate_dummy_sphere()

        print(f"Using mesh for SDF sampling: {os.path.basename(mesh_path)}")
        try:
            mesh = trimesh.load(mesh_path)
            if isinstance(mesh, trimesh.Scene): mesh = list(mesh.geometry.values())[0]
            offset = mesh.bounding_box.centroid
            scale = np.max(np.linalg.norm(mesh.vertices - offset, axis=1))
            mesh.vertices = (mesh.vertices - offset) / scale
            p_surf, s_surf = mesh_to_sdf.sample_sdf_near_surface(mesh, number_of_points=15000)
            p_rand = np.random.rand(5000, 3) * 2.0 - 1.0
            s_rand = mesh_to_sdf.mesh_to_sdf(mesh, p_rand)
            p_all = np.concatenate([p_surf, p_rand])
            s_all = np.concatenate([s_surf, s_rand])
            return torch.from_numpy(p_all).float().to(self.device), torch.from_numpy(s_all).float().to(self.device)
        except Exception as e:
            print(f"Error loading mesh: {e}. Using Dummy Sphere.")
            return self.generate_dummy_sphere()
    
    def generate_dummy_sphere_grid_based(self):
        """Generate dummy sphere data using grid-based approach."""
        # Create sphere mesh
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
        sphere.vertices = sphere.vertices  # Already centered
        
        # Compute SDF for all grid points
        sdfs_all_grid = mesh_to_sdf.mesh_to_sdf(sphere, self.grid_points_dense_np)
        
        # Sample training points
        mask_near_surface = np.abs(sdfs_all_grid) < 0.0075
        mask_inside = sdfs_all_grid < 0
        
        near_surface_indices = np.where(mask_near_surface)[0]
        train_surface_indices = np.random.choice(
            near_surface_indices, size=min(15000, len(near_surface_indices)), replace=False
        )
        
        inside_indices = np.where(mask_inside)[0]
        train_inside_indices = np.random.choice(
            inside_indices, size=min(5000, len(inside_indices)), replace=False
        )
        
        train_indices = np.concatenate([train_surface_indices, train_inside_indices])
        train_mask = np.zeros(len(self.grid_points_dense_np), dtype=bool)
        train_mask[train_indices] = True
        
        train_points = self.grid_points_dense_np[train_mask]
        train_sdfs = sdfs_all_grid[train_mask]
        
        test_mask = ~train_mask
        test_points = self.grid_points_dense_np[test_mask]
        test_sdfs = sdfs_all_grid[test_mask]
        
        return (
            torch.from_numpy(train_points).float().to(self.device),
            torch.from_numpy(train_sdfs).float().to(self.device),
            train_mask,
            torch.from_numpy(test_points).float().to(self.device),
            torch.from_numpy(test_sdfs).float().to(self.device)
        )

    def generate_dummy_sphere(self):
        n_points = 20000
        p = np.random.rand(n_points, 3) * 2.0 - 1.0
        d = np.linalg.norm(p, axis=1) - 0.5
        d += np.random.normal(0, 0.02, size=d.shape) 
        return torch.from_numpy(p).float().to(self.device), torch.from_numpy(d).float().to(self.device)

    def frustum_mask(self, points, cam_origin, cam_dir, fov_deg=60.0, aspect=1.0,
                    near=0.1, far=3.0):
        """
        points: (N,3) torch tensor
        cam_origin: (3,) torch tensor
        cam_dir: (3,) torch tensor, UNIT VECTOR!
        """
        # Vector from camera → each point
        v = points - cam_origin[None, :]
        dist = torch.norm(v, dim=1)
        
        # Distance must be inside near/far clipping planes
        mask_dist = (dist > near) & (dist < far)
        
        # Normalize v to compute angle
        v_normed = v / (dist[:, None] + 1e-9)
        
        # Cosine of angle to camera forward direction
        cos_angle = torch.sum(v_normed * cam_dir[None, :], dim=1)
        
        # Angle threshold from FOV
        half_fov_rad = torch.deg2rad(torch.tensor(fov_deg * 0.5))
        cos_thresh = torch.cos(half_fov_rad)
        
        # Inside FOV
        mask_fov = cos_angle > cos_thresh
        
        # Final frustum mask
        return mask_dist & mask_fov

    def draw_frustum_wireframe(self, ax, cam_origin, cam_dir, fov_deg=60.0, 
                          near=0.01, far=0.8, n_segments=16):
        """Draw frustum as wireframe truncated cone."""
        if torch.is_tensor(cam_origin):
            cam_origin = cam_origin.cpu().numpy()
        if torch.is_tensor(cam_dir):
            cam_dir = cam_dir.cpu().numpy()
        
        half_fov_rad = np.deg2rad(fov_deg * 0.5)
        radius_near = near * np.tan(half_fov_rad)
        radius_far = far * np.tan(half_fov_rad)
        
        up_default = np.array([0, 0, 1])
        if np.abs(np.dot(cam_dir, up_default)) > 0.9:
            up_default = np.array([0, 1, 0])
        
        right = np.cross(cam_dir, up_default)
        right = right / (np.linalg.norm(right) + 1e-9)
        up = np.cross(right, cam_dir)
        up = up / (np.linalg.norm(up) + 1e-9)
        
        angles = np.linspace(0, 2*np.pi, n_segments, endpoint=False)
        circle_near = np.zeros((n_segments, 3))
        circle_far = np.zeros((n_segments, 3))
        
        for i, angle in enumerate(angles):
            local_point = np.cos(angle) * right + np.sin(angle) * up
            circle_near[i] = cam_origin + near * cam_dir + radius_near * local_point
            circle_far[i] = cam_origin + far * cam_dir + radius_far * local_point
        
        circle_near_closed = np.vstack([circle_near, circle_near[0]])
        ax.plot(circle_near_closed[:, 0], circle_near_closed[:, 1], 
                circle_near_closed[:, 2], 'b-', alpha=0.5, linewidth=1.5)
        
        circle_far_closed = np.vstack([circle_far, circle_far[0]])
        ax.plot(circle_far_closed[:, 0], circle_far_closed[:, 1], 
                circle_far_closed[:, 2], 'b-', alpha=0.5, linewidth=1.5)
        
        step = max(1, n_segments // 4)
        for i in range(0, n_segments, step):
            ax.plot([circle_near[i, 0], circle_far[i, 0]],
                    [circle_near[i, 1], circle_far[i, 1]],
                    [circle_near[i, 2], circle_far[i, 2]], 
                    'b-', alpha=0.3, linewidth=1)

    def run(self, save_points=False):
        print("Generating 4 comparison frames at fixed camera positions...")
        
        output_dir = os.path.join(CUR_DIR, "output")
        os.makedirs(output_dir, exist_ok=True)
        
        angles = np.linspace(0, 2 * np.pi, 4, endpoint=False)
        z_angles = np.linspace(0, 2 * np.pi, 4, endpoint=False)
        
        output_frames = []
        all_metadata_rows = []
        
        for i, (ang, zang) in enumerate(zip(angles, z_angles)):
            t_start = time.time()
            print(f"\n--- Computing Frame {i+1}/4 ---")
            
            # 1. Player/Camera Position
            px = float(np.cos(ang) * self.orbit_radius)
            py = float(np.sin(ang) * self.orbit_radius)
            pz = float(np.sin(zang) * 0.4)
            
            player_pos = torch.tensor([px, py, pz]).float().to(self.device)
            
            # Compute camera direction
            obj_center = torch.tensor([0.0, 0.0, 0.0], device=self.device)
            cam_dir = (obj_center - player_pos)
            cam_dir = cam_dir / torch.norm(cam_dir)
            
            # Compute frustum mask
            frustum_mask = self.frustum_mask(
                self.points,
                cam_origin=player_pos,
                cam_dir=cam_dir,
                fov_deg=60.0,
                near=0.01,
                far=0.65
            )
            
            # 2. Get Bernstein coefficients (either from NeRF or least squares)
            if self.use_nerf and self.nerf_model is not None:
                print(f"  Using NeRF to predict coefficients...")
                with torch.no_grad():
                    weights = self.nerf_model(player_pos, cam_dir)
                active_pts = frustum_mask.sum().item()
            else:
                print(f"  Using least squares to solve for coefficients...")
                weights, active_pts = self.bp_sdf.solve_weighted_batch(
                    self.points, self.sdfs,
                    player_pos,
                    self.focus_radius,
                    self.focus_weight,
                    frustum_mask=frustum_mask
                )
            
            # 3. Predict on Grid + Marching Cubes
            sdf_grid = self.bp_sdf.predict_grid_chunked(self.grid_points, weights)
            sdf_np = sdf_grid.cpu().numpy().reshape(self.grid_res, self.grid_res, self.grid_res)
            
            try:
                verts, faces, _, _ = skimage.measure.marching_cubes(
                    sdf_np, level=0.0,
                    spacing=(1.8/(self.grid_res-1),)*3
                )
                verts -= [0.9, 0.9, 0.9]
            except RuntimeError:
                verts, faces = [], []
            
            # 3.5 Save the data and evaluation metrics
            pred_sdf_grid = sdf_grid.cpu().numpy().reshape(-1)
            
            if len(self.gt_mesh_verts) > 0 and len(self.gt_mesh_faces) > 0:
                gt_sdf_grid = mesh_to_sdf.mesh_to_sdf(
                    trimesh.Trimesh(vertices=self.gt_mesh_verts, faces=self.gt_mesh_faces),
                    self.grid_points_np
                )
                
                sse = np.sum((pred_sdf_grid - gt_sdf_grid)**2)
                mse = sse / len(pred_sdf_grid) 
                rmse = np.sqrt(mse)
                n_all_points = len(pred_sdf_grid)
                
                p_all_torch = self.points.to(self.bp_sdf.device)
                with torch.no_grad():
                    pred_s_train = self.bp_sdf.predict_grid_chunked(p_all_torch, weights).cpu().numpy().reshape(-1)
                
                gt_s_train = self.sdfs.cpu().numpy().reshape(-1)
                sse_train = np.sum((pred_s_train - gt_s_train)**2)
                mse_train = sse_train / len(pred_s_train)
                rmse_train = np.sqrt(mse_train)
                n_train_points = len(pred_s_train)
                
                # Use grid-based test points (no data leakage - guaranteed no overlap with training)
                # Test points are all grid points excluding training points
                if hasattr(self, 'test_points_dense') and len(self.test_points_dense) > 0:
                    # Evaluate on all test points from dense grid
                    with torch.no_grad():
                        pred_sdf_test = self.bp_sdf.predict_grid_chunked(self.test_points_dense, weights)
                    
                    pred_sdf_test_np = pred_sdf_test.cpu().numpy().flatten()
                    test_sdfs_gt = self.test_sdfs_dense.cpu().numpy()
                    
                    n_test_points = len(pred_sdf_test_np)
                    sse_test = np.sum((pred_sdf_test_np - test_sdfs_gt)**2)
                    mse_test = sse_test / n_test_points
                    rmse_test = np.sqrt(mse_test)
                    
                    # NEW METRIC: Test points that are in frustum AND near surface
                    # This measures view-dependent performance on visible surface points
                    near_surface_threshold = 0.0075
                    test_points_torch = self.test_points_dense.to(self.device)
                    test_sdfs_torch = self.test_sdfs_dense.to(self.device)
                    
                    # Frustum mask for test points
                    frustum_mask_test = self.frustum_mask(
                        test_points_torch,
                        cam_origin=player_pos,
                        cam_dir=cam_dir,
                        fov_deg=60.0,
                        near=0.01,
                        far=0.65
                    )
                    
                    # Near surface mask for test points
                    mask_near_surface_test = torch.abs(test_sdfs_torch) < near_surface_threshold
                    
                    # Combined mask: test points in frustum AND near surface
                    view_surface_mask = frustum_mask_test & mask_near_surface_test
                    
                    if view_surface_mask.sum().item() > 0:
                        view_surface_points = test_points_torch[view_surface_mask]
                        view_surface_sdfs_gt = test_sdfs_torch[view_surface_mask]
                        
                        with torch.no_grad():
                            pred_sdf_view_surface = self.bp_sdf.predict_grid_chunked(view_surface_points, weights)
                        
                        pred_sdf_view_surface_np = pred_sdf_view_surface.cpu().numpy().flatten()
                        view_surface_sdfs_gt_np = view_surface_sdfs_gt.cpu().numpy()
                        
                        n_view_surface_points = len(pred_sdf_view_surface_np)
                        sse_view_surface = np.sum((pred_sdf_view_surface_np - view_surface_sdfs_gt_np)**2)
                        mse_view_surface = sse_view_surface / n_view_surface_points
                        rmse_view_surface = np.sqrt(mse_view_surface)
                    else:
                        sse_view_surface = mse_view_surface = rmse_view_surface = np.nan
                        n_view_surface_points = 0
                else:
                    # Fallback to old method if grid-based split not available
                    mask_in_frustum = self.frustum_mask(
                        self.points,
                        cam_origin=player_pos,
                        cam_dir=cam_dir,
                        fov_deg=60.0,
                        near=0.01,
                        far=0.65
                    )
                    
                    mask_near_surface_train = torch.abs(self.sdfs) < 0.0075
                    surface_test_pts_mask = mask_in_frustum & mask_near_surface_train
                    
                    if surface_test_pts_mask.sum().item() > 0:
                        test_pts_torch = self.points[surface_test_pts_mask]
                        test_sdfs_gt = self.sdfs[surface_test_pts_mask].cpu().numpy()
                        
                        pred_sdf_test = self.bp_sdf.predict_grid_chunked(test_pts_torch, weights)
                        pred_sdf_test_np = pred_sdf_test.cpu().numpy().flatten()
                        
                        n_test_points = len(pred_sdf_test_np)
                        sse_test = np.sum((pred_sdf_test_np - test_sdfs_gt)**2)
                        mse_test = sse_test / n_test_points
                        rmse_test = np.sqrt(mse_test)
                    else:
                        sse_test = mse_test = rmse_test = np.nan
                        n_test_points = 0
                    
                    # Fallback: set view_surface metrics to NaN
                    sse_view_surface = mse_view_surface = rmse_view_surface = np.nan
                    n_view_surface_points = 0
            else:
                sse = mse = rmse = np.nan
                n_all_points = 0
                sse_train = mse_train = rmse_train = np.nan
                n_train_points = 0
                sse_test = mse_test = rmse_test = np.nan
                n_test_points = 0
                sse_view_surface = mse_view_surface = rmse_view_surface = np.nan
                n_view_surface_points = 0
            
            metadata_row = np.array([
                i+1, px, py, pz,
                self.focus_radius, self.focus_weight,
                sse, mse, rmse, n_all_points,
                sse_train, mse_train, rmse_train, n_train_points,
                sse_test, mse_test, rmse_test, n_test_points,
                sse_view_surface, mse_view_surface, rmse_view_surface, n_view_surface_points
            ])
            
            all_metadata_rows.append(metadata_row)
            
            # 4. Plotting
            self.ax.clear()
            self.ax.view_init(elev=self.elev, azim=self.azim)
            
            if len(self.gt_mesh_verts) > 0:
                self.ax.plot_trisurf(
                    self.gt_mesh_verts[:, 0], self.gt_mesh_verts[:, 1], self.gt_mesh_verts[:, 2],
                    triangles=self.gt_mesh_faces,
                    color='k', alpha=0.2, linewidth=0.0, edgecolor='k', label='Ground Truth'
                )
            
            if len(verts) > 0:
                self.ax.plot_trisurf(
                    verts[:, 0], verts[:, 1], verts[:, 2],
                    triangles=faces,
                    color='red', alpha=0.9, linewidth=0.1, edgecolor='k', label='Approximation'
                )
            
            self.ax.scatter([px], [py], [pz], color='red', s=200)
            
            self.ax.set_xlim(-1, 1)
            self.ax.set_ylim(-1, 1)
            self.ax.set_zlim(-1, 1)
            method_name = "NeRF" if self.use_nerf else "Least Squares"
            self.ax.set_title(f"SDF Approximation ({method_name}) - View {i+1}/4\nActive Pts: {active_pts}")
            
            if len(self.gt_mesh_verts) > 0:
                cam_origin_plot = np.array([px, py, pz])
                cam_dir_plot = cam_dir.cpu().numpy()
                
                self.draw_frustum_wireframe(
                    self.ax, cam_origin_plot, cam_dir_plot,
                    fov_deg=60.0, near=0.01, far=0.8, n_segments=16
                )
            
            # 5. Save Image
            method_suffix = "_nerf" if self.use_nerf else "_ls"
            frame_path = os.path.join(CUR_DIR, f"output/sdf_comparison_view_{i+1}{method_suffix}.png")
            self.fig.savefig(frame_path, dpi=200)
            output_frames.append(frame_path)
            
            print(f"Saved: {frame_path}  (Computed in {time.time()-t_start:.3f}s)")
        
        # Save metadata
        if len(all_metadata_rows) > 0:
            metadata_array = np.array(all_metadata_rows)
            method_suffix = "_nerf" if self.use_nerf else "_ls"
            metadata_csv_path = os.path.join(CUR_DIR, f"output/all_frames_metadata{method_suffix}.csv")
            np.savetxt(
                metadata_csv_path,
                metadata_array,
                delimiter=",",
                header="frame,cam_x,cam_y,cam_z,focus_radius,focus_weight,"
                "sse,mse,rmse,n_all_points,"
                "sse_train,mse_train,rmse_train,n_train_points,"
                "sse_test,mse_test,rmse_test,n_test_points,"
                "sse_view_surface,mse_view_surface,rmse_view_surface,n_view_surface_points",
                comments=""
            )
            print(f"\n--- Saved all metadata to: {metadata_csv_path} ---")
        
        print("\n--- Finished generating all 4 frames ---")
        for p in output_frames:
            print("  •", p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SDF Approximation with NeRF or Least Squares')
    parser.add_argument('--use-nerf', action='store_true', help='Use NeRF to predict coefficients')
    parser.add_argument('--train-nerf', action='store_true', help='Train NeRF model first')
    parser.add_argument('--nerf-model', type=str, default=None, help='Path to trained NeRF model')
    parser.add_argument('--nerf-epochs', type=int, default=1000, help='Number of training epochs')
    parser.add_argument('--degree', type=int, default=8, help='Bernstein polynomial degree')
    parser.add_argument('--use-sdf-loss', action='store_true', 
                       help='Use SDF loss for training (end-to-end, can outperform baseline). '
                            'If not set, uses coefficient matching loss (baseline).')
    
    args = parser.parse_args()
    
    sim = LiveSimulation3D(
        degree=args.degree,
        use_nerf=args.use_nerf,
        nerf_model_path=args.nerf_model,
        train_nerf=args.train_nerf,
        nerf_epochs=args.nerf_epochs,
        use_sdf_loss=args.use_sdf_loss
    )
    sim.run()

