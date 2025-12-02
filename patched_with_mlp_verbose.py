# -----------------------------------------------------------------------------
# SPDX-License-Identifier: MIT
# This file is part of the RDF project.
# Copyright (c) 2023 Idiap Research Institute <contact@idiap.ch>
# Contributor: Yimming Li <yiming.li@idiap.ch>
# -----------------------------------------------------------------------------


import torch
import os
import numpy as np
import glob
import trimesh
import mesh_to_sdf
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import skimage.measure
import time
# Added for GIF creation
import imageio.v3 as iio 
from matplotlib.backends.backend_agg import FigureCanvasAgg 


# Disable LaTeX to avoid potential rendering lag/errors
try:
    plt.rcParams['text.usetex'] = False
except:
    pass


CUR_DIR = os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# BPSDF Class (Unchanged)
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
# LIVE 3D SIMULATION CLASS
# -----------------------------------------------------------------------------
# ===========================================================================
# ==== ADDED FOR RESIDUAL MLP (VERBOSE, COMMENT-PRESERVING) ==================
# ===========================================================================
# The ResidualMLP below is a small multilayer perceptron used to learn the
# residual between the analytic Bernstein SDF approximation and the ground
# truth SDF values.  We train this network on the residuals (ground_truth - bernstein)
# on the sampled point cloud and then add its predictions back onto the
# Bernstein prediction when creating the final SDF used for marching cubes
# and evaluation.  Detailed comments are included to explain every step.
#
# Notes:
# - The MLP takes only 3D coordinates (x,y,z) as input in this variant. If you
#   want view-dependent corrections (i.e. camera-dependent detail), change the
#   input to include view or camera-position features (for example, [x,y,z,cam_x,cam_y,cam_z])
#   and update the training/evaluation calls accordingly.
# - To keep runtime reasonable, we train the MLP for a small number of gradient
#   steps per frame (configurable below). This gives a fast, adaptive correction
#   without requiring long training loops.
# ===========================================================================
import torch.nn as nn
import torch.optim as optim

class ResidualMLP(nn.Module):
    """Small MLP to predict scalar SDF residuals from 3D point coordinates.

    Architecture:
        input (3) -> Linear(hidden) -> ReLU -> Linear(hidden) -> ReLU -> Linear(1)
    
    Optionally includes positional encoding for better spatial learning.

    The network outputs a single scalar per 3D point (the residual to add to the
    Bernstein SDF).
    """
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=3, use_positional_encoding=False, 
                 positional_encoding_freqs=10):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_positional_encoding = use_positional_encoding
        self.positional_encoding_freqs = positional_encoding_freqs
        
        # Positional encoding: map 3D coords to higher dimensional space
        if use_positional_encoding:
            # Each coordinate gets encoded with sin/cos at multiple frequencies
            # Output dim: 3 * 2 * freqs = 3 * 2 * 10 = 60
            self.encoding_dim = 3 * 2 * positional_encoding_freqs
            actual_input_dim = self.encoding_dim
        else:
            actual_input_dim = input_dim

        # Build network with configurable depth
        layers = []
        layers.append(nn.Linear(actual_input_dim, hidden_dim))
        layers.append(nn.ReLU(inplace=True))
        
        for _ in range(num_layers - 2):  # -2 because we have input and output layers
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        
        # Initialize weights for better training
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights with small values for better convergence."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)  # Small gain for residuals
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def positional_encode(self, x):
        """Apply positional encoding to 3D coordinates.
        
        Args:
            x: (N, 3) tensor of 3D coordinates
            
        Returns:
            (N, encoding_dim) tensor of encoded coordinates
        """
        # Create frequency bands
        freqs = torch.linspace(2.**0, 2.**(self.positional_encoding_freqs-1), 
                              self.positional_encoding_freqs, device=x.device)
        
        # Encode each coordinate with sin/cos
        encoded = []
        for i in range(3):  # x, y, z
            for freq in freqs:
                encoded.append(torch.sin(freq * np.pi * x[:, i:i+1]))
                encoded.append(torch.cos(freq * np.pi * x[:, i:i+1]))
        
        return torch.cat(encoded, dim=1)

    def forward(self, x):
        """Forward pass.

        Args:
            x: Tensor of shape (N, 3) containing 3D coordinates.

        Returns:
            Tensor of shape (N, 1) containing predicted residuals.
        """
        if self.use_positional_encoding:
            x = self.positional_encode(x)
        return self.net(x)

# End of ResidualMLP additions.


class LiveSimulation3D:
    def __init__(self, degree=8): 
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.bp_sdf = BPSDF(degree, -1.0, 1.0, self.device)

        # ===========================================================================
        # ==== ADDED: Residual MLP initialization (kept verbose for clarity) ========
        # ===========================================================================
        # We create a small ResidualMLP instance that will be trained on the residuals
        # between the Bernstein approximation and the ground-truth SDF values. The
        # network, optimizer, and loss are stored as members of the simulation so
        # they persist between frames if desired.
        #
        # TUNING GUIDE:
        # --------------
        # If MLP isn't making a difference, try:
        # 1. Increase mlp_steps_per_frame (50 -> 200 -> 500) for more training
        # 2. Increase mlp_hidden_dim (128 -> 256 -> 512) for more capacity
        # 3. Increase mlp_num_layers (2 -> 4 -> 6) for deeper network
        # 4. Enable mlp_use_pos_encoding (True) for better spatial learning
        # 5. Adjust mlp_learning_rate (try 1e-3, 5e-4, 1e-4, 2e-4)
        # 6. Enable mlp_train_on_large_residuals (True) to focus on harder points
        # 7. Check residual stats in output - if residuals are tiny (<0.001), MLP may not help
        # 8. If loss doesn't decrease, try different learning rate or more steps
        # ===========================================================================
        
        # MLP Architecture hyperparameters (tunable)
        self.mlp_hidden_dim = 256  # Increased from 128 for more capacity
        self.mlp_num_layers = 4   # Deeper network (was 2, now 4 layers)
        self.mlp_use_pos_encoding = False  # Disable positional encoding (user preference)
        self.mlp_pos_encoding_freqs = 10  # Number of frequency bands for positional encoding
        
        self.mlp = ResidualMLP(
            input_dim=3, 
            hidden_dim=self.mlp_hidden_dim,
            num_layers=self.mlp_num_layers,
            use_positional_encoding=self.mlp_use_pos_encoding,
            positional_encoding_freqs=self.mlp_pos_encoding_freqs
        ).to(self.device)
        
        # Training hyperparameters (tunable)
        self.mlp_learning_rate = 5e-4  # Increased from 1e-3, can try 1e-3, 5e-4, 1e-4
        self.mlp_optimizer = optim.Adam(self.mlp.parameters(), lr=self.mlp_learning_rate)
        # Mean squared error is the natural choice for SDF residual regression.
        self.mlp_loss_fn = nn.MSELoss()
        # How many gradient steps to perform each frame (tradeoff: speed vs accuracy)
        self.mlp_steps_per_frame = 200  # Increased from 50 for better convergence
        # Batch size used when training on residuals sampled from the point cloud.
        self.mlp_batch_size = 512
        # Focus training on points with larger residuals (more informative)
        self.mlp_train_on_large_residuals = True  # New: focus on points with larger errors
        self.mlp_residual_threshold_percentile = 50  # Train on top 50% of residuals by magnitude
        # ===========================================================================
        
        print(f"--- Initializing Live 3D Simulation (Degree={degree}) ---")
        
        self.points, self.sdfs = self.load_link1_data()
        self.gt_mesh_verts, self.gt_mesh_faces = self.load_ground_truth_mesh()
        
        self.orbit_radius = 0.8
        self.angle = 0.0
        self.z_angle = 0.0
        self.focus_radius = 0.5
        self.focus_weight = 50.0 
        # self.focus_weight = 30.0 
        
        self.grid_res = 32 
        x = np.linspace(-0.9, 0.9, self.grid_res)
        y = np.linspace(-0.9, 0.9, self.grid_res)
        z = np.linspace(-0.9, 0.9, self.grid_res)
        grid_x, grid_y, grid_z = np.meshgrid(x, y, z, indexing='ij')
        
        self.grid_points_np = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1)
        self.grid_points = torch.from_numpy(self.grid_points_np).float().to(self.device)
        
        # Matplotlib Setup for GIF Generation
        plt.ion()
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.fig.canvas = FigureCanvasAgg(self.fig) 
        
        # Initial view angle 
        self.elev = 30
        self.azim = -60


    def load_ground_truth_mesh(self):
        print("--- Loading Ground Truth Link 1 Mesh for Visualization... ---")
        mesh_path = os.path.join(CUR_DIR, "panda_layer/meshes/visual/link1.stl")
        
        if not os.path.exists(mesh_path):
            mesh_path = glob.glob(os.path.join(CUR_DIR, "panda_layer/meshes/voxel_128/*link1*.stl"))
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


    def load_link1_data(self):
        print("--- Loading Link 1 Data Points for SDF Fitting... ---")
        mesh_path = os.path.join(CUR_DIR, "panda_layer/meshes/visual/link1.stl")
        if not os.path.exists(mesh_path):
            mesh_path = glob.glob(os.path.join(CUR_DIR, "panda_layer/meshes/voxel_128/*link1*.stl"))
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


    def generate_dummy_sphere(self):
        n_points = 20000
        p = np.random.rand(n_points, 3) * 2.0 - 1.0
        d = np.linalg.norm(p, axis=1) - 0.5
        d += np.random.normal(0, 0.02, size=d.shape) 
        return torch.from_numpy(p).float().to(self.device), torch.from_numpy(d).float().to(self.device)

    def train_residual_mlp(self, pts, residuals, mask=None):
        """Train the residual MLP for a small number of steps using mini-batches.

        This function is intentionally verbose and documents every step:
        - pts: (N,3) torch tensor of 3D points (on the same device as self.mlp).
        - residuals: (N,) or (N,1) torch tensor of target residuals (SDF_gt - SDF_bern).
        - mask: (N,) optional boolean tensor to filter which points to train on.
        The method will sample random mini-batches and perform self.mlp_steps_per_frame
        gradient steps per frame to quickly adapt the MLP to the current residuals.

        Note: both inputs should be on the same device as the model (self.device).
        """
        if pts is None or residuals is None:
            # Nothing to train on
            return {
                'initial_loss': np.nan,
                'final_loss': np.nan,
                'avg_loss': np.nan,
                'improvement_percent': np.nan,
                'n_training_points': 0,
                'n_steps': 0
            }

        # Ensure residuals shape is (N,)
        if residuals.dim() == 2 and residuals.shape[1] == 1:
            residuals = residuals.squeeze(1)

        # Apply mask if provided (e.g., to focus on near-surface + frustum points)
        if mask is not None:
            pts = pts[mask]
            residuals = residuals[mask]

        N = pts.shape[0]
        if N == 0:
            print("  Warning: No points to train MLP on after filtering!")
            return {
                'initial_loss': np.nan,
                'final_loss': np.nan,
                'avg_loss': np.nan,
                'improvement_percent': np.nan,
                'n_training_points': 0,
                'n_steps': 0
            }

        # Optionally filter to points with larger residuals (more informative for learning)
        if self.mlp_train_on_large_residuals and N > 100:
            residual_abs = residuals.abs()
            threshold = torch.quantile(residual_abs, self.mlp_residual_threshold_percentile / 100.0)
            mask = residual_abs >= threshold
            pts_filtered = pts[mask]
            residuals_filtered = residuals[mask]
            N_filtered = pts_filtered.shape[0]
            
            if N_filtered > 0:
                pts = pts_filtered
                residuals = residuals_filtered
                N = N_filtered
                print(f"  Training on {N} points with larger residuals (threshold: {threshold.item():.6f})")
        else:
            print(f"  Training on all {N} points")

        # Set training mode
        self.mlp.train()

        batch_size = min(self.mlp_batch_size, N)
        
        # Track average loss for verification
        total_loss = 0.0
        initial_loss = None

        for step in range(self.mlp_steps_per_frame):
            # Random indices for a mini-batch
            idx = torch.randint(0, N, (batch_size,), device=self.device)

            batch_x = pts[idx]          # (batch_size, 3)
            batch_y = residuals[idx]    # (batch_size,)

            # Forward prediction (note: MLP returns shape (B,1))
            pred_y = self.mlp(batch_x).squeeze(1)

            # Compute loss (MSE on residual)
            loss = self.mlp_loss_fn(pred_y, batch_y)
            total_loss += loss.item()
            
            # Track initial loss
            if step == 0:
                initial_loss = loss.item()

            # Backprop + optimizer step
            self.mlp_optimizer.zero_grad()
            loss.backward()
            # Optional gradient clipping to stabilize updates
            torch.nn.utils.clip_grad_norm_(self.mlp.parameters(), max_norm=1.0)
            self.mlp_optimizer.step()

        # After training steps, switch to evaluation mode for inference
        self.mlp.eval()

        # Compute training statistics
        avg_loss = total_loss / self.mlp_steps_per_frame
        final_loss = loss.item() if 'loss' in locals() else avg_loss
        improvement = None
        if initial_loss is not None and initial_loss > 0:
            improvement = ((initial_loss - final_loss) / initial_loss) * 100
        
        # Print training statistics
        if initial_loss is not None:
            print(f"  MLP training: {self.mlp_steps_per_frame} steps, loss: {initial_loss:.6f} -> {final_loss:.6f} ({improvement:+.1f}% improvement)")
        else:
            print(f"  MLP training: {self.mlp_steps_per_frame} steps, avg loss: {avg_loss:.6f}")
        
        # Return training metrics for CSV logging
        return {
            'initial_loss': initial_loss if initial_loss is not None else avg_loss,
            'final_loss': final_loss,
            'avg_loss': avg_loss,
            'improvement_percent': improvement if improvement is not None else 0.0,
            'n_training_points': N,
            'n_steps': self.mlp_steps_per_frame
        }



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
        """
        Draw frustum as wireframe truncated cone.
        
        cam_origin: (3,) torch tensor or numpy array
        cam_dir: (3,) torch tensor or numpy array (normalized)
        fov_deg: field of view in degrees
        near, far: clipping plane distances
        n_segments: number of segments for circle approximation
        """
        # Convert to numpy if needed
        if torch.is_tensor(cam_origin):
            cam_origin = cam_origin.cpu().numpy()
        if torch.is_tensor(cam_dir):
            cam_dir = cam_dir.cpu().numpy()
        
        # Compute radii at near and far planes
        half_fov_rad = np.deg2rad(fov_deg * 0.5)
        radius_near = near * np.tan(half_fov_rad)
        radius_far = far * np.tan(half_fov_rad)
        
        # Create coordinate system: cam_dir is forward, need up and right vectors
        # Use a default up vector (0,0,1) and compute right via cross product
        up_default = np.array([0, 0, 1])
        if np.abs(np.dot(cam_dir, up_default)) > 0.9:  # Too parallel, use different up
            up_default = np.array([0, 1, 0])
        
        right = np.cross(cam_dir, up_default)
        right = right / (np.linalg.norm(right) + 1e-9)
        up = np.cross(right, cam_dir)
        up = up / (np.linalg.norm(up) + 1e-9)
        
        # Generate circle points for near plane
        angles = np.linspace(0, 2*np.pi, n_segments, endpoint=False)
        circle_near = np.zeros((n_segments, 3))
        circle_far = np.zeros((n_segments, 3))
        
        for i, angle in enumerate(angles):
            # Point on circle in local coordinate system
            local_point = np.cos(angle) * right + np.sin(angle) * up
            circle_near[i] = cam_origin + near * cam_dir + radius_near * local_point
            circle_far[i] = cam_origin + far * cam_dir + radius_far * local_point
        
        # Draw near plane circle - thicker and brighter for visibility
        circle_near_closed = np.vstack([circle_near, circle_near[0]])
        ax.plot(circle_near_closed[:, 0], circle_near_closed[:, 1], 
                circle_near_closed[:, 2], 'blue', alpha=0.9, linewidth=2.0, zorder=10)
        
        # Draw far plane circle - thicker and brighter for visibility
        circle_far_closed = np.vstack([circle_far, circle_far[0]])
        ax.plot(circle_far_closed[:, 0], circle_far_closed[:, 1], 
                circle_far_closed[:, 2], 'blue', alpha=0.9, linewidth=2.0, zorder=10)
        
        # Draw lines connecting near to far (every 4th point for cleaner look)
        step = max(1, n_segments // 4)  # Draw 4 connecting lines
        for i in range(0, n_segments, step):
            ax.plot([circle_near[i, 0], circle_far[i, 0]],
                    [circle_near[i, 1], circle_far[i, 1]],
                    [circle_near[i, 2], circle_far[i, 2]], 
                    'blue', alpha=0.9, linewidth=2.0, zorder=10)

    def run(self, save_points=False):
        print("Generating 4 comparison frames at fixed camera positions...")

        output_dir = os.path.join(CUR_DIR, "output")
        os.makedirs(output_dir, exist_ok=True)

        # Choose 4 equally spaced angles around the object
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

            # Compute camera direction toward object center (for frustum filtering)
            obj_center = torch.tensor([0.0, 0.0, 0.0], device=self.device)
            cam_dir = (obj_center - player_pos)
            cam_dir = cam_dir / torch.norm(cam_dir)

            # Compute frustum mask using existing method
            frustum_mask = self.frustum_mask(
                self.points,
                cam_origin=player_pos,
                cam_dir=cam_dir,
                fov_deg=60.0,
                near=0.01,
                far=0.65
            )

            # 2. Solve SDF Approximation (with frustum filtering)
            weights, active_pts = self.bp_sdf.solve_weighted_batch(
                self.points, self.sdfs,
                player_pos,
                self.focus_radius,
                self.focus_weight,
                frustum_mask=frustum_mask
            )


            # ------------------------------------------------------------------
            # === Compute Bernstein prediction on sampled (training) points ===
            # We compute the Bernstein model's prediction on the same points used
            # to fit the basis (self.points). The residual between ground truth
            # SDF (self.sdfs) and this Bernstein prediction is what the MLP will learn.
            # We keep torch.no_grad() here because we don't need gradients through
            # the Bernstein evaluation; gradients are handled when training the MLP.
            # ------------------------------------------------------------------
            with torch.no_grad():
                pred_bern_train = self.bp_sdf.predict_grid_chunked(self.points, weights).squeeze()

            # Residual targets for MLP: r = ground_truth_sdf - bernstein_prediction
            residual_targets = (self.sdfs - pred_bern_train).detach()

            # Reuse camera direction and frustum mask computed earlier for solve_weighted_batch
            # (cam_dir and frustum_mask already computed above)
            cam_origin = player_pos
            mask_in_frustum = frustum_mask  # Reuse the frustum mask from earlier
            
            # Near-surface mask (same threshold as used for test points)
            mask_near_surface = torch.abs(self.sdfs) < 0.0075
            
            # Combined mask: points near surface AND within camera frustum
            mlp_training_mask = mask_in_frustum & mask_near_surface
            
            n_mlp_training_points = mlp_training_mask.sum().item()
            print(f"  MLP training mask: {n_mlp_training_points} points (near surface + in frustum)")
            
            # Print residual statistics for verification (on filtered points)
            if n_mlp_training_points > 0:
                residual_filtered = residual_targets[mlp_training_mask]
                residual_mean = residual_filtered.mean().item()
                residual_std = residual_filtered.std().item()
                residual_abs_mean = residual_filtered.abs().mean().item()
                print(f"  Residual stats (filtered): mean={residual_mean:.6f}, std={residual_std:.6f}, abs_mean={residual_abs_mean:.6f}")
            else:
                residual_mean = residual_targets.mean().item()
                residual_std = residual_targets.std().item()
                residual_abs_mean = residual_targets.abs().mean().item()
                print(f"  Residual stats (all points): mean={residual_mean:.6f}, std={residual_std:.6f}, abs_mean={residual_abs_mean:.6f}")
                print(f"  Warning: No points in frustum+surface, training on all points")

            # Train the MLP on residuals (focusing on near-surface + frustum points)
            mlp_training_metrics = self.train_residual_mlp(self.points, residual_targets, mask=mlp_training_mask if n_mlp_training_points > 0 else None)
            # 3. Predict on Grid + Marching Cubes
            # === Compute full SDF on grid: Bernstein prediction + MLP residual ===
            with torch.no_grad():
                sdf_grid_bern = self.bp_sdf.predict_grid_chunked(self.grid_points, weights)
                try:
                    sdf_grid_res = self.mlp(self.grid_points).squeeze()
                except Exception:
                    sdf_grid_res = torch.zeros_like(sdf_grid_bern)
                sdf_grid = sdf_grid_bern + sdf_grid_res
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
            pred_sdf_grid = sdf_grid.cpu().numpy().reshape(-1)       # predicted

            # Compute GT SDF if ground truth mesh is available (in our project it is always available)
            if len(self.gt_mesh_verts) > 0 and len(self.gt_mesh_faces) > 0:
                gt_sdf_grid = mesh_to_sdf.mesh_to_sdf(
                    trimesh.Trimesh(vertices=self.gt_mesh_verts, faces=self.gt_mesh_faces),
                    self.grid_points_np  # (N,3) numpy
                )
                
                # --- Compute SSE, MSE, RMSE for all grid points ---
                sse = np.sum((pred_sdf_grid - gt_sdf_grid)**2)
                mse = sse / len(pred_sdf_grid) 
                rmse = np.sqrt(mse)
                n_all_points = len(pred_sdf_grid)
                
                # --- Compute SSE, MSE, RMSE for training points ---
                # Points are already torch tensors on self.device
                p_all_torch = self.points.to(self.bp_sdf.device)

                with torch.no_grad():
                                    pred_s_train_bern = self.bp_sdf.predict_grid_chunked(p_all_torch, weights)
                with torch.no_grad():
                    try:
                        pred_s_train_res = self.mlp(p_all_torch).squeeze()
                    except Exception:
                        pred_s_train_res = torch.zeros_like(pred_s_train_bern)
                pred_s_train = (pred_s_train_bern + pred_s_train_res).cpu().numpy().reshape(-1)

                gt_s_train = self.sdfs.cpu().numpy().reshape(-1)
                sse_train = np.sum((pred_s_train - gt_s_train)**2)
                mse_train = sse_train / len(pred_s_train)
                rmse_train = np.sqrt(mse_train)
                n_train_points = len(pred_s_train)


                # --- Compute SSE, MSE, RMSE for test points (points within conic camera frustum) ---
                # Reuse camera direction and frustum mask computed earlier for MLP training
                # (cam_dir and mask_in_frustum already computed above)
                
                # Near-surface mask (same as used for MLP training)
                mask_near_surface_train = torch.abs(self.sdfs) < 0.0075

                # Combine masks (same combination as used for MLP training)
                surface_test_pts_mask = mask_in_frustum & mask_near_surface_train

                if surface_test_pts_mask.sum().item() > 0:
                    test_pts_torch = self.points[surface_test_pts_mask]
                    test_sdfs_gt = self.sdfs[surface_test_pts_mask].cpu().numpy()

                    # Compute Bernstein prediction + MLP residual for test points
                    with torch.no_grad():
                        pred_sdf_test_bern = self.bp_sdf.predict_grid_chunked(test_pts_torch, weights)
                    with torch.no_grad():
                        try:
                            pred_sdf_test_res = self.mlp(test_pts_torch).squeeze()
                        except Exception:
                            pred_sdf_test_res = torch.zeros_like(pred_sdf_test_bern)
                    pred_sdf_test = pred_sdf_test_bern + pred_sdf_test_res
                    pred_sdf_test_np = pred_sdf_test.cpu().numpy().flatten()

                    n_test_points = len(pred_sdf_test_np)
                    sse_test = np.sum((pred_sdf_test_np - test_sdfs_gt)**2)
                    mse_test = sse_test / n_test_points
                    rmse_test = np.sqrt(mse_test)

                else:
                    sse_test = mse_test = rmse_test = np.nan
                    n_test_points = 0
                
                # Save the data and evaluation metrics if save_points is True
                if save_points:
                    dataset = np.column_stack([
                        self.grid_points_np,    # (N,3)
                        pred_sdf_grid,          # predicted sdf
                        gt_sdf_grid             # ground truth sdf
                    ])
                    
                    # --- Save dataset to CSV ---
                    csv_path = os.path.join(CUR_DIR, f"output/sdf_dataset_frame_{i+1}.csv")
                    np.savetxt(csv_path, dataset,
                            delimiter=",",
                            header="x,y,z,predicted_sdf,ground_truth_sdf",
                            comments='')
                    
                    # --- Save dataset to .npz as well ---
                    npz_path = os.path.join(CUR_DIR, f"output/sdf_dataset_frame_{i+1}.npz")
                    np.savez(npz_path,
                            points=self.grid_points_np,
                            pred_sdf=pred_sdf_grid,
                            gt_sdf=gt_sdf_grid)
            else:
                # Save only predicted SDF if GT is not available - This should never happen in our project
                sse = np.nan  # Can't compute SSE without ground truth
                mse = np.nan
                rmse = np.nan
                n_all_points = 0
                sse_train = np.nan
                mse_train = np.nan
                rmse_train = np.nan
                n_train_points = 0
                sse_test = np.nan
                mse_test = np.nan
                rmse_test = np.nan
                n_test_points = 0
                
                if save_points:
                    dataset = np.column_stack([
                        self.grid_points_np,    # (N,3)
                        pred_sdf_grid           # predicted sdf only
                    ])
                    
                    csv_path = os.path.join(CUR_DIR, f"output/sdf_dataset_frame_{i+1}.csv")
                    np.savetxt(csv_path, dataset,
                            delimiter=",",
                            header="x,y,z,predicted_sdf",
                            comments='')
                    
                    npz_path = os.path.join(CUR_DIR, f"output/sdf_dataset_frame_{i+1}.npz")
                    np.savez(npz_path,
                            points=self.grid_points_np,
                            pred_sdf=pred_sdf_grid)

            # --- Save per-frame metadata as row in all_metadata_rows list ---
            # Extract MLP training metrics (with defaults if not available)
            mlp_init_loss = mlp_training_metrics['initial_loss'] if mlp_training_metrics else np.nan
            mlp_final_loss = mlp_training_metrics['final_loss'] if mlp_training_metrics else np.nan
            mlp_avg_loss = mlp_training_metrics['avg_loss'] if mlp_training_metrics else np.nan
            mlp_improvement = mlp_training_metrics['improvement_percent'] if mlp_training_metrics else np.nan
            mlp_n_train_pts = mlp_training_metrics['n_training_points'] if mlp_training_metrics else 0
            mlp_n_steps = mlp_training_metrics['n_steps'] if mlp_training_metrics else 0
            
            metadata_row = np.array([
                i+1,
                px, py, pz,
                self.focus_radius,
                self.focus_weight,
                sse,            # SSE for all grid points
                mse,            # MSE for all grid points
                rmse,           # RMSE for all grid points
                n_all_points,   # Number of all grid points
                sse_train,      # SSE for training points
                mse_train,      # MSE for training points
                rmse_train,     # RMSE for training points
                n_train_points,  # Number of training points
                sse_test,       # SSE for test points
                mse_test,       # MSE for test points
                rmse_test,      # RMSE for test points
                n_test_points,  # Number of test points
                mlp_init_loss,  # MLP initial training loss
                mlp_final_loss, # MLP final training loss
                mlp_avg_loss,   # MLP average training loss
                mlp_improvement, # MLP improvement percentage
                mlp_n_train_pts, # MLP number of training points
                mlp_n_steps      # MLP number of training steps
            ])

            all_metadata_rows.append(metadata_row)

            # 4. Plotting
            self.ax.clear()
            self.ax.view_init(elev=self.elev, azim=self.azim)

            # Draw frustum BEFORE meshes (so parts behind mesh are visible)
            if len(self.gt_mesh_verts) > 0:  # Only if we computed cam_dir
                obj_center = np.array([0.0, 0.0, 0.0])
                cam_origin_plot = np.array([px, py, pz])
                cam_dir_plot = obj_center - cam_origin_plot
                cam_dir_plot = cam_dir_plot / (np.linalg.norm(cam_dir_plot) + 1e-9)
                
                self.draw_frustum_wireframe(
                    self.ax, 
                    cam_origin_plot, 
                    cam_dir_plot,
                    fov_deg=60.0,
                    near=0.01,
                    far=0.65,
                    n_segments=16
                )

            # Ground truth mesh
            if len(self.gt_mesh_verts) > 0:
                self.ax.plot_trisurf(
                    self.gt_mesh_verts[:, 0], self.gt_mesh_verts[:, 1], self.gt_mesh_verts[:, 2],
                    triangles=self.gt_mesh_faces,
                    color='k', alpha=0.2, linewidth=0.0, edgecolor='k', label='Ground Truth'
                )

            # Approximated mesh
            if len(verts) > 0:
                self.ax.plot_trisurf(
                    verts[:, 0], verts[:, 1], verts[:, 2],
                    triangles=faces,
                    color='red', alpha=0.9, linewidth=0.1, edgecolor='k', label='Approximation'
                )


            # Player location
            self.ax.scatter([px], [py], [pz], color='red', s=200)

            # Focus sphere (wireframe)
            u, v = np.mgrid[0:2*np.pi:10j, 0:np.pi:10j]
            sx = px + self.focus_radius * np.cos(u) * np.sin(v)
            sy = py + self.focus_radius * np.sin(u) * np.sin(v)
            sz = pz + self.focus_radius * np.cos(v)
            self.ax.plot_wireframe(sx, sy, sz, color='red', alpha=0.1)

            self.ax.set_xlim(-1, 1)
            self.ax.set_ylim(-1, 1)
            self.ax.set_zlim(-1, 1)
            self.ax.set_title(f"SDF Approximation - View {i+1}/4\nActive Pts: {active_pts}")

            # Draw frustum AGAIN AFTER meshes (so parts in front of mesh are visible)
            if len(self.gt_mesh_verts) > 0:  # Only if we computed cam_dir
                self.draw_frustum_wireframe(
                    self.ax, 
                    cam_origin_plot, 
                    cam_dir_plot,
                    fov_deg=60.0,
                    near=0.01,
                    far=0.65,
                    n_segments=16
                )

            # 5. Save Image
            frame_path = os.path.join(CUR_DIR, f"output/sdf_comparison_view_{i+1}.png")
            self.fig.savefig(frame_path, dpi=200)
            output_frames.append(frame_path)

            print(f"Saved: {frame_path}  (Computed in {time.time()-t_start:.3f}s)")

        # --- Save all metadata to a single CSV file after loop finishes ---
        if len(all_metadata_rows) > 0:
            metadata_array = np.array(all_metadata_rows)
            metadata_csv_path = os.path.join(CUR_DIR, "output/all_frames_metadata.csv")
            np.savetxt(
                metadata_csv_path,
                metadata_array,
                delimiter=",",
                header="frame,cam_x,cam_y,cam_z,focus_radius,focus_weight,"
                "sse,mse,rmse,n_all_points,"
                "sse_train,mse_train,rmse_train,n_train_points,"
                "sse_test,mse_test,rmse_test,n_test_points,"
                "mlp_init_loss,mlp_final_loss,mlp_avg_loss,mlp_improvement_percent,mlp_n_train_points,mlp_n_steps",
                comments=""
            )
            print(f"\n--- Saved all metadata to: {metadata_csv_path} ---")

        print("\n--- Finished generating all 4 frames ---")
        for p in output_frames:
            print("  •", p)


if __name__ == '__main__':
    sim = LiveSimulation3D(degree=8)
    # sim = LiveSimulation3D(degree=5)
    sim.run()
