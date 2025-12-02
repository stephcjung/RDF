# -----------------------------------------------------------------------------
# SPDX-License-Identifier: MIT
# This file is part of the RDF project.
# Copyright (c) 2023 Idiap Research Institute <contact@idiap.ch>
# Contributor: Yimming Li <yiming.li@idiap.ch>
# -----------------------------------------------------------------------------

import os
os.environ["PYOPENGL_PLATFORM"] = "egl"   # or "osmesa" if you prefer
os.environ["TRIMESH_NO_OPENGL"] = "1"     # tells trimesh not to call OpenGL
os.environ["MESA_GL_VERSION_OVERRIDE"] = "3.3"
import sys
sys.modules['pyrender'] = None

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
# Added for GIF creation
import imageio.v3 as iio 
from matplotlib.backends.backend_agg import FigureCanvasAgg 

# Disable LaTeX to avoid potential rendering lag/errors
try:
    plt.rcParams['text.usetex'] = False
except:
    pass

# CUR_DIR = os.path.dirname(os.path.abspath(__file__))
try:
    CUR_DIR = os.path.dirname(os.path.abspath(__file__))
except:
    CUR_DIR = os.getcwd()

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

    def solve_weighted_batch(self, points, sdfs, player_pos, focus_radius, focus_weight):
        d_player = torch.norm(points - player_pos, dim=1)
        W_vec = torch.ones_like(sdfs)
        mask_near_player = d_player < focus_radius
        mask_near_surface = torch.abs(sdfs) < 0.2
        active_mask = mask_near_player & mask_near_surface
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
class LiveSimulation3D:
    def __init__(self, degree=8): 
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.bp_sdf = BPSDF(degree, -1.0, 1.0, self.device)
        
        print(f"--- Initializing Live 3D Simulation (Degree={degree}) ---")
        
        self.points, self.sdfs = self.load_link1_data()
        self.gt_mesh_verts, self.gt_mesh_faces = self.load_ground_truth_mesh()
        
        self.orbit_radius = 0.8
        self.angle = 0.0
        self.z_angle = 0.0
        self.focus_radius = 0.5
        self.focus_weight = 50.0 
        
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
            mesh = trimesh.load(mesh_path, force='mesh')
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
            mesh = trimesh.load(mesh_path, force='mesh')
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

    def run(self):
        print("Starting 3D Loop and collecting 100 frames for GIF...")
        
        frames = []
        MAX_FRAMES = 100  # <-- CHANGED: Max frames set to 100
        frame = 0
        
        # CHANGED: Revert to original, smaller steps for smooth orbit over 100 frames
        ANGLE_STEP = 0.08   
        Z_ANGLE_STEP = 0.03
        
        while frame < MAX_FRAMES:
            t_start = time.time()
            
            # 1. Update Player Position (3D Orbit)
            self.angle += ANGLE_STEP
            self.z_angle += Z_ANGLE_STEP
            
            px = float(np.cos(self.angle) * self.orbit_radius)
            py = float(np.sin(self.angle) * self.orbit_radius)
            pz = float(np.sin(self.z_angle) * 0.4)
            
            player_pos = torch.tensor([px, py, pz]).float().to(self.device)
            
            # 2. Solve Weighted SDF
            weights, active_pts = self.bp_sdf.solve_weighted_batch(
                self.points, self.sdfs, 
                player_pos, 
                self.focus_radius, 
                self.focus_weight
            )
            
            # 3. Generate 3D Mesh (Marching Cubes)
            sdf_grid = self.bp_sdf.predict_grid_chunked(self.grid_points, weights)
            sdf_grid_np = sdf_grid.cpu().numpy().reshape(self.grid_res, self.grid_res, self.grid_res)
            
            try:
                verts, faces, _, _ = skimage.measure.marching_cubes(
                    sdf_grid_np, level=0.0, 
                    spacing=(1.8/(self.grid_res-1), 1.8/(self.grid_res-1), 1.8/(self.grid_res-1))
                )
                verts -= [0.9, 0.9, 0.9] 
            except RuntimeError:
                verts, faces = [], []

            # 4. Visualize
            self.ax.clear()
            
            # Keep the camera view fixed
            self.ax.view_init(elev=self.elev, azim=self.azim)
            
            # A. Plot The Ground Truth Mesh
            if len(self.gt_mesh_verts) > 0:
                 self.ax.plot_trisurf(
                    self.gt_mesh_verts[:, 0], self.gt_mesh_verts[:, 1], self.gt_mesh_verts[:, 2], 
                    triangles=self.gt_mesh_faces, 
                    color='k', alpha=0.2, linewidth=0.0, edgecolor='k', label='Ground Truth'
                )

            # B. Plot The Approximated Mesh 
            if len(verts) > 0:
                self.ax.plot_trisurf(
                    verts[:, 0], verts[:, 1], verts[:, 2], 
                    triangles=faces, 
                    color='red', alpha=0.9, linewidth=0.1, edgecolor='k', label='Approximation'
                )
            
            # C. Plot Player (Red Sphere Center)
            self.ax.scatter([px], [py], [pz], color='red', s=200, label='Player')
            
            # D. Plot Focus Zone (Wireframe approximation)
            u, v = np.mgrid[0:2*np.pi:10j, 0:np.pi:10j]
            sx = px + self.focus_radius * np.cos(u) * np.sin(v)
            sy = py + self.focus_radius * np.sin(u) * np.sin(v)
            sz = pz + self.focus_radius * np.cos(v)
            self.ax.plot_wireframe(sx, sy, sz, color='red', alpha=0.1)

            # E. Formatting
            self.ax.set_xlim(-1, 1)
            self.ax.set_ylim(-1, 1)
            self.ax.set_zlim(-1, 1)
            self.ax.set_title(f"Frame {frame+1}/{MAX_FRAMES}: SDF Comparison (Active Pts: {active_pts})")
            
            # F. Collect frame data (Using the explicit buffer print fix)
            self.fig.canvas.draw()
            
            # Use print_to_buffer to ensure the figure is fully rendered into memory
            buf, size = self.fig.canvas.print_to_buffer()
            
            # Convert the RGBA buffer (4 bytes per pixel) into a NumPy array
            img_rgba = np.frombuffer(buf, dtype=np.uint8).reshape(size[1], size[0], 4)
            
            # Convert RGBA to RGB (dropping the alpha channel)
            img = img_rgba[:, :, :3]
            frames.append(img)
            
            # G. Increment and status update
            t_end = time.time()
            print(f"Frame {frame+1}/{MAX_FRAMES} collected. Time taken: {t_end-t_start:.4f}s")
            frame += 1
        
        # 5. Save GIF after loop finishes
        gif_path = os.path.join(CUR_DIR, "sdf_link1_comparison_simulation_newlink.gif")
        print(f"--- All {MAX_FRAMES} frames collected. Saving GIF to: {gif_path} ---")
        
        # CHANGED: Duration set to 100ms (0.1s) per frame for a smooth 10 FPS animation
        iio.imwrite(gif_path, frames, duration=100, loop=0) 
        
        print("--- GIF SAVED! Simulation finished. ---")


if __name__ == '__main__':
    sim = LiveSimulation3D(degree=8)
    sim.run()