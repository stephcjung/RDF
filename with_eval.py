# -----------------------------------------------------------------------------
# SPDX-License-Identifier: MIT
# This file is part of the RDF project.
# Copyright (c) 2023 Idiap Research Institute <contact@idiap.ch>
# Contributor: Yimming Li <yiming.li@idiap.ch>
# -----------------------------------------------------------------------------

'''
Old version, checkpoint
'''

import os
# Force trimesh to not use any OpenGL or display-dependent backends
os.environ["DISPLAY"] = ""
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TRIMESH_NO_VISUAL"] = "1"
os.environ["MPLBACKEND"] = "Agg"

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
        # lambda_reg = 1e-4
        lambda_reg = 1e-2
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
            # mesh = trimesh.load(mesh_path)
            mesh = trimesh.load(mesh_path, force='mesh', skip_materials=True, process=False)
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
            # mesh = trimesh.load(mesh_path)
            mesh = trimesh.load(mesh_path, force='mesh', skip_materials=True, process=False)
            if isinstance(mesh, trimesh.Scene): mesh = list(mesh.geometry.values())[0]
            offset = mesh.bounding_box.centroid
            scale = np.max(np.linalg.norm(mesh.vertices - offset, axis=1))
            mesh.vertices = (mesh.vertices - offset) / scale
            p_surf, s_surf = mesh_to_sdf.sample_sdf_near_surface(mesh, number_of_points=15000)
            p_rand = np.random.rand(5000, 3) * 2.0 - 1.0

            # p_surf, s_surf = mesh_to_sdf.sample_sdf_near_surface(mesh, number_of_points=8000)
            # p_rand = np.random.rand(2000, 3) * 2.0 - 1.0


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


    def run(self, save_points=False):
        print("Generating 4 comparison frames at fixed camera positions...")

        # Create output directory if it doesn't exist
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

            # 2. Solve SDF Approximation
            weights, active_pts = self.bp_sdf.solve_weighted_batch(
                self.points, self.sdfs,
                player_pos,
                self.focus_radius,
                self.focus_weight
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
            # --- Build dataset for this frame ---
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
                    pred_s_train = self.bp_sdf.predict_grid_chunked(p_all_torch, weights).cpu().numpy().reshape(-1)

                gt_s_train = self.sdfs.cpu().numpy().reshape(-1)
                sse_train = np.sum((pred_s_train - gt_s_train)**2)
                mse_train = sse_train / len(pred_s_train)
                rmse_train = np.sqrt(mse_train)
                n_train_points = len(pred_s_train)

                # --- Compute SSE, MSE, RMSE for all grid points near surface (test points) ---
                # Identify test points (according to logic used in solve_weighted_batch to identify active points)
                # choose radius = 3σ = 0.0075 of largest Gaussian jitter in mesh_to_sdf.sample_sdf_near_surface()
                d_player_train = torch.norm(self.points - player_pos, dim=1)
                mask_near_player_train = d_player_train < self.focus_radius
                mask_near_surface_train = torch.abs(self.sdfs) < 0.0075
                surface_test_pts_mask = mask_near_player_train & mask_near_surface_train
                
                if surface_test_pts_mask.sum().item() > 0:
                    # Get test points
                    test_pts_torch = self.points[surface_test_pts_mask]
                    test_sdfs_gt = self.sdfs[surface_test_pts_mask].cpu().numpy()  # Ground truth SDF for active points
                    
                    # Predict SDF at test point locations using fitted weights
                    test_points_np = test_pts_torch.cpu().numpy()
                    test_pts_torch_for_pred = test_pts_torch  # Already on correct device
                    pred_sdf_test = self.bp_sdf.predict_grid_chunked(test_pts_torch_for_pred, weights)
                    pred_sdf_test_np = pred_sdf_test.cpu().numpy().flatten()
                    
                    # Compute metrics
                    n_test_points = len(pred_sdf_test_np)
                    sse_test = np.sum((pred_sdf_test_np - test_sdfs_gt)**2)
                    mse_test = sse_test / n_test_points
                    rmse_test = np.sqrt(mse_test)
                else:
                    # No active points (shouldn't happen, but handle it)
                    sse_test = np.nan
                    mse_test = np.nan
                    rmse_test = np.nan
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
                n_test_points   # Number of test points
            ])

            all_metadata_rows.append(metadata_row)

            # 4. Plotting
            self.ax.clear()
            self.ax.view_init(elev=self.elev, azim=self.azim)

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
                "sse,mse,rmse, n_all_points,"
                "sse_train,mse_train,rmse_train,n_train_points,"
                "sse_test,mse_test,rmse_test,n_test_points",
                comments=""
            )
            print(f"\n--- Saved all metadata to: {metadata_csv_path} ---")

        print("\n--- Finished generating all 4 frames ---")
        for p in output_frames:
            print("  •", p)




if __name__ == '__main__':
    sim = LiveSimulation3D(degree=5)
    # sim = LiveSimulation3D(degree=5)
    sim.run()
