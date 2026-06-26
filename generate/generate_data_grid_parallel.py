import argparse
import os
import sys
import math
import numpy as np
import torch
import h5py
import random
import time

from typing import Tuple
from scipy.integrate import solve_ivp
from copy import copy
from datetime import datetime
from joblib import Parallel, delayed
from equations.PDEs import PDE, KdV, KS, Heat, CombinedEquation


def check_files(pde: PDE, modes: dict, coeff_batch_size: int = None) -> None:
    """
    Check if data files exist and replace them if wanted.
    Args:
        pde (PDE): pde at hand [KS, KdV, Heat]
        modes (dict): mode ([train, valid, test]), replace, num_samples, training suffix
        coeff_batch_size (int): coefficient batch size to include in filename
    Returns:
            None
    """
    for mode, replace, num_samples, suffix in modes:
        save_name = "data/" + "_".join([str(pde), mode])
        if mode == "train" and coeff_batch_size is not None:
            save_name = save_name + "_envsize" + str(coeff_batch_size)
        if suffix:
            save_name = save_name + "_" + suffix
        if (replace == True):
            if os.path.exists(f'{save_name}.h5'):
                os.remove(f'{save_name}.h5')
                print(f'File {save_name}.h5 is deleted.')
            else:
                print(f'No file {save_name}.h5 exists yet.')
        else:
            print(f'File {save_name}.h5 is kept.')

def check_directory() -> None:
    """
    Check if data and log directories exist, and create otherwise.
    """
    if os.path.exists(f'data'):
        print(f'Data directory exists and will be written to.')
    else:
        os.mkdir(f'data')
        print(f'Data directory created.')

    if not os.path.exists(f'data/log'):
        os.mkdir(f'data/log')

def uniform_grid(N: int = 32) -> np.ndarray:
    """
    Get uniform grid with N points: 1/N, 2/N, ..., N/N
    Args:
         N (int): number of points (default 32)
    Returns:
        np.ndarray: array of N grid points from 1/N to 1
    """
    return np.arange(1, N + 1) / N

def initial_conditions(A: np.ndarray, phi: np.ndarray, l: np.ndarray, L: float):
    """
    Return initial conditions based on initial parameters.
    Args:
        A (np.ndarray): amplitude of different sine waves
        phi (np.ndarray): phase shift of different sine waves
        l (np.ndarray): frequency of different sine waves
        L (float): length of the spatial domain
    Returns:
        None
    """
    def fnc(x):
        u = np.sum(A * np.sin(2 * np.pi * l * x / L + phi), -1)
        return u
    return fnc

def params(pde: PDE, batch_size: int, device: torch.cuda.device="cpu") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get initial parameters for KdV, KS, and Burgers' equation.
    Args:
        pde (PDE): pde at hand [KS, KdV, Heat]
        batch_size (int): batch size
        device: device (cpu/gpu)
    Returns:
        np.ndarray: amplitude of different sin waves
        np.ndarray: phase shift
        np.ndarray: space dependent frequency
    """
    A = np.random.rand(1, pde.N) - 0.5
    phi = 2.0 * np.pi * np.random.rand(1, pde.N)
    l = np.random.randint(pde.lmin, pde.lmax, (1, pde.N))
    return A, phi, l

def inv_cole_hopf(psi0: np.ndarray, scale: float = 10.) -> np.ndarray:
    """
    Inverse Cole-Hopf transformation to obtain Heat equation out of initial conditions of Burgers' equation.
    Args:
        psi0 (np.ndarray): Burgers' equation (at arbitrary timestep) which gets transformed into Heat equation
        scale (float): scaling factor for transformation
    Returns:
        np.ndarray: transformed Heat equation
    """
    psi0 = psi0 - np.amin(psi0)
    psi0 = scale * 2 * ((psi0 / np.amax(psi0)) - 0.5)
    psi0 = np.exp(psi0)
    return psi0

def generate_trajectories(pde: PDE,
                          mode: str,
                          num_samples: int,
                          suffix: str,
                          batch_size: int,
                          device: torch.cuda.device="cpu") -> None:
    """
    Generate data trajectories for KdV, KS equation on periodic spatial domains.
    Args:
        pde (PDE): pde at hand [KS, KdV, Heat]
        mode (str): [train, valid, test]
        num_samples (int): how many trajectories do we create
        suffix (str): naming suffix for special trajectories
        batch_size (int): batch size
        device: device (cpu/gpu)
    Returns:
        None
    """

    # parallel data generation is not yet implemented
    assert(batch_size == 1)
    num_batches = num_samples // batch_size

    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Number of samples: {num_samples}')

    sys.stdout.flush()

    save_name = "data/" + "_".join([pde_string, mode])
    if mode == "train":
        save_name = save_name + "_" + str(num_samples)
    if suffix:
        save_name = save_name + '_' + suffix
    h5f = h5py.File("".join([save_name, '.h5']), 'a')
    dataset = h5f.create_group(mode)

    tcoord = {}
    xcoord = {}
    dx = {}
    dt = {}
    h5f_u = {}

    # Tolerance of the solver
    tol = 1e-9
    nt = pde.grid_size[0]
    nx = pde.grid_size[1]
    # The field u, the coordinations (xcoord, tcoord) and dx, dt are saved
    # All nt time steps of each trajectories are saved
    h5f_u = dataset.create_dataset(f'pde_{nt}-{nx}', (num_samples, nt, nx), dtype=float)
    xcoord = dataset.create_dataset(f'x', (num_samples, nx), dtype=float)
    dx = dataset.create_dataset(f'dx', (num_samples,), dtype=float)
    tcoord = dataset.create_dataset(f't', (num_samples, nt), dtype=float)
    dt = dataset.create_dataset(f'dt', (num_samples,), dtype=float)

    # Track timing for benchmarking
    trajectory_times = []

    for idx in range(num_batches):
        
        # Start timing for this trajectory
        trajectory_start_time = time.time()

        # For the Heat (Burgers') equation, a fixed grid is used
        # For KdV and KS, the grid is flexible ->  this is due to scale symmetries which we want to exploit
        if pde_string == 'Heat':
            T = pde.tmax
            L = pde.L

        else:
            t1 = pde.tmax - pde.tmax / 10
            t2 = pde.tmax + pde.tmax / 10
            T = (t1 - t2) * np.random.rand() + t2
            l1 = pde.L - pde.L / 10
            l2 = pde.L + pde.L / 10
            L = (l1 - l2) * np.random.rand() + l2

        t = np.linspace(pde.tmin, T, nt)
        x = np.linspace(0, (1 - 1.0 / nx) * L, nx)

        # Parameters for initial conditions
        A, omega, l = params(pde, batch_size, device=device)

        # Initial condition of the equation at end
        u0 = initial_conditions(A, omega, l, L)(x[:, None])

        # We use the initial condition of Burgers' equation and inverse Cole-Hopf transform it into the Heat equation
        if pde_string == 'Heat':
            u0 = inv_cole_hopf(u0)

        # We use WENO reconstruction as spatial solver for stability
        if hasattr(pde, 'weno_reconstruction') and pde.weno_reconstruction is not None:
            spatial_method = pde.weno_reconstruction
            print(f"Using WENO reconstruction for spatial discretization")
        else:
            # Fallback to pseudospectral reconstruction
            spatial_method = pde.pseudospectral_reconstruction
            print(f"Using pseudospectral reconstruction for spatial discretization")

        # Solving for the full trajectories
        # For integration in time, we use an implicit Runge-Kutta method of Radau IIA family, order 5
        solved_trajectory = solve_ivp(fun=spatial_method,
                                      t_span=[t[0], t[-1]],
                                      y0=u0,
                                      method='Radau',
                                      t_eval=t,
                                      args=(L, ),
                                      atol=tol,
                                      rtol=tol)

        # Saving the trajectories, if successfully solved
        if solved_trajectory.success:
            sol = solved_trajectory.y.T
            h5f_u[idx:idx+1, :, :] = sol
            xcoord[idx:idx+1, :] = x
            dx[idx:idx+1] = L/nx
            tcoord[idx:idx + 1, :] = t
            dt[idx:idx+1] = T/(nt-1)
            
            # Record time for successful trajectory
            trajectory_end_time = time.time()
            trajectory_times.append(trajectory_end_time - trajectory_start_time)

        else:
            print("Solution was not successful.")

        print("Solved indices: {:d} : {:d}".format(idx * batch_size, (idx + 1) * batch_size - 1))
        print("Solved batches: {:d} of {:d}".format(idx + 1, num_batches))
        sys.stdout.flush()

    print()
    print("Data saved")
    
    # Print timing statistics
    if trajectory_times:
        avg_time = np.mean(trajectory_times)
        std_time = np.std(trajectory_times)
        print(f"Trajectory generation timing:")
        print(f"  Average time per trajectory: {avg_time:.4f} seconds")
        print(f"  Standard deviation: {std_time:.4f} seconds")
        print(f"  Total successful trajectories: {len(trajectory_times)}")
    
    print()
    print()
    h5f.close()


def generate_combined_trajectories(pde: CombinedEquation,
                                 mode: str,
                                 num_samples: int,
                                 suffix: str,
                                 batch_size: int,
                                 alpha_range: list,
                                 beta_range: list,
                                 gamma_range: list,
                                 coeff_batch_size: int = 1,
                                 device: torch.cuda.device="cpu") -> None:
    """
    Generate data trajectories for Combined equation with configurable physics parameters.
    Args:
        pde (CombinedEquation): combined equation PDE
        mode (str): [train, valid, test]
        num_samples (int): how many trajectories do we create
        suffix (str): naming suffix for special trajectories
        batch_size (int): batch size (for parallel processing, currently must be 1)
        alpha_range (list): [min, max] range for advection coefficient
        beta_range (list): [min, max] range for diffusion coefficient
        gamma_range (list): [min, max] range for dispersion coefficient
        coeff_batch_size (int): number of consecutive trajectories that use same PDE coefficients
        device: device (cpu/gpu)
    Returns:
        None
    """
    
    # parallel data generation is not yet implemented
    assert(batch_size == 1)
    num_batches = num_samples // batch_size

    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Number of samples: {num_samples}')
    print(f'Alpha range: {alpha_range}')
    print(f'Beta range: {beta_range}')
    print(f'Gamma range: {gamma_range}')

    sys.stdout.flush()

    save_name = "data/" + "_".join([pde_string, mode])
    if mode == "train":
        save_name = save_name + "_envsize" + str(coeff_batch_size)
    if suffix:
        save_name = save_name + '_' + suffix
    h5f = h5py.File("".join([save_name, '.h5']), 'a')
    dataset = h5f.create_group(mode)
    
    # Store experiment metadata
    dataset.attrs['alpha_range'] = alpha_range
    dataset.attrs['beta_range'] = beta_range
    dataset.attrs['gamma_range'] = gamma_range
    dataset.attrs['physics_components'] = [
        'advection' if alpha_range[1] > 0 else '',
        'diffusion' if beta_range[1] > 0 else '', 
        'dispersion' if gamma_range[1] > 0 else ''
    ]
    dataset.attrs['generation_timestamp'] = str(datetime.now())

    tcoord = {}
    xcoord = {}
    dx = {}
    dt = {}
    h5f_u = {}
    h5f_alpha = {}
    h5f_beta = {}
    h5f_gamma = {}
    h5f_A = {}
    h5f_phi = {}
    h5f_l = {}

    # Tolerance of the solver
    tol = 1e-9
    nt = pde.grid_size[0]
    nx = pde.grid_size[1]
    
    # The field u, the coordinations (xcoord, tcoord) and dx, dt are saved
    h5f_u = dataset.create_dataset(f'pde_{nt}-{nx}', (num_samples, nt, nx), dtype=float)
    xcoord = dataset.create_dataset(f'x', (num_samples, nx), dtype=float)
    dx_dataset = dataset.create_dataset(f'dx', (num_samples,), dtype=float)
    tcoord = dataset.create_dataset(f't', (num_samples, nt), dtype=float)
    dt_dataset = dataset.create_dataset(f'dt', (num_samples,), dtype=float)
    
    # Store PDE parameters
    h5f_alpha = dataset.create_dataset('alpha', (num_samples, ), dtype=float)
    h5f_beta = dataset.create_dataset('beta', (num_samples, ), dtype=float)
    h5f_gamma = dataset.create_dataset('gamma', (num_samples, ), dtype=float)
    
    # Store initial condition parameters
    h5f_A = dataset.create_dataset('A', (num_samples, pde.N), dtype=float)
    h5f_phi = dataset.create_dataset('phi', (num_samples, pde.N), dtype=float)
    h5f_l = dataset.create_dataset('l', (num_samples, pde.N), dtype=int)

    # Track timing for benchmarking
    trajectory_times = []

    # Initialize PDE coefficients for batched parameter generation
    alpha, beta, gamma = None, None, None
    
    for idx in range(num_batches):
        
        # Start timing for this trajectory
        trajectory_start_time = time.time()

        # Fixed grid for combined equation (similar to Heat in LPSDA)
        T = pde.tmax
        L = pde.L

        t = np.linspace(pde.tmin, T, nt)
        x = np.linspace(0, (1 - 1.0 / nx) * L, nx)

        # Sample new PDE parameters every coeff_batch_size trajectories
        if idx % coeff_batch_size == 0:
            if alpha_range[0] == alpha_range[1]:
                alpha = alpha_range[0]
            else:
                alpha = np.random.uniform(alpha_range[0], alpha_range[1])
                
            if beta_range[0] == beta_range[1]:
                beta = beta_range[0]
            else:
                beta = np.random.uniform(beta_range[0], beta_range[1])
                
            if gamma_range[0] == gamma_range[1]:
                gamma = gamma_range[0]
            else:
                gamma = np.random.uniform(gamma_range[0], gamma_range[1])
            
            print(f"New PDE coefficients for trajectories {idx}-{min(idx+coeff_batch_size-1, num_batches-1)}: α={alpha:.3f}, β={beta:.3f}, γ={gamma:.3f}")

        # Set PDE parameters (same for coeff_batch_size consecutive trajectories)
        pde.alpha = alpha
        pde.beta = beta
        pde.gamma = gamma

        # Parameters for initial conditions
        A, phi, l = params(pde, batch_size, device=device)

        # Initial condition of the equation
        u0 = initial_conditions(A, phi, l, L)(x[:, None])

        # We use WENO reconstruction as spatial solver for stability
        if hasattr(pde, 'weno_reconstruction') and pde.weno_reconstruction is not None:
            spatial_method = pde.weno_reconstruction
            print(f"Using WENO reconstruction for spatial discretization")
        else:
            # Fallback to pseudospectral reconstruction
            spatial_method = pde.pseudospectral_reconstruction
            print(f"Using pseudospectral reconstruction for spatial discretization")

        # Solving for the full trajectories
        # For integration in time, we use an implicit Runge-Kutta method of Radau IIA family, order 5
        solved_trajectory = solve_ivp(fun=spatial_method,
                                      t_span=[t[0], t[-1]],
                                      y0=u0,
                                      method='Radau',
                                      t_eval=t,
                                      args=(L, ),
                                      atol=tol,
                                      rtol=tol)

        # Saving the trajectories, if successfully solved
        if solved_trajectory.success:
            sol = solved_trajectory.y.T
            h5f_u[idx:idx+1, :, :] = sol
            xcoord[idx:idx+1, :] = x
            dx_dataset[idx:idx+1] = L/nx
            tcoord[idx:idx + 1, :] = t
            dt_dataset[idx:idx+1] = T/(nt-1)
            
            # Save PDE parameters
            h5f_alpha[idx:idx+1] = alpha
            h5f_beta[idx:idx+1] = beta
            h5f_gamma[idx:idx+1] = gamma
            
            # Save initial condition parameters
            h5f_A[idx:idx+1, :] = A.flatten()
            h5f_phi[idx:idx+1, :] = phi.flatten()
            h5f_l[idx:idx+1, :] = l.flatten()
            
            # Record time for successful trajectory
            trajectory_end_time = time.time()
            trajectory_times.append(trajectory_end_time - trajectory_start_time)

        else:
            print("Solution was not successful.")

        print("Solved indices: {:d} : {:d}".format(idx * batch_size, (idx + 1) * batch_size - 1))
        print("Solved batches: {:d} of {:d}".format(idx + 1, num_batches))
        sys.stdout.flush()

    print()
    print("Data saved")
    
    # Print timing statistics
    if trajectory_times:
        avg_time = np.mean(trajectory_times)
        std_time = np.std(trajectory_times)
        print(f"Trajectory generation timing:")
        print(f"  Average time per trajectory: {avg_time:.4f} seconds")
        print(f"  Standard deviation: {std_time:.4f} seconds")
        print(f"  Total successful trajectories: {len(trajectory_times)}")
    
    print()
    print()
    h5f.close()


def generate_combined_trajectories_grid(pde: CombinedEquation,
                                       mode: str,
                                       suffix: str,
                                       alpha_range: list,
                                       beta_range: list,
                                       gamma_range: list,
                                       grid_sizes: dict,
                                       coeff_batch_size: int = 1,
                                       device: torch.cuda.device="cpu") -> None:
    """
    Generate data trajectories for Combined equation using systematic grid sampling of physics parameters.
    Args:
        pde (CombinedEquation): combined equation PDE
        mode (str): [train, valid, test]
        suffix (str): naming suffix for special trajectories
        alpha_range (list): [min, max] range for advection coefficient
        beta_range (list): [min, max] range for diffusion coefficient
        gamma_range (list): [min, max] range for dispersion coefficient
        grid_sizes (dict): grid sizes for each parameter {'alpha': N, 'beta': N, 'gamma': N}
        coeff_batch_size (int): number of trajectories to generate per parameter combination
        device: device (cpu/gpu)
    Returns:
        None
    """
    
    # Create parameter grids
    alpha_grid = uniform_grid(grid_sizes.get('alpha', 1)) * (alpha_range[1] - alpha_range[0]) + alpha_range[0] if grid_sizes.get('alpha', 0) > 0 else np.array([alpha_range[0]])
    beta_grid = uniform_grid(grid_sizes.get('beta', 1)) * (beta_range[1] - beta_range[0]) + beta_range[0] if grid_sizes.get('beta', 0) > 0 else np.array([beta_range[0]])
    gamma_grid = uniform_grid(grid_sizes.get('gamma', 1)) * (gamma_range[1] - gamma_range[0]) + gamma_range[0] if grid_sizes.get('gamma', 0) > 0 else np.array([gamma_range[0]])
    
    # Create parameter combinations using meshgrid
    if len(alpha_grid) > 1 and len(beta_grid) > 1 and len(gamma_grid) > 1:
        # 3D grid (ALL experiment)
        alpha_mesh, beta_mesh, gamma_mesh = np.meshgrid(alpha_grid, beta_grid, gamma_grid, indexing='ij')
        param_combinations = list(zip(alpha_mesh.flatten(), beta_mesh.flatten(), gamma_mesh.flatten()))
    elif len(alpha_grid) > 1 and len(beta_grid) > 1:
        # 2D grid (HE experiment)
        alpha_mesh, beta_mesh = np.meshgrid(alpha_grid, beta_grid, indexing='ij')
        param_combinations = [(a, b, gamma_grid[0]) for a, b in zip(alpha_mesh.flatten(), beta_mesh.flatten())]
    elif len(beta_grid) > 1 and len(gamma_grid) > 1:
        # 2D grid (BG experiment)
        beta_mesh, gamma_mesh = np.meshgrid(beta_grid, gamma_grid, indexing='ij')
        param_combinations = [(alpha_grid[0], b, g) for b, g in zip(beta_mesh.flatten(), gamma_mesh.flatten())]
    elif len(alpha_grid) > 1 and len(gamma_grid) > 1:
        # 2D grid (ED experiment)
        alpha_mesh, gamma_mesh = np.meshgrid(alpha_grid, gamma_grid, indexing='ij')
        param_combinations = [(a, beta_grid[0], g) for a, g in zip(alpha_mesh.flatten(), gamma_mesh.flatten())]
    elif len(beta_grid) > 1:
        # 1D grid (HEAT experiment)
        param_combinations = [(alpha_grid[0], b, gamma_grid[0]) for b in beta_grid]
    elif len(gamma_grid) > 1:
        # 1D grid (DISP experiment) 
        param_combinations = [(alpha_grid[0], beta_grid[0], g) for g in gamma_grid]
    else:
        # Single point
        param_combinations = [(alpha_grid[0], beta_grid[0], gamma_grid[0])]
    
    num_grid_points = len(param_combinations)
    num_samples = num_grid_points * coeff_batch_size  # Total trajectories = grid points × trajectories per point
    batch_size = 1  # Grid generation uses batch_size=1
    
    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Number of grid points: {num_grid_points}')
    print(f'Trajectories per grid point: {coeff_batch_size}')
    print(f'Total number of samples: {num_samples}')
    print(f'Alpha grid: {len(alpha_grid)} points in [{alpha_range[0]}, {alpha_range[1]}]')
    print(f'Beta grid: {len(beta_grid)} points in [{beta_range[0]}, {beta_range[1]}]')
    print(f'Gamma grid: {len(gamma_grid)} points in [{gamma_range[0]}, {gamma_range[1]}]')

    sys.stdout.flush()

    save_name = "data/" + "_".join([pde_string, mode])
    if mode == "train":
        save_name = save_name + "_gridparam" + str(num_samples)
    if suffix:
        save_name = save_name + '_' + suffix
    h5f = h5py.File("".join([save_name, '.h5']), 'a')
    dataset = h5f.create_group(mode)
    
    # Store experiment metadata
    dataset.attrs['alpha_range'] = alpha_range
    dataset.attrs['beta_range'] = beta_range
    dataset.attrs['gamma_range'] = gamma_range
    dataset.attrs['grid_sizes'] = [grid_sizes.get('alpha', 1), grid_sizes.get('beta', 1), grid_sizes.get('gamma', 1)]
    dataset.attrs['generation_type'] = 'grid_based'
    dataset.attrs['physics_components'] = [
        'advection' if alpha_range[1] > 0 else '',
        'diffusion' if beta_range[1] > 0 else '', 
        'dispersion' if gamma_range[1] > 0 else ''
    ]
    dataset.attrs['generation_timestamp'] = str(datetime.now())

    # Tolerance of the solver
    tol = 1e-9
    nt = pde.grid_size[0]
    nx = pde.grid_size[1]
    
    # The field u, the coordinations (xcoord, tcoord) and dx, dt are saved
    h5f_u = dataset.create_dataset(f'pde_{nt}-{nx}', (num_samples, nt, nx), dtype=float)
    xcoord = dataset.create_dataset(f'x', (num_samples, nx), dtype=float)
    dx_dataset = dataset.create_dataset(f'dx', (num_samples,), dtype=float)
    tcoord = dataset.create_dataset(f't', (num_samples, nt), dtype=float)
    dt_dataset = dataset.create_dataset(f'dt', (num_samples,), dtype=float)
    
    # Store PDE parameters
    h5f_alpha = dataset.create_dataset('alpha', (num_samples, ), dtype=float)
    h5f_beta = dataset.create_dataset('beta', (num_samples, ), dtype=float)
    h5f_gamma = dataset.create_dataset('gamma', (num_samples, ), dtype=float)
    
    # Store initial condition parameters
    h5f_A = dataset.create_dataset('A', (num_samples, pde.N), dtype=float)
    h5f_phi = dataset.create_dataset('phi', (num_samples, pde.N), dtype=float)
    h5f_l = dataset.create_dataset('l', (num_samples, pde.N), dtype=int)

    # Track timing for benchmarking
    trajectory_times = []
    
    trajectory_idx = 0
    for grid_idx, (alpha, beta, gamma) in enumerate(param_combinations):
        print(f"Grid point {grid_idx+1}/{num_grid_points}: α={alpha:.4f}, β={beta:.4f}, γ={gamma:.4f}")
        
        # Set PDE parameters from grid
        pde.alpha = alpha
        pde.beta = beta
        pde.gamma = gamma
        
        for traj_in_batch in range(coeff_batch_size):
            print(f"  Trajectory {traj_in_batch+1}/{coeff_batch_size} for this grid point")
            
            # Start timing for this trajectory
            trajectory_start_time = time.time()

            # Fixed grid for combined equation
            T = pde.tmax
            L = pde.L

            t = np.linspace(pde.tmin, T, nt)
            x = np.linspace(0, (1 - 1.0 / nx) * L, nx)

            # Parameters for initial conditions
            A, phi, l = params(pde, batch_size, device=device)

            # Initial condition of the equation
            u0 = initial_conditions(A, phi, l, L)(x[:, None])

            # We use WENO reconstruction as spatial solver for stability
            if hasattr(pde, 'weno_reconstruction') and pde.weno_reconstruction is not None:
                spatial_method = pde.weno_reconstruction
            else:
                # Fallback to pseudospectral reconstruction
                spatial_method = pde.pseudospectral_reconstruction

            # Solving for the full trajectories
            solved_trajectory = solve_ivp(fun=spatial_method,
                                          t_span=[t[0], t[-1]],
                                          y0=u0,
                                          method='Radau',
                                          t_eval=t,
                                          args=(L, ),
                                          atol=tol,
                                          rtol=tol)

            # Saving the trajectories, if successfully solved
            if solved_trajectory.success:
                sol = solved_trajectory.y.T
                h5f_u[trajectory_idx:trajectory_idx+1, :, :] = sol
                xcoord[trajectory_idx:trajectory_idx+1, :] = x
                dx_dataset[trajectory_idx:trajectory_idx+1] = L/nx
                tcoord[trajectory_idx:trajectory_idx + 1, :] = t
                dt_dataset[trajectory_idx:trajectory_idx+1] = T/(nt-1)
                
                # Save PDE parameters
                h5f_alpha[trajectory_idx:trajectory_idx+1] = alpha
                h5f_beta[trajectory_idx:trajectory_idx+1] = beta
                h5f_gamma[trajectory_idx:trajectory_idx+1] = gamma
                
                # Save initial condition parameters
                h5f_A[trajectory_idx:trajectory_idx+1, :] = A.flatten()
                h5f_phi[trajectory_idx:trajectory_idx+1, :] = phi.flatten()
                h5f_l[trajectory_idx:trajectory_idx+1, :] = l.flatten()
                
                # Record time for successful trajectory
                trajectory_end_time = time.time()
                trajectory_times.append(trajectory_end_time - trajectory_start_time)
                
                trajectory_idx += 1

            else:
                print("Solution was not successful.")

            sys.stdout.flush()

    print()
    print("Data saved")
    
    # Print timing statistics
    if trajectory_times:
        avg_time = np.mean(trajectory_times)
        std_time = np.std(trajectory_times)
        print(f"Trajectory generation timing:")
        print(f"  Average time per trajectory: {avg_time:.4f} seconds")
        print(f"  Standard deviation: {std_time:.4f} seconds")
        print(f"  Total successful trajectories: {len(trajectory_times)}")
    
    print()
    print()
    h5f.close()


def solve_grid_batch(pde_class, pde_config, nx, nt, L, T, param_combinations, start_idx, end_idx, batch_id, save_dir, experiment_name, trajectories_per_point=1):
    """
    Solve a batch of PDE trajectories for grid-based parameter combinations.
    
    Args:
        pde_class: CombinedEquation class
        pde_config: Configuration dictionary for PDE initialization
        nx, nt: Spatial and temporal grid sizes
        L, T: Domain length and time
        param_combinations: List of (alpha, beta, gamma) tuples
        start_idx: Start index in param_combinations
        end_idx: End index in param_combinations
        batch_id: Unique identifier for this batch
        save_dir: Directory to save temporary files
        experiment_name: Name of the experiment
        trajectories_per_point: Number of trajectories to generate per grid point
    
    Returns:
        str: Path to temporary HDF5 file
    """
    # Create PDE instance
    pde = pde_class(**pde_config, experiment_name=experiment_name)
    
    num_grid_points = end_idx - start_idx
    batch_size = num_grid_points * trajectories_per_point
    trajectories = np.zeros((batch_size, nt, nx), dtype=np.float32)
    
    # Storage for parameters
    alpha_vals = np.zeros(batch_size, dtype=np.float32)
    beta_vals = np.zeros(batch_size, dtype=np.float32)
    gamma_vals = np.zeros(batch_size, dtype=np.float32)
    A_vals = np.zeros((batch_size, pde.N), dtype=np.float32)
    phi_vals = np.zeros((batch_size, pde.N), dtype=np.float32)
    l_vals = np.zeros((batch_size, pde.N), dtype=int)
    
    t_eval = np.linspace(0, T, nt)
    x = np.linspace(0, (1 - 1.0 / nx) * L, nx)
    
    tol = 1e-9
    
    output_idx = 0
    for i, (alpha, beta, gamma) in enumerate(param_combinations[start_idx:end_idx]):
        # Set PDE parameters from grid
        pde.alpha = alpha
        pde.beta = beta
        pde.gamma = gamma
        
        # Generate multiple trajectories for this grid point
        for traj_idx in range(trajectories_per_point):
            alpha_vals[output_idx] = alpha
            beta_vals[output_idx] = beta
            gamma_vals[output_idx] = gamma
            
            # Generate new initial conditions for each trajectory
            A, phi, l = params(pde, 1)
            u0 = initial_conditions(A, phi, l, L)(x[:, None])
            
            # Store initial condition parameters
            A_vals[output_idx] = A.flatten()
            phi_vals[output_idx] = phi.flatten()
            l_vals[output_idx] = l.flatten()
            
            # Choose spatial method
            if hasattr(pde, 'weno_reconstruction') and pde.weno_reconstruction is not None:
                spatial_method = pde.weno_reconstruction
            else:
                spatial_method = pde.pseudospectral_reconstruction
            
            # Solve PDE
            sol = solve_ivp(spatial_method, [0, T], u0.flatten(), t_eval=t_eval,
                           method="Radau", args=(L,), rtol=tol, atol=tol)
            
            if sol.success:
                trajectories[output_idx] = sol.y.T
            else:
                print(f"Warning: Solution failed for grid point α={alpha:.4f}, β={beta:.4f}, γ={gamma:.4f}, trajectory {traj_idx}")
                trajectories[output_idx] = np.zeros((nt, nx))
            
            output_idx += 1
    
    # Save to temporary file
    tmp_file = os.path.join(save_dir, f"batch_{batch_id}.h5")
    with h5py.File(tmp_file, "w") as f:
        f["trajectories"] = trajectories
        f["x"] = np.tile(x, (batch_size, 1))
        f["t"] = np.tile(t_eval, (batch_size, 1))
        f["dx"] = np.full(batch_size, L/nx)
        f["dt"] = np.full(batch_size, T/(nt-1))
        f["alpha"] = alpha_vals
        f["beta"] = beta_vals
        f["gamma"] = gamma_vals
        f["A"] = A_vals
        f["phi"] = phi_vals
        f["l"] = l_vals
    
    return tmp_file


def merge_grid_h5_files(batch_files, param_combinations, coeff_batch_size):
    """
    Merge multiple HDF5 batch files from grid-based generation, 
    repeating each grid point's data coeff_batch_size times.
    
    Args:
        batch_files: List of HDF5 file paths
        param_combinations: List of (alpha, beta, gamma) parameter combinations
        coeff_batch_size: Number of trajectories per grid point
    
    Returns:
        Dictionary containing all merged data arrays
    """
    # First pass: get total size and data shapes
    total_grid_points = 0
    data_shape = None
    
    for f in batch_files:
        with h5py.File(f, "r") as fin:
            batch_size = fin["trajectories"].shape[0]
            total_grid_points += batch_size
            if data_shape is None:
                data_shape = fin["trajectories"].shape[1:]
    
    total_trajectories = total_grid_points * coeff_batch_size
    nt, nx = data_shape
    
    # Initialize output arrays
    trajectories = np.zeros((total_trajectories, nt, nx), dtype=np.float32)
    x_coords = np.zeros((total_trajectories, nx), dtype=np.float32)
    t_coords = np.zeros((total_trajectories, nt), dtype=np.float32)
    dx_vals = np.zeros(total_trajectories, dtype=np.float32)
    dt_vals = np.zeros(total_trajectories, dtype=np.float32)
    alpha_vals = np.zeros(total_trajectories, dtype=np.float32)
    beta_vals = np.zeros(total_trajectories, dtype=np.float32)
    gamma_vals = np.zeros(total_trajectories, dtype=np.float32)
    
    # Get N for initial condition parameters
    with h5py.File(batch_files[0], "r") as fin:
        N = fin["A"].shape[1]
    
    A_vals = np.zeros((total_trajectories, N), dtype=np.float32)
    phi_vals = np.zeros((total_trajectories, N), dtype=np.float32)
    l_vals = np.zeros((total_trajectories, N), dtype=int)
    
    # Second pass: merge and repeat data
    output_idx = 0
    
    for f in batch_files:
        with h5py.File(f, "r") as fin:
            batch_trajectories = fin["trajectories"][:]
            batch_size = batch_trajectories.shape[0]
            
            # For each grid point in the batch
            for grid_idx in range(batch_size):
                # Repeat the trajectory data coeff_batch_size times
                for repeat in range(coeff_batch_size):
                    trajectories[output_idx] = batch_trajectories[grid_idx]
                    x_coords[output_idx] = fin["x"][grid_idx]
                    t_coords[output_idx] = fin["t"][grid_idx]
                    dx_vals[output_idx] = fin["dx"][grid_idx]
                    dt_vals[output_idx] = fin["dt"][grid_idx]
                    alpha_vals[output_idx] = fin["alpha"][grid_idx]
                    beta_vals[output_idx] = fin["beta"][grid_idx]
                    gamma_vals[output_idx] = fin["gamma"][grid_idx]
                    
                    # For initial conditions, generate new ones for each repeat
                    A_vals[output_idx] = fin["A"][grid_idx] if repeat == 0 else A_vals[output_idx-1]
                    phi_vals[output_idx] = fin["phi"][grid_idx] if repeat == 0 else phi_vals[output_idx-1]
                    l_vals[output_idx] = fin["l"][grid_idx] if repeat == 0 else l_vals[output_idx-1]
                    
                    output_idx += 1
    
    return {
        "trajectories": trajectories,
        "x": x_coords,
        "t": t_coords,
        "dx": dx_vals,
        "dt": dt_vals,
        "alpha": alpha_vals,
        "beta": beta_vals,
        "gamma": gamma_vals,
        "A": A_vals,
        "phi": phi_vals,
        "l": l_vals
    }


def generate_combined_trajectories_grid_parallel(pde: CombinedEquation,
                                                mode: str,
                                                suffix: str,
                                                alpha_range: list,
                                                beta_range: list,
                                                gamma_range: list,
                                                grid_sizes: dict,
                                                coeff_batch_size: int = 1,
                                                num_parallel_jobs: int = -1,
                                                device: torch.cuda.device="cpu") -> None:
    """
    Generate data trajectories for Combined equation using systematic grid sampling 
    with parallel processing across CPU cores.
    
    Args:
        pde (CombinedEquation): combined equation PDE
        mode (str): [train, valid, test]
        suffix (str): naming suffix for special trajectories
        alpha_range (list): [min, max] range for advection coefficient
        beta_range (list): [min, max] range for diffusion coefficient
        gamma_range (list): [min, max] range for dispersion coefficient
        grid_sizes (dict): grid sizes for each parameter {'alpha': N, 'beta': N, 'gamma': N}
        coeff_batch_size (int): number of trajectories to generate per parameter combination
        num_parallel_jobs (int): number of parallel jobs (-1 for all cores)
        device: device (cpu/gpu)
    Returns:
        None
    """
    
    # Create parameter grids (same as original)
    alpha_grid = uniform_grid(grid_sizes.get('alpha', 1)) * (alpha_range[1] - alpha_range[0]) + alpha_range[0] if grid_sizes.get('alpha', 0) > 0 else np.array([alpha_range[0]])
    beta_grid = uniform_grid(grid_sizes.get('beta', 1)) * (beta_range[1] - beta_range[0]) + beta_range[0] if grid_sizes.get('beta', 0) > 0 else np.array([beta_range[0]])
    gamma_grid = uniform_grid(grid_sizes.get('gamma', 1)) * (gamma_range[1] - gamma_range[0]) + gamma_range[0] if grid_sizes.get('gamma', 0) > 0 else np.array([gamma_range[0]])
    
    # Create parameter combinations using meshgrid
    if len(alpha_grid) > 1 and len(beta_grid) > 1 and len(gamma_grid) > 1:
        # 3D grid (ALL experiment)
        alpha_mesh, beta_mesh, gamma_mesh = np.meshgrid(alpha_grid, beta_grid, gamma_grid, indexing='ij')
        param_combinations = list(zip(alpha_mesh.flatten(), beta_mesh.flatten(), gamma_mesh.flatten()))
    elif len(alpha_grid) > 1 and len(beta_grid) > 1:
        # 2D grid (HE experiment)
        alpha_mesh, beta_mesh = np.meshgrid(alpha_grid, beta_grid, indexing='ij')
        param_combinations = [(a, b, gamma_grid[0]) for a, b in zip(alpha_mesh.flatten(), beta_mesh.flatten())]
    elif len(beta_grid) > 1 and len(gamma_grid) > 1:
        # 2D grid (BG experiment)
        beta_mesh, gamma_mesh = np.meshgrid(beta_grid, gamma_grid, indexing='ij')
        param_combinations = [(alpha_grid[0], b, g) for b, g in zip(beta_mesh.flatten(), gamma_mesh.flatten())]
    elif len(alpha_grid) > 1 and len(gamma_grid) > 1:
        # 2D grid (ED experiment)
        alpha_mesh, gamma_mesh = np.meshgrid(alpha_grid, gamma_grid, indexing='ij')
        param_combinations = [(a, beta_grid[0], g) for a, g in zip(alpha_mesh.flatten(), gamma_mesh.flatten())]
    elif len(beta_grid) > 1:
        # 1D grid (HEAT experiment)
        param_combinations = [(alpha_grid[0], b, gamma_grid[0]) for b in beta_grid]
    elif len(gamma_grid) > 1:
        # 1D grid (DISP experiment)
        param_combinations = [(alpha_grid[0], beta_grid[0], g) for g in gamma_grid]
    else:
        # Single point
        param_combinations = [(alpha_grid[0], beta_grid[0], gamma_grid[0])]
    
    num_grid_points = len(param_combinations)
    num_samples = num_grid_points * coeff_batch_size
    
    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Number of grid points: {num_grid_points}')
    print(f'Trajectories per grid point: {coeff_batch_size}')
    print(f'Total number of samples: {num_samples}')
    print(f'Alpha grid: {len(alpha_grid)} points in [{alpha_range[0]}, {alpha_range[1]}]')
    print(f'Beta grid: {len(beta_grid)} points in [{beta_range[0]}, {beta_range[1]}]')
    print(f'Gamma grid: {len(gamma_grid)} points in [{gamma_range[0]}, {gamma_range[1]}]')
    print(f'Using {num_parallel_jobs} parallel jobs (-1 means all cores)')
    
    sys.stdout.flush()
    
    # Setup PDE configuration
    pde_config = {
        'tmin': pde.tmin,
        'tmax': pde.tmax,
        'grid_size': pde.grid_size,
        'nt_effective': pde.nt_effective,
        'L': pde.L,
        'device': device
    }
    
    nt = pde.grid_size[0]
    nx = pde.grid_size[1]
    T = pde.tmax
    L = pde.L
    
    # Create temporary directory
    save_dir = "data/tmp"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Determine batch splits for parallel processing
    # Each batch will process a subset of grid points
    num_cores = os.cpu_count() if num_parallel_jobs == -1 else num_parallel_jobs
    grid_points_per_batch = max(1, num_grid_points // num_cores)
    
    # Create batch indices
    batch_indices = []
    for i in range(0, num_grid_points, grid_points_per_batch):
        end_idx = min(i + grid_points_per_batch, num_grid_points)
        batch_indices.append((i, end_idx))
    
    print(f"Processing {len(batch_indices)} batches in parallel...")
    
    # Track timing
    start_time = time.time()
    
    # Launch batches in parallel
    tmpfiles = Parallel(n_jobs=num_parallel_jobs, verbose=1)(
        delayed(solve_grid_batch)(
            type(pde), pde_config, nx, nt, L, T, 
            param_combinations, start_idx, end_idx, 
            batch_id, save_dir, pde.experiment_name, coeff_batch_size
        )
        for batch_id, (start_idx, end_idx) in enumerate(batch_indices)
    )
    
    parallel_time = time.time() - start_time
    print(f"Parallel processing completed in {parallel_time:.2f} seconds")
    
    # Now we need to merge files and generate coeff_batch_size trajectories per grid point
    print("Merging batch files and generating multiple trajectories per grid point...")
    
    # For grid-based generation, we need to generate coeff_batch_size trajectories
    # for each grid point, with different initial conditions but same PDE parameters
    save_name = "data/" + "_".join([pde_string, mode])
    if mode == "train":
        save_name = save_name + "_gridparam" + str(num_samples)
    if suffix:
        save_name = save_name + '_' + suffix
    
    # Create final HDF5 file
    h5f = h5py.File("".join([save_name, '.h5']), 'a')
    dataset = h5f.create_group(mode)
    
    # Store experiment metadata
    dataset.attrs['alpha_range'] = alpha_range
    dataset.attrs['beta_range'] = beta_range
    dataset.attrs['gamma_range'] = gamma_range
    dataset.attrs['grid_sizes'] = [grid_sizes.get('alpha', 1), grid_sizes.get('beta', 1), grid_sizes.get('gamma', 1)]
    dataset.attrs['generation_type'] = 'grid_based_parallel'
    dataset.attrs['physics_components'] = [
        'advection' if alpha_range[1] > 0 else '',
        'diffusion' if beta_range[1] > 0 else '', 
        'dispersion' if gamma_range[1] > 0 else ''
    ]
    dataset.attrs['generation_timestamp'] = str(datetime.now())
    
    # The field u, the coordinations (xcoord, tcoord) and dx, dt are saved
    h5f_u = dataset.create_dataset(f'pde_{nt}-{nx}', (num_samples, nt, nx), dtype=float)
    xcoord = dataset.create_dataset(f'x', (num_samples, nx), dtype=float)
    dx_dataset = dataset.create_dataset(f'dx', (num_samples,), dtype=float)
    tcoord = dataset.create_dataset(f't', (num_samples, nt), dtype=float)
    dt_dataset = dataset.create_dataset(f'dt', (num_samples,), dtype=float)
    
    # Store PDE parameters
    h5f_alpha = dataset.create_dataset('alpha', (num_samples, ), dtype=float)
    h5f_beta = dataset.create_dataset('beta', (num_samples, ), dtype=float)
    h5f_gamma = dataset.create_dataset('gamma', (num_samples, ), dtype=float)
    
    # Store initial condition parameters
    h5f_A = dataset.create_dataset('A', (num_samples, pde.N), dtype=float)
    h5f_phi = dataset.create_dataset('phi', (num_samples, pde.N), dtype=float)
    h5f_l = dataset.create_dataset('l', (num_samples, pde.N), dtype=int)
    
    # Process each temporary file - all trajectories are already generated in parallel
    trajectory_idx = 0
    
    for batch_id, tmp_file in enumerate(tmpfiles):
        with h5py.File(tmp_file, 'r') as fin:
            batch_trajectories = fin['trajectories'][:]
            batch_size = batch_trajectories.shape[0]
            
            # Copy all data from the batch file
            h5f_u[trajectory_idx:trajectory_idx+batch_size] = batch_trajectories
            xcoord[trajectory_idx:trajectory_idx+batch_size] = fin['x'][:]
            dx_dataset[trajectory_idx:trajectory_idx+batch_size] = fin['dx'][:]
            tcoord[trajectory_idx:trajectory_idx+batch_size] = fin['t'][:]
            dt_dataset[trajectory_idx:trajectory_idx+batch_size] = fin['dt'][:]
            h5f_alpha[trajectory_idx:trajectory_idx+batch_size] = fin['alpha'][:]
            h5f_beta[trajectory_idx:trajectory_idx+batch_size] = fin['beta'][:]
            h5f_gamma[trajectory_idx:trajectory_idx+batch_size] = fin['gamma'][:]
            h5f_A[trajectory_idx:trajectory_idx+batch_size] = fin['A'][:]
            h5f_phi[trajectory_idx:trajectory_idx+batch_size] = fin['phi'][:]
            h5f_l[trajectory_idx:trajectory_idx+batch_size] = fin['l'][:]
            
            trajectory_idx += batch_size
    
    # Clean up temporary files
    for tmp_file in tmpfiles:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
    
    print()
    print("Data saved")
    
    print(f"Total time for parallel generation: {time.time() - start_time:.2f} seconds")
    print()
    print()
    h5f.close()


def generate_data(experiment: str,
                  starting_time : float,
                  end_time: float,
                  L: float,
                  nx: int,
                  nt: int,
                  nt_effective: int,
                  num_samples_train: int,
                  num_samples_valid: int,
                  num_samples_test: int,
                  batch_size: int=1,
                  device: torch.cuda.device="cpu") -> None:
    """
    Generate data for KdV, KS equation on periodic spatial domains.
    Args:
        experiment (str): pde at hand [KS, KdV, Heat]
        starting_time (float): starting time of PDE solving
        end_time (float): end time of PDE solving
        L (float): length of the spatial domain
        nx (int): spatial resolution
        nt (int): temporal resolution
        num_samples_train (int): number of trajectories created for training
        num_samples_valid (int): number of trajectories created for validation
        num_samples_test (int): number of trajectories created for testing
        batch_size (int): batch size
        device: device (cpu/gpu)
    Returns:
        None
    """
    print(f'Generating data')
    dateTimeObj = datetime.now()
    timestring = f'{dateTimeObj.date().month}{dateTimeObj.date().day}{dateTimeObj.time().hour}{dateTimeObj.time().minute}'
    if args.log:
        logfile = f'data/log/{experiment}_time{timestring}.csv'
        print(f'Writing to log file {logfile}')
        sys.stdout = open(logfile, 'w')

    # Create instances of PDE
    if experiment == 'KdV':
        pde = KdV(tmin=starting_time,
                  tmax=end_time,
                  grid_size=(nt, nx),
                  nt_effective=nt_effective,
                  L=L,
                  device=device)
    elif experiment == 'KS':
        pde = KS(tmin=starting_time,
                 tmax=end_time,
                 grid_size=(nt, nx),
                 nt_effective=nt_effective,
                 L=L,
                 device=device)

    elif experiment == 'Burgers':
        # Heat equation is generated; afterwards trajectories are transformed via Cole-Hopf transformation.
        # L is not set for Burgers equation, since it is very sensitive. Default value is 2*math.pi.
        pde = Heat(tmin=starting_time,
                 tmax=end_time,
                 grid_size=(nt, nx),
                 nt_effective=nt_effective,
                 device=device)

    else:
        raise Exception("Wrong experiment")

    # Check if train, valid and test files already exist and replace if wanted
    files = {("train", True, num_samples_train, args.suffix),
             ("valid", num_samples_valid > 0, num_samples_valid, args.suffix),
             ("test", num_samples_test > 0, num_samples_test, args.suffix)}
    check_files(pde, files)

    # Obtain trajectories for different modes
    for mode, _, num_samples, suffix in files:
        if num_samples > 0:
            generate_trajectories(pde=pde,
                                  mode=mode,
                                  num_samples=num_samples,
                                  suffix=suffix,
                                  batch_size=batch_size,
                                  device=device)


def generate_combined_data(experiment: str,
                          starting_time: float,
                          end_time: float,
                          L: float,
                          nx: int,
                          nt: int,
                          nt_effective: int,
                          num_samples_train: int,
                          num_samples_valid: int,
                          num_samples_test: int,
                          alpha_range: list,
                          beta_range: list,
                          gamma_range: list,
                          batch_size: int = 1,
                          coeff_batch_size: int = 1,
                          device: torch.cuda.device = "cpu") -> None:
    """
    Generate data for Combined equation on periodic spatial domains.
    Args:
        experiment (str): experiment name [E_HEAT, E_EULER, E_DISP, E_HE, E_ED, E_BG, E_ALL]
        starting_time (float): starting time of PDE solving
        end_time (float): end time of PDE solving
        L (float): length of the spatial domain
        nx (int): spatial resolution
        nt (int): temporal resolution
        nt_effective (int): effective temporal resolution for storage
        num_samples_train (int): number of trajectories created for training
        num_samples_valid (int): number of trajectories created for validation
        num_samples_test (int): number of trajectories created for testing
        alpha_range (list): [min, max] range for advection coefficient
        beta_range (list): [min, max] range for diffusion coefficient
        gamma_range (list): [min, max] range for dispersion coefficient
        batch_size (int): batch size (for parallel processing, currently must be 1)
        coeff_batch_size (int): number of consecutive trajectories that use same PDE coefficients
        device: device (cpu/gpu)
    Returns:
        None
    """
    print(f'Generating combined equation data for {experiment}')
    dateTimeObj = datetime.now()
    timestring = f'{dateTimeObj.date().month}{dateTimeObj.date().day}{dateTimeObj.time().hour}{dateTimeObj.time().minute}'
    if args.log:
        logfile = f'data/log/{experiment}_time{timestring}.csv'
        print(f'Writing to log file {logfile}')
        sys.stdout = open(logfile, 'w')

    # Create instance of CombinedEquation PDE
    pde = CombinedEquation(tmin=starting_time,
                          tmax=end_time,
                          grid_size=(nt, nx),
                          nt_effective=nt_effective,
                          L=L,
                          experiment_name=experiment,
                          device=device)

    # Check if train, valid and test files already exist and replace if wanted
    files = {("train", True, num_samples_train, args.suffix),
             ("valid", num_samples_valid > 0, num_samples_valid, args.suffix),
             ("test", num_samples_test > 0, num_samples_test, args.suffix)}
    check_files(pde, files, coeff_batch_size=coeff_batch_size)

    # Obtain trajectories for different modes
    for mode, _, num_samples, suffix in files:
        if num_samples > 0:
            generate_combined_trajectories(pde=pde,
                                         mode=mode,
                                         num_samples=num_samples,
                                         suffix=suffix,
                                         batch_size=batch_size,
                                         alpha_range=alpha_range,
                                         beta_range=beta_range,
                                         gamma_range=gamma_range,
                                         coeff_batch_size=coeff_batch_size,
                                         device=device)


def generate_combined_data_grid(experiment: str,
                               starting_time: float,
                               end_time: float,
                               L: float,
                               nx: int,
                               nt: int,
                               nt_effective: int,
                               num_samples_valid: int,
                               num_samples_test: int,
                               alpha_range: list,
                               beta_range: list,
                               gamma_range: list,
                               grid_sizes: dict,
                               num_parallel_jobs: int = -1,
                               device: torch.cuda.device = "cpu") -> None:
    """
    Generate data for Combined equation using grid-based parameter sampling.
    Args:
        experiment (str): experiment name [E_HEAT, E_EULER, E_DISP, E_HE, E_ED, E_BG, E_ALL]
        starting_time (float): starting time of PDE solving
        end_time (float): end time of PDE solving
        L (float): length of the spatial domain
        nx (int): spatial resolution
        nt (int): temporal resolution
        nt_effective (int): effective temporal resolution for storage
        num_samples_valid (int): number of trajectories created for validation
        num_samples_test (int): number of trajectories created for testing
        alpha_range (list): [min, max] range for advection coefficient
        beta_range (list): [min, max] range for diffusion coefficient
        gamma_range (list): [min, max] range for dispersion coefficient
        grid_sizes (dict): grid sizes for each parameter {'alpha': N, 'beta': N, 'gamma': N}
        num_parallel_jobs (int): number of parallel jobs (-1 for all cores)
        device: device (cpu/gpu)
    Returns:
        None
    """
    print(f'Generating grid-based combined equation data for {experiment}')
    dateTimeObj = datetime.now()
    timestring = f'{dateTimeObj.date().month}{dateTimeObj.date().day}{dateTimeObj.time().hour}{dateTimeObj.time().minute}'
    if args.log:
        logfile = f'data/log/{experiment}_grid_time{timestring}.csv'
        print(f'Writing to log file {logfile}')
        sys.stdout = open(logfile, 'w')

    # Create instance of CombinedEquation PDE
    pde = CombinedEquation(tmin=starting_time,
                          tmax=end_time,
                          grid_size=(nt, nx),
                          nt_effective=nt_effective,
                          L=L,
                          experiment_name=experiment,
                          device=device)

    # Generate train, valid and test modes using grid-based parameter sampling
    files = {("train", args.train_samples > 0, args.suffix),
             ("valid", num_samples_valid > 0, args.suffix),
             ("test", num_samples_test > 0, args.suffix)}

    # Obtain trajectories for different modes
    for mode, should_generate, suffix in files:
        if should_generate:
            # Calculate grid size for reducing coeff_batch_size if needed
            total_grid_size = 1
            for param_name in ['alpha', 'beta', 'gamma']:
                total_grid_size *= max(1, grid_sizes.get(param_name, 1))
            
            # Adjust coeff_batch_size for validation/test
            if mode == "train":
                adjusted_coeff_batch_size = args.coeff_batch_size
            else:  # valid or test
                # For validation/test, use min(coeff_batch_size, n_samples/grid_size)
                if mode == "valid":
                    target_samples = num_samples_valid
                else:  # test
                    target_samples = num_samples_test
                adjusted_coeff_batch_size = min(args.coeff_batch_size, max(1, target_samples // total_grid_size))
            
            generate_combined_trajectories_grid_parallel(pde=pde,
                                                        mode=mode,
                                                        suffix=suffix,
                                                        alpha_range=alpha_range,
                                                        beta_range=beta_range,
                                                        gamma_range=gamma_range,
                                                        grid_sizes=grid_sizes,
                                                        coeff_batch_size=adjusted_coeff_batch_size,
                                                        num_parallel_jobs=num_parallel_jobs,
                                                        device=device)


def main(args: argparse) -> None:
    """
    Main method for data generation.
    """
    check_directory()

    if args.device != "cpu":
        raise NotImplementedError

    if args.batch_size != 1:
        raise NotImplementedError

    # Original LPSDA experiments
    if args.experiment in ['KdV', 'KS', 'Burgers']:
        generate_data(experiment=args.experiment,
                      starting_time=0.0,
                      end_time=args.end_time,
                      L=args.L,
                      nt=args.nt,
                      nt_effective=args.nt_effective,
                      nx=args.nx,
                      num_samples_train=args.train_samples,
                      num_samples_valid=args.valid_samples,
                      num_samples_test=args.test_samples,
                      batch_size=args.batch_size,
                      device=args.device)
    
    # Combined equation experiments based on MP-Neural-PDE-Solvers
    elif args.experiment == 'E_HEAT':
        # Pure diffusion: α=0, β=[0,0.4], γ=0 with 32-point grid
        generate_combined_data_grid(experiment=args.experiment,
                                   starting_time=0.0,
                                   end_time=args.end_time,
                                   L=args.L,
                                   nt=args.nt,
                                   nt_effective=args.nt_effective,
                                   nx=args.nx,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   alpha_range=[0.0, 0.0],
                                   beta_range=[0.0, 0.4],
                                   gamma_range=[0.0, 0.0],
                                   grid_sizes={'alpha': 0, 'beta': 32, 'gamma': 0},
                                   num_parallel_jobs=args.num_parallel_jobs,
                                   device=args.device)
    
    elif args.experiment == 'E_EULER':
        # Pure advection/inviscid Burgers: α=[0,3], β=0, γ=0
        generate_combined_data(experiment=args.experiment,
                              starting_time=0.0,
                              end_time=args.end_time,
                              L=args.L,
                              nt=args.nt,
                              nt_effective=args.nt_effective,
                              nx=args.nx,
                              num_samples_train=args.train_samples,
                              num_samples_valid=args.valid_samples,
                              num_samples_test=args.test_samples,
                              alpha_range=[0.0, 3.0],
                              beta_range=[0.0, 0.0],
                              gamma_range=[0.0, 0.0],
                              batch_size=args.batch_size,
                              coeff_batch_size=args.coeff_batch_size,
                              device=args.device)
    
    elif args.experiment == 'E_DISP':
        # Pure dispersion: α=0, β=0, γ=[0,1] with 32-point grid
        generate_combined_data_grid(experiment=args.experiment,
                                   starting_time=0.0,
                                   end_time=args.end_time,
                                   L=args.L,
                                   nt=args.nt,
                                   nt_effective=args.nt_effective,
                                   nx=args.nx,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   alpha_range=[0.0, 0.0],
                                   beta_range=[0.0, 0.0],
                                   gamma_range=[0.0, 1.0],
                                   grid_sizes={'alpha': 0, 'beta': 0, 'gamma': 32},
                                   num_parallel_jobs=args.num_parallel_jobs,
                                   device=args.device)
    
    elif args.experiment == 'E_HE':
        # Heat + Euler: α=[0,1], β=[0,0.4], γ=0 with 8x8 grid
        generate_combined_data_grid(experiment=args.experiment,
                                   starting_time=0.0,
                                   end_time=args.end_time,
                                   L=args.L,
                                   nt=args.nt,
                                   nt_effective=args.nt_effective,
                                   nx=args.nx,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   alpha_range=[0.0, 1.0],
                                   beta_range=[0.0, 0.4],
                                   gamma_range=[0.0, 0.0],
                                   grid_sizes={'alpha': 8, 'beta': 8, 'gamma': 0},
                                   num_parallel_jobs=args.num_parallel_jobs,
                                   device=args.device)
    
    elif args.experiment == 'E_ED':
        # Euler + Dispersion: α=[0,1], β=0, γ=[0,1] with 8x8 grid
        generate_combined_data_grid(experiment=args.experiment,
                                   starting_time=0.0,
                                   end_time=args.end_time,
                                   L=args.L,
                                   nt=args.nt,
                                   nt_effective=args.nt_effective,
                                   nx=args.nx,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   alpha_range=[0.0, 1.0],
                                   beta_range=[0.0, 0.0],
                                   gamma_range=[0.0, 1.0],
                                   grid_sizes={'alpha': 8, 'beta': 0, 'gamma': 8},
                                   num_parallel_jobs=args.num_parallel_jobs,
                                   device=args.device)
    
    elif args.experiment == 'E_BG':
        # Heat + Dispersion: α=0, β=[0,0.4], γ=[0,1] with 8x8 grid
        generate_combined_data_grid(experiment=args.experiment,
                                   starting_time=0.0,
                                   end_time=args.end_time,
                                   L=args.L,
                                   nt=args.nt,
                                   nt_effective=args.nt_effective,
                                   nx=args.nx,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   alpha_range=[0.0, 0.0],
                                   beta_range=[0.0, 0.4],
                                   gamma_range=[0.0, 1.0],
                                   grid_sizes={'alpha': 0, 'beta': 8, 'gamma': 8},
                                   num_parallel_jobs=args.num_parallel_jobs,
                                   device=args.device)
    
    elif args.experiment == 'E_ALL':
        # All three physics: α=[0,1], β=[0,0.4], γ=[0,1] with 4x4x4 grid
        generate_combined_data_grid(experiment=args.experiment,
                                   starting_time=0.0,
                                   end_time=args.end_time,
                                   L=args.L,
                                   nt=args.nt,
                                   nt_effective=args.nt_effective,
                                   nx=args.nx,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   alpha_range=[0.0, 1.0],
                                   beta_range=[0.0, 0.4],
                                   gamma_range=[0.0, 1.0],
                                   grid_sizes={'alpha': 4, 'beta': 4, 'gamma': 4},
                                   num_parallel_jobs=args.num_parallel_jobs,
                                   device=args.device)
    
    else:
        raise ValueError(f"Unknown experiment: {args.experiment}. Choose from [KdV, KS, Burgers, E_HEAT, E_EULER, E_DISP, E_HE, E_ED, E_BG, E_ALL]")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Generating PDE data')
    parser.add_argument('--experiment', type=str, default='KdV',
                        help='Experiment for which data should create for: [KdV, KS, Burgers, E_HEAT, E_EULER, E_DISP, E_HE, E_ED, E_BG, E_ALL]')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Used device')
    parser.add_argument('--end_time', type=float, default=4.,#100
                        help='How long do we want to simulate')
    parser.add_argument('--nt', type=int, default=250,
                        help='Time steps used for solving')
    parser.add_argument('--nt_effective', type=int, default=140,
                        help='Solved timesteps used for training')
    parser.add_argument('--nx', type=int, default=256,
                        help='Spatial resolution')
    parser.add_argument('--L', type=float, default=16., #128
                        help='Length for which we want to solve the PDE')
    parser.add_argument('--train_samples', type=int, default=2 ** 5,
                        help='Samples in the training dataset')
    parser.add_argument('--valid_samples', type=int, default=2 ** 5,
                        help='Samples in the validation dataset')
    parser.add_argument('--test_samples', type=int, default=2 ** 5,
                        help='Samples in the test dataset')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size used for creating training, val, and test dataset. So far the code only works for batch_size==1')
    parser.add_argument('--coeff_batch_size', type=int, default=256, #16,
                        help='Number of consecutive trajectories that use the same PDE coefficients (only for combined equation experiments)')
    parser.add_argument('--suffix', type=str, default='',
                        help='Suffix for additional datasets')
    parser.add_argument('--log', type=eval, default=False,
                        help='pip the output to log file')
    parser.add_argument('--num_parallel_jobs', type=int, default=-1,
                        help='Number of parallel jobs for data generation (-1 to use all cores)')

    args = parser.parse_args()
    main(args)