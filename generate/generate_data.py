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
            
            generate_combined_trajectories_grid(pde=pde,
                                              mode=mode,
                                              suffix=suffix,
                                              alpha_range=alpha_range,
                                              beta_range=beta_range,
                                              gamma_range=gamma_range,
                                              grid_sizes=grid_sizes,
                                              coeff_batch_size=adjusted_coeff_batch_size,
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

    args = parser.parse_args()
    main(args)