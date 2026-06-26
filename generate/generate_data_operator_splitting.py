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
from equations.PDEs import PDE, KdV, KS, Heat, CombinedEquation, CombinedEquationOperatorSplitting


def check_files(pde: PDE, modes: dict) -> None:
    """
    Check if data files exist and replace them if wanted.
    Args:
        pde (PDE): pde at hand [KS, KdV, Heat]
        modes (dict): mode ([train, valid, test]), replace, num_samples, training suffix
    Returns:
            None
    """
    for mode, replace, num_samples, suffix in modes:
        save_name = "data/" + "_".join([str(pde), mode])
        if mode == "train":
            save_name = save_name + "_" + str(num_samples)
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

def check_files_operator_splitting(pde: PDE, modes: dict, alpha: float, beta: float, gamma: float) -> None:
    """
    Check if data files exist for operator splitting experiments and replace them if wanted.
    Args:
        pde (PDE): pde at hand (CombinedEquationOperatorSplitting)
        modes (dict): mode ([train, valid, test]), replace, num_samples, training suffix
        alpha (float): advection coefficient
        beta (float): diffusion coefficient
        gamma (float): dispersion coefficient
    Returns:
            None
    """
    for mode, replace, num_samples, suffix in modes:
        save_name = "data/" + "_".join([str(pde), mode])
        # Add parameter values to filename
        save_name = save_name + f"_alpha{alpha}_beta{beta}_gamma{gamma}"
        if mode == "train":
            save_name = save_name + "_" + str(num_samples)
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
        else:
            # Fallback to pseudospectral reconstruction
            spatial_method = pde.pseudospectral_reconstruction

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
        save_name = save_name + "_" + str(num_samples)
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
        else:
            # Fallback to pseudospectral reconstruction
            spatial_method = pde.pseudospectral_reconstruction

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

def merge_h5(batch_files, final_file):
    """
    Merge multiple HDF5 batch files into one big HDF5 file.
    Each batch file should have the same dataset structure.
    """
    with h5py.File(final_file, "w") as fout:
        first = True
        offset = 0

        for f in batch_files:
            with h5py.File(f, "r") as fin:
                for key in fin.keys():
                    data = fin[key][:]
                    if first:
                        # Create dataset with enough space for all batches
                        maxshape = (None,) + data.shape[1:]  # unlimited in first dim
                        fout.create_dataset(
                            key,
                            data=data,
                            maxshape=maxshape,
                            chunks=True,
                        )
                    else:
                        # Append to existing dataset
                        ds = fout[key]
                        ds.resize((ds.shape[0] + data.shape[0]), axis=0)
                        ds[-data.shape[0]:] = data

            first = False


def solve_batch(pde_class, pde_config, nx, nt, L, T, coeff_batch_size, batch_id, save_dir, use_combined=False, combined_config=None):
    """
    Solve a batch of PDE trajectories and save to temporary HDF5 file.
    
    Args:
        pde_class: PDE class to instantiate
        pde_config: Configuration dictionary for PDE initialization
        nx, nt: Spatial and temporal grid sizes
        L, T: Domain length and time
        coeff_batch_size: Number of trajectories in this batch
        batch_id: Unique identifier for this batch
        save_dir: Directory to save temporary files
        use_combined: Whether using CombinedEquation
        combined_config: Additional config for combined equation
    
    Returns:
        str: Path to temporary HDF5 file
    """
    # Create PDE instance
    if use_combined:
        pde = pde_class(**pde_config, experiment_name=combined_config['experiment_name'])
    else:
        pde = pde_class(**pde_config)
    
    dx = L / nx
    dt = T / (nt - 1)
    
    # Generate initial condition parameters
    trajectories = np.zeros((coeff_batch_size, nt, nx), dtype=np.float32)
    coeffs_data = {}
    initial_params = {}
    
    # For combined equation, track PDE coefficients
    if use_combined:
        alpha_vals = np.zeros(coeff_batch_size, dtype=np.float32)
        beta_vals = np.zeros(coeff_batch_size, dtype=np.float32) 
        gamma_vals = np.zeros(coeff_batch_size, dtype=np.float32)
        A_vals = np.zeros((coeff_batch_size, pde.N), dtype=np.float32)
        phi_vals = np.zeros((coeff_batch_size, pde.N), dtype=np.float32)
        l_vals = np.zeros((coeff_batch_size, pde.N), dtype=int)
    
    t_eval = np.linspace(0, T, nt)
    x = np.linspace(0, (1 - 1.0 / nx) * L, nx)
    
    tol = 1e-9
    
    for i in range(coeff_batch_size):
        # Set PDE coefficients for combined equation
        if use_combined:
            # Sample new coefficients every coeff_batch_size trajectories
            if i % combined_config.get('coeff_batch_size', 1) == 0:
                alpha_range = combined_config['alpha_range']
                beta_range = combined_config['beta_range']
                gamma_range = combined_config['gamma_range']
                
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
            
            # Set PDE parameters
            pde.alpha = alpha
            pde.beta = beta
            pde.gamma = gamma
            
            alpha_vals[i] = alpha
            beta_vals[i] = beta
            gamma_vals[i] = gamma
        
        # Generate initial conditions
        A, phi, l = params(pde, 1)
        u0 = initial_conditions(A, phi, l, L)(x[:, None])
        
        # Apply Cole-Hopf transformation for Heat equation
        if str(pde) == 'Heat' and not use_combined:
            u0 = inv_cole_hopf(u0)
        
        # Store initial condition parameters
        if use_combined:
            A_vals[i] = A.flatten()
            phi_vals[i] = phi.flatten() 
            l_vals[i] = l.flatten()
        
        # Choose spatial method
        if hasattr(pde, 'weno_reconstruction') and pde.weno_reconstruction is not None:
            spatial_method = pde.weno_reconstruction
        else:
            spatial_method = pde.pseudospectral_reconstruction
        
        # Solve PDE
        sol = solve_ivp(spatial_method, [0, T], u0.flatten(), t_eval=t_eval,
                       method="Radau", args=(L,), rtol=tol, atol=tol)
        
        if sol.success:
            trajectories[i] = sol.y.T
        else:
            print(f"Warning: Solution failed for trajectory {i} in batch {batch_id}")
            # Fill with zeros or previous successful solution
            trajectories[i] = np.zeros((nt, nx))
    
    # Save to temporary file
    tmp_file = os.path.join(save_dir, f"batch_{batch_id}.h5")
    with h5py.File(tmp_file, "w") as f:
        f["trajectories"] = trajectories
        f["x"] = np.tile(x, (coeff_batch_size, 1))
        f["t"] = np.tile(t_eval, (coeff_batch_size, 1))
        f["dx"] = np.full(coeff_batch_size, L/nx)
        f["dt"] = np.full(coeff_batch_size, T/(nt-1))
        
        if use_combined:
            f["alpha"] = alpha_vals
            f["beta"] = beta_vals
            f["gamma"] = gamma_vals
            f["A"] = A_vals
            f["phi"] = phi_vals
            f["l"] = l_vals
    
    return tmp_file


def solve_batch_and_save(pde_class, pde_config, nx, nt, L, T, coeff_batch_size, batch_idx, save_dir, use_combined=False, combined_config=None):
    """
    Wrapper that runs solve_batch and returns the filename.
    """
    return solve_batch(pde_class, pde_config, nx, nt, L, T, coeff_batch_size, batch_idx, save_dir, use_combined, combined_config)


def solve_all_batches_parallel(pde_class, pde_config, nx, nt, L, T, coeff_batch_size, num_batches, save_dir, num_jobs=-1, use_combined=False, combined_config=None):
    """
    Parallelize across batches with joblib, then merge into one HDF5 file.
    
    Args:
        pde_class: PDE class to use
        pde_config: Configuration for PDE initialization
        nx, nt: Spatial and temporal grid sizes
        L, T: Domain size
        coeff_batch_size: Trajectories per batch
        num_batches: Number of parallel batches
        save_dir: Directory for temporary files
        num_jobs: Number of parallel jobs (-1 for all cores)
        use_combined: Whether using CombinedEquation
        combined_config: Additional config for combined equation
    
    Returns:
        str: Path to final merged HDF5 file
    """
    print(f"Running {num_batches} batches in parallel with {coeff_batch_size} trajectories each...")
    
    # Launch batches in parallel
    tmpfiles = Parallel(n_jobs=num_jobs, verbose=1)(
        delayed(solve_batch_and_save)(pde_class, pde_config, nx, nt, L, T, coeff_batch_size, b, save_dir, use_combined, combined_config)
        for b in range(num_batches)
    )
    
    # Merge into a single file
    final_file = os.path.join(save_dir, "all_batches.h5")
    merge_h5(tmpfiles, final_file)
    
    # Clean up temporary files
    for tmp_file in tmpfiles:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
    
    return final_file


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
                  num_parallel_batches: int=None,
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
        batch_size (int): batch size for sequential processing
        num_parallel_batches (int): number of parallel batches to use (None for auto)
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
            if num_parallel_batches is not None and num_parallel_batches > 1:
                generate_trajectories_parallel(pde=pde,
                                              mode=mode,
                                              num_samples=num_samples,
                                              suffix=suffix,
                                              num_parallel_batches=num_parallel_batches,
                                              device=device)
            else:
                generate_trajectories(pde=pde,
                                      mode=mode,
                                      num_samples=num_samples,
                                      suffix=suffix,
                                      batch_size=batch_size,
                                      device=device)


def generate_operator_splitting_trajectories(pde: CombinedEquationOperatorSplitting,
                                            mode: str,
                                            num_samples: int,
                                            suffix: str,
                                            batch_size: int,
                                            alpha: float,
                                            beta: float,
                                            gamma: float,
                                            device: torch.cuda.device="cpu") -> None:
    """
    Generate trajectories for operator splitting with fixed coefficients and 64 frequencies.
    """
    assert(batch_size == 1)
    num_batches = num_samples // batch_size

    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Number of samples: {num_samples}')
    print(f'Fixed coefficients: α={alpha}, β={beta}, γ={gamma}')

    sys.stdout.flush()

    save_name = "data/" + "_".join([pde_string, mode])
    # Add parameter values to filename for operator splitting experiments
    save_name = save_name + f"_alpha{alpha}_beta{beta}_gamma{gamma}"
    if mode == "train":
        save_name = save_name + "_" + str(num_samples)
    if suffix:
        save_name = save_name + '_' + suffix
    h5f = h5py.File("".join([save_name, '.h5']), 'a')
    dataset = h5f.create_group(mode)

    # Store experiment metadata
    dataset.attrs['alpha'] = alpha
    dataset.attrs['beta'] = beta
    dataset.attrs['gamma'] = gamma
    dataset.attrs['experiment_type'] = 'operator_splitting'
    dataset.attrs['num_frequencies'] = pde.N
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
    
    # Store PDE parameters (fixed for all trajectories)
    h5f_alpha = dataset.create_dataset('alpha', (num_samples, ), dtype=float)
    h5f_beta = dataset.create_dataset('beta', (num_samples, ), dtype=float)
    h5f_gamma = dataset.create_dataset('gamma', (num_samples, ), dtype=float)
    
    # Store initial condition parameters (varying for each trajectory)
    h5f_A = dataset.create_dataset('A', (num_samples, pde.N), dtype=float)
    h5f_phi = dataset.create_dataset('phi', (num_samples, pde.N), dtype=float)
    h5f_l = dataset.create_dataset('l', (num_samples, pde.N), dtype=int)

    # Track timing for benchmarking
    trajectory_times = []

    for idx in range(num_batches):
        
        # Start timing for this trajectory
        trajectory_start_time = time.time()

        # Fixed grid for operator splitting experiments
        T = pde.tmax
        L = pde.L

        t = np.linspace(pde.tmin, T, nt)
        x = np.linspace(0, (1 - 1.0 / nx) * L, nx)

        # Parameters for initial conditions (these vary for each trajectory)
        A, phi, l = params(pde, batch_size, device=device)

        # Initial condition of the equation
        u0 = initial_conditions(A, phi, l, L)(x[:, None])

        # Use WENO reconstruction as spatial solver for stability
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
            h5f_u[idx:idx+1, :, :] = sol
            xcoord[idx:idx+1, :] = x
            dx_dataset[idx:idx+1] = L/nx
            tcoord[idx:idx + 1, :] = t
            dt_dataset[idx:idx+1] = T/(nt-1)
            
            # Save fixed PDE parameters
            h5f_alpha[idx:idx+1] = alpha
            h5f_beta[idx:idx+1] = beta
            h5f_gamma[idx:idx+1] = gamma
            
            # Save varying initial condition parameters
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


def generate_operator_splitting_data(experiment: str,
                                    starting_time: float,
                                    end_time: float,
                                    L: float,
                                    nx: int,
                                    nt: int,
                                    nt_effective: int,
                                    num_samples_train: int,
                                    num_samples_valid: int,
                                    num_samples_test: int,
                                    alpha: float,
                                    beta: float,
                                    gamma: float,
                                    batch_size: int = 1,
                                    coeff_batch_size: int = 1,
                                    num_parallel_batches: int = None,
                                    device: torch.cuda.device = "cpu") -> None:
    """
    Generate data for operator splitting experiments with fixed parameters.
    Args:
        experiment (str): experiment name [OP_HEAT, OP_BURGERS, OP_DISP, OP_HE, OP_ED, OP_BG]
        starting_time (float): starting time of PDE solving
        end_time (float): end time of PDE solving
        L (float): length of the spatial domain
        nx (int): spatial resolution
        nt (int): temporal resolution
        nt_effective (int): effective temporal resolution for storage
        num_samples_train (int): number of trajectories created for training
        num_samples_valid (int): number of trajectories created for validation
        num_samples_test (int): number of trajectories created for testing
        alpha (float): fixed advection coefficient
        beta (float): fixed diffusion coefficient
        gamma (float): fixed dispersion coefficient
        batch_size (int): batch size (for parallel processing, currently must be 1)
        coeff_batch_size (int): number of consecutive trajectories that use same PDE coefficients
        num_parallel_batches (int): number of parallel batches to use (None for auto)
        device: device (cpu/gpu)
    Returns:
        None
    """
    print(f'Generating operator splitting data for {experiment}')
    print(f'Fixed parameters: α={alpha}, β={beta}, γ={gamma}')
    
    dateTimeObj = datetime.now()
    timestring = f'{dateTimeObj.date().month}{dateTimeObj.date().day}{dateTimeObj.time().hour}{dateTimeObj.time().minute}'
    if args.log:
        logfile = f'data/log/{experiment}_time{timestring}.csv'
        print(f'Writing to log file {logfile}')
        sys.stdout = open(logfile, 'w')

    # Create instance of CombinedEquationOperatorSplitting PDE
    pde = CombinedEquationOperatorSplitting(tmin=starting_time,
                                           tmax=end_time,
                                           grid_size=(nt, nx),
                                           nt_effective=nt_effective,
                                           L=L,
                                           experiment_name=experiment,
                                           device=device)

    # Set fixed coefficients
    pde.alpha = alpha
    pde.beta = beta
    pde.gamma = gamma

    # Check if train, valid and test files already exist and replace if wanted
    files = {("train", True, num_samples_train, args.suffix),
             ("valid", num_samples_valid > 0, num_samples_valid, args.suffix),
             ("test", num_samples_test > 0, num_samples_test, args.suffix)}
    check_files_operator_splitting(pde, files, alpha, beta, gamma)

    # Generate trajectories for different modes using the original generate_trajectories function
    # but with fixed coefficients
    for mode, _, num_samples, suffix in files:
        if num_samples > 0:
            if num_parallel_batches is not None and num_parallel_batches > 1:
                generate_operator_splitting_trajectories_parallel(pde=pde,
                                                                 mode=mode,
                                                                 num_samples=num_samples,
                                                                 suffix=suffix,
                                                                 alpha=alpha,
                                                                 beta=beta,
                                                                 gamma=gamma,
                                                                 num_parallel_batches=num_parallel_batches,
                                                                 device=device)
            else:
                generate_operator_splitting_trajectories(pde=pde,
                                                        mode=mode,
                                                        num_samples=num_samples,
                                                        suffix=suffix,
                                                        batch_size=batch_size,
                                                        alpha=alpha,
                                                        beta=beta,
                                                        gamma=gamma,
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
                          num_parallel_batches: int = None,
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
        num_parallel_batches (int): number of parallel batches to use (None for auto)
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
    check_files(pde, files)

    # Obtain trajectories for different modes
    for mode, _, num_samples, suffix in files:
        if num_samples > 0:
            if num_parallel_batches is not None and num_parallel_batches > 1:
                generate_combined_trajectories_parallel(pde=pde,
                                                       mode=mode,
                                                       num_samples=num_samples,
                                                       suffix=suffix,
                                                       alpha_range=alpha_range,
                                                       beta_range=beta_range,
                                                       gamma_range=gamma_range,
                                                       coeff_batch_size=coeff_batch_size,
                                                       num_parallel_batches=num_parallel_batches,
                                                       device=device)
            else:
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
                      num_parallel_batches=args.num_parallel_batches,
                      device=args.device)
    
    # Combined equation experiments based on MP-Neural-PDE-Solvers
    elif args.experiment == 'E_HEAT':
        # Pure diffusion: α=0, β=[0,0.4], γ=0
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
                              alpha_range=[0.0, 0.0],
                              beta_range=[0.0, 0.4],
                              gamma_range=[0.0, 0.0],
                              batch_size=args.batch_size,
                              coeff_batch_size=args.coeff_batch_size,
                              num_parallel_batches=args.num_parallel_batches,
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
                              num_parallel_batches=args.num_parallel_batches,
                              device=args.device)
    
    elif args.experiment == 'E_DISP':
        # Pure dispersion: α=0, β=0, γ=[0,1]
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
                              alpha_range=[0.0, 0.0],
                              beta_range=[0.0, 0.0],
                              gamma_range=[0.0, 1.0],
                              batch_size=args.batch_size,
                              coeff_batch_size=args.coeff_batch_size,
                              num_parallel_batches=args.num_parallel_batches,
                              device=args.device)
    
    elif args.experiment == 'E_HE':
        # Heat + Euler: α=[0,3], β=[0,0.4], γ=0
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
                              beta_range=[0.0, 0.4],
                              gamma_range=[0.0, 0.0],
                              batch_size=args.batch_size,
                              coeff_batch_size=args.coeff_batch_size,
                              num_parallel_batches=args.num_parallel_batches,
                              device=args.device)
    
    elif args.experiment == 'E_ED':
        # Euler + Dispersion: α=[0,3], β=0, γ=[0,1]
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
                              gamma_range=[0.0, 1.0],
                              batch_size=args.batch_size,
                              coeff_batch_size=args.coeff_batch_size,
                              num_parallel_batches=args.num_parallel_batches,
                              device=args.device)
    
    elif args.experiment == 'E_BG':
        # Heat + Dispersion: α=0, β=[0,0.4], γ=[0,1] 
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
                              alpha_range=[0.0, 0.0],
                              beta_range=[0.0, 0.4],
                              gamma_range=[0.0, 1.0],
                              batch_size=args.batch_size,
                              coeff_batch_size=args.coeff_batch_size,
                              num_parallel_batches=args.num_parallel_batches,
                              device=args.device)
    
    elif args.experiment == 'E_ALL':
        # All three physics: α=[0,3], β=[0,0.4], γ=[0,1]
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
                              beta_range=[0.0, 0.4],
                              gamma_range=[0.0, 1.0],
                              batch_size=args.batch_size,
                              coeff_batch_size=args.coeff_batch_size,
                              num_parallel_batches=args.num_parallel_batches,
                              device=args.device)
    
    # Operator Splitting experiments with 64 frequencies and fixed parameters
    elif args.experiment == 'OP_HEAT':
        # Pure Heat/diffusion for operator splitting: α=0, β=fixed, γ=0
        generate_operator_splitting_data(experiment=args.experiment,
                                       starting_time=0.0,
                                       end_time=args.end_time,
                                       L=args.L,
                                       nt=args.nt,
                                       nt_effective=args.nt_effective,
                                       nx=args.nx,
                                       num_samples_train=args.train_samples,
                                       num_samples_valid=args.valid_samples,
                                       num_samples_test=args.test_samples,
                                       alpha=args.alpha,
                                       beta=args.beta,
                                       gamma=args.gamma,
                                       batch_size=args.batch_size,
                                       coeff_batch_size=args.coeff_batch_size,
                                       num_parallel_batches=args.num_parallel_batches,
                                       device=args.device)
    
    elif args.experiment == 'OP_BURGERS':
        # Pure Burgers/advection for operator splitting: α=fixed, β=0, γ=0
        generate_operator_splitting_data(experiment=args.experiment,
                                       starting_time=0.0,
                                       end_time=args.end_time,
                                       L=args.L,
                                       nt=args.nt,
                                       nt_effective=args.nt_effective,
                                       nx=args.nx,
                                       num_samples_train=args.train_samples,
                                       num_samples_valid=args.valid_samples,
                                       num_samples_test=args.test_samples,
                                       alpha=args.alpha,
                                       beta=args.beta,
                                       gamma=args.gamma,
                                       batch_size=args.batch_size,
                                       coeff_batch_size=args.coeff_batch_size,
                                       num_parallel_batches=args.num_parallel_batches,
                                       device=args.device)
    
    elif args.experiment == 'OP_DISP':
        # Pure dispersion/KdV for operator splitting: α=0, β=0, γ=fixed
        generate_operator_splitting_data(experiment=args.experiment,
                                       starting_time=0.0,
                                       end_time=args.end_time,
                                       L=args.L,
                                       nt=args.nt,
                                       nt_effective=args.nt_effective,
                                       nx=args.nx,
                                       num_samples_train=args.train_samples,
                                       num_samples_valid=args.valid_samples,
                                       num_samples_test=args.test_samples,
                                       alpha=args.alpha,
                                       beta=args.beta,
                                       gamma=args.gamma,
                                       batch_size=args.batch_size,
                                       coeff_batch_size=args.coeff_batch_size,
                                       num_parallel_batches=args.num_parallel_batches,
                                       device=args.device)
    
    elif args.experiment == 'OP_HE':
        # Heat + Euler (Burgers) for operator splitting: α=fixed, β=fixed, γ=0
        generate_operator_splitting_data(experiment=args.experiment,
                                       starting_time=0.0,
                                       end_time=args.end_time,
                                       L=args.L,
                                       nt=args.nt,
                                       nt_effective=args.nt_effective,
                                       nx=args.nx,
                                       num_samples_train=args.train_samples,
                                       num_samples_valid=args.valid_samples,
                                       num_samples_test=args.test_samples,
                                       alpha=args.alpha,
                                       beta=args.beta,
                                       gamma=args.gamma,
                                       batch_size=args.batch_size,
                                       coeff_batch_size=args.coeff_batch_size,
                                       num_parallel_batches=args.num_parallel_batches,
                                       device=args.device)
    
    elif args.experiment == 'OP_ED':
        # Euler + Dispersion for operator splitting: α=fixed, β=0, γ=fixed
        generate_operator_splitting_data(experiment=args.experiment,
                                       starting_time=0.0,
                                       end_time=args.end_time,
                                       L=args.L,
                                       nt=args.nt,
                                       nt_effective=args.nt_effective,
                                       nx=args.nx,
                                       num_samples_train=args.train_samples,
                                       num_samples_valid=args.valid_samples,
                                       num_samples_test=args.test_samples,
                                       alpha=args.alpha,
                                       beta=args.beta,
                                       gamma=args.gamma,
                                       batch_size=args.batch_size,
                                       coeff_batch_size=args.coeff_batch_size,
                                       num_parallel_batches=args.num_parallel_batches,
                                       device=args.device)
    
    elif args.experiment == 'OP_BG':
        # Heat + Dispersion for operator splitting: α=0, β=fixed, γ=fixed
        generate_operator_splitting_data(experiment=args.experiment,
                                       starting_time=0.0,
                                       end_time=args.end_time,
                                       L=args.L,
                                       nt=args.nt,
                                       nt_effective=args.nt_effective,
                                       nx=args.nx,
                                       num_samples_train=args.train_samples,
                                       num_samples_valid=args.valid_samples,
                                       num_samples_test=args.test_samples,
                                       alpha=args.alpha,
                                       beta=args.beta,
                                       gamma=args.gamma,
                                       batch_size=args.batch_size,
                                       coeff_batch_size=args.coeff_batch_size,
                                       num_parallel_batches=args.num_parallel_batches,
                                       device=args.device)
    
    else:
        raise ValueError(f"Unknown experiment: {args.experiment}. Choose from [KdV, KS, Burgers, E_HEAT, E_EULER, E_DISP, E_HE, E_ED, E_BG, E_ALL, OP_HEAT, OP_BURGERS, OP_DISP, OP_HE, OP_ED, OP_BG]")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Generating PDE data')
    parser.add_argument('--experiment', type=str, default='KdV',
                        help='Experiment for which data should create for: [KdV, KS, Burgers, E_HEAT, E_EULER, E_DISP, E_HE, E_ED, E_BG, E_ALL, OP_HEAT, OP_BURGERS, OP_DISP, OP_HE, OP_ED, OP_BG]')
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
    parser.add_argument('--coeff_batch_size', type=int, default=16,
                        help='Number of consecutive trajectories that use the same PDE coefficients (only for combined equation experiments)')
    parser.add_argument('--suffix', type=str, default='',
                        help='Suffix for additional datasets')
    parser.add_argument('--log', type=eval, default=False,
                        help='pip the output to log file')

    parser.add_argument('--num_parallel_batches', type=int, default=None,
                        help='Number of parallel batches for data generation (None to disable parallelization)')
    
    # Operator splitting parameters
    parser.add_argument('--alpha', type=float, default=0.0,
                        help='Advection/Burgers coefficient for operator splitting experiments')
    parser.add_argument('--beta', type=float, default=0.0,
                        help='Diffusion/Heat coefficient for operator splitting experiments')
    parser.add_argument('--gamma', type=float, default=0.0,
                        help='Dispersion/KdV coefficient for operator splitting experiments')

    args = parser.parse_args()


def generate_trajectories_parallel(pde: PDE,
                                  mode: str,
                                  num_samples: int,
                                  suffix: str,
                                  num_parallel_batches: int = 4,
                                  device: torch.cuda.device="cpu") -> None:
    """
    Generate data trajectories using parallel batch processing.
    
    Args:
        pde (PDE): pde at hand [KS, KdV, Heat]
        mode (str): [train, valid, test]
        num_samples (int): how many trajectories to create
        suffix (str): naming suffix for special trajectories
        num_parallel_batches (int): number of batches to run in parallel
        device: device (cpu/gpu)
    """
    print(f'Generating {num_samples} trajectories using {num_parallel_batches} parallel batches')
    
    # Calculate trajectories per batch
    coeff_batch_size = max(1, num_samples // num_parallel_batches)
    if num_samples % num_parallel_batches != 0:
        print(f"Warning: {num_samples} trajectories not evenly divisible by {num_parallel_batches} batches")
        print(f"Will generate {coeff_batch_size * num_parallel_batches} trajectories")
    
    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Batch size per core: {coeff_batch_size}')
    
    # Setup PDE configuration
    pde_config = {
        'tmin': pde.tmin,
        'tmax': pde.tmax,
        'grid_size': pde.grid_size,
        'nt_effective': pde.nt_effective,
        'device': device
    }
    
    if hasattr(pde, 'L'):
        pde_config['L'] = pde.L
    
    nt = pde.grid_size[0]
    nx = pde.grid_size[1]
    
    # Create temporary directory
    save_dir = "data/tmp"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Run parallel batches
    if pde_string == 'Heat':
        T = pde.tmax
        L = pde.L
    else:
        T = pde.tmax
        L = pde.L
    
    final_file = solve_all_batches_parallel(
        pde_class=type(pde),
        pde_config=pde_config,
        nx=nx,
        nt=nt,
        L=L,
        T=T,
        coeff_batch_size=coeff_batch_size,
        num_batches=num_parallel_batches,
        save_dir=save_dir,
        num_jobs=-1,
        use_combined=False
    )
    
    # Move final file to proper location
    save_name = "data/" + "_".join([pde_string, mode])
    if mode == "train":
        save_name = save_name + "_" + str(num_samples)
    if suffix:
        save_name = save_name + '_' + suffix
    final_save_path = save_name + '.h5'
    
    # Reorganize data to match original format
    reorganize_parallel_data(final_file, final_save_path, mode, nt, nx, num_samples)
    
    # Cleanup
    if os.path.exists(final_file):
        os.remove(final_file)
    
    print("Parallel data generation completed")


def generate_combined_trajectories_parallel(pde: CombinedEquation,
                                           mode: str,
                                           num_samples: int,
                                           suffix: str,
                                           alpha_range: list,
                                           beta_range: list,
                                           gamma_range: list,
                                           coeff_batch_size: int = 1,
                                           num_parallel_batches: int = 4,
                                           device: torch.cuda.device="cpu") -> None:
    """
    Generate combined equation trajectories using parallel batch processing.
    """
    print(f'Generating {num_samples} combined trajectories using {num_parallel_batches} parallel batches')
    
    # Calculate trajectories per batch
    batch_size = max(1, num_samples // num_parallel_batches)
    if num_samples % num_parallel_batches != 0:
        print(f"Warning: {num_samples} trajectories not evenly divisible by {num_parallel_batches} batches")
        print(f"Will generate {batch_size * num_parallel_batches} trajectories")
    
    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Batch size per core: {batch_size}')
    
    # Setup PDE configuration
    pde_config = {
        'tmin': pde.tmin,
        'tmax': pde.tmax,
        'grid_size': pde.grid_size,
        'nt_effective': pde.nt_effective,
        'L': pde.L,
        'device': device
    }
    
    combined_config = {
        'experiment_name': pde.experiment_name,
        'alpha_range': alpha_range,
        'beta_range': beta_range,
        'gamma_range': gamma_range,
        'coeff_batch_size': coeff_batch_size
    }
    
    nt = pde.grid_size[0]
    nx = pde.grid_size[1]
    
    # Create temporary directory
    save_dir = "data/tmp"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Run parallel batches
    T = pde.tmax
    L = pde.L
    
    final_file = solve_all_batches_parallel(
        pde_class=type(pde),
        pde_config=pde_config,
        nx=nx,
        nt=nt,
        L=L,
        T=T,
        coeff_batch_size=batch_size,
        num_batches=num_parallel_batches,
        save_dir=save_dir,
        num_jobs=-1,
        use_combined=True,
        combined_config=combined_config
    )
    
    # Move final file to proper location
    save_name = "data/" + "_".join([pde_string, mode])
    if mode == "train":
        save_name = save_name + "_" + str(num_samples)
    if suffix:
        save_name = save_name + '_' + suffix
    final_save_path = save_name + '.h5'
    
    # Reorganize data to match original format
    reorganize_parallel_combined_data(final_file, final_save_path, mode, nt, nx, num_samples, alpha_range, beta_range, gamma_range)
    
    # Cleanup
    if os.path.exists(final_file):
        os.remove(final_file)
    
    print("Parallel combined data generation completed")


def generate_operator_splitting_trajectories_parallel(pde: CombinedEquation,
                                                     mode: str,
                                                     num_samples: int,
                                                     suffix: str,
                                                     alpha: float,
                                                     beta: float,
                                                     gamma: float,
                                                     num_parallel_batches: int = 4,
                                                     device: torch.cuda.device="cpu") -> None:
    """
    Generate operator splitting trajectories using parallel batch processing.
    """
    print(f'Generating {num_samples} operator splitting trajectories using {num_parallel_batches} parallel batches')
    
    # Calculate trajectories per batch
    batch_size = max(1, num_samples // num_parallel_batches)
    if num_samples % num_parallel_batches != 0:
        print(f"Warning: {num_samples} trajectories not evenly divisible by {num_parallel_batches} batches")
        print(f"Will generate {batch_size * num_parallel_batches} trajectories")
    
    pde_string = str(pde)
    print(f'Equation: {pde_string}')
    print(f'Mode: {mode}')
    print(f'Batch size per core: {batch_size}')
    print(f'Fixed coefficients: α={alpha}, β={beta}, γ={gamma}')
    
    # Setup PDE configuration
    pde_config = {
        'tmin': pde.tmin,
        'tmax': pde.tmax,
        'grid_size': pde.grid_size,
        'nt_effective': pde.nt_effective,
        'L': pde.L,
        'device': device
    }
    
    combined_config = {
        'experiment_name': pde.experiment_name,
        'alpha_range': [alpha, alpha],  # Fixed coefficients
        'beta_range': [beta, beta],
        'gamma_range': [gamma, gamma],
        'coeff_batch_size': 1  # Fixed coefficients for all trajectories
    }
    
    nt = pde.grid_size[0]
    nx = pde.grid_size[1]
    
    # Create temporary directory
    save_dir = "data/tmp"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Run parallel batches
    T = pde.tmax
    L = pde.L
    
    final_file = solve_all_batches_parallel(
        pde_class=type(pde),
        pde_config=pde_config,
        nx=nx,
        nt=nt,
        L=L,
        T=T,
        coeff_batch_size=batch_size,
        num_batches=num_parallel_batches,
        save_dir=save_dir,
        num_jobs=-1,
        use_combined=True,
        combined_config=combined_config
    )
    
    # Move final file to proper location
    save_name = "data/" + "_".join([pde_string, mode])
    # Add parameter values to filename for operator splitting experiments
    save_name = save_name + f"_alpha{alpha}_beta{beta}_gamma{gamma}"
    if mode == "train":
        save_name = save_name + "_" + str(num_samples)
    if suffix:
        save_name = save_name + '_' + suffix
    final_save_path = save_name + '.h5'
    
    # Reorganize data to match original operator splitting format
    reorganize_parallel_operator_splitting_data(final_file, final_save_path, mode, nt, nx, num_samples, alpha, beta, gamma)
    
    # Cleanup
    if os.path.exists(final_file):
        os.remove(final_file)
    
    print("Parallel operator splitting data generation completed")


def reorganize_parallel_data(source_file, target_file, mode, nt, nx, num_samples):
    """
    Reorganize parallel-generated data to match original format.
    """
    with h5py.File(source_file, 'r') as src, h5py.File(target_file, 'w') as tgt:
        dataset = tgt.create_group(mode)
        
        # Copy and rename datasets to match original format
        trajectories = src['trajectories'][:]
        dataset.create_dataset(f'pde_{nt}-{nx}', data=trajectories, dtype=float)
        dataset.create_dataset('x', data=src['x'][:], dtype=float)
        dataset.create_dataset('dx', data=src['dx'][:], dtype=float)
        dataset.create_dataset('t', data=src['t'][:], dtype=float)
        dataset.create_dataset('dt', data=src['dt'][:], dtype=float)


def reorganize_parallel_combined_data(source_file, target_file, mode, nt, nx, num_samples, alpha_range, beta_range, gamma_range):
    """
    Reorganize parallel-generated combined equation data to match original format.
    """
    with h5py.File(source_file, 'r') as src, h5py.File(target_file, 'w') as tgt:
        dataset = tgt.create_group(mode)
        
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
        
        # Copy datasets
        trajectories = src['trajectories'][:]
        dataset.create_dataset(f'pde_{nt}-{nx}', data=trajectories, dtype=float)
        dataset.create_dataset('x', data=src['x'][:], dtype=float)
        dataset.create_dataset('dx', data=src['dx'][:], dtype=float)
        dataset.create_dataset('t', data=src['t'][:], dtype=float)
        dataset.create_dataset('dt', data=src['dt'][:], dtype=float)
        
        # Copy PDE parameters
        dataset.create_dataset('alpha', data=src['alpha'][:], dtype=float)
        dataset.create_dataset('beta', data=src['beta'][:], dtype=float)
        dataset.create_dataset('gamma', data=src['gamma'][:], dtype=float)
        
        # Copy initial condition parameters
        dataset.create_dataset('A', data=src['A'][:], dtype=float)
        dataset.create_dataset('phi', data=src['phi'][:], dtype=float)
        dataset.create_dataset('l', data=src['l'][:], dtype=int)


def reorganize_parallel_operator_splitting_data(source_file, target_file, mode, nt, nx, num_samples, alpha, beta, gamma):
    """
    Reorganize parallel-generated operator splitting data to match original format.
    """
    with h5py.File(source_file, 'r') as src, h5py.File(target_file, 'w') as tgt:
        dataset = tgt.create_group(mode)
        
        # Store experiment metadata
        dataset.attrs['alpha'] = alpha
        dataset.attrs['beta'] = beta
        dataset.attrs['gamma'] = gamma
        dataset.attrs['experiment_type'] = 'operator_splitting'
        dataset.attrs['num_frequencies'] = src['l'].shape[1] if 'l' in src else 64  # Default to 64 frequencies
        dataset.attrs['generation_timestamp'] = str(datetime.now())
        
        # Copy datasets
        trajectories = src['trajectories'][:]
        dataset.create_dataset(f'pde_{nt}-{nx}', data=trajectories, dtype=float)
        dataset.create_dataset('x', data=src['x'][:], dtype=float)
        dataset.create_dataset('dx', data=src['dx'][:], dtype=float)
        dataset.create_dataset('t', data=src['t'][:], dtype=float)
        dataset.create_dataset('dt', data=src['dt'][:], dtype=float)
        
        # Copy PDE parameters (fixed for all trajectories in operator splitting)
        dataset.create_dataset('alpha', data=src['alpha'][:], dtype=float)
        dataset.create_dataset('beta', data=src['beta'][:], dtype=float)
        dataset.create_dataset('gamma', data=src['gamma'][:], dtype=float)
        
        # Copy initial condition parameters (varying for each trajectory)
        dataset.create_dataset('A', data=src['A'][:], dtype=float)
        dataset.create_dataset('phi', data=src['phi'][:], dtype=float)
        dataset.create_dataset('l', data=src['l'][:], dtype=int)


if __name__ == "__main__":
    main(args)