#!/usr/bin/env python3
"""
Data Loading and Visualization Script for LPSDA PDE Datasets

This script loads data from HDF5 files generated for the LPSDA neural PDE solver experiments
and creates comprehensive visualizations of the Heat and Combined equation datasets.
Adapted from MP-Neural-PDE-Solvers visualization code.
"""

import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize
import argparse
from typing import Dict, List, Tuple
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class PDEDataLoader:
    """Load and manage PDE dataset from HDF5 files"""
    
    def __init__(self, data_path: str):
        """
        Initialize data loader
        Args:
            data_path: Path to HDF5 data file
        """
        self.data_path = data_path
        self.data = None
        self.metadata = {}
        self._load_data()
    
    def _load_data(self):
        """Load data from HDF5 file"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        with h5py.File(self.data_path, 'r') as f:
            # Load available keys (data arrays and metadata)
            self.keys = list(f.keys())
            print(f"Available keys: {self.keys}")
            
            # Check for standard LPSDA data structure
            if 'X' in self.keys and 'Y' in self.keys:
                # Load data shapes for metadata
                x_shape = f['X'].shape
                y_shape = f['Y'].shape
                
                self.metadata = {
                    'n_samples': x_shape[0],
                    'n_timesteps_input': x_shape[1],
                    'n_spatial': x_shape[2],
                    'n_timesteps_output': y_shape[1] if len(y_shape) > 1 else 1,
                    'data_type': 'LPSDA_format'
                }
                
                # Try to load additional metadata
                for key in ['t', 'x', 'dt', 'dx']:
                    if key in self.keys:
                        self.metadata[key] = f[key][:]
                
                print(f"Loaded metadata: {self.metadata}")
            else:
                # Check for new data format with train/test/valid groups
                data_group = None
                for key in ['train', 'test', 'valid']:
                    if key in self.keys:
                        data_group = key
                        break
                
                if data_group:
                    # Find the PDE dataset key dynamically
                    pde_key = None
                    for key in f[data_group].keys():
                        if key.startswith('pde_'):
                            pde_key = key
                            break
                    
                    if pde_key:
                        # Load data shapes for metadata from the new format
                        pde_shape = f[data_group][pde_key].shape
                    
                        self.metadata = {
                            'n_samples': pde_shape[0],
                            'n_timesteps_input': pde_shape[1],
                            'n_spatial': pde_shape[2],
                            'data_type': 'grouped_format',
                            'data_group': data_group,
                            'pde_key': pde_key
                        }
                    
                    # Load coordinate arrays
                    if 't' in f[data_group]:
                        self.metadata['t'] = f[data_group]['t'][:]
                    if 'x' in f[data_group]:
                        self.metadata['x'] = f[data_group]['x'][:]
                    if 'dt' in f[data_group]:
                        self.metadata['dt'] = f[data_group]['dt'][:]
                    if 'dx' in f[data_group]:
                        self.metadata['dx'] = f[data_group]['dx'][:]
                    
                        print(f"Loaded metadata from {data_group} group: {self.metadata}")
                    else:
                        print("Warning: No PDE dataset found in group. Available keys:", list(f[data_group].keys()) if data_group else self.keys)
                else:
                    print("Warning: No compatible data format found. Available keys:", self.keys)
    
    def load_sample(self, idx: int = 0) -> Dict:
        """
        Load a single sample from the dataset
        Args:
            idx: Sample index
        Returns:
            Dictionary containing sample data
        """
        with h5py.File(self.data_path, 'r') as f:
            if self.metadata.get('data_type') == 'grouped_format':
                # Handle new grouped format
                data_group = self.metadata['data_group']
                pde_key = self.metadata['pde_key']
                pde_data = f[data_group][pde_key][idx]  # Full trajectory
                
                # Get coordinates
                if 'x' in self.metadata:
                    x_coords = self.metadata['x'][idx]  # Each sample may have different x coords
                else:
                    x_coords = np.linspace(0, 1, pde_data.shape[1])
                    
                if 't' in self.metadata:
                    t_coords = self.metadata['t'][idx]  # Each sample may have different t coords
                else:
                    t_coords = np.linspace(0, 1, pde_data.shape[0])
                
                # For this format, treat the full trajectory as both input and output
                # Split could be done based on application needs
                split_point = pde_data.shape[0] // 2
                X = pde_data[:split_point]  # First half as input
                Y = pde_data[split_point:]  # Second half as output
                
                return {
                    'u': pde_data,
                    'X': X,
                    'Y': Y,
                    'x': x_coords,
                    't': t_coords,
                    'metadata': self.metadata
                }
            else:
                # Handle original LPSDA format
                X = f['X'][idx]  # Input sequence
                Y = f['Y'][idx]  # Output/target
                
                # Create time and space coordinates
                n_timesteps_in = X.shape[0]
                n_spatial = X.shape[1]
                
                # Use metadata if available, otherwise create default coordinates
                if 'x' in self.metadata:
                    x_coords = self.metadata['x']
                else:
                    x_coords = np.linspace(0, 1, n_spatial)
                    
                if 't' in self.metadata:
                    t_coords = self.metadata['t'][:n_timesteps_in]
                else:
                    t_coords = np.linspace(0, 1, n_timesteps_in)
                
                # Combine input and output for full trajectory if Y is temporal
                if Y.ndim == 2:  # Y is a sequence
                    u_full = np.concatenate([X, Y], axis=0)
                    t_full = np.linspace(0, 2, n_timesteps_in + Y.shape[0])
                else:  # Y is single timestep
                    u_full = X
                    t_full = t_coords
                
                return {
                    'u': u_full,
                    'X': X,
                    'Y': Y,
                    'x': x_coords,
                    't': t_full,
                    'metadata': self.metadata
                }
    
    def get_statistics(self) -> Dict:
        """Get dataset statistics"""
        with h5py.File(self.data_path, 'r') as f:
            if self.metadata.get('data_type') == 'grouped_format':
                # Handle new grouped format
                data_group = self.metadata['data_group']
                pde_key = self.metadata['pde_key']
                all_data = f[data_group][pde_key][:]
                
                # Split data for X and Y statistics
                split_point = all_data.shape[1] // 2
                X = all_data[:, :split_point, :]
                Y = all_data[:, split_point:, :]
                
                stats = {
                    'n_samples': all_data.shape[0],
                    'n_timesteps': all_data.shape[1],
                    'n_spatial': all_data.shape[2],
                    'mean': np.mean(all_data),
                    'std': np.std(all_data),
                    'min': np.min(all_data),
                    'max': np.max(all_data),
                    'X_mean': np.mean(X),
                    'X_std': np.std(X),
                    'Y_mean': np.mean(Y),
                    'Y_std': np.std(Y)
                }
            else:
                # Handle original LPSDA format
                X = f['X'][:]
                Y = f['Y'][:]
                
                # Combine X and Y for overall statistics
                if Y.ndim == 3:  # Y has temporal dimension
                    all_data = np.concatenate([X, Y], axis=1)
                else:  # Y is single timestep
                    all_data = X
                
                stats = {
                    'n_samples': all_data.shape[0],
                    'n_timesteps': all_data.shape[1],
                    'n_spatial': all_data.shape[2],
                    'mean': np.mean(all_data),
                    'std': np.std(all_data),
                    'min': np.min(all_data),
                    'max': np.max(all_data),
                    'X_mean': np.mean(X),
                    'X_std': np.std(X),
                    'Y_mean': np.mean(Y),
                    'Y_std': np.std(Y)
                }
            
            return stats

def create_trajectory_snapshots_multiple(data_loader: PDEDataLoader, equation_type: str,
                                       output_dir: str = "plots", n_samples: int = 3,
                                       n_snapshots: int = 6):
    """
    Create trajectory snapshots showing each sample in its own subplot
    Args:
        data_loader: PDEDataLoader instance
        equation_type: Type of equation ('heat', 'combined', etc.)
        output_dir: Directory to save plots
        n_samples: Number of samples to show in separate subplots
        n_snapshots: Number of time snapshots to show
    """
    stats = data_loader.get_statistics()
    n_available_samples = min(n_samples, stats['n_samples'])
    
    # Load first sample to get time structure
    first_sample = data_loader.load_sample(0)
    time_indices = np.linspace(0, len(first_sample['t'])-1, n_snapshots, dtype=int)
    
    # Find global min/max across all samples for consistent scaling
    vmin, vmax = float('inf'), float('-inf')
    for i in range(n_available_samples):
        sample = data_loader.load_sample(i)
        vmin = min(vmin, np.min(sample['u']))
        vmax = max(vmax, np.max(sample['u']))
    
    # Create separate subplot for each sample
    fig, axes = plt.subplots(n_available_samples, 2, figsize=(16, 6 * n_available_samples))
    
    # Ensure axes is 2D even for single sample
    if n_available_samples == 1:
        axes = axes.reshape(1, -1)
    
    colors = plt.cm.viridis(np.linspace(0, 1, n_snapshots))
    
    for sample_idx in range(n_available_samples):
        sample = data_loader.load_sample(sample_idx)
        u, x, t = sample['u'], sample['x'], sample['t']
        
        # Left subplot: Heatmap of trajectory evolution
        im = axes[sample_idx, 0].imshow(u, aspect='auto', cmap='RdBu_r', 
                                       extent=[x[0], x[-1], t[-1], t[0]], 
                                       vmin=vmin, vmax=vmax)
        axes[sample_idx, 0].set_title(f'Sample {sample_idx}: Trajectory Evolution with Snapshot Times')
        axes[sample_idx, 0].set_xlabel('Spatial coordinate (x)')
        axes[sample_idx, 0].set_ylabel('Time (t)')
        
        # Add horizontal lines at snapshot times
        for t_idx in time_indices:
            axes[sample_idx, 0].axhline(y=t[t_idx], color='white', linestyle='--', alpha=0.8, linewidth=1)
        
        # Add colorbar for each heatmap
        cbar = plt.colorbar(im, ax=axes[sample_idx, 0])
        cbar.set_label('Solution u(x,t)')
        
        # Right subplot: Trajectory snapshots at different times
        for i, (t_idx, color) in enumerate(zip(time_indices, colors)):
            # Adjust time index if samples have different time dimensions
            actual_t_idx = min(t_idx, u.shape[0] - 1)
            
            axes[sample_idx, 1].plot(x, u[actual_t_idx, :], color=color, linewidth=2,
                                   alpha=0.8, label=f't = {t[actual_t_idx]:.3f}')
        
        axes[sample_idx, 1].set_title(f'Sample {sample_idx}: Trajectory Snapshots')
        axes[sample_idx, 1].set_xlabel('Spatial coordinate (x)')
        axes[sample_idx, 1].set_ylabel('u(x,t)')
        axes[sample_idx, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[sample_idx, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/{equation_type}_trajectory_snapshots_separate.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_visualizations(data_loader: PDEDataLoader, equation_type: str, 
                         output_dir: str = "plots", n_samples: int = 3):
    """
    Create trajectory snapshots combined visualization only
    Args:
        data_loader: PDEDataLoader instance
        equation_type: Type of equation ('heat', 'combined', etc.)
        output_dir: Directory to save plots
        n_samples: Number of samples to visualize
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Creating trajectory snapshots visualization for {equation_type} equation...")
    
    # Get dataset statistics
    stats = data_loader.get_statistics()
    print(f"Dataset statistics: {stats}")
    
    # Create trajectory snapshots with multiple samples
    create_trajectory_snapshots_multiple(data_loader, equation_type, output_dir, 
                                        n_samples=n_samples, n_snapshots=6)
    
    print(f"Saved {equation_type} trajectory snapshots visualization to {output_dir}/")

def main():
    """Main function to run data loading and visualization"""
    parser = argparse.ArgumentParser(description='Load and visualize LPSDA PDE data')
    parser.add_argument('--data_dir', type=str, default='data', 
                       help='Directory containing HDF5 data files')
    parser.add_argument('--output_dir', type=str, default='plots',
                       help='Output directory for plots')
    parser.add_argument('--n_samples', type=int, default=3,
                       help='Number of samples to visualize')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Dynamically find all .h5 files in the data directory
    h5_files = []
    if os.path.exists(args.data_dir):
        for filename in os.listdir(args.data_dir):
            if filename.endswith('.h5'):
                h5_files.append(filename)
    
    if not h5_files:
        print(f"No .h5 files found in {args.data_dir}")
        return
    
    print(f"Found {len(h5_files)} HDF5 files: {h5_files}")
    
    # Process each data file
    for filename in h5_files:
        data_path = os.path.join(args.data_dir, filename)
        
        # Extract equation type from filename (remove .h5 extension)
        equation_type = os.path.splitext(filename)[0]
        
        print(f"\n=== Processing {equation_type.upper()} data ===")
        
        # Load data
        try:
            data_loader = PDEDataLoader(data_path)
            
            # Create visualizations
            create_visualizations(data_loader, equation_type, 
                                args.output_dir, args.n_samples)
            
            # Print summary
            stats = data_loader.get_statistics()
            print(f"\n{equation_type.upper()} Dataset Summary:")
            print(f"  Samples: {stats['n_samples']}")
            print(f"  Time steps: {stats['n_timesteps']}")
            print(f"  Spatial points: {stats['n_spatial']}")
            print(f"  Value range: [{stats['min']:.3f}, {stats['max']:.3f}]")
            print(f"  Input (X) stats: mean={stats['X_mean']:.3f}, std={stats['X_std']:.3f}")
            print(f"  Output (Y) stats: mean={stats['Y_mean']:.3f}, std={stats['Y_std']:.3f}")
            
        except Exception as e:
            print(f"Error processing {data_path}: {e}")
    
    print(f"\nAll visualizations saved to: {args.output_dir}")

if __name__ == "__main__":
    main()