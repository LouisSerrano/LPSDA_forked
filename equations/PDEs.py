import os
import sys
import math
import numpy as np
import torch

from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter
from common.augmentation import Subalgebra
from scipy.fftpack import diff as psdiff

# Import WENO and FDM from MP-Neural-PDE-Solvers
#sys.path.append('/mnt/home/lserrano/MP-Neural-PDE-Solvers')
try:
    from common.derivatives import WENO, FDM
    WENO_AVAILABLE = True
except ImportError:
    print("Warning: WENO and FDM not available. Falling back to pseudospectral only.")
    WENO_AVAILABLE = False



class PDE(nn.Module):
    """
    Generic PDE template
    """
    def __init__(self):
        super().__init__()
        pass

    def __repr__(self):
        return "PDE"

    def pseudospectral_reconstruction(self):
        """
        A pseudospectral method template
        """
        pass

    def fvm_reconstruction(self):
        """
        A finite volumes method template
        """
        pass


class KdV(PDE):
    """
    The Korteweg-de Vries equation:
    ut + (0.5*u**2 + uxx)x = 0
    """
    def __init__(self,
                 tmin: float=None,
                 tmax: float=None,
                 grid_size: list=None,
                 nt_effective: int=None,
                 L: float=None,
                 lmin: float=None,
                 lmax: float=None,
                 device: torch.cuda.device = "cpu"):
        super().__init__()
        # Start and end time of the trajectory
        self.tmin = 0 if tmin is None else tmin
        self.tmax = 4. if tmax is None else tmax #20
        # Sine frequencies for initial conditions
        self.lmin = 1 if lmin is None else lmin
        self.lmax = 3 if lmax is None else lmax
        # Number of different waves
        self.N = 10
        # Length of the spatial domain
        self.L = 128. if L is None else L
        self.grid_size = (100, 2 ** 8) if grid_size is None else grid_size
        # The effective time steps used for learning and inference
        self.nt_effective = 100 if nt_effective is None else nt_effective
        self.nt = self.grid_size[0]
        self.nx = self.grid_size[1]
        # dt and dx are slightly different due to periodicity in the spatial domain
        self.dt = self.tmax / (self.grid_size[0]-1)
        self.dx = self.L / (self.grid_size[1])
        self.device = device
        if self.device != "cpu":
            raise NotImplementedError

        # Parameters for Lie Point symmetry data augmentation
        self.time_shift = 0
        self.max_x_shift = 0.0
        self.max_velocity = 0.0
        self.max_scale = 0.0

        assert (self.grid_size[0] >= self.nt_effective)

    def __repr__(self):
        return f'KdV'

    def pseudospectral_reconstruction(self, t: float, u: np.ndarray, L: float) -> np.ndarray:
        """
        Pseudospectral reconstruction of the spatial derivatives of the KdV equation, discretized in x.
        Args:
            t (float): time point
            u (np.ndarray): 1D input field
            L (float): length of the spatial domain
        Returns:
            np.ndarray: reconstructed pseudospectral time derivative
        """
        # Compute the x derivatives using the pseudo-spectral method.
        ux = psdiff(u, period=L)
        uxxx = psdiff(u, order=3, period=L)
        # Compute du/dt.
        dudt = - u*ux - uxxx
        return dudt

    def fvm_reconstruction(self, t: float, u: np.ndarray, L: float) -> np.ndarray:
        """
        FVM reconstruction for the spatial derivatives of the KdV equation, discretized in x.
        Args:
            t (float): time point
            u (np.ndarray): 1D input field
            L (float): length of the spatial domain
        Returns:
            np.ndarray: reconstructed FVM time derivative
        """
        dx = L / len(u)
        # Integrate: exact at half nodes
        iu = np.cumsum(u) * dx
        # Derivatives
        u = psdiff(iu, order=0 + 1, period=L)
        uxx = psdiff(iu, order=2 + 1, period=L)
        # Compute du/dt.
        Jrhs = 0.5 * (u ** 2) + uxx
        Jlhs = np.roll(Jrhs, 1)
        dudt = -(Jrhs - Jlhs) / dx
        return dudt


class KS(PDE):
    """
    The Kuramoto-Sivashinsky equation:
    ut + (0.5*u**2 + ux + uxxx)x = 0
    """
    def __init__(self,
                 tmin: float=None,
                 tmax: float=None,
                 grid_size: list=None,
                 nt_effective: int=None,
                 L: float=None,
                 lmin: float=None,
                 lmax: float=None,
                 device: torch.cuda.device = "cpu"):
        super().__init__()
        # Start and end time of the trajectory
        self.tmin = 0 if tmin is None else tmin
        self.tmax = 40. if tmax is None else tmax
        # Sine frequencies for initial conditions
        self.lmin = 1 if lmin is None else lmin
        self.lmax = 3 if lmax is None else lmax
        # Number of different waves
        self.N = 10
        # Length of the spatial domain
        self.L = 64. if L is None else L
        self.grid_size = (100, 2 ** 8) if grid_size is None else grid_size
        # The effective time steps used for learning and inference
        self.nt_effective = 100 if nt_effective is None else nt_effective
        self.nt = self.grid_size[0]
        self.nx = self.grid_size[1]
        # dt and dx are slightly different due to periodicity in the spatial domain
        self.dt = self.tmax / (self.grid_size[0]-1)
        self.dx = self.L / (self.grid_size[1])
        self.device = device
        if self.device != "cpu":
            raise NotImplementedError

        # Parameters for Lie Point symmetry data augmentation
        self.time_shift = 0
        self.max_x_shift = 0.0
        self.max_velocity = 0.0

        assert (self.grid_size[0] >= self.nt_effective)

    def __repr__(self):
        return f'KS'

    def pseudospectral_reconstruction(self, t: float, u: np.ndarray, L: float) -> np.ndarray:
        """
        Pseudospectral reconstruction of the spatial derivatives of the KS equation, discretized in x.
        Args:
            t (float): time point
            u (np.ndarray): 1D input field
            L (float): length of the spatial domain
        Returns:
            np.ndarray: reconstructed pseudospectral time derivative
        """
        # Compute the x derivatives using the pseudo-spectral method.
        ux = psdiff(u, period=L)
        uxx = psdiff(u, period=L, order=2)
        uxxxx = psdiff(u, period=L, order=4)
        # Compute du/dt.
        dudt = - u*ux - uxx - uxxxx
        return dudt

    def fvm_reconstruction(self, t: float, u: np.ndarray, L: float) -> np.ndarray:
        """
        FVM reconstruction of the spatial derivatives of the KS equation, discretized in x.
        Args:
            t (float): time point
            u (np.ndarray): 1D input field
            L (float): length of the spatial domain
        Returns:
            np.ndarray: reconstructed FVM time derivative
        """
        dx = L / len(u)
        # Integrate: exact at half nodes
        iu = np.cumsum(u) * dx
        # Derivatives
        u = psdiff(iu, order=0 + 1, period=L)
        ux = psdiff(iu, order=1 +1 , period=L)
        uxxx = psdiff(iu, order=3 + 1, period=L)
        # Compute du/dt.
        Jrhs = 0.5 * (u ** 2) + ux + uxxx
        Jlhs = np.roll(Jrhs, 1)
        dudt = -(Jrhs - Jlhs) / dx
        return dudt


class Heat(PDE):
    """
    The heat equation ut - nu * uxx = 0
    which we use to get data for the Burgers' equation via the Cole-Hopf transformation
    """
    def __init__(self,
                 nu: float=None,
                 tmin: float=None,
                 tmax: float=None,
                 grid_size: list=None,
                 nt_effective: int=None,
                 L: float=None,
                 lmin: float=None,
                 lmax: float=None,
                 device: torch.cuda.device = "cpu"):
        super().__init__()
        # Diffusion coefficient
        self.nu = 0. if nu is None else nu
        # Start and end time of the trajectory
        self.tmin = 0 if tmin is None else tmin
        self.tmax = 16. if tmax is None else tmax
        # Sin frequencies for initial conditions
        self.lmin = 1 if lmin is None else lmin
        self.lmax = 7 if lmax is None else lmax
        # Number of different waves
        self.N = 20
        # Length of the spatial domain
        self.L = 2 * math.pi if L is None else L
        self.grid_size = (100, 2 ** 8) if grid_size is None else grid_size
        # The effective time steps used for learning and inference
        self.nt_effective = 100 if nt_effective is None else nt_effective
        self.nt = self.grid_size[0]
        self.nx = self.grid_size[1]
        # dt and dx are slightly different due to periodicity in the spatial domain
        self.dt = self.tmax / (self.grid_size[0]-1)
        self.dx = self.L / (self.grid_size[1])
        self.device = device
        if self.device != "cpu":
            raise NotImplementedError

        # Parameters for Lie Point symmetry data augmentation
        self.time_shift = 0
        self.max_x_shift = 0.0
        self.alpha = 0.0

        # Subalgebra class for mixing different solutions
        self.subalgebra = Subalgebra(self.nu, self.alpha)

        assert (self.grid_size[0] >= self.nt_effective)

    def __repr__(self):
        return f'Heat'

    def pseudospectral_reconstruction(self, t: float, u: np.ndarray, L: float) -> np.ndarray:
        """
        Pseudospectral reconstruction of the spatial derivatives of the Heat equation, discretized in x.
        Args:
            t (float): time point
            u (np.ndarray): 1D input field
            L (float): length of the spatial domain
        Returns:
            np.ndarray: Pseudospectral reconstructed time derivative
        """
        # Compute the x derivatives using the pseudo-spectral method.
        uxx = psdiff(u, period=L, order=2)
        # Compute du/dt.
        dudt = self.nu * uxx
        return dudt


class CombinedEquation(PDE):
    """
    Combined equation implementing:
    ∂u/∂t = -α·u·∂u/∂x + β·∂²u/∂x² - γ·∂³u/∂x³
    
    Where:
    - α controls advection/nonlinear term (Burgers/Euler)
    - β controls diffusion (Heat equation)  
    - γ controls dispersion (KdV-like)
    
    Uses hybrid solver:
    - WENO5 for shock-capturing advection term
    - Pseudospectral for smooth diffusion/dispersion terms
    """
    def __init__(self,
                 alpha: float = 0.0,
                 beta: float = 0.0,
                 gamma: float = 0.0,
                 experiment_name: str = "CombinedEquation",
                 tmin: float = None,
                 tmax: float = None,
                 grid_size: list = None,
                 nt_effective: int = None,
                 L: float = None,
                 lmin: float = None,
                 lmax: float = None,
                 device: torch.cuda.device = "cpu"):
        super().__init__()
        
        # PDE coefficients
        self.alpha = alpha  # Advection coefficient
        self.beta = beta    # Diffusion coefficient  
        self.gamma = gamma  # Dispersion coefficient
        
        # Experiment name for output naming
        self.experiment_name = experiment_name
        
        # Start and end time of the trajectory
        self.tmin = 0 if tmin is None else tmin
        self.tmax = 4.0 if tmax is None else tmax
        
        # Sine frequencies for initial conditions
        self.lmin = 1 if lmin is None else lmin
        self.lmax = 5 if lmax is None else lmax
        
        # Number of different waves for initial conditions
        self.N = 5
        
        # Length of the spatial domain
        self.L = 2 * math.pi if L is None else L
        self.grid_size = (250, 256) if grid_size is None else grid_size
        
        # The effective time steps used for learning and inference
        self.nt_effective = 250 if nt_effective is None else nt_effective
        self.nt = self.grid_size[0]
        self.nx = self.grid_size[1]
        
        # dt and dx are slightly different due to periodicity in the spatial domain
        self.dt = self.tmax / (self.grid_size[0] - 1)
        self.dx = self.L / self.grid_size[1]
        self.device = device
        
        if self.device != "cpu":
            raise NotImplementedError
            
        # Initialize WENO and FDM solvers if available
        if WENO_AVAILABLE:
            self.weno = WENO(self, order=3, device=self.device)
            self.fdm = FDM(self, device=self.device)
            self.flux_splitting = 'godunov'  # Default flux splitting method
        else:
            self.weno = None
            self.fdm = None
            
        assert (self.grid_size[0] >= self.nt_effective)

    def __repr__(self):
        return f'{self.experiment_name}'
    
    def flux(self, input: torch.Tensor) -> torch.Tensor:
        """
        Flux function for WENO reconstruction: f(u) = 0.5*u^2
        Used for the advection term in Burgers/Euler equations
        """
        return 0.5 * input ** 2

    def pseudospectral_reconstruction(self, t: float, u: np.ndarray, L: float) -> np.ndarray:
        """
        Pseudospectral reconstruction of the combined equation:
        ∂u/∂t = -α·u·∂u/∂x + β·∂²u/∂x² - γ·∂³u/∂x³
        
        Args:
            t (float): time point
            u (np.ndarray): 1D input field
            L (float): length of the spatial domain
        Returns:
            np.ndarray: reconstructed pseudospectral time derivative
        """
        dudt = np.zeros_like(u)
        
        # Advection term: -α·u·∂u/∂x (use WENO for shock-capturing)
        if self.alpha != 0:
            if WENO_AVAILABLE and self.weno is not None:
                # Convert to torch tensor for WENO operations
                u_torch = torch.tensor(u, dtype=torch.float64).unsqueeze(0).unsqueeze(0)
                u_padded_weno = self.weno.pad(u_torch)
                if self.flux_splitting == 'godunov':
                    advection_term = -self.alpha * self.weno.reconstruct_godunov(u_padded_weno, self.dx)
                else:
                    advection_term = -self.alpha * self.weno.reconstruct_laxfriedrichs(u_padded_weno, self.dx)
                dudt += advection_term.squeeze().detach().numpy()
            else:
                # Fallback to pseudospectral
                ux = psdiff(u, period=L)
                dudt -= self.alpha * u * ux
            
        # Diffusion term: +β·∂²u/∂x²
        if self.beta != 0:
            uxx = psdiff(u, order=2, period=L)
            dudt += self.beta * uxx
            
        # Dispersion term: -γ·∂³u/∂x³
        if self.gamma != 0:
            uxxx = psdiff(u, order=3, period=L)
            dudt -= self.gamma * uxxx
            
        return dudt


class CombinedEquationOperatorSplitting(PDE):
    """
    Combined equation for operator splitting experiments with 64 frequencies:
    u_t + alpha * u * u_x + beta * u_xx - gamma * u_xxx = 0
    
    This combines:
    - alpha: advection/Burgers term (nonlinear)
    - beta: diffusion/heat term  
    - gamma: dispersion/KdV term
    """
    def __init__(self,
                 tmin: float = None,
                 tmax: float = None,
                 grid_size: list = None,
                 nt_effective: int = None,
                 L: float = None,
                 lmin: float = None,
                 lmax: float = None,
                 experiment_name: str = "OP_SPLIT",
                 device: torch.cuda.device = "cpu"):
        super().__init__()
        # Experiment name for output naming
        self.experiment_name = experiment_name
        
        # Time parameters
        self.tmin = 0 if tmin is None else tmin
        self.tmax = 1.0 if tmax is None else tmax
        
        # Sine frequencies for initial conditions - increased to 64 for operator splitting
        self.lmin = 1 if lmin is None else lmin
        self.lmax = 5 if lmax is None else lmax
        
        # Number of different waves - increased from 5 to 64
        self.N = 10
        
        # Spatial domain
        self.L = 2.0 * math.pi if L is None else L
        self.grid_size = (100, 256) if grid_size is None else grid_size
        self.nt_effective = 100 if nt_effective is None else nt_effective
        self.nt = self.grid_size[0]
        self.nx = self.grid_size[1]
        
        # Grid spacing
        self.dt = self.tmax / (self.grid_size[0] - 1)
        self.dx = self.L / self.grid_size[1]
        
        # Device
        self.device = device
        if self.device != "cpu":
            raise NotImplementedError
            
        # Initialize WENO and FDM solvers if available
        if WENO_AVAILABLE:
            self.weno = WENO(self, order=3, device=self.device)
            self.fdm = FDM(self, device=self.device)
            self.flux_splitting = 'godunov'  # Default flux splitting method
        else:
            self.weno = None
            self.fdm = None
            
        assert (self.grid_size[0] >= self.nt_effective)

    def __repr__(self):
        return f'{self.experiment_name}'
    
    def flux(self, input: torch.Tensor) -> torch.Tensor:
        """
        Flux function for WENO reconstruction: f(u) = 0.5*u^2
        Used for the advection term in Burgers/Euler equations
        """
        return 0.5 * input ** 2

    def pseudospectral_reconstruction(self, t: float, u: np.ndarray, L: float) -> np.ndarray:
        """
        Pseudospectral reconstruction of the combined equation:
        ∂u/∂t = -α·u·∂u/∂x + β·∂²u/∂x² - γ·∂³u/∂x³
        
        Args:
            t (float): time point
            u (np.ndarray): 1D input field
            L (float): length of the spatial domain
        Returns:
            np.ndarray: reconstructed pseudospectral time derivative
        """
        dudt = np.zeros_like(u)
        
        # Advection term: -α·u·∂u/∂x (use WENO for shock-capturing)
        if self.alpha != 0:
            if WENO_AVAILABLE and self.weno is not None:
                # Convert to torch tensor for WENO operations
                u_torch = torch.tensor(u, dtype=torch.float64).unsqueeze(0).unsqueeze(0)
                u_padded_weno = self.weno.pad(u_torch)
                if self.flux_splitting == 'godunov':
                    advection_term = -self.alpha * self.weno.reconstruct_godunov(u_padded_weno, self.dx)
                else:
                    advection_term = -self.alpha * self.weno.reconstruct_laxfriedrichs(u_padded_weno, self.dx)
                dudt += advection_term.squeeze().detach().numpy()
            else:
                # Fallback to pseudospectral
                ux = psdiff(u, period=L)
                dudt -= self.alpha * u * ux
            
        # Diffusion term: +β·∂²u/∂x²
        if self.beta != 0:
            uxx = psdiff(u, order=2, period=L)
            dudt += self.beta * uxx
            
        # Dispersion term: -γ·∂³u/∂x³
        if self.gamma != 0:
            uxxx = psdiff(u, order=3, period=L)
            dudt -= self.gamma * uxxx
            
        return dudt
