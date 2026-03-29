"""
Pressure module for FARGO3D Python.

Translated from: CompPresIso.c, CompPresAd.c, CompPresPoly.c

This module handles pressure computation for different equations of state:
- Isothermal: P = cs^2 * rho
- Adiabatic: P = (gamma - 1) * e
- Polytropic: P = K * rho^gamma
"""

import numpy as np
from typing import Optional

# Try to import torch for GPU support
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def compute_pressure_iso(
    density,
    cs,
    output: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute pressure for isothermal equation of state.

    Translated from CompPresIso.c.

    Isothermal: P = cs^2 * rho

    In FARGO3D isothermal simulations, the Energy field stores the sound speed (cs),
    NOT the internal energy. Pressure is computed as P = rho * cs^2.

    Args:
        density: Density field
        cs: Sound speed field (stored in Energy field for isothermal)
        output: Output array (optional)

    Returns:
        Pressure field
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        # cs can be a scalar or a tensor (field)
        if isinstance(cs, torch.Tensor):
            pressure = density * cs * cs
        else:
            pressure = cs * cs * density
    else:
        if output is not None:
            if isinstance(cs, np.ndarray):
                np.multiply(density, cs * cs, out=output)
            else:
                np.multiply(density, cs * cs, out=output)
            return output
        if isinstance(cs, np.ndarray):
            pressure = density * cs * cs
        else:
            pressure = cs * cs * density

    return pressure


def compute_pressure_adi(
    energy,
    gamma: float = 1.4,
    output: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute pressure for adiabatic equation of state.
    
    Translated from CompPresAd.c.
    
    Adiabatic: P = (gamma - 1) * e
    where e is the internal energy density
    
    Args:
        energy: Energy field (internal energy density)
        gamma: Adiabatic index
        output: Output array (optional)
    
    Returns:
        Pressure field
    """
    if HAS_TORCH and isinstance(energy, torch.Tensor):
        pressure = (gamma - 1.0) * energy
    else:
        if output is not None:
            np.multiply(energy, gamma - 1.0, out=output)
            return output
        pressure = (gamma - 1.0) * energy
    
    return pressure


def compute_pressure_poly(
    density,
    kappa: float,
    gamma: float = 1.4,
    output: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute pressure for polytropic equation of state.
    
    Translated from CompPresPoly.c.
    
    Polytropic: P = K * rho^gamma
    
    Args:
        density: Density field
        kappa: Polytropic constant K
        gamma: Polytropic index
        output: Output array (optional)
    
    Returns:
        Pressure field
    """
    if HAS_TORCH and isinstance(density, torch.Tensor):
        pressure = kappa * torch.pow(density, gamma)
    else:
        if output is not None:
            np.power(density, gamma, out=output)
            np.multiply(output, kappa, out=output)
            return output
        pressure = kappa * np.power(density, gamma)
    
    return pressure


def compute_sound_speed(
    pressure,
    density,
    gamma: float = 1.4,
    isothermal: bool = False,
    cs_iso: float = 1.0,
) -> np.ndarray:
    """
    Compute sound speed from pressure and density.
    
    For isothermal: cs = constant
    For adiabatic: cs = sqrt(gamma * P / rho)
    
    Args:
        pressure: Pressure field
        density: Density field
        gamma: Adiabatic index
        isothermal: Whether simulation is isothermal
        cs_iso: Isothermal sound speed
    
    Returns:
        Sound speed field
    """
    if isothermal:
        if HAS_TORCH and isinstance(density, torch.Tensor):
            return cs_iso * torch.ones_like(density)
        return cs_iso * np.ones_like(density)
    
    # Adiabatic sound speed
    if HAS_TORCH and isinstance(pressure, torch.Tensor):
        cs = torch.sqrt(gamma * pressure / (density + 1e-30))
    else:
        cs = np.sqrt(gamma * pressure / (density + 1e-30))
    
    return cs


def compute_temperature(
    pressure,
    density,
    mu: float = 2.35,
    boltzmann: float = 1.380649e-23,
    mass_proton: float = 1.6726219e-27,
) -> np.ndarray:
    """
    Compute temperature from pressure and density.
    
    Ideal gas: P = n * k_B * T = (rho / mu * m_p) * k_B * T
    
    Args:
        pressure: Pressure field
        density: Density field
        mu: Mean molecular weight
        boltzmann: Boltzmann constant
        mass_proton: Proton mass
    
    Returns:
        Temperature field
    """
    # T = P * mu * m_p / (rho * k_B)
    if HAS_TORCH and isinstance(pressure, torch.Tensor):
        temperature = pressure * mu * mass_proton / (density * boltzmann + 1e-30)
    else:
        temperature = pressure * mu * mass_proton / (density * boltzmann + 1e-30)
    
    return temperature


def compute_internal_energy(
    pressure,
    gamma: float = 1.4,
) -> np.ndarray:
    """
    Compute internal energy density from pressure.
    
    e = P / (gamma - 1)
    
    Args:
        pressure: Pressure field
        gamma: Adiabatic index
    
    Returns:
        Internal energy density field
    """
    if HAS_TORCH and isinstance(pressure, torch.Tensor):
        energy = pressure / (gamma - 1.0)
    else:
        energy = pressure / (gamma - 1.0)
    
    return energy


def compute_total_energy(
    internal_energy,
    kinetic_energy,
    magnetic_energy=None,
) -> np.ndarray:
    """
    Compute total energy density.
    
    E = e_internal + e_kinetic + e_magnetic
    
    Args:
        internal_energy: Internal energy density
        kinetic_energy: Kinetic energy density (0.5 * rho * v^2)
        magnetic_energy: Magnetic energy density (B^2 / 2) (optional)
    
    Returns:
        Total energy density field
    """
    if HAS_TORCH and isinstance(internal_energy, torch.Tensor):
        total = internal_energy + kinetic_energy
        if magnetic_energy is not None:
            total = total + magnetic_energy
    else:
        total = internal_energy + kinetic_energy
        if magnetic_energy is not None:
            total = total + magnetic_energy
    
    return total


class EquationOfState:
    """
    Base class for equations of state.
    """
    
    def __init__(self):
        pass
    
    def pressure(self, density, energy=None):
        """Compute pressure."""
        raise NotImplementedError
    
    def sound_speed(self, density, pressure=None, energy=None):
        """Compute sound speed."""
        raise NotImplementedError


class IsothermalEOS(EquationOfState):
    """
    Isothermal equation of state.

    P = cs^2 * rho

    Note: In FARGO3D, the Energy field stores the sound speed (cs) for isothermal
    simulations, not the internal energy. This allows spatially varying sound speed.
    """

    def __init__(self, cs: float = 1.0):
        """
        Initialize isothermal EOS.

        Args:
            cs: Sound speed (can be overridden by energy field)
        """
        super().__init__()
        self.cs = cs

    def pressure(self, density, energy=None):
        """
        Compute pressure.

        Args:
            density: Density field
            energy: Energy field (stores cs for isothermal in FARGO3D)
                   If provided, uses this as sound speed instead of self.cs
        """
        if energy is not None:
            # Use energy field as sound speed (FARGO3D convention)
            return compute_pressure_iso(density, energy)
        return compute_pressure_iso(density, self.cs)

    def sound_speed(self, density, pressure=None, energy=None):
        """
        Compute sound speed.

        Args:
            density: Density field
            pressure: Pressure field (unused for isothermal)
            energy: Energy field (stores cs for isothermal in FARGO3D)
                   If provided, returns this as sound speed
        """
        if energy is not None:
            # Energy field stores cs in FARGO3D isothermal simulations
            return energy
        if HAS_TORCH and isinstance(density, torch.Tensor):
            return self.cs * torch.ones_like(density)
        return self.cs * np.ones_like(density)


class AdiabaticEOS(EquationOfState):
    """
    Adiabatic equation of state.
    
    P = (gamma - 1) * e
    """
    
    def __init__(self, gamma: float = 1.4):
        """
        Initialize adiabatic EOS.
        
        Args:
            gamma: Adiabatic index
        """
        super().__init__()
        self.gamma = gamma
    
    def pressure(self, density, energy):
        """Compute pressure."""
        return compute_pressure_adi(energy, self.gamma)
    
    def sound_speed(self, density, pressure, energy=None):
        """Compute sound speed."""
        return compute_sound_speed(pressure, density, self.gamma, isothermal=False)


class PolytropicEOS(EquationOfState):
    """
    Polytropic equation of state.
    
    P = K * rho^gamma
    """
    
    def __init__(self, kappa: float, gamma: float = 1.4):
        """
        Initialize polytropic EOS.
        
        Args:
            kappa: Polytropic constant K
            gamma: Polytropic index
        """
        super().__init__()
        self.kappa = kappa
        self.gamma = gamma
    
    def pressure(self, density, energy=None):
        """Compute pressure."""
        return compute_pressure_poly(density, self.kappa, self.gamma)
    
    def sound_speed(self, density, pressure=None, energy=None):
        """Compute sound speed."""
        if pressure is None:
            pressure = self.pressure(density)
        return compute_sound_speed(pressure, density, self.gamma, isothermal=False)