"""
Planetary system module for FARGO3D Python.

Translated from: psys.c, planets.c

This module handles the planetary system including planet initialization,
orbital evolution, and planet-disk interactions.
"""

import numpy as np
from typing import List, Optional, TYPE_CHECKING
from dataclasses import dataclass

if TYPE_CHECKING:
    from ..core.grid import Grid


@dataclass
class Planet:
    """Data class for a single planet."""
    name: str
    mass: float
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    accretion_rate: float = 0.0
    feel_disk: bool = True
    feel_others: bool = True


class PlanetarySystem:
    """
    Planetary system class.
    
    Translated from psys.c and structs.h (PlanetarySystem structure).
    
    This class manages a system of planets including their positions,
    velocities, and orbital evolution.
    """
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize planetary system.
        
        Args:
            config_file: Path to planet configuration file (.cfg)
        """
        self.planets: List[Planet] = []
        self.n_planets = 0
        
        # Indirect term (acceleration from disk on star)
        self.indirect_x = 0.0
        self.indirect_y = 0.0
        self.indirect_z = 0.0
        
        if config_file is not None:
            self.read_config(config_file)
    
    def read_config(self, config_file: str):
        """
        Read planet configuration from file.
        
        Translated from psys.c - InitPlanetarySystem.
        
        Args:
            config_file: Path to configuration file
        """
        with open(config_file, 'r') as f:
            for line in f:
                line = line.strip()
                
                # Skip comments and empty lines
                if not line or line.startswith('#'):
                    continue
                
                # Parse planet data
                parts = line.split()
                if len(parts) >= 8:
                    planet = Planet(
                        name=parts[0],
                        mass=float(parts[1]),
                        x=float(parts[2]),
                        y=float(parts[3]),
                        z=float(parts[4]),
                        vx=float(parts[5]),
                        vy=float(parts[6]),
                        vz=float(parts[7]),
                    )
                    self.planets.append(planet)
                    self.n_planets += 1
    
    def add_planet(
        self,
        name: str,
        mass: float,
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        vz: float,
    ):
        """
        Add a planet to the system.
        
        Args:
            name: Planet name
            mass: Planet mass
            x, y, z: Initial position
            vx, vy, vz: Initial velocity
        """
        planet = Planet(name, mass, x, y, z, vx, vy, vz)
        self.planets.append(planet)
        self.n_planets += 1
    
    def get_planet(self, index: int) -> Planet:
        """Get planet by index."""
        return self.planets[index]
    
    def get_planet_by_name(self, name: str) -> Optional[Planet]:
        """Get planet by name."""
        for planet in self.planets:
            if planet.name == name:
                return planet
        return None
    
    def solve_orbits(self, dt: float):
        """
        Solve orbital evolution using leapfrog integration.
        
        Translated from psys.c - SolveOrbits.
        
        Args:
            dt: Time step
        """
        # Compute accelerations
        ax = np.zeros(self.n_planets)
        ay = np.zeros(self.n_planets)
        az = np.zeros(self.n_planets)
        
        for i, planet in enumerate(self.planets):
            # Gravitational acceleration from star (at origin)
            r = np.sqrt(planet.x**2 + planet.y**2 + planet.z**2)
            if r > 0:
                ax[i] = -planet.x / (r**3)
                ay[i] = -planet.y / (r**3)
                az[i] = -planet.z / (r**3)
            
            # Planet-planet interactions
            if planet.feel_others:
                for j, other in enumerate(self.planets):
                    if i != j:
                        dx = other.x - planet.x
                        dy = other.y - planet.y
                        dz = other.z - planet.z
                        r = np.sqrt(dx**2 + dy**2 + dz**2)
                        if r > 0:
                            ax[i] += other.mass * dx / (r**3)
                            ay[i] += other.mass * dy / (r**3)
                            az[i] += other.mass * dz / (r**3)
            
            # Add indirect term
            ax[i] -= self.indirect_x
            ay[i] -= self.indirect_y
            az[i] -= self.indirect_z
        
        # Leapfrog integration
        for i, planet in enumerate(self.planets):
            # Kick
            planet.vx += 0.5 * dt * ax[i]
            planet.vy += 0.5 * dt * ay[i]
            planet.vz += 0.5 * dt * az[i]
            
            # Drift
            planet.x += dt * planet.vx
            planet.y += dt * planet.vy
            planet.z += dt * planet.vz
            
            # Kick
            planet.vx += 0.5 * dt * ax[i]
            planet.vy += 0.5 * dt * ay[i]
            planet.vz += 0.5 * dt * az[i]
    
    def compute_total_mass(self) -> float:
        """Compute total mass of all planets."""
        return sum(p.mass for p in self.planets)
    
    def compute_center_of_mass(self) -> tuple:
        """Compute center of mass of the system."""
        total_mass = self.compute_total_mass()
        if total_mass == 0:
            return (0.0, 0.0, 0.0)
        
        x_cm = sum(p.mass * p.x for p in self.planets) / total_mass
        y_cm = sum(p.mass * p.y for p in self.planets) / total_mass
        z_cm = sum(p.mass * p.z for p in self.planets) / total_mass
        
        return (x_cm, y_cm, z_cm)


def create_planetary_system(
    config_file: str,
) -> PlanetarySystem:
    """
    Create a planetary system from a configuration file.
    
    Args:
        config_file: Path to configuration file
    
    Returns:
        PlanetarySystem object
    """
    return PlanetarySystem(config_file)