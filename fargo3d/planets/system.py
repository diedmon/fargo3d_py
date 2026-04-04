"""
Planetary system module for FARGO3D Python.

Translated from: psys.c, planets.c

This module handles the planetary system including planet initialization,
orbital evolution, and planet-disk interactions.
"""

import numpy as np
from typing import List, Optional, TYPE_CHECKING, Dict, Any, Union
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
    fx_inner: float = 0.0
    fy_inner: float = 0.0
    fz_inner: float = 0.0
    fx_ex_inner: float = 0.0
    fy_ex_inner: float = 0.0
    fz_ex_inner: float = 0.0
    fx_outer: float = 0.0
    fy_outer: float = 0.0
    fz_outer: float = 0.0
    fx_ex_outer: float = 0.0
    fy_ex_outer: float = 0.0
    fz_ex_outer: float = 0.0


@dataclass
class OrbitalElements:
    """Orbital elements written by FARGO3D's FindOrbitalElements()."""
    e: float
    a: float
    M: float
    ta: float
    per: float
    i: float
    an: float
    perihelion_phi: float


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
        self.x_axis_rotation_angle = 0.0
        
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
                if len(parts) >= 6:
                    feel_disk = parts[4].lower().startswith(('y', 't'))
                    feel_others = parts[5].lower().startswith(('y', 't'))
                    self.add_planet_from_orbit(
                        name=parts[0],
                        distance=float(parts[1]),
                        mass=float(parts[2]),
                        accretion_rate=float(parts[3]),
                        feel_disk=feel_disk,
                        feel_others=feel_others,
                    )
    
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

    def add_planet_from_orbit(
        self,
        name: str,
        distance: float,
        mass: float,
        accretion_rate: float = 0.0,
        feel_disk: bool = True,
        feel_others: bool = True,
        eccentricity: float = 0.0,
        inclination: float = 0.0,
        gravitational_constant: float = 1.0,
        star_mass: float = 1.0,
    ):
        """
        Initialize a planet from the same orbital convention as FARGO3D's
        InitPlanetarySystem(): apoastron on the +x axis.
        """
        distance = float(distance)
        mass = float(mass)
        eccentricity = float(eccentricity)
        inclination = float(inclination)

        x = distance * (1.0 + eccentricity)
        y = 0.0
        z = 0.0

        vy = np.sqrt(gravitational_constant * (star_mass + mass) / distance)
        vy *= np.sqrt((1.0 - eccentricity) / (1.0 + eccentricity))
        vy *= np.cos(inclination)
        vx = -0.0 * vy
        cos_inc = np.cos(inclination)
        vz = 0.0 if abs(cos_inc) < 1.0e-14 else vy * np.sin(inclination) / cos_inc

        planet = Planet(
            name=name,
            mass=mass,
            x=x,
            y=y,
            z=z,
            vx=vx,
            vy=vy,
            vz=vz,
            accretion_rate=accretion_rate,
            feel_disk=feel_disk,
            feel_others=feel_others,
        )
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

    def rotate(self, angle: float):
        """Rotate positions and velocities by the frame angle, like RotatePsys()."""
        sint = np.sin(angle)
        cost = np.cos(angle)
        self.x_axis_rotation_angle = (self.x_axis_rotation_angle + angle) % (2.0 * np.pi)
        for planet in self.planets:
            xt = planet.x
            yt = planet.y
            planet.x = xt * cost + yt * sint
            planet.y = -xt * sint + yt * cost

            vxt = planet.vx
            vyt = planet.vy
            planet.vx = vxt * cost + vyt * sint
            planet.vy = -vxt * sint + vyt * cost

    def advance_rk5(
        self,
        dt: float,
        gravitational_constant: float = 1.0,
        star_mass: float = 1.0,
        indirect_term: bool = False,
    ):
        """
        Advance the planetary system with the RK5 scheme from runge_kutta.c.
        """
        n = self.n_planets
        if n == 0:
            return

        q0 = np.zeros(6 * n, dtype=np.float64)
        q1 = np.zeros_like(q0)
        masses = np.zeros(n, dtype=np.float64)
        feelothers = np.zeros(n, dtype=bool)

        for i, planet in enumerate(self.planets):
            q0[i] = planet.x
            q0[i + n] = planet.y
            q0[i + 2 * n] = planet.z
            q0[i + 3 * n] = planet.vx
            q0[i + 4 * n] = planet.vy
            q0[i + 5 * n] = planet.vz
            masses[i] = planet.mass
            feelothers[i] = planet.feel_others

        def deriv_motion(q_init: np.ndarray) -> np.ndarray:
            x = q_init[:n]
            y = q_init[n:2 * n]
            z = q_init[2 * n:3 * n]
            vx = q_init[3 * n:4 * n]
            vy = q_init[4 * n:5 * n]
            vz = q_init[5 * n:6 * n]

            deriv = np.zeros_like(q_init)
            deriv[:n] = vx
            deriv[n:2 * n] = vy
            deriv[2 * n:3 * n] = vz

            dist = np.sqrt(x * x + y * y + z * z)
            dist3 = np.where(dist > 0.0, dist * dist * dist, np.inf)
            deriv[3 * n:4 * n] = -gravitational_constant * star_mass * x / dist3
            deriv[4 * n:5 * n] = -gravitational_constant * star_mass * y / dist3
            deriv[5 * n:6 * n] = -gravitational_constant * star_mass * z / dist3

            if indirect_term:
                for i in range(n):
                    for j in range(n):
                        coef = gravitational_constant * masses[j] / dist3[j]
                        deriv[i + 3 * n] -= coef * x[j]
                        deriv[i + 4 * n] -= coef * y[j]
                        deriv[i + 5 * n] -= coef * z[j]

            for i in range(n):
                if not feelothers[i]:
                    continue
                for j in range(n):
                    if i == j:
                        continue
                    dx = x[j] - x[i]
                    dy = y[j] - y[i]
                    dz = z[j] - z[i]
                    d = np.sqrt(dx * dx + dy * dy + dz * dz)
                    if d <= 0.0:
                        continue
                    coef = gravitational_constant * masses[j] / (d * d * d)
                    deriv[i + 3 * n] += coef * dx
                    deriv[i + 4 * n] += coef * dy
                    deriv[i + 5 * n] += coef * dz

            return deriv * dt

        def translate(qold, c1, c2, c3, c4, c5, k1, k2, k3, k4, k5):
            return qold + c1 * k1 + c2 * k2 + c3 * k3 + c4 * k4 + c5 * k5

        k1 = deriv_motion(q0)
        q1 = translate(q0, 0.2, 0.0, 0.0, 0.0, 0.0, k1, 0.0, 0.0, 0.0, 0.0)
        k2 = deriv_motion(q1)
        q1 = translate(q0, 0.075, 0.225, 0.0, 0.0, 0.0, k1, k2, 0.0, 0.0, 0.0)
        k3 = deriv_motion(q1)
        q1 = translate(q0, 0.3, -0.9, 1.2, 0.0, 0.0, k1, k2, k3, 0.0, 0.0)
        k4 = deriv_motion(q1)
        q1 = translate(q0, -11.0 / 54.0, 2.5, -70.0 / 27.0, 35.0 / 27.0, 0.0, k1, k2, k3, k4, 0.0)
        k5 = deriv_motion(q1)
        q1 = translate(
            q0,
            1631.0 / 55296.0,
            175.0 / 512.0,
            575.0 / 13824.0,
            44275.0 / 110592.0,
            253.0 / 4096.0,
            k1,
            k2,
            k3,
            k4,
            k5,
        )
        k6 = deriv_motion(q1)

        q1 = (
            q0
            + 37.0 / 378.0 * k1
            + 250.0 / 621.0 * k3
            + 125.0 / 594.0 * k4
            + 512.0 / 1771.0 * k6
        )

        for i, planet in enumerate(self.planets):
            planet.x = q1[i]
            planet.y = q1[i + n]
            planet.z = q1[i + 2 * n]
            planet.vx = q1[i + 3 * n]
            planet.vy = q1[i + 4 * n]
            planet.vz = q1[i + 5 * n]
    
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

    @staticmethod
    def state_vector_to_orbital_elements(
        x: float,
        y: float,
        z: float,
        vx: float,
        vy: float,
        vz: float,
        central_mass: float,
        gravitational_constant: float = 1.0,
    ) -> OrbitalElements:
        """
        Translate FARGO3D's SV2OE() from planets.c.
        """
        d = float(np.sqrt(x * x + y * y + z * z))

        hx = y * vz - z * vy
        hy = z * vx - x * vz
        hz = x * vy - y * vx
        hhor = float(np.sqrt(hx * hx + hy * hy))

        h2 = hx * hx + hy * hy + hz * hz
        h = float(np.sqrt(h2))
        inc = float(np.arcsin(hhor / h)) if h > 0.0 else 0.0

        gm = gravitational_constant * central_mass
        ax = vy * hz - vz * hy - gm * x / d
        ay = vz * hx - vx * hz - gm * y / d
        az = vx * hy - vy * hx - gm * z / d

        avec2 = ax * ax + ay * ay + az * az
        e = float(np.sqrt(avec2) / gm) if gm > 0.0 else 0.0

        denom = gm * (1.0 - e * e)
        a = float(h2 / denom) if abs(denom) > 0.0 else np.inf

        if e != 0.0:
            arg_e = (1.0 - d / a) / e
            arg_e = max(-1.0, min(1.0, arg_e))
            E = float(np.arccos(arg_e))
        else:
            E = 0.0
        if x * vx + y * vy + z * vz < 0.0:
            E = -E
        if np.isnan(E):
            E = 0.0 if d < a else float(np.pi)

        M = float(E - e * np.sin(E))

        if e > 1.0e-14:
            arg_v = (a * (1.0 - e * e) / d - 1.0) / e
            arg_v = max(-1.0, min(1.0, arg_v))
            ta = float(np.arccos(arg_v))
        else:
            ta = 0.0
        if E < 0.0:
            ta = -ta

        if abs(inc) > 1.0e-5:
            an = float(np.arctan2(hy, hx) + 0.5 * np.pi)
            if an > 2.0 * np.pi:
                an -= 2.0 * np.pi
        else:
            an = 0.0

        if avec2 > 0.0:
            arg_per = (ax * np.cos(an) + ay * np.sin(an)) / np.sqrt(avec2)
            arg_per = max(-1.0, min(1.0, float(arg_per)))
            per = float(np.arccos(arg_per))
            test = (
                -hz * np.sin(an) * ax
                + hz * np.cos(an) * ay
                + (hx * np.sin(an) - hy * np.cos(an)) * az
            )
            if test < 0.0:
                per = float(2.0 * np.pi - per)
        else:
            per = 0.0

        if ax * ax + ay * ay > 0.0:
            perihelion_phi = float(np.arctan2(ay, ax))
        else:
            perihelion_phi = float(np.arctan2(y, x))

        return OrbitalElements(
            e=e,
            a=a,
            M=M,
            ta=ta,
            per=per,
            i=inc,
            an=an,
            perihelion_phi=perihelion_phi,
        )

    def get_orbital_elements(
        self,
        index: int,
        star_mass: float = 1.0,
        gravitational_constant: float = 1.0,
    ) -> OrbitalElements:
        """Get the FARGO3D-style orbital elements for one planet."""
        planet = self.planets[index]
        return self.state_vector_to_orbital_elements(
            planet.x,
            planet.y,
            planet.z,
            planet.vx,
            planet.vy,
            planet.vz,
            central_mass=star_mass + planet.mass,
            gravitational_constant=gravitational_constant,
        )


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


def create_planetary_system_from_config(
    config: Union[Dict[str, Any], List[Dict[str, Any]]],
    gravitational_constant: float = 1.0,
    star_mass: float = 1.0,
    eccentricity: float = 0.0,
    inclination: float = 0.0,
) -> PlanetarySystem:
    """Create a planetary system from the in-memory config used by the examples."""
    system = PlanetarySystem()
    configs = config if isinstance(config, list) else [config]
    for planet_config in configs:
        system.add_planet_from_orbit(
            name=planet_config.get("name", "planet"),
            distance=planet_config.get("distance", 1.0),
            mass=planet_config.get("mass", 0.0),
            accretion_rate=planet_config.get("accretion", 0.0),
            feel_disk=planet_config.get("feels_disk", True),
            feel_others=planet_config.get("feels_others", True),
            eccentricity=eccentricity,
            inclination=inclination,
            gravitational_constant=gravitational_constant,
            star_mass=star_mass,
        )
    return system
