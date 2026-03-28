"""
FARGO3D Python - A Python translation of FARGO3D hydrodynamics simulation code.

FARGO3D is a hydrodynamics code for astrophysical simulations, particularly
protoplanetary disks. It implements the FARGO algorithm (Fast Advection in
Rotating Gaseous Objects) for efficient advection in rotating frames.
"""

from setuptools import setup, find_packages

setup(
    name="fargo3d-py",
    version="0.1.0",
    description="Python translation of FARGO3D hydrodynamics simulation code",
    author="FARGO3D Python Translation Project",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.20.0",
        "numba>=0.50.0",
        "scipy>=1.7.0",
        "h5py>=3.0.0",
        "matplotlib>=3.0.0",
    ],
    extras_require={
        "gpu": ["torch>=1.9.0"],
        "mpi": ["mpi4py>=3.0.0"],
    },
    python_requires=">=3.8",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Astronomy",
    ],
)