from setuptools import setup, find_packages

# Read version from GA package
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from GA import __version__

setup(
    name="GA",
    version=__version__,
    description="Genetic algorithm for variable selection",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=["numpy"],
)