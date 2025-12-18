from setuptools import setup, find_packages

setup(
    name="GA",
    version="0.0.1",
    description="Genetic algorithm for variable selection",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=["numpy"],
)