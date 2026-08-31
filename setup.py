import os
from setuptools import setup, find_packages

# Read the contents of your README file for the long description
# This will be displayed on the PyPI project page
here = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(
    # The name of your package (what people 'pip install')
    name="ML Project",
    
    version="0.1.0",

    description="ML Project",
    
    url="https://github.com/Nikhil-Sahu106/ML-Project",
    
    author="Nikhil Sahu",
    author_email="sahunikhil106@gmail.com",



    # Keywords that describe your project
    keywords="sample setuptools development packaging",

    # Automatically find packages in your project folder
    # (Looks for directories containing an __init__.py file)
    packages=find_packages(exclude=["tests", "tests.*"]),

    # Specify the minimum Python version required
    python_requires=">=3.8",

    # Runtime dependencies that will be installed automatically via pip
    install_requires=[
        "requests>=2.28.0",
        "numpy>=1.22.0",
    ],

    # Optional extra dependencies (e.g. for development or testing)
    # Installed via: pip install my_sample_package[dev]
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=22.0",
        ],
    },

    # If your package includes non-python files (like data files or configs)
    include_package_data=True,

    # Automatically create command-line scripts pointing to your package functions
    entry_points={
        "console_scripts": [
            "sample-cli=my_sample_package.cli:main",
        ],
    },
)
