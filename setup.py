"""
BilingualEmbeddings - A framework for creating bilingual embeddings.

Setup configuration for installing the package.
"""

from setuptools import setup, find_packages
import os

# Read the README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="bilingual-embeddings",
    version="0.1.0",
    author="Bhaashik Team",
    author_email="",
    description="A framework for creating bilingual embeddings for relatively less resource languages",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/bhaashik/BilingualEmbeddings",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=0.990",
        ],
    },
    entry_points={
        "console_scripts": [
            "bilingual-embeddings=bilingual_embeddings.cli:main",
        ],
    },
    include_package_data=True,
    keywords="nlp embeddings bilingual word-embeddings cross-lingual translation",
)
