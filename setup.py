"""Setup script for BilingualEmbeddings package."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / 'README.md'
if readme_path.exists():
    with open(readme_path, 'r', encoding='utf-8') as f:
        long_description = f.read()
else:
    long_description = 'BilingualEmbeddings - A framework for creating bilingual embeddings'

# Core dependencies
install_requires = [
    'numpy>=1.21.0',
    'scipy>=1.7.0',
    'gensim>=4.0.0',
    'matplotlib>=3.4.0',
    'scikit-learn>=1.0.0',
    'pyyaml>=6.0',
    'langid>=1.1.6',  # Core language identification
]

# Optional dependencies
extras_require = {
    'transformers': [
        'transformers>=4.20.0',
        'torch>=1.10.0',
        'sentencepiece>=0.1.96',
    ],
    'nlp': [
        'nltk>=3.6.0',
        'spacy>=3.0.0',
    ],
    'langid': [
        'langid>=1.1.6',
        'glotlid>=1.0.0',
        'fasttext>=0.9.2',
        'lingua-language-detector>=1.3.0',
    ],
    'corpus-repair': [
        'sentence-transformers>=2.2.0',
        'laserembeddings>=1.1.2',
    ],
    'visualization': [
        'seaborn>=0.11.0',
        'umap-learn>=0.5.0',
    ],
    'java': [
        'jpype1>=1.3.0',
    ],
    'django': [
        'djangorestframework>=3.13.0',
        'django>=3.2.0',
    ],
    'data': [
        'pandas>=1.3.0',
        'h5py>=3.6.0',
    ],
    'dev': [
        'pytest>=7.0.0',
        'pytest-cov>=3.0.0',
        'black>=22.0.0',
        'flake8>=4.0.0',
        'mypy>=0.950',
    ],
    'docs': [
        'sphinx>=4.5.0',
        'sphinx-rtd-theme>=1.0.0',
    ],
}

# All optional dependencies
extras_require['all'] = [
    dep for deps in extras_require.values() for dep in deps
]

setup(
    name='bilingual-embeddings',
    version='0.1.0',
    author='Bhaashik Project',
    author_email='',
    description='A framework for creating bilingual embeddings for less-resourced languages',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/bhaashik/BilingualEmbeddings',
    packages=find_packages(exclude=['tests', 'examples', 'docs']),
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Text Processing :: Linguistic',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
    python_requires='>=3.7',
    install_requires=install_requires,
    extras_require=extras_require,
    entry_points={
        'console_scripts': [
            'bilingual-embeddings=bilingual_embeddings.cli:main',
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
