"""Setup script for TmpAi Tokenizer."""

from setuptools import setup, find_packages
import os

# Read requirements
def read_requirements():
    reqs = []
    req_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    if os.path.exists(req_path):
        with open(req_path, 'r') as f:
            reqs = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return reqs

# Read long description
def read_long_description():
    readme_path = os.path.join(os.path.dirname(__file__), 'docs', 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

setup(
    name='tmpai-tokenizer',
    version='1.0.0',
    description='Tokenizer for LLM TmpAi series',
    long_description=read_long_description(),
    long_description_content_type='text/markdown',
    author='TmpAi Development Team',
    author_email='dev@tmpai.example.com',
    url='https://github.com/tmpai/tokenizer',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    python_requires='>=3.8',
    install_requires=read_requirements(),
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=4.0.0',
            'black>=23.0.0',
            'flake8>=6.0.0',
            'mypy>=1.0.0',
        ],
        'pytorch': ['torch>=2.0.0'],
        'tensorflow': ['tensorflow>=2.12.0'],
        'all': ['torch>=2.0.0', 'tensorflow>=2.12.0'],
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    keywords='nlp tokenizer llm tmpai bpe wordpiece',
    entry_points={
        'console_scripts': [
            'tmpai-tokenize=tmpai_tokenizer.cli:main',
        ],
    },
)
