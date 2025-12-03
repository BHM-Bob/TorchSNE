from setuptools import setup, find_packages

setup(
    name='torchsne',
    version='0.1.0',
    description='A PyTorch implementation of t-SNE',
    author='',
    author_email='',
    packages=find_packages(),
    install_requires=[
        'torch>=1.0.0',
        'numpy>=1.18.0',
    ],
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.6',
)