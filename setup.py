#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""The setup script."""
import os
import re
from setuptools import setup, find_packages


with open(os.path.join('codonprime', '__init__.py')) as ver_file:
    for line in ver_file:
        line = line.rstrip()
        if line.startswith('__version__'):
            version = re.sub("'", "", line[line.index("'"):])
        elif line.startswith('__description__'):
            desc = re.sub("'", "", line[line.index("'"):])
        elif line.startswith('__repo_url__'):
            repo_url = re.sub("'", "", line[line.index("'"):])
        elif line.startswith('__author__'):
            author = re.sub("'", "", line[line.index("'"):])
        elif line.startswith('__email__'):
            email = re.sub("'", "", line[line.index("'"):])

with open('README.rst') as readme_file:
    readme = readme_file.read()

with open('HISTORY.rst') as history_file:
    history = history_file.read()

# packages we need here, ideally without version
requirements = ['requests',
                'biopython',
                'pandas',
                'numpy',
                'swalign',
                'lxml',
                'pyyaml',
                'pyarrow',
                'genet',
                'viennaRNA',
                'scipy',
                'prettytable',
                'optuna',
                'tqdm',
                'torch',
                'scikit-learn',
                'matplotlib',
                'Levenshtein',
                'spliceai'
]

setup_requirements = [ ] # not used

setup(
    author=author,
    author_email=email,
    classifiers=[
        'Development Status :: 2 - Pre-Alpha',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: Apache Software License',
        'Natural Language :: English',
        #'Programming Language :: Python :: 3.8',
        #'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        #'Programming Language :: Python :: 3.11'
    ],
    description=desc,
    install_requires=requirements,
    license="Apache Software License 2.0",
    long_description=readme + '\n\n' + history,
    long_description_content_type='text/x-rst',
    include_package_data=True,
    keywords='codonprime',
    name='codonprime',
    packages=find_packages(include=['codonprime']),
    package_dir={'codonprime': 'codonprime'},
    scripts=[ 'codonprime/codonprime-cli.py'], # where is the command-line script ?
    setup_requires=setup_requirements,

    url=repo_url,
    version=version,
    zip_safe=False)
