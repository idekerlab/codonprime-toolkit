===========
CodonPrime
===========

..  |a| |b| |c|

..  .. |a| image:: https://img.shields.io/pypi/v/codonprime.svg
..          :target: https://pypi.python.org/pypi/codonprime

..  .. |b| image:: https://app.travis-ci.com/idekerlab/codonprime.svg
..          :target: https://app.travis-ci.com/idekerlab/codonprime

..  .. |c| image:: https://readthedocs.org/projects/codonprime/badge/?version=latest
..          :target: https://codonprime.readthedocs.io/en/latest/?badge=latest
..          :alt: Documentation Status

Codon Prime

.. * Documentation: https://codonprime.readthedocs.io.
* Source code: https://github.com/idekerlab/codonprime


Dependencies
------------

* `Python 3.10 <https://python.org/>__
* `requests <https://pypi.org/project/requests>`__
* `biopython <https://pypi.org/project/biopython>`__
* `pandas <https://pypi.org/project/pandas>`__
* `numpy <https://pypi.org/project/numpy>`__
* `swalign <https://pypi.org/project/swalign>`__
* `lxml <https://pypi.org/project/lxml>`__
* `pyyaml <https://pypi.org/project/pyyaml>`__
* `genet <https://pypi.org/project/genet>`__
* `viennaRNA <https://pypi.org/project/viennaRNA>`__
* `scipy <https://pypi.org/project/scipy>`__
* `prettytable <https://pypi.org/project/prettytable>`__
* `optuna <https://pypi.org/project/optuna>`__
* `tqdm <https://pypi.org/project/tqdm>`__
* `torch <https://pypi.org/project/torch>`__
* `scikit-learn <https://pypi.org/project/scikit>`__
* `matplotlib <https://pypi.org/project/matplotlib>`__

Optional
###########

* `NCBI Blast <https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/>`__

System requirements
-------------
* Linux operating system, including Windows Subsystem for Linux.
* Testing has been conducted on Ubuntu 24.04 LTS and Ubuntu 25.04

Installation
------------

.. code-block::

   git clone https://github.com/idekerlab/codonprime
   cd CodonPrime
   pip install -r requirements_dev.txt
   make install

The above should take no more than a few minutes.
After this point, you can run CodonPrime for single
amino-acid variants only, since reference sequence retrieval
will rely on real-time sequence fetching (see below).


For tabular/batch input, it is required to set up local
sequence retrieval. This requires parts of the NCBI-BLAST+
toolkit, for which you can find precompiled binaries at
the `NCBI FTP site <https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/>`_

These must be in your `$PATH` for proper execution.

Then, execute the following : 

.. code-block::
   cd data
   bash setup_data.sh
   python package_gff.py
   cd ..

The above code will download the current NCBI human genome build and annotations,
and build a matching BLAST database. It will also package relevant annotations
in a lightweight fashion for fast access. The whole process should not take more
than a few minutes.

.. note:: 
   No support for non-human reference sequences so far.

Demo
-----
For a quick use case,
.. code-block::
    codonprime-cli.py --clinvar 9

Will produce codonprime pegRNA candidates for the HFE C282Y variant.
These can be found in the `output` folder created in the
current working directory. For instructions specifying target variants,
output folder, etc. see below. Runtime is approximately 4m30s
on an 16-core Ubuntu desktop with an AMD Ryzen™ 7 3700X×16 processor.

For a larger-scale use case that **requires** local sequence retrieval,
.. code-block::
    codonprime-cli.py --tabular data/demo_braf.txt
will design variants for several amino-acid substitutions
observed cancer. Runtime is approximately 23 minutes on the same machine.

.. Run **make** command with no arguments to see other build/deploy options including creation of Docker image

    .. code-block::

       make

    Output:

    .. code-block::

   clean                remove all build, test, coverage and Python artifacts
   clean-build          remove build artifacts
   clean-pyc            remove Python file artifacts
   clean-test           remove test and coverage artifacts
   lint                 check style with flake8
   test                 run tests quickly with the default Python
   test-all             run tests on every Python version with tox
   coverage             check code coverage quickly with the default Python
   docs                 generate Sphinx HTML documentation, including API docs
   servedocs            compile the docs watching for changes
   testrelease          package and upload a TEST release
   release              package and upload a release
   dist                 builds source and wheel package
   install              install the package to the active Python's site-packages
   dockerbuild          build docker image and store in local repository
   dockerpush           push image to dockerhub

Usage
-----
usage: codonprime-cli [-h]
                      (--identifier IDENTIFIER | --tabular TABULAR | --clinvar CLINVAR | --cosmic COSMIC | --imports | --create_blastdb CREATE_BLASTDB)
                      [--output OUTPUT] [--site SITE] [--installed INSTALLED] [--nt_original NT_ORIGINAL]
                      [--nt_installed NT_INSTALLED] [--reference REFERENCE] [--blastdb BLASTDB] [--data DATA]
                      [--model_root_dir MODEL_ROOT_DIR] [--cores CORES] [--nicking]

pegRNA design and efficiency prediction

options:
  -h, --help            show this help message and exit
  --identifier IDENTIFIER, -i IDENTIFIER
                        Identifier of target gene or protein. Accepted identifiers are GeneID (integer), HUGO Gene
                        Symbol, Protein accession (e.g. NP_), RNA accession (e.g. NM_). Gene-level identifiers will be
                        mapped to MANE transcript/protein isoforms.
  --tabular TABULAR, -t TABULAR
                        File name for batch mutation input. The file must be tab-separated text, with case-insensitive
                        column headers on the first row. Column headers MUST include:
                        * site : integer amino-acid residue to be mutated 
                        * installed : single-letter amino acid symbol to be installed at the site 
                        * identifier : acceptable identifiers (see "--identifier"). Whichever form of identifier
                        is chosen, it must be consistent throughout the column.
                        Column headers MAY include:
                        * nt_original : original nucleotide sequence spanning the intended substitution 
                        * nt_installed : substituted nucleotide sequence spanning the intended substitution.
                        The above two headers must be both be included or omitted. They are used for the detection of 
                        Flex- and Strict-codon pegRNAs. The script WILL NOT validate nt_original if provided in error, 
                        in the future, it will print a warning if the columns are provided but no 'Strict' designs are 
                        detected.
                        * reference : reference for amino acid mutation in pegRNA data table

  --clinvar CLINVAR     Clinvar identifier, either long identifier (e.g. NM_000410.4(HFE):c.845G>A (p.Cys282Tyr)),
                        Variation ID, (e.g. 9), or accession (e.g. VCV000000009.137)
  --cosmic COSMIC       COSMIC accession (e.g. COSV55497419)
  --imports             do nothing (for debugging)
  --create_blastdb CREATE_BLASTDB
                        Downloads and creates blast database, requires internetand makeblastdb to be installed in
                        system
  --output OUTPUT       Directory containing output.
  --site SITE, -s SITE  integer amino-acid residue to be mutated. Ignored if --tabular is provided.
  --installed INSTALLED, -n INSTALLED
                        single-letter amino acid symbol to be installed at the site. Ignored if --tabular is provided.
  --nt_original NT_ORIGINAL
                        original nucleotide sequence spanning the intended substitution.
  --nt_installed NT_INSTALLED
                        substituted nucleotide sequence spanning the intended substitution The above two options must
                        be both be included or omitted. They are used for the detection of Flex- and Strict-codon
                        pegRNAs. The script WILL NOT validate nt_original if provided in error, in the future, it will
                        print a warning if the arguments are provided but no 'Strict' designs are detected.
  --reference REFERENCE
                        AA mutation name, intended to be human-readable. Procedurally generated if not supplied by
                        this argument.
  --blastdb BLASTDB     File path accessed by blastdbcmd, used for batch input. Providing "remote" will use remote
                        fetchers (generally slower)
  --data DATA           File path for data. It should probably have everything generated by # in CodonPrime/data bash
                        setup_data.sh && python package_gff.py
  --model_root_dir MODEL_ROOT_DIR
                        Directory where trained models in run#/ folders exist
  --cores CORES         Number of cores to use for multiprocessing. Default value uses 3 available cores. Recommend no
                        more than 3 to prevent memory issues.
  --nicking             Additionally, design nicking guides for edit (PE3) with DeepSpCas9 prediction.

Here is among the simplest possible invocations for a single variant : 

:: 
    codonprime-cli.py --identifier NM_004985 --site 12 --installed V


**Example usage**

**TODO:** Add information about example usage

.. code-block::

   codonprime-cli.py # TODO Add other needed arguments here

For developers
-------------------------------------------

.. note::

    Commands below assume ``pip install -r requirements_dev.txt`` has been run

Run tests
~~~~~~~~~~

To run unit tests:

.. code-block::

    make test

To run tests in multiple python environments defined by ``tox.ini``:

.. code-block::

    make test-all

Continuous integration / Continuous development
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A ``.travis.yml`` file is included in this
repo to easily enable continous integration / continuous development
via `Travis <https://travis-ci.com>`__

The configuration leverages `coverage <https://pypi.org/project/coverage/>`__
and `coveralls <https://coveralls.io>`__ to log
code coverage


Make documentation
~~~~~~~~~~~~~~~~~~~~

Documentation for this code is stored under ``docs/`` and can
be easily configured for display on `Read the Docs <https://readthedocs.io>`__
once the repo is linked from within `Read the Docs <https://readthedocs.io>`__
via github account

Command below requires additional packages that can be installed
with this command:

.. code-block::

    pip install -r docs/requirements.txt

Running the command below creates html documentation under
``docs/_build/html`` that is displayed to the user via
"default" browser

.. code-block::

    make docs


To deploy development versions of this package
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Below are steps to make changes to this code base, deploy, and then run
against those changes.

#. Make changes

   Modify code in this repo as desired

#. Build and deploy

.. code-block::

    # From base directory of this repo codonprime
    pip uninstall codonprime -y ; make clean dist; pip install dist/codonprime*whl



Needed files
------------

**TODO:** Add description of needed files


Via Docker
~~~~~~~~~~~~~~~~~~~~~~

**Example usage**

**TODO:** Add information about example usage


.. code-block::

   Coming soon ...

.. _Cookiecutter: https://github.com/audreyr/cookiecutter
.. _`audreyr/cookiecutter-pypackage`: https://github.com/audreyr/cookiecutter-pypackage
.. _NDEx: http://www.ndexbio.org
