===========
CodonPrime
===========


|a| |b| |c|

.. |a| image:: https://img.shields.io/pypi/v/codonprime.svg
        :target: https://pypi.python.org/pypi/codonprime

.. |b| image:: https://app.travis-ci.com/idekerlab/codonprime.svg
        :target: https://app.travis-ci.com/idekerlab/codonprime

.. |c| image:: https://readthedocs.org/projects/codonprime/badge/?version=latest
        :target: https://codonprime.readthedocs.io/en/latest/?badge=latest
        :alt: Documentation Status




Codon Prime


* Free software: Apache Software License 2.0
* Documentation: https://codonprime.readthedocs.io.
* Source code: https://github.com/idekerlab/codonprime



Dependencies
------------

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
* `NCBI Blast <https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/>`__

Compatibility
-------------

* Python 3.10

Installation
------------

.. code-block::

   git clone https://github.com/idekerlab/codonprime
   cd CodonPrime
   pip install -r requirements_dev.txt
   make install

After this point, you can run CodonPrime in `remote` mode, which will fetch
relevant sequence data from NCBI. It is **highly** recommended that you run
the following : 

.. code-block::
   cd data
   bash setup_data.sh
   python package_gff.py
   cd ..

The above code will download the current NCBI human genome build and annotations,
and build a matching BLAST database. It will also package relevant annotations
in a lightweight fashion for fast access. The whole process should not take more
than a few minutes. After successful completion
Should you wish, you can remove ``GRCh38_latest_genomic.fna.gz`` and ``GRCh38_latest_genomic.gff.gz`` without consequence.

If you opt **not** to do so, any commands will require remote retrieval from NCBI,
and tabular input will not function (although it is planned).

.. note:: 
   No support for non-human organisms so far.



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

For information invoke :code:`codonprime-cli.py -h`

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
