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
* `Levenshtein <https://pypi.org/project/Levenshtein>`__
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

After this point, you can run CodonPrime in ``remote`` mode, which will fetch
relevant sequence data from NCBI. However, it is **highly** recommended that you run
the following to setup local sequence retrieval: 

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

Basic usage is : 

.. code-block::

    codonprime-cli [-h] {command} [options]

Where ``command`` is one of ``direct``, ``maf``, ``tabular``, ``clinvar``, ``cosmic``, and ``imports``.
The ``imports`` command is for utility/debugging purposes only.

+---------------+---------------------------+--------------------+
| Command       | Modes                     | Number of variants |
+===============+===========================+====================+
| direct        | Either (by ``--blastdb``) | 1                  |
+---------------+---------------------------+--------------------+
| maf           | Local                     | many               |
+---------------+---------------------------+--------------------+
| tabular       | Local                     | many               |
+---------------+---------------------------+--------------------+
| clinvar       | Remote                    | 1                  |
+---------------+---------------------------+--------------------+
| cosmic        | Remote                    | 1                  |
+---------------+---------------------------+--------------------+

Most options are common to all commands, and will be covered later.

Direct
~~~~~~

.. code-block::

    codonprime-cli direct [options]

Specify by target gene, transcript or protein, plus protein mutation site and installed amino acid.
This command has the following unique arguments:

--identifier IDENTIFIER, -i IDENTIFIER
                    Identifier of target gene or protein. Accepted
                    identifiers are GeneID (integer), HUGO Gene Symbol,
                    Protein accession (e.g. NP\_), RNA accession (e.g.
                    NM\_). Gene-level identifiers will be mapped to MANE
                    transcript/protein isoforms.
--site SITE, -s SITE  integer amino-acid residue to be mutated.
--installed INSTALLED, -n INSTALLED
                    single-letter amino acid symbol to be installed at the
                    site.
--nt_original NT_ORIGINAL
                    original nucleotide sequence spanning the intended
                    substitution.
--nt_installed NT_INSTALLED
                    substituted nucleotide sequence spanning the intended
                    substitution The above two options must be both be
                    included or omitted. They are used for the detection
                    of Flex- and Strict-codon pegRNAs. The script WILL NOT
                    validate nt_original if provided in error, in the
                    future, it will print a warning if the arguments are
                    provided but no 'Strict' designs are detected.
--reference REFERENCE
                    AA mutation name, intended to be human-readable.
                    Procedurally generated if not supplied by this
                    argument.

MAF
~~~

.. code-block::

    codonprime-cli maf maf_file_name [options]


maf_file_name  MAF file name for batch mutation input. MAF file format is 
    specified at the following URL: https://docs.gdc.cancer.gov/Data/File_Formats/MAF_Format/.
    If you are generating only amino-acid variants found in tumors and/or patients, this 
    input format is almost certainly the most straightforward to use. NB that not 
    all platforms hosting MAF files use all these columns, and some include their 
    own. The columns required here are 'Hugo_Symbol', 'Transcript_ID', 
    'Reference_Allele', 'Tumor_Seq_Allele1', 'Tumor_Seq_Allele2', and 'HGVSp', 
    which should be present for almost any genuine MAF output. This command 
    supports the use of Ensembl transcript identifiers.

This mode has the following unique options: 

 --use_xscript_for_reference
    When creating short names for amino-acid variant references, 
    use the Transcript_ID (e.g. NM_1234567) rather than the Hugo_Symbol. Relevant in
    cases where non-reference transcript isoforms are used.


Tabular
~~~~~~~

.. code-block::

    codonprime-cli tabular table_file_name [options]

table_file_name      File name for tabular mutation input.
    The file must be tab-separated text, with case-insensitive column headers on the first row.

Column headers MUST include:
- site : integer amino-acid residue to be mutated 
- installed : single-letter amino acid symbol to be installed at the
site. * = terminator 
-identifier : acceptable identifiers (see "--identifier" in the "Direct" section.).
Whichever form of identifier is chosen, it must be consistent throughout the column.

Column headers MAY include:
- reference : reference string for amino acid mutation in pegRNA data table (for user convencence).
- nt_original : original nucleotide sequence spanning the intended substitution.
- nt_installed : substituted nucleotide sequence spanning the intended substitution.
The above two headers must be both be included or omitted. They are used for the detection of
Flex- and Strict-codon pegRNAs. The script WILL NOT validate nt_original if provided in error, in the
future, it will print a warning if the columns are provided but no 'Strict' designs are detected. 

ClinVar
~~~~~~~

.. code-block::

    codonprime-cli clinvar clinvar_identifier [options]

clinvar_identifer
    Clinvar identifier, either long identifier (e.g. NM_000410.4(HFE):c.845G>A (p.Cys282Tyr)),
    Variation ID, (e.g. 9), or accession (e.g. VCV000000009.137)


COSMIC
~~~~~~

.. code-block::

    codonprime-cli cosmic cosmic_accession [options]

cosmic_accession
        COSMIC accession (e.g. COSV55497419)


Common options
~~~~~~~~~~~~~~

-h, --help            show help message and exit
--blastdb BLASTDB     File path accessed by blastdbcmd, used for batch
                      input. Providing "remote" will use remote fetchers
                      (generally slower). Some options may require or disallow
                      the use of ``remote``. The default is the `data` directory.

--output OUTPUT       Directory containing output; default ``./output``
 
--nicking           Additionally, design nicking guides for edit (PE3)
                    with DeepSpCas9 prediction. This is barely supported,
                    and not advised.

--processes PROCESSES, --proc PROCESSES
                    Number of simultaneous processes to run. Default value
                    is machine core count-1.

--n_summary N_SUMMARY
                    Number of guides to be included in the summary file
                    for each amino-acid variant (default 10).
                    If 0, all guides will be included.i
                    If negative, summary file will not be generated.

--pre_triage_level PRE_TRIAGE_LEVEL
                    To save computation time, candidate pegRNA designs
                    that are highly unlikely to score well are triaged
                    before evaluation by the transformer model. Higher
                    values will discard more guides. At the default value,
                    discarded guides have a 2.5% chance of showing an
                    actual editing efficiency greater than 5%. Lower
                    values of this parameter will result in longer
                    computation times. Negative values *but not 0* of the parameter
                    will remove this pre-triage step entirely, but
                    whatever time savings result from removing the step
                    is almost certainly going to be offset by the
                    increased number of predicted efficiencies.

Advanced
^^^^^^^^

These arguments change parameters that are likely best left alone by the
typical user. Exceptions include users working with non-human organisms or
who wish to use alternative models for pegRNA efficiency prediction.

--data DATA           File path for data. It should probably have everything
                    generated by ``cd data && bash setup_data.sh && python package_gff.py``
--chunksize CHUNKSIZE
                    Frame chunking size ( by # of contexts). For
                    debugging/optimization purposes.
--model_root_dir MODEL_ROOT_DIR
                    Directory where trained models in run#/ folders exist.
--debug             Set debug mode for logging.
--prevent_secret_parallelism
                    For degugging purposes, prevent builtin paralellism
                    from underlying modules such as numpy and pytorch.

