===========
CodonPrime
===========

CodonPrime

* Documentation: https://codonprime.readthedocs.io.
* Source code: https://github.com/idekerlab/codonprime


Dependencies
------------

* `Python 3.10 <https://python.org/>`__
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
^^^^^^^^

* `NCBI Blast <https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/LATEST/>`__

System requirements
-------------------
* Linux operating system, including Windows Subsystem for Linux.
* Testing has been conducted on Ubuntu 24.04 LTS and Ubuntu 25.04

Installation
------------

.. code::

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

These must be in your ``$PATH`` for proper execution.

Then, execute the following : 

.. code::

   cd data
   bash setup_data.sh
   python package_gff.py
   cd ..

The above code will download the current NCBI human genome build and annotations,
and build a matching BLAST database. It will also package relevant annotations
in a lightweight fashion for fast access. The whole process should not take more
than a few minutes.

Demo
-----
For a quick use case,

.. code::

    codonprime-cli.py --clinvar 9

Will produce codonprime pegRNA candidates, and their
corresponding predicted scores, for the HFE C282Y variant.
These can be found in the `output` folder created in the
current working directory. For instructions specifying target variants,
output folder, etc. see below. Runtime is approximately 4m30s
on an 16-core Ubuntu desktop with an AMD Ryzen™ 7 3700X×16 processor.

For a larger-scale use case that **requires** local sequence retrieval,

.. code::

    codonprime-cli.py --tabular data/demo_braf.txt

will design variants for several amino-acid substitutions
observed cancer. Runtime is approximately 23 minutes on the same machine;
output is as described above.

Notes
^^^^^
#. Areas of ongoing work :

   #. Logging and output messages are being streamlined.
   #. Performance enhancements
   #. Summarized files of pegRNAs (e.g. $n$ per variant)

#. This code is NOT designed to reproduce construction of the
   first pegRNA library reported in Zhao et al. In the first instance,
   it uses the transformer model introduced in this paper and not
   available to the authors at the time. In the second, late-arising
   issues with a small minority of pegRNA designs have been corrected
   in this code base.

Usage
-----

.. code::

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
