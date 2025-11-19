import json
import argparse
import sys
import pypegpermuter as ppp

ap=argparse.ArgumentParser(
        prog='CodonPrime',
        description='pegRNA design and efficiency prediction',
        eplilog='https://github.com/idekerlab/CodonPrime')

mutex_grp=ap.add_mutually_exclusive_group(required=True)
mutex_grp.add_argument('--identifier','-i',
                       action='store',
                       help="""Identifier of target gene or protein. 
                            Accepted identifiers are GeneID (integer), 
                            HUGO Gene Symbol, Protein accession (e.g. NP_), 
                            RNA accession (e.g. NM_). Gene-level identifiers
                            will be mapped to MANE transcript/protein isoforms.
                       """,
                       )
mutex_grp.add_argument('--tabular','-t',
                       action='store',
                       help="""File name for batch mutation input.
                            The file must be tab-separated text, with case-insensitive column headers on the first row.
                            Column headers MUST include:
                            - site  : integer amino-acid residue to be mutated
                            - installed  : single-letter amino acid symbol to be installed at the site
                            - identifier : acceptable identifiers (see "--identifier"). Whichever form
                                           of identifier is chosen, it must be consistent throughout the column.
                            Column headers MAY include:
                            - nt_original : original nucleotide sequence spanning the intended substitution
                            - nt_installed : substituted nucleotide sequence spanning the intended substitution
                                The above two headers must be both be included or omitted. They are used for the detection of
                                Flex- and Strict-codon pegRNAs. The script WILL NOT validate nt_original if provided in error,
                                in the future, it will print a warning if the columns are provided but no 'Strict' designs are detected.

                            - name : reference name for pegRNA
                            """
                       )
mutex_grp.add_argument('--clinvar',
                       action='store',
                       help="Clinvar identifier, either long identifier (e.g. NM_000410.4(HFE):c.845G>A (p.Cys282Tyr)),
                       Variation ID, (e.g. 9), or accession (e.g. VCV000000009.137)"
                       )

mutex_grp.add_argument('--cosmic',
                       action='store',
                       help="COSMIC accession (e.g. COSV55497419)")

mutex_grp.add_argument('--imports',
                       action='store_true',
                       help="do nothing (for debugging)")


ap.add_argument('--site','-s',
                action='store',
                type=int,
                help="integer amino-acid residue to be mutated. Ignored if --tabular is provided.")

ap.add_argument('--installed','-n',
                action='store',
                help="single-letter amino acid symbol to be installed at the site. Ignored if --tabular is provided.")

ap.add_argument('--nt_original'
                action='store',
                help="original nucleotide sequence spanning the intended substitution.")

ap.add_argument('--nt_original'
                action='store',
                help="""substituted nucleotide sequence spanning the intended substitution
                    The above two options must be both be included or omitted. They are used for the detection of
                    Flex- and Strict-codon pegRNAs. The script WILL NOT validate nt_original if provided in error,
                    in the future, it will print a warning if the arguments are provided but no 'Strict' designs are detected."""
                )

ap.add_argument('--name',
                action='store',
                type=str,
                required=False,
                help="PegRNA name, intended to be human-readable. Procedurally generated if not supplied by this argument.")

ap.add_argument('--blastdb',
                action='store',
                default='../../data/blastdb/hg38'
                help='File path accessed by blastdbcmd, used for batch input.')

if __name__ == '__main__' : 

    parsed=ap.parse_args()
    ns=vars(parsed)

    if not ns.get('imports') : 
        if ns.get('identifier') :
            site=ns.get('site')
            dest=ns.get('dest')
            identifier=ns.get('identifier')
            if not ppp.validate_site(site) : 
                raise ValueError('Site must be interpretable as a positive integer (given : {})'.format(site))
            if not ppp.validate_dest(dest) : 
                raise ValueError('Destination AA must be a single-letter amino acid code or asterisk (given : {})'.format(dest))

            if ns.get('blastdb') == 'remote' :
                contexts=ppp.get_single_remote(identifier,site,dest,name=ns.get('name','_'.join([identifier,str(site),str(dest)))
            else : 
                contexts=ppp.get_single_local(identifier,site,dest,name=ns.get('name','_'.join([identifier,str(site),str(dest))))

        elif ns.get('cosmic') : 
            cosmic=ns.get('cosmic')
            contexts=ppp.get_from_cosmic(cosmic)

        elif ns.get('clinvar') : 
            clinvar=ns.get('clinvar')
            contexts=ppp.get_from_clinvar(clinvar)

        elif ns.get('tabular') : 
            tabular_fp=ns.get('tabular')
            contexts=ppp.get_multiple_local(tabular_fp,blastdb_path=ns.blastdb)
        else :
            raise ValueError('How did this even happen?')

