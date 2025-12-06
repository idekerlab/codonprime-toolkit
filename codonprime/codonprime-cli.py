#!/usr/bin/env python

import argparse
import os
import sys
from codonprime import pypegpermuter as ppp
__spec__=None # IPython compatibility

ap=argparse.ArgumentParser(
        prog='codonprime-cli',
        description="""codon-optimized pegRNA design and efficiency prediction for amino-acid substitutions

CodonPrime can be run to take inputs of several varieties.\n
Run codonprime-cli.py [command] --help to see usage for each case.

direct , d [default] Specify by target gene, transcript or protein,\n
                      plus protein mutation site and installed amino acid.\n

tabular , t          Tabular input for batch mode.\n

clinvar               Clinvar identifier.\n

cosmic                COSMIC identifier.\n

imports               No input, for debugging utility.\n
                      """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        )

sps=ap.add_subparsers(title="subcommands",required=True,dest='cmd',help=None,
                      metavar=None,
                      )




ap_direct=sps.add_parser('direct',aliases=['d'])
ap_direct.add_argument('--identifier','-i',
                       action='store',
                       help="""Identifier of target gene or protein.
                            Accepted identifiers are GeneID (integer),
                            HUGO Gene Symbol, Protein accession (e.g. NP_),
                            RNA accession (e.g. NM_). Gene-level identifiers
                            will be mapped to MANE transcript/protein isoforms.
                       """,
                       required=True,
                       )
ap_direct.add_argument('--site','-s',
                action='store',
                type=int,
                required=True,
                help="integer amino-acid residue to be mutated.")

ap_direct.add_argument('--installed','-n',
                action='store',
                required=True,
                help="single-letter amino acid symbol to be installed at the site.")

ap_direct.add_argument('--nt_original',
                action='store',
                help="original nucleotide sequence spanning the intended substitution.")

ap_direct.add_argument('--nt_installed',
                action='store',
                help="""substituted nucleotide sequence spanning the intended substitution
                    The above two options must be both be included or omitted. They are used for the detection of
                    Flex- and Strict-codon pegRNAs. The script WILL NOT validate nt_original if provided in error,
                    in the future, it will print a warning if the arguments are provided but no 'Strict' designs are detected."""
                )

ap_tabular=sps.add_parser('tabular',aliases=['t'])
ap_tabular.add_argument('table_file_name',
                       action='store',
                       help="""File name for batch mutation input.
                            The file must be tab-separated text, with case-insensitive column headers on the first row.
                            Column headers MUST include:
                            - site  : integer amino-acid residue to be mutated
                            - installed  : single-letter amino acid symbol to be installed at the site. * = terminator
                            - identifier : acceptable identifiers (see "--identifier"). Whichever form
                                           of identifier is chosen, it must be consistent throughout the column.
                            Column headers MAY include:
                            - nt_original : original nucleotide sequence spanning the intended substitution
                            - nt_installed : substituted nucleotide sequence spanning the intended substitution
                                The above two headers must be both be included or omitted. They are used for the detection of
                                Flex- and Strict-codon pegRNAs. The script WILL NOT validate nt_original if provided in error,
                                in the future, it will print a warning if the columns are provided but no 'Strict' designs are detected.

                            - reference : reference for amino acid mutation in pegRNA data table
                            """)

ap_clinvar=sps.add_parser('clinvar')
ap_clinvar.add_argument('clinvar_identifier',
                       action='store',
                       help="""Clinvar identifier, either long identifier (e.g. NM_000410.4(HFE):c.845G>A (p.Cys282Tyr)),
                       Variation ID, (e.g. 9), or accession (e.g. VCV000000009.137)"""
                       )

ap_cos=sps.add_parser('cosmic')
ap_cos.add_argument('cosmic_accession',
                       action='store',
                       help="COSMIC accession (e.g. COSV55497419)")

ap_imports=sps.add_parser('imports')
ap_imports.add_argument('imports',
                       action='store_true',
                       help="do nothing (for debugging)")

blastdb_argument_kwargs=dict(
                action='store',
                default=os.path.abspath(os.path.join(os.path.split(ppp.__file__)[0],'../data/blastdb/hg38',)),
                help="""File path accessed by blastdbcmd, used for batch input.
                Providing "remote" will use remote fetchers (generally slower).
                In the current version, --clinvar and --cosmic will ignore this argument;
                Supplying `remote` when --tabular is used will throw an error.
                """)
output_kwargs=dict(action='store',
                type=str,
                default='./output',
                help="Directory containing output.")
reference_kwargs=dict(action='store',
                type=str,
                required=False,
                help="AA mutation name, intended to be human-readable. Procedurally generated if not supplied by this argument.")
nicking_kwargs=dict(action='store_true',
                help="""Additionally, design nicking guides for edit (PE3)
                with DeepSpCas9 prediction.""")

for sp in [ap_direct,ap_tabular,ap_clinvar,ap_cos,ap_imports] : 
    sp.add_argument('--blastdb',**blastdb_argument_kwargs)
    sp.add_argument('--output',**output_kwargs)
    sp.add_argument('--reference',**reference_kwargs)
    sp.add_argument("--nicking",**nicking_kwargs)
    sp.add_argument("--cores",
                    type=int,
                    default=3,
                    help="""Number of cores to use for multiprocessing.
                    Default value uses 3 available cores.
                    Recommend no more than 3 to prevent memory issues."""
                    )
    sp.add_argument('--data',
                    action='store',
                    default=os.path.abspath(os.path.join(os.path.split(ppp.__file__)[0],'../data/')),
                    help="""File path for data. It should probably have
                    everything generated by

                    # in CodonPrime/data
                    bash setup_data.sh && python package_gff.py


                    It is not recommended for the casual user to supply this argument, and
                    is probably only necessary when modifying a non-human and/or non-reference
                    genome.
                    """)

    sp.add_argument('--chunksize',
                    action='store',
                    default=10000,
                    help="Frame chunking size. For debugging/optimization purposes.")


    sp.add_argument('--model_root_dir', action='store',
                    help="""Directory where trained models in run#/ folders exist.i
                    This, too, is not recommended for the casual user.""",
                    default=os.path.abspath(
                        os.path.join(os.path.split(ppp.__file__)[0],'../trained_models/exp_2025-11-20_23-00-00/train_val',)
                        )
                    )

#TODO ???
ap.add_argument('--create_blastdb',
                       action='store',
                       help="Downloads and creates blast database, requires internet "
                            "and makeblastdb to be installed in system")



if __name__ == '__main__' :
    parsed=ap.parse_args()
    ns=vars(parsed)


def _get_core_count() -> int:
    """
    Get number of accessible cores up to 3

    :return: Number of accessible cpu cores up to 3
    :rtype: int
    """
    max_num_cores = 3
    cpu_count = 0
    try:
        # NOTE: only available on some Unix platforms
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_count = os.cpu_count()
        if not isinstance(cpu_count, int):
            cpu_count = max_num_cores
    return max(cpu_count, max_num_cores)


# if there is an argument parsing issue, it's better to 
# do the imports after the arguments have been parsed
import json
import os
import time
import pandas as pd
from tqdm.auto import tqdm
from codonprime import pegrna_design

def bsdfiter(df,nicking,) : 
    for i in range(df.shape[0]) :
        yield df.iloc[i],nicking

def pes_closure(argtup) : 
    dfrow,nicking=argtup
    name,pegdf,nicking=pegrna_design.pegRNA_searching(
            dfrow,
            editor='PE2-NGG',
            PBSlength_variants=pegrna_design.PBSlengthrange,
            windowsize=pegrna_design.windowsize_max,
            RTseqoverhang_variants=pegrna_design.RToverhanglengthrange,
            include_nicking=nicking
            )

    pegdf['peg_search_name']=name
    if nicking.shape[0] > 0 : 
        nicking['peg_search_name']=name

    #pegdf=pegrna_design.compute_pegRNA_features(pegdf)
    return pegdf,nicking

def pred_iter(raws,run_ids,model_root_dir) : 

    for feat_df in raws:
        yield(dict(
                    peg_df=feat_df,
                    run_ids=run_ids,
                    model_root_dir=model_root_dir,
                    ))

def pred_closure(argdict) : 
    return pegrna_design.model_predicting(**argdict)


def design_and_score(batchsequencedf,out_dir='.',
                     num_proc_arg=None,nicking=False,ngsprimer=False,run_ids=[0],
                     model_root_dir=None) : 
    if num_proc_arg is None:
        num_proc_arg = _get_core_count()

    from codonprime import pegrna_design
    import multiprocessing as mp

    with mp.Pool(processes=num_proc_arg) as p : 
        # name, raw_df, nick_df
        peg_search_out=p.imap_unordered(pes_closure,bsdfiter(batchsequencedf,nicking))
        outsizes=list()
        raws=list()
        nicks=list()
        for _raw_df,_nick_df in tqdm(peg_search_out,total=batchsequencedf.shape[0],desc='Designing pegRNAs...') : 
            raws.append(_raw_df)
            outsizes.append(_raw_df.shape[0])
            nicks.append(_nick_df)

        # next up -- parallelizing feature extraction
        #print(pd.Series(outsizes).value_counts())
        rowct=sum(outsizes)
        wbar=tqdm(total=rowct,desc='Scoring...')

        predchunx=list()
        for pred in p.imap_unordered(pred_closure,pred_iter(raws,run_ids=run_ids,model_root_dir=model_root_dir)) : 
            predchunx.append(pred)
            wbar.update(pred.shape[0])
        wbar.close()


    pred_df=pd.concat(predchunx,axis=0).reset_index(drop=True)
    pred_df.to_csv(os.path.join(out_dir, "pegRNA_full_predictions.csv"), index=False)
    nick_df=pd.concat(nicks,axis=0).reset_index(drop=True)
    nick_df.to_csv(os.path.join(out_dir, "nicking_guides.csv"), index=False)
    return pred_df


def _legacy_design_and_score(batchsequencedf,out_dir='.',
                     num_proc_arg=None,nicking=False,ngsprimer=False,run_ids=[0],
                     model_root_dir=None):

    if num_proc_arg is None:
        num_proc_arg = _get_core_count()

    from codonprime import pegrna_design
    """Perform pegRNA predictions in batch-mode."""
    log_entries = []
    if 'editseq' in batchsequencedf:
        if 'sequence_name' in batchsequencedf:
            if len(batchsequencedf.sequence_name.unique()) == len(batchsequencedf.sequence_name):
                print(f'... Designing pegRNAs for {len(batchsequencedf)} sequences ...')
                try:
                    # make sequence_name column to string even if there are only numbers
                    batchsequencedf['sequence_name'] = batchsequencedf['sequence_name'].astype(str)
                    pegrna_design.run_processing_parallel(batchsequencedf, out_dir, num_proc_arg, nicking, ngsprimer, run_ids, log_entries, model_root_dir)
                except Exception as e:
                    print(f"Exception: {e}")
                    print('***\n Error :( Check your input format is compatible with CodonPrime! ')
                    for _, row in batchsequencedf.iterrows():
                        log_entries.append({'sequence_name': row['sequence_name'], 'editseq': row['editseq'], 'log': str(e)})
            else:
                print('Please check your input-file! (Column "sequence_name" is not unique.)')
                # Log error for unique names
                for _, row in batchsequencedf.iterrows():
                    log_entries.append({'sequence_name': row['sequence_name'], 'editseq': row['editseq'], 'log': 'At least one sequence_name in input batch file is not unique. Prediction aborted.'})
        else:
            print('Please check your input-file! (Missing "sequence_name" column.)')
            # Log error for missing sequence_name column
            for _, row in batchsequencedf.iterrows():
                log_entries.append({'sequence_name': 'Missing "sequence_name" column.', 'editseq': row['editseq'], 'log': 'Missing "sequence_name" column.'})

    else:
        print('Please check your input-file! (Missing "editseq" column.)')
        # Log error for missing editseq column
        for _, row in batchsequencedf.iterrows():
            log_entries.append({'sequence_name': row['sequence_name'], 'editseq': 'Missing "editseq" column', 'log': 'Missing "editseq" column.'})

    # Save log entries to CSV

    log_df = pd.DataFrame(log_entries)
    # Get current date and time
    current_time = time.strftime("%Y%m%d_%H%M")
    # Create the log filename with date and time
    log_dir=os.path.abspath(os.path.join(os.path.split(__file__)[0],'..','log'))
    log_filename = f"{current_time}_batch_logfile.csv"
    os.makedirs(log_dir, exist_ok=True)
    log_df.to_csv(os.path.join(log_dir, log_filename), index=False)



contexts=list()
if __name__ == '__main__' : 

    ppp.DATA_PATH=ns['data']
    ppp.BLASTDB_PATH=ns['blastdb']

    if not os.path.isdir(ppp.DATA_PATH) : 
        raise FileNotFoundError("{} is not a directory.".format(ns['data']))

    if not os.path.exists(ppp.BLASTDB_PATH+'.ndb') and not ns['blastdb'].lower() == 'remote' : 
        raise FileNotFoundError("{} is not a valid BLAST database prefix.".format(ns['blastdb']))

    match ns.get('cmd') : 
        case 'direct'  :
            site=ns.get('site')
            installed=ns.get('installed')
            identifier=ns.get('identifier')
            if not ppp.validate_site(site) :
                raise ValueError('Site must be interpretable as a positive integer (given : {})'.format(site))
            if not ppp.validate_dest(installed) :
                raise ValueError('Destination AA must be a single-letter amino acid code or asterisk (given : {})'.format(installed))

            if ns.get('blastdb') == 'remote' :
                contexts=ppp.get_single_remote(
                        identifier,
                        site,
                        installed,
                        reference=ns.get('reference','_'.join([identifier,str(site),str(installed)])),
                        )

            else :
                contexts=ppp.get_single_local(identifier,
                                              site,
                                              installed,
                                              reference=ns.get('reference','_'.join([identifier,str(site),str(installed)])),
                                              )
        case 'cosmic' :
            cosmic=ns.get('cosmic_accession')
            contexts=ppp.get_from_cosmic(cosmic)

        case 'clinvar' :
            clinvar=ns.get('clinvar_identifier')
            contexts=ppp.get_from_clinvar(clinvar)

        case 'tabular' :
            tabular_fp=ns.get('table_file_name')
            contexts=ppp.get_multiple_local(tabular_fp,blastdb_path=ns['blastdb'])
        case 'imports'  :
            pass
        case _ :
            raise ValueError('ns["cmd"] = {}'.format(ns.get('cmd')))

if len(contexts) > 0 : 

    batchsequencedf=pd.DataFrame(data=[ c[1] for c in contexts ]).rename(columns={ 'NT_reference' : 'sequence_name' })
    batchsequencedf['editseq']=[ c[0] for c in contexts ]

    old_batchsequencedf_size=int(batchsequencedf.shape[0])
    batchsequencedf=batchsequencedf.drop_duplicates(subset='editseq')
    new_batchsequencedf_size=int(batchsequencedf.shape[0])
    if new_batchsequencedf_size != old_batchsequencedf_size : 
        print('Caught {} duplicates'.format(old_batchsequencedf_size-new_batchsequencedf_size))

    out_dir=ns.get('output','.')
    os.makedirs(out_dir,exist_ok=True)

    num_proc_arg=ns.get('cores',3)
    nicking=ns.get('nicking',False)
    ngsprimer=False
    run_ids=[0,]
    model_root_dir=ns.get('model_root_dir')

    if num_proc_arg is None:
        num_proc_arg = _get_core_count()

    from codonprime import pegrna_design
    import multiprocessing as mp

    with mp.Pool(processes=num_proc_arg) as p : 
        # name, raw_df, nick_df
        peg_search_out=p.imap_unordered(pes_closure,bsdfiter(batchsequencedf,nicking))
        # TODO stuttering here indicates that the generator is limiting somehow
        outsizes=list()
        raws=list()
        nicks=list()
        for _raw_df,_nick_df in tqdm(peg_search_out,total=batchsequencedf.shape[0],desc='Designing pegRNAs...') : 
            raws.append(_raw_df)
            outsizes.append(_raw_df.shape[0])
            nicks.append(_nick_df)


        # the dataframe _WITH_ the features is about 3kb/row.
        # so, 1M rows is about 3GB
        # something like 10-100k rows seems reasonable as a job packet

        # let's also say that a dataset becomes a problem at 4GB.
        # that is _barely_ more than necessary for _one_guide_!
        # this is why xiaoyu operated the way she did

        # the next thing to to is to get runtimes for each step, operating
        # on a single frame en masse

        # times : 
        # pegrna raw generation  : 0.2s /context @ 12 cores =  1s/context/cpu ( 2 minutes user time)
        # feature calculation : 7.57s for ~19k guide RNAs (!), single process (but something underneath is parallelized)
        # scoring calculation : 26s for ~19k guide RNAs, single process ( " ) 



if False : 

        # next up -- parallelizing feature extraction
        #print(pd.Series(outsizes).value_counts())
        rowct=sum(outsizes)
        wbar=tqdm(total=rowct,desc='Scoring...')

        predchunx=list()
        for pred in p.imap_unordered(pred_closure,pred_iter(raws,run_ids=run_ids,model_root_dir=model_root_dir)) : 
            predchunx.append(pred)
            wbar.update(pred.shape[0])
        wbar.close()

if False :
    pred_df=pd.concat(predchunx,axis=0).reset_index(drop=True)
    pred_df.to_csv(os.path.join(out_dir, "pegRNA_full_predictions.csv"), index=False)
    nick_df=pd.concat(nicks,axis=0).reset_index(drop=True)
    nick_df.to_csv(os.path.join(out_dir, "nicking_guides.csv"), index=False)



    #design_and_score(batchsequencedf,
    #_working_design_and_score(batchsequencedf,
                     #num_proc_arg=ns.get('cores',3),
                     #out_dir=out_dir,
                     #nicking=True,
                     #ngsprimer=False,
                     #run_ids=[0,],
                     #model_root_dir=ns.get('model_root_dir')
                     #)
