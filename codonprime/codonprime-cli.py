#!/usr/bin/env python

import os

import argparse
import sys
import codonprime
from codonprime import logger,logging,mp,_get_core_count
__spec__=None # IPython compatibility

ap=argparse.ArgumentParser(
        prog='codonprime-cli',
        description="""codon-optimized pegRNA design and efficiency prediction for amino-acid substitutions

CodonPrime can be run to take inputs of several varieties.\n
Run codonprime-cli.py [command] --help to see usage for each case.

direct, d             Specify by target gene, transcript or protein,\n
                      plus protein mutation site and installed amino acid.\n

maf, m                MAF input for batch mode.\n

tabular, t            Tabular input for batch mode. This is useful when\n
                      non-naturally-occuring AA variants are to be designed.\n

clinvar               Clinvar identifier.\n

cosmic                COSMIC identifier.\n

imports               No input, for debugging utility.\n
                      """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        )

sps=ap.add_subparsers(title="subcommands",required=True,dest='cmd',help=None,
                      metavar=None,
                      )

ap_maf=sps.add_parser('maf',aliases=['m'])
ap_maf.add_argument('maf_file_name',
                    action='store',
                    help="""MAF file name for batch mutation input. MAF file format is specified 
                    at the following URL: https://docs.gdc.cancer.gov/Data/File_Formats/MAF_Format/.
                    If you are generating only amino-acid variants found in tumors and/or patients, this input
                    format is almost certainly the most straightforward to use. NB that not all
                    platforms hosting MAF files use all these columns, and some include their own. The
                    columns required here are 'Hugo_Symbol','Transcript_ID','Reference_Allele','Tumor_Seq_Allele1','Tumor_Seq_Allele2',
                    and 'HGVSp', which should be present for almost any genuine MAF output. This command supports the use
                    of Ensembl transcript identifiers.
                    """,
                    )

ap_maf.add_argument('--use_xscript_for_reference',
                    action='store_true',
                    help="""When creating short names for amino-acid variant references,
                    use the Transcript_ID (e.g. NM_1234567) rather than the Hugo_Symbol.
                    Relevant in cases where non-reference transcript isoforms are used."""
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
                       help="""File name for tabular mutation input.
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
                default=os.path.abspath(os.path.join(os.path.split(codonprime.__file__)[0],'../data/blastdb/hg38',)),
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

for sp in [ap_direct,ap_maf,ap_tabular,ap_clinvar,ap_cos,ap_imports] : 
    sp.add_argument('--blastdb',**blastdb_argument_kwargs)
    sp.add_argument('--output',**output_kwargs)
    sp.add_argument('--reference',**reference_kwargs)
                    


    sp.add_argument("--processes",'--proc',
                    type=int,
                    help="""Number of simultaneous processes to run. Default value is machine core count -1."""
                    )
    sp.add_argument('--n_summary',type=int,action='store',default=10,
                    help="""Number of guides to be included in the summary file
                    for each amino-acid variant. If 0, all guides will be included.
                    If negative, summary file will not be generated."""
                    )

    sp.add_argument('--pre_triage_level',type=float,action='store',default=7.0,
                    help="""To save computation time, candidate pegRNA designs that
                    are highly unlikely to score well are triaged before evaluation
                    by the transformer model. Higher values will discard more guides.
                    At the default value, discarded guides have a 2.5%% chance of 
                    showing an actual editing efficiency greater than 5%%. Lower
                    values of this parameter will result in longer computation times.
                    Negative values of the parameter will remove this pre-triage step
                    entirely, but whatever time savings result from removing the step
                    are almost certainly going to be offset by the increased number of
                    predicted efficiencies.""") 

    sp.add_argument('--run_spliceai',action='store_true',default=False,
                    help="""Run spliceAI (Jaganathan et al., Cell 2019) on pegRNA designs.
                    Two additional columns will be added to the output tables: 
                    
                    spliceai_deltascore
                    : maximum delta score (see ref.) for this pegRNA.
                    The spliceAI authors suggest scores ≥0.5 as "high-confidence", but their
                    own data suggests that even such scores often correspond to low penetrance and
                    validation rates; the cutoff used in Zhao et al is 0.8.

                    splice_summary
                    : The nature of the splice site change (donor/acceptor, gain/loss) associated
                    with the maximum deltascore.
                    """)

    sp.add_argument('--check_offtargets',action='store_true',default=False,
                    help="""Run DeepPrime-Off (Yu et al., Cell 2023) on pegRNA designs.
                    DeepPrime-Off requires cas-offtarget (redistributed with this github repo)
                    and cas-offtarget inturn requires an OpenCL-enabled device. This *should*
                    encompass most Linux setups with a graphics card, but one notable
                    exception is the Windows Subsystem for Linux (WSL). You should not
                    expect this option to work without OpenCL bindings.

                    The following columns will be added to the full-length output table, 
                    with values referring to the single most likely off-target site:

                    DPO: Location
                    : chromosome containing site

                    DPO: Position
                    : chromosomal coordinates of site

                    DPO: Strand
                    : strand (+/-)

                    DPO: MM_num
                    : number of mismatches at off-target site

                    Additionally, this will create the file `offtarget_predictions_full.csv.gz`
                    in your chosen output directory.
                    """)






    adv=sp.add_argument_group(title='ADVANCED',
                              description="""These arguments change parameters that are
                              likely best left alone by the typical user. Exceptions include
                              users working with non-human organisms or who wish to use
                              alternative models for pegRNA efficiency prediction."""
                              )

    adv.add_argument("--relax_flexout_restrictions",action='store_true',
                    help="""FlexOUT pegRNAs are designed to permute
                    positions 1, 2, 3, 5, and 6 of the RTT. In cases where
                    FlexOFF nucleotide sequences are designed with respect
                    to one spacer but pegRNAs are designed to use a different
                    PAM site, FlexOFF pegRNAs will have permutations at positions
                    other than these. It is not yet clear whether such pegRNAs
                    should be considered within the training space of the scoring models.
                    When this option is not set, codonprime-cli will surveil pegRNA designs 
                    to strictly enforce the limits on permutation;  when it is set,
                    this surveillance step will be skipped.""")

    adv.add_argument('--data',
                    action='store',
                    default=os.path.abspath(os.path.join(os.path.split(codonprime.__file__)[0],'../data/')),
                    help="""File path for data. It should probably have
                    everything generated by

                    # in CodonPrime/data
                    bash setup_data.sh && python package_gff.py

                    """)

    nicking_kwargs=dict(action='store_true',
                    help="""Additionally, design nicking guides for edit (PE3)
                    with DeepSpCas9 prediction. Note that none of the included models
                    are designed, tested, or even cognizant of PE3 systems.""")
    sp.add_argument("--nicking",**nicking_kwargs)

    adv.add_argument('--chunksize',
                    action='store',
                    default=10,
                    help="Frame chunking size ( by # of contexts). For debugging/optimization purposes.")


    adv.add_argument('--model_root_dir', action='store',
                    help="""Directory where trained models in run#/ folders exist.""",
                    default=os.path.abspath(
                        os.path.join(os.path.split(codonprime.__file__)[0],'../trained_models/exp_2025-11-20_23-00-00/train_val',)
                        )
                    )
    adv.add_argument('--debug',action='store_true',help='Set debug mode for logging.')
    adv.add_argument('--prevent_secret_parallelism',action='store_true',
                    help='For degugging purposes, prevent builtin paralellism from underlying modules such as numpy and pytorch.',default=False)

#TODO ???
#   ap.add_argument('--create_blastdb',
#                          action='store',
#                          help="Downloads and creates blast database, requires internet "
#                               "and makeblastdb to be installed in system")


if __name__ == '__main__' :
    parsed=ap.parse_args()
    ns=vars(parsed)
    if ns.get('debug',False) : 
        logger.setLevel(logging.DEBUG)
    else : 
        logger.setLevel(logging.INFO)


_triage_feature_columns=[
    'Correction_Length','RTlength', 'PBSlength', 'extlength', 'RToverhanglength',
       'nGC_PBS', 'nGC_RTT', 'nGC_ext', 'nGC_RHA', 'fGC_PBS', 'fGC_RTT',
       'fGC_ext', 'fGC_RHA', 'Tm_PBS', 'Tm_RTT', 'DeepSpCas9_score','pam_disrupted',
    ]

_summary_feature_columns=[
        'AA_reference','seq_id','pred_AAedit','sgRNA','PBS','RTT','Scaffold_Optimized',
        'pegRNA','pam_disrupted'
        ]



# if there is an argument parsing issue, it's better to 
# do the imports after the arguments have been parsed
import json
import os
import time
import pandas as pd
import numpy as np
from codonprime import tqdm
from codonprime import pegrna_design


def bsdfiter(df,nicking) : 
    #for i in range(df.shape[0]) :
    for t in df.itertuples() :
        yield t._asdict(),nicking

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
    pegdf['AA_reference']=dfrow['AA_reference']
    pegdf['nt_start']=dfrow['nt_start']
    pegdf['design_type']=dfrow['design_type']
    if nicking.shape[0] > 0 : 
        nicking['peg_search_name']=name

    #pegdf=pegrna_design.compute_pegRNA_features(pegdf)
    return pegdf,nicking


def model_input_handler(batchsequencedf,fQ,chunksize,nicking,loglevel,flexout_restrictions) :

    locallogger=logging.getLogger(__name__)
    locallogger.setLevel(loglevel)

    for x,bsdf in batchsequencedf.groupby('chunk_number') : 
        raws=list()
        cols=None

        if nicking : nick_counter=0

        locallogger.debug('working on packet {} : {}'.format(x,' '.join(bsdf['AA_reference'].unique())))

        for pes_args in bsdfiter(bsdf,nicking) : 

            subraw,subnick=pes_closure(pes_args)
            if subraw.shape[0] > 0 : 
                if flexout_restrictions : 
                    subraw=subraw.merge(batchsequencedf.rename(
                                                    columns=dict(editseq='Input_Sequence')
                                                    )[['Input_Sequence','intended_spacer']],
                                                  on='Input_Sequence',
                                                  how='left',
                                                  )
                    subraw=subraw.query('(intended_spacer == sgRNA) or (intended_spacer =="")').drop(columns='intended_spacer')
                if cols is None : cols=subraw.columns
                raws.append(subraw)
            if nicking :
                subnick.to_csv('/tmp/nicking_part_{:0>5d}.csv'.format(nick_counter))
                nick_counter +=1 

        if len(raws) > 0 :
            dfraw=pd.concat(raws,axis=0)
        else : 
            dfraw=pd.DataFrame(columns=cols)


        locallogger.debug('    {} pegRNAs'.format(dfraw.shape[0]))
        #feat=pegrna_design.compute_pegRNA_features(
                    #dfraw.reset_index(drop=True),
                    #)


        feat=dfraw.reset_index(drop=True)

        fQ.put(feat)
        locallogger.debug('dispatched packet {}'.format(x))


    locallogger.debug('finished inputs')

from codonprime.predict_outcome import CodonPrimeModel
from codonprime.utilities import get_device

def model_pred_handler(inQ,outQ,run_ids,model_root_dir,loglevel,triage=-7,datapath="") : 

    import uuid
    locallogger=logging.getLogger(__name__)
    locallogger.setLevel(loglevel)

    if triage <= 0 : 
        locallogger.debug('Loading model for guide-level triage')
        with open(os.path.join(datapath,'triage_model.pickle'),'rb') as f : 
            import pickle
            from sklearn.svm import SVR
            from sklearn.preprocessing import MaxAbsScaler
            scaler,est=pickle.load(f)

    #NOTE this is going to just use the first run_id

    codonprime_model = CodonPrimeModel(device=get_device(True, 0),
                            wsize=40,
                            scaler_instance=os.path.join(model_root_dir,'ss_{}.pickle'.format(run_ids[0])),
                        )
    codonprime_model.build_retrieve_models(os.path.join(model_root_dir,'run_{}'.format(run_ids[0])))
    locallogger.debug('built model instance')
    while True : 
        peg_df=inQ.get()
        locallogger.debug('retrieved input')
        if peg_df is None :
            locallogger.debug('poisoned')
            return
        if peg_df.empty:
            outQ.put(peg_df)
            continue
        peg_df=pegrna_design.compute_pegRNA_features(peg_df)
        peg_df['pam_disrupted']=peg_df.RTT_rc.apply(pam_disrupted)

        if triage <= 0 : 
            pred_scores=est.predict(scaler.transform(peg_df[_triage_feature_columns]))
            peg_df['tmp_pred_scores']=pred_scores
            peg_df['tmp_seqrank']=peg_df.groupby('AA_reference').tmp_pred_scores.rank(ascending=False,method='min')
            rankthresh=max(abs(triage)*10,10)
            peg_df=peg_df.query('(tmp_seqrank < @rankthresh) or (tmp_pred_scores >= @triage)').drop(
                columns=['tmp_pred_scores','tmp_seqrank'])

            locallogger.debug('Triage  : removed {} pegRNAs, leaving {}'.format(len(pred_scores)-peg_df.shape[0],peg_df.shape[0]))

        dloader = codonprime_model.prepare_data(df=peg_df, y_ref=[], batch_size=512)
        pred_df = codonprime_model._run_prediction(dloader,y_ref=['AAedit'])
        locallogger.debug('calculated predictions')

        avg_preds = pred_df.groupby("seq_id", as_index=False).mean(numeric_only=True)
        pred_out = pd.merge(pred_df, avg_preds, on="seq_id", how="left",suffixes=['','_avg'])
        pred_out = pd.merge(pred_out,peg_df.set_index(pred_out.index),left_index=True,right_index=True)
        #pred_out.to_feather('/tmp/pred_out_{}.feather'.format(uuid.uuid4().hex))
        #locallogger.debug('wrote predictions')

        outQ.put(pred_out)
        locallogger.debug('dumped')

def pam_disrupted(rtt_rc) : 
    return rtt_rc.upper()[4:6] != 'GG'

def triage_scores_st(rawdf,datapath) : 
    import pickle
    from sklearn.svm import SVR
    from sklearn.preprocessing import MaxAbsScaler
    with open(os.path.join(datapath,'triage_model.pickle'),'rb') as f : 
        scaler,est=pickle.load(f)

    ft=scaler.transform(rawdf[_triage_feature_columns].copy())
    predvals=est.predict(ft)

    return predvals

def summarize(frame,n_summarize,min_acceptable_ext3_distance=2) : 
    from Levenshtein import distance
    from functools import reduce


    frame=frame.sort_values('pred_AAedit',ascending=False).reset_index(drop=True)
    picked_ids_by_aar={ aar : set() for aar in frame.AA_reference.unique() }
    dones=set()
    picked_ext3s=list()

    completion=n_summarize*len(picked_ids_by_aar)


    if n_summarize > 0 : 
        wbar=tqdm(total=completion,desc='Creating summary frame...',bar_format='{l_bar}{bar}| [{elapsed}<{remaining}] {postfix}')
        for e,r in enumerate(frame.itertuples()) :

            if len(dones) >= len(picked_ids_by_aar) : break
            pickedbefore=len(picked_ids_by_aar[r.AA_reference])
            if (r.AA_reference in dones) or (pickedbefore > n_summarize) :  continue
            e3u=r.Extension_rc.upper()

            if any([ distance(e3u,already)<min_acceptable_ext3_distance for already in picked_ext3s ]) : continue

            picked_ids_by_aar.update({ r.AA_reference : picked_ids_by_aar[r.AA_reference] | {r.seq_id,} })
            picked_ext3s.append(r.Extension_rc.upper())
            wbar.update()

            if pickedbefore >= n_summarize-1 :
                 dones.add(r.AA_reference)

        wbar.close()
        all_picked_ids=reduce(set.union,picked_ids_by_aar.values())
        retval=frame.query('seq_id in @all_picked_ids')[_summary_feature_columns].copy()
    else :
        retval=frame[_summary_feature_columns].copy()


    retval=retval.sort_values(['AA_reference','pred_AAedit'],ascending=[True,False])

    return retval

contexts=list()
if __name__ == '__main__' : 

    num_proc_arg=ns.get('processes',_get_core_count())
    if num_proc_arg is None : num_proc_arg=_get_core_count()
    if num_proc_arg > 1 or ns.get('prevent_secret_parallelism') : 
        os.environ['MKL_NUM_THREADS']='1'
        os.environ['OMP_NUM_THREADS']='1'
        os.environ['OPENBLAS_NUM_THREADS']='1'
        os.environ['BLIS_NUM_THREADS']='1'
        # this has to be here to prevent initialization of numpy, scipy, torch
        # with environment arguments set to defaults

    from codonprime import pypegpermuter as ppp
    ppp.DATA_PATH=ns['data']
    ppp.BLASTDB_PATH=ns['blastdb']

    if not os.path.isdir(ppp.DATA_PATH) : 
        raise FileNotFoundError("{} is not a directory.".format(ns['data']))

    if not os.path.exists(ppp.BLASTDB_PATH+'.ndb') and not any([ 
        ns['blastdb'].lower() == 'remote',
        ns.get('cosmic') is not None,
        ns.get('clinvar') is not None, ]) : 
        raise FileNotFoundError("{} is not a valid BLAST database prefix.".format(ns['blastdb']))

    logger.debug('{:0>2d} processes'.format(num_proc_arg))
    if num_proc_arg > 1 : 
        import multiprocessing as mp
        mp.set_start_method('spawn',force=True)

    match ns.get('cmd') : 
        case 'direct' | 'd' :
            site=ns.get('site')
            installed=ns.get('installed')
            identifier=ns.get('identifier')
            reference=ns.get('reference')
            if reference is None :
                reference='_'.join([identifier,str(site),str(installed)])
            if not ppp.validate_site(site) :
                raise ValueError('Site must be interpretable as a positive integer (given : {})'.format(site))
            if not ppp.validate_dest(installed) :
                raise ValueError('Destination AA must be a single-letter amino acid code or asterisk (given : {})'.format(installed))

            single_args=dict(identifier=identifier,
                             res_number=site,
                             dest_aa=installed,
                             nt_original=ns.get('nt_original',''),
                             nt_installed=ns.get('nt_installed',''),
                             reference=reference,
                             nts_are_strand_aware=True,
                            )

            if ns.get('blastdb') == 'remote' :
                logger.info('Fetching from NCBI Entrez...')
                contexts=ppp.get_single(mode='remote',**single_args)
                logger.info('    Done.')

            else :
                logger.info('Fetching from local blast database...')
                contexts=ppp.get_single(mode='local',**single_args)
                logger.info('    Done.')

        case 'cosmic' :
            logger.info('Fetching from COSMIC...')
            cosmic=ns.get('cosmic_accession')
            contexts=ppp.get_from_cosmic(cosmic)
            logger.info('    Done.')

        case 'clinvar' :
            logger.info('Fetching from ClinVar...')
            clinvar=ns.get('clinvar_identifier')
            contexts=ppp.get_from_clinvar(clinvar)
            logger.info('    Done.')

        case 'maf' | 'm' :
            logger.info('Identifiying nucleotide contexts [this may take some time]...')
            maf_fp=ns.get('maf_file_name')
            maf_use_xscript_for_reference=ns.get('use_xscript_for_reference',False)
            intable=pd.read_csv(maf_fp,sep='\t',comment='#')
            contexts=ppp.get_metatabular_local(intable,table_type='maf',blastdb_path=ns['blastdb'],use_xscript_for_reference=maf_use_xscript_for_reference,num_proc=num_proc_arg)
            logger.info('    Done.')

        case 'tabular' | 't' :
            logger.info('Identifiying nucleotide contexts [this may take some time]...')
            tabular_fp=ns.get('table_file_name')
            intable=pd.read_csv(tabular_fp,sep='\t').rename(columns=str.lower)
            contexts=ppp.get_metatabular_local(intable,table_type='house',blastdb_path=ns['blastdb'],num_proc=num_proc_arg)
            logger.info('    Done.')
        case 'imports'  :
            pass
        case _ :
            raise ValueError('ns["cmd"] = {}'.format(ns.get('cmd')))


    logger.debug(json.dumps(ns,indent=4))
    out_dir=ns.get('output','.')
    os.makedirs(out_dir,exist_ok=True)

    nicking=ns.get('nicking',False)
    ngsprimer=False
    run_ids=[0,]
    model_root_dir=ns.get('model_root_dir')


    triage_level=-1*ns.get('pre_triage_level',7)

def splice_disp_from_row(row) : 
    from codonprime import design_extras
    return design_extras.assess_splice_disruption(row.editseq,row.sequence_is_sense)

if len(contexts) > 0 : 

    batchsequencedf=pd.DataFrame(data=contexts)

    if logger.level <= logging.DEBUG : 
        logger.debug('Writing context info to {}/batchsequencedf.csv.gz for debug.'.format(out_dir))
        batchsequencedf.to_csv(os.path.join(out_dir,'batchsequencedf.csv.gz'),compression='gzip',index=False)

    ncontexts=batchsequencedf.shape[0]

    if ns.get('run_spliceai') : 
        logger.info('Running SpliceAI on proposed contexts [this will take some time]...')
        if num_proc_arg > 1 : 
            with mp.Pool(processes=num_proc_arg//2) as p : 
                souts=[ x for x in tqdm(
                                    p.imap(
                                        splice_disp_from_row,
                                        map(lambda t : t[1],batchsequencedf.iterrows())
                                        ),
                                    total=ncontexts)
                       ]
        else : 
            souts=[ splice_disp_from_row(r) for r in 
                   tqdm(
                       batchsequencedf.itertuples(),
                       total=ncontexts,
                       )
                   ]

        splicedf=pd.DataFrame(
                    souts,
                    columns=['spliceai_deltascore','splice_summary']
                    )
        splicedf['Input_Sequence']=batchsequencedf.editseq.values

    from codonprime import pegrna_design
    chunksize=int(ns.get('chunksize',10))
    batchsequencedf['chunk_number']=np.arange(batchsequencedf.shape[0])//chunksize
    nchunx=batchsequencedf.chunk_number.nunique()

    # i.e. multi-core mode
    if num_proc_arg > 1 : 

        mgr=mp.Manager()

        fQ=mgr.Queue(4)
        oQ=mgr.Queue()
        logger.debug('started queues')

        logger.debug('Inferred {:0>4d} chunks from {:0>7d} contexts and chunksize of {:0>4d}'.format(nchunx,ncontexts,chunksize))

        mih=mp.Process(target=model_input_handler,args=(
            batchsequencedf,fQ,chunksize,nicking,logger.level, not ns.get('relax_flexout_restrictions',False))
                       ,name='input_handler')
        mih.start()
        logger.debug('Started input handler')

        mphs=[ 
              mp.Process(target=model_pred_handler,
                         args=(fQ,oQ,run_ids,model_root_dir,logger.level),
                         kwargs=dict(datapath=ppp.DATA_PATH,triage=triage_level),
                         name='pred_handler_'+str(x),
                         )
              for x in range(num_proc_arg) ]

        for mph in mphs : 
            mph.start()
        logger.debug('Started {} handler processes'.format(len(mphs)))

        poisoned=False
        predframes=list()
        chunk_counter=0

        last_status_report=-1
        if logger.level >= logging.INFO :
            wbar=tqdm(total=nchunx,bar_format='{l_bar}{bar}| [{elapsed}<{remaining}] {postfix}',desc='Scoring...')

        proc_dict={ pr.name : pr for pr in [mih]+mphs }
        errorbit=False
        while True : 

            if last_status_report < (time.time()-15) : 
                logger.debug('fQ size {:0>2d} | oQ size {:0>2d} | psn : {} | mih_alive  : {} | chunx ret : {} of {}'.format(
                    fQ.qsize() , oQ.qsize() , poisoned , mih.is_alive() , chunk_counter, nchunx ))
                last_status_report=time.time()

            for pk,pr in proc_dict.items() : 
                if pr.exitcode is not None and pr.exitcode > 0 : 
                    logger.critical('Error in {}'.format(pk))
                    errorbit=True
                    break

            if errorbit : 
                for pk,pr in proc_dict.items() : 
                    if pr.exitcode is None : 
                        pr.interrupt()
                for pr in proc_dict.values() : 
                    pr.close()

                fQ.cancel_join_thread()
                oQ.cancel_join_thread()
                #fQ.close()
                #oQ.close()
           
            if not poisoned and not mih.is_alive() : 
                logger.debug('Wrapping up input queue'.format(chunk_counter,nchunx))
                for x in range(len(mphs)) : 
                    fQ.put(None)
                #fQ.close()
                poisoned=True
                mih.join()

            if chunk_counter < nchunx: 
                logger.debug('With {: >4d} chunks of {: >4d} retrieved, awaiting next'.format(chunk_counter,nchunx))
                pred_frame=oQ.get()
                predframes.append(pred_frame)
                chunk_counter+=1
                if logger.level >= logging.INFO :
                    wbar.update()
                logger.debug('Retrieved prediction chunk {: >4d} of {: >4d}'.format(chunk_counter,nchunx))

            if chunk_counter >= nchunx and poisoned : break

        if not errorbit : 
            if logger.level >= logging.INFO :
                wbar.close()
            mih.close()

            logger.debug('closing output queue')
            #oQ.close()

            for mph in mphs : 
                mph.join()
            logger.debug('Wrapped up prediction handlers'.format(chunk_counter,nchunx))

            pred_df=pd.concat(predframes,axis=0).reset_index(drop=True)
            logger.debug('concatenated predictions')

    else : #i.e. "single-core" (but not really) mode

        wbar=tqdm(desc='Generating candidates...',total=nchunx,bar_format='{l_bar}{bar}| [{elapsed}<{remaining}] {postfix}')

        raws=list()
        for x,bsdf in batchsequencedf.groupby('chunk_number') : 
            if nicking : nick_counter=0

            for subraw,subnick in map(pes_closure,bsdfiter(bsdf,nicking)) : 
                if not ns.get('relax_flexout_restrictions',False) : 
                    subraw=subraw.merge(batchsequencedf.rename(
                                                    columns=dict(editseq='Input_Sequence')
                                                    )[['Input_Sequence','intended_spacer']],
                                                  on='Input_Sequence',
                                                  how='left',
                                                  )
                    subraw=subraw.query('(intended_spacer == sgRNA) or (intended_spacer =="")').drop(columns='intended_spacer')

                raws.append(subraw)
                if nicking :
                    subnick.to_csv('/tmp/nicking_part_{:0>5d}.csv')
                    nick_counter +=1 

            wbar.update()
        wbar.close()
        dfraw=pd.concat(raws,axis=0).reset_index(drop=True)
        logger.info('    Done.')

        logger.info('Feature computation [this may take some time]...')
        bigfeat=pegrna_design.compute_pegRNA_features(
                        dfraw,
                        )

        bigfeat['pam_disrupted']=bigfeat.RTT_rc.apply(pam_disrupted)

        if triage_level <= 0 : 
            pred_scores=triage_scores_st(bigfeat,ppp.DATA_PATH)
            bigfeat['tmp_pred_scores']=pred_scores
            bigfeat['tmp_seqrank']=bigfeat.groupby('AA_reference').tmp_pred_scores.rank(ascending=False,method='min')
            rankthresh=max(abs(triage_level)*10,10)

            bigfeat=bigfeat.query('(tmp_seqrank < @rankthresh) or (tmp_pred_scores >= @triage_level)').drop(
                columns=['tmp_pred_scores','tmp_seqrank'])
            logger.debug('Triage  : removed {} doubtful pegRNAs, leaving {}'.format(len(pred_scores)-bigfeat.shape[0],bigfeat.shape[0]))
            logger.info('    Done.')

        logger.info('Efficiency prediction [this may take some time]...')
        pred_df=pegrna_design.model_predicting(
            peg_df=bigfeat,
            run_ids=run_ids,
            model_root_dir=model_root_dir,
            )
        logger.info('   Done.')


    bs_uaarefs=batchsequencedf.AA_reference.unique()
    p_uaarefs=pred_df.AA_reference.unique()

    if len(bs_uaarefs) != len(p_uaarefs) : 
        logger.warning("The following amino-acid variants have no pegRNA candidates, likely due to a lack of available PAM sites:\n{}".format(
                        ' '.join(np.setdiff1d(bs_uaarefs,p_uaarefs))))

    pred_df['seq_id']=pred_df.AA_reference+'.'+pred_df.groupby('AA_reference').pred_AAedit.rank(
                            method='first',ascending=False).astype(int).astype(str)

    if ns.get('run_spliceai') : 
        pred_df=pred_df.merge(splicedf,
                              on='Input_Sequence',
                              how='left'
                              )



    if ns.get('check_offtargets') : 
        logger.info('Searching for predicted off-target editing [this may take some time]...')
        from codonprime import design_extras
        offtargets_full=design_extras.find_offtargets(pred_df,
                                                      os.path.join(ppp.DATA_PATH,'GRCh38_latest_genomic.fna.gz'),
                                                      ppp.BLASTDB_PATH)
        #RESUME -- check in the notebook with by reading the output table
        offtargets_full=offtargets_full.merge(pred_df.assign(**{
                                                                 'Spacer' : pred_df.sgRNA,
                                                                 'RT-PBS' : pred_df.Extension,
                                                                })[['seq_id','Spacer','RT-PBS']],
                                               how='left',
                                               )
        likeliest_offtarget_by_guide=offtargets_full.loc[
            offtargets_full.groupby('seq_id')['DeepPrime-Off_score']
                .idxmax()][['seq_id','Location','Position','Strand','MM_num','DeepPrime-Off_score']]
        likeliest_offtarget_by_guide=likeliest_offtarget_by_guide.rename(
                    columns=lambda c : 'DPO : {}'.format(c) if c != 'seq_id' else c)

        pred_df=pred_df.merge(likeliest_offtarget_by_guide,on='seq_id',how='left')
        offtargets_full.to_csv(os.path.join(out_dir,"offtarget_predictions_full.csv.gz"),index=False,compression=dict(method='gzip'))
        logger.info('    Done.')

    pred_df.to_csv(os.path.join(out_dir, "pegRNA_full_predictions.csv.gz"), index=False,compression=dict(method='gzip'))


    #bigfeat.to_csv(os.path.join(out_dir, "bigdf.csv.gz"), index=False,compression=dict(method='gzip'))
    #logger.debug('Wrote prediction table with {} entries.'.format(pred_df.shape[0]))


    n_summary=ns.get('n_summary')
    if n_summary >= 0 : 
        summary_df=summarize(pred_df,n_summary,min_acceptable_ext3_distance=2)
        summary_df.to_csv(os.path.join(out_dir, "pegRNA_summary.csv"), index=False)

    logger.info('Wrote predictions for {} designs.'.format(pred_df.shape[0]))

    if nicking : 
        nicking_paths=filter(lambda fp: fp.endswith('.csv') and fp.startswith('nick'),
                             os.listdir('/tmp/'))

        from functools import partial
        nick=pd.concat(
                map(partial(pd.read_csv,index_col=0),
                    nicking_paths),
                    axis=0)
        nick=nick.reset_index(drop=True)
        nick.to_csv(os.path.join(out_dir,"nicking_full.csv"),index=False)
        logger.info('repackaged nicking guides')



if False : 
    pd2=pred_df.merge(batchsequencedf.rename(
                                    columns=dict(editseq='Input_Sequence')
                                    )[['Input_Sequence','intended_spacer']],
                                  on='Input_Sequence',
                                  how='left',
                                  )
    pd2=pd2.query('(intended_spacer == sgRNA) or (intended_spacer =="")').drop(columns='intended_spacer')
