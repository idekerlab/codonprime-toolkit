import numpy as np
import codonprime
import spliceai


from keras.models import load_model
from pkg_resources import resource_filename
from spliceai.utils import one_hot_encode

from codonprime.pypegpermuter import qrc

import contextlib
import io

import Bio
from Bio import SeqIO,SeqRecord
import os
import pandas as pd
import isal.igzip as igzip
from Bio.Seq import Seq, transcribe, back_transcribe, reverse_complement, reverse_complement_rna
from Bio.SeqUtils import MeltingTemp as mt
from Bio.SeqUtils import gc_fraction as gc
from RNA import fold_compound


###############################################################################
# Splicing
###############################################################################

with contextlib.redirect_stdout(io.StringIO()) as f:
    sai_paths = ('models/spliceai{}.h5'.format(x) for x in range(1, 6))
    sai_models = [load_model(resource_filename('spliceai', x),compile=True) for x in sai_paths]


def _get_splice_window_details(sai_input_endo,sai_input_dest) : 

    x_endo = one_hot_encode(sai_input_endo)[None,:]
    x_dest = one_hot_encode(sai_input_dest)[None,:]
    y_endo = np.concatenate([sai_models[m].predict(x_endo,verbose=0) for m in range(5)], axis=0)
    y_dest = np.concatenate([sai_models[m].predict(x_dest,verbose=0) for m in range(5)], axis=0)

    win_endo=y_endo
    win_dest=y_dest    

    return win_endo,win_dest

def _assess_splice_disruption_single(sai_input_endo,sai_input_dest) : 

    win_endo,win_dest=_get_splice_window_details(sai_input_endo,sai_input_dest)

    pevent_endo=win_endo[:,:,1:].mean(axis=0)
    pevent_dest=win_dest[:,:,1:].mean(axis=0)

    var_endo=win_endo[:,:,1:].var(axis=0)
    var_dest=win_dest[:,:,1:].var(axis=0)

    delta_error=np.sqrt(var_endo+var_dest)

    return pevent_endo,pevent_dest,delta_error

def _prepare_splice_context(wts,wts_ed,sequence_is_sense) :

    # the SpliceAI delta score is the 
    # maximum change in probability of an acceptor
    # or donor event within 50nt of the variant

    padding_left=5000*'N'
    padding_right=str(padding_left)
    if sequence_is_sense :
        sai_input_endo=padding_left+wts+padding_right
        sai_input_dest=padding_left+wts_ed+padding_right
    else : 
        sai_input_endo=padding_right+qrc(wts)+padding_left
        sai_input_dest=padding_right+qrc(wts_ed)+padding_left

    return sai_input_endo,sai_input_dest

def unpack_editseq(edit_seq): 

    edit_seq=edit_seq.replace('(','|').replace('/','|').replace(')','|')
    left_const,orig,dest,right_const=edit_seq.split('|')

    wts=left_const+orig+right_const
    wts_ed=left_const+dest+right_const

    return wts,wts_ed

def assess_splice_disruption(edit_seq,sequence_is_sense) :

    wts,wts_ed=unpack_editseq(edit_seq)

    sai_input_endo,sai_input_dest=_prepare_splice_context(wts,wts_ed,sequence_is_sense)
    pevent_endo,pevent_dest,delta_error=_assess_splice_disruption_single(sai_input_endo,sai_input_dest)
    devent=pevent_dest-pevent_endo
    dmag=np.abs(devent)

    endo_array=np.array(list(sai_input_endo)[5000:-5000])
    dest_array=np.array(list(sai_input_dest)[5000:-5000])
    #endo_array=np.array(list(sai_input_endo.strip('N')))
    #dest_array=np.array(list(sai_input_dest.strip('N')))
    mmat=np.argwhere(endo_array != dest_array)

    rr,cc=np.indices(dmag.shape)
    left_bound=mmat.min()-50
    right_bound=mmat.max()+50

    dmag[ (rr < left_bound) | (rr > right_bound) ]=-1000
    biggest_delta=dmag.max()
    if biggest_delta > 0.5 : 
        site_of_biggest_delta=np.unravel_index(dmag.argmax(),dmag.shape)
        if devent[site_of_biggest_delta] > 0 : 
            flavorchange='gain'
        else : 
            flavorchange='loss'
        if site_of_biggest_delta[1] == 0 :
            flavor='acceptor'
        else :
            flavor='donor' 
        splice_summary=' '.join([flavor,flavorchange])
        derr=delta_error[site_of_biggest_delta]
    else : 
        splice_summary='no change'
        derr=0.0

    return biggest_delta,splice_summary

###############################################################################
# Off-targets
###############################################################################

from subprocess import run


chrom_acc_convert=dict(zip(
    list(range(1,23))+['X','Y','MT'],
    ['NC_000001', 'NC_000002', 'NC_000003', 'NC_000004', 'NC_000005',
'NC_000006', 'NC_000007', 'NC_000008', 'NC_000009', 'NC_000010',
    'NC_000011', 'NC_000012', 'NC_000013', 'NC_000014', 'NC_000015',
    'NC_000016', 'NC_000017', 'NC_000018', 'NC_000019', 'NC_000020',
    'NC_000021', 'NC_000022', 'NC_000023', 'NC_000024', 'NC_012920']))

chrom_acc_convert.update({ v : k for k,v in chrom_acc_convert.items() })

def _versionless(acc) :
    if type(acc) in {int,float} : return acc
    if '.' in acc : 
        return '.'.join(acc.split('.')[:-1])
    return acc

def fix_name(idstr) : 
    vlid=_versionless(idstr.split(' ')[0])
    if vlid in chrom_acc_convert : 
        fixdesc='chr{}'.format(chrom_acc_convert[vlid])
        return fixdesc
    else : 
        return None

notnull=lambda o : o is not None

def repackage_fgz(inpath, outdir):
    os.makedirs(outdir, exist_ok=True)
    fo = None
    with igzip.open(inpath, 'rt') as f:
        for line in f:
            if line.startswith('>'):
                if fo: fo.close()
                name = fix_name(line[1:].strip())
                if name : 
                    fo = open(os.path.join(outdir, name + '.fa'), 'w', buffering=1<<20)
                    fo.write('>'+name+'\n')
                else :
                    fo=None
            elif fo:
                fo.write(line)
    if fo: fo.close()

def package_cas_offinder_input(df_features,fp='/tmp/cas_offinder_input.txt') : 

    contents=[r'/tmp/cp_genome',('N'*21)+'GG']
    contents.extend([ ' '.join([sp+'NNN','3'])
        for sp in df_features.Spacer.unique() ] )
    with open(fp,'w') as f : 
        f.write('\n'.join(contents)+'\n')

    return 

def calc_tm1(pbs) : 
    return mt.Tm_NN(seq=Seq(transcribe(pbs)),nn_table=mt.R_DNA_NN1)

def calc_tm2(target,rtt) : 
    return mt.Tm_NN(seq=Seq(transcribe(target[21:21+len(rtt)])), nn_table=mt.DNA_NN3)  

def calc_tm4(target,rtt) : 
    seq_Tm3=Seq(transcribe(target[21:21+len(rtt)]))
    sTm4antiSeq=reverse_complement(seq_Tm3)
    seq_Tm4=[ back_transcribe(reverse_complement(rtt)), sTm4antiSeq ]
    for sSeq1, sSeq2 in zip(seq_Tm4[0], seq_Tm4[1]):
        try:
            fTm4 = mt.Tm_NN(seq=sSeq1, c_seq=sSeq2, nn_table=mt.DNA_NN3)
        except ValueError:
            fTm4 = 0
    return fTm4

def calc_tm5(rtt) : 
    return mt.Tm_NN(seq=Seq(transcribe(rtt)), nn_table=mt.DNA_NN3)

def fold_mfe(s) : 
    return fold_compound(s).mfe()[1]

def prep_cas_offinder(bigfeat) : 
    package_cas_offinder_input(bigfeat.rename(columns=dict(sgRNA='Spacer')))
    h=run(['./cas-offinder','/tmp/cas_offinder_input.txt','G','/tmp/OFFinder_output.txt'],capture_output=True)
    try : 
        codf=pd.read_csv('/tmp/OFFinder_output.txt',sep='\t',names=['pattern','chromo','start','boundto','strand','nbubble'])
    except BaseException as e :
        print(h.stderr)
        raise e("""There was an issue reading Cas-offinder output. This is highly likely to be
                caused by an issue with OpenCL; if you are running this on WSL then at
                the time of this writing the issue cannot be resolved.""")

    # necessary for compatibility with deepprimeoff
    spoofdata=list()
    for chromo in codf.chromo.unique() :
        for strand in ['+','-'] : 
            datum=[ 'N'*23, chromo, 1, 'N'*23, strand, 23 ]
            spoofdata.append(datum)

    codf=pd.concat([ codf, pd.DataFrame(columns=codf.columns,data=spoofdata)],axis=0)
    codf['chromo']=codf.chromo.apply(lambda s : s[3:])
    codf.to_csv('/tmp/OFFinder_output.txt',index=False,header=False,sep='\t')

    return codf

def calc_dpofeatures(bigfeat) : 


    # feature calculations for deepprime-off, adapted from source
    # at https://github.com/Goosang-Yu/genet/blob/main/genet/predict/PrimeEditor.py
    dpofeat=bigfeat.copy()
    dpofeat['ID']=dpofeat.peg_search_name
    dpofeat['Spacer']=dpofeat.sgRNA
    dpofeat['RT-PBS']=dpofeat.Extension
    dpofeat['RT-PBS_len']=dpofeat['RT-PBS'].str.len()
    dpofeat['PBS_len']=dpofeat.PBS.str.len()
    dpofeat['RTT_len']=dpofeat['RTT'].str.len()
    dpofeat['Edit_pos']=dpofeat.Editing_Position
    dpofeat['Edit_len']=dpofeat.Correction_Length
    dpofeat['RHA_len']=dpofeat.RHA.str.len()
    dpofeat['Target']=dpofeat.wide_initial_target
    dpofeat['Masked_EditSeq']=['x'*(21-len(r.PBS)) + reverse_complement(r['RT-PBS']) + 'x'*(74-21-len(r.RTT))
                               for x,r in dpofeat.iterrows() ]
    dpofeat['type_sub']=1
    dpofeat['type_ins']=0
    dpofeat['type_del']=0
    dpofeat['Tm1_PBS']=dpofeat.RTT.apply(calc_tm1)
    dpofeat['Tm2_RTT_cTarget_sameLength']=[ calc_tm2(r.Target,r.RTT) for r in dpofeat.itertuples() ]
    dpofeat['Tm3_RTT_cTarget_replaced']=dpofeat.Tm2_RTT_cTarget_sameLength # this TM differ from Tm2 for indels, but not for substitutions
    dpofeat['Tm4_cDNA_PAM-oppositeTarget']=[ calc_tm4(r.Target,r.RTT) for r in dpofeat.itertuples() ]
    dpofeat['Tm5_RTT_cDNA']=dpofeat.RTT.apply(calc_tm5)
    dpofeat['deltaTm_Tm4-Tm2']=dpofeat['Tm4_cDNA_PAM-oppositeTarget']-dpofeat['Tm2_RTT_cTarget_sameLength']
    dpofeat['GC_count_PBS']=dpofeat.PBS.str.count('G') + dpofeat.PBS.str.count('C')
    dpofeat['GC_count_RTT']=dpofeat.RTT.str.count('G') + dpofeat.RTT.str.count('C')
    dpofeat['GC_count_RT-PBS']=dpofeat['RT-PBS'].str.count('G') + dpofeat['RT-PBS'].str.count('C')
    dpofeat['GC_contents_PBS']=100*dpofeat.PBS.apply(gc)
    dpofeat['GC_contents_RTT' ]=100*dpofeat.RTT.apply(gc)
    dpofeat['GC_contents_RT-PBS']=100*dpofeat['RT-PBS'].apply(gc)
    dpofeat['MFE_RT-PBS-polyT']=(dpofeat['RT-PBS']+'TTTTTT').apply(fold_mfe).round(1)
    dpofeat['MFE_Spacer']=dpofeat.Spacer.apply(lambda s : 'G'+s[1:]).apply(fold_mfe).round(1)
    
    dpocols=[ 'ID', 'Spacer', 'RT-PBS', 'RT-PBS_len', 'PBS_len', 'RTT_len', 'Edit_pos',
    'Edit_len', 'RHA_len', 'Target', 'Masked_EditSeq', 'type_sub', 'type_ins',
    'type_del', 'Tm1_PBS', 'Tm2_RTT_cTarget_sameLength', 'Tm3_RTT_cTarget_replaced',
    'Tm4_cDNA_PAM-oppositeTarget', 'Tm5_RTT_cDNA', 'deltaTm_Tm4-Tm2', 'GC_count_PBS',
    'GC_count_RTT', 'GC_count_RT-PBS', 'GC_contents_PBS', 'GC_contents_RTT' ,
    'GC_contents_RT-PBS', 'MFE_RT-PBS-polyT', 'MFE_Spacer', 'DeepSpCas9_score']
    dpofeat=dpofeat[dpocols].infer_objects()

    return dpofeat

def run_dpo(dpofeat) : 
    from genet.predict import DeepPrimeOff
    from io import StringIO
    import contextlib as ctxt

    firstpass = DeepPrimeOff()
    se=StringIO()
    with ctxt.redirect_stderr(se)  : 
        firstpass.setup(
            #features=featuretables,
            features=dpofeat,
            cas_offinder_result='/tmp/OFFinder_output.txt',
            ref_genome='/tmp/cp_genome', 
            #download_fasta=True,
            custom_genome='/tmp/cp_genome', 
        ) ; 
    se.close()

    p1feat=firstpass.features
    bads=p1feat[ p1feat['Off-context'].str.contains('N') ]
    codf=pd.read_csv('/tmp/OFFinder_output.txt',sep='\t',names=['pattern','chromo','start','boundto','strand','nbubble'])
    todrop=list()
    for x,r in bads.iterrows() : 
        badslice=codf[ codf.boundto.eq(r['Off-target']) & codf.chromo.eq(r['Location']) ]
        todrop.extend(list(badslice.index))
    codf=codf.drop(todrop)
    codf.to_csv('/tmp/OFFinder_output.txt',index=False,header=False,sep='\t')


    secondpass = DeepPrimeOff()
    se=StringIO()
    with ctxt.redirect_stderr(se)  : 
        secondpass.setup(
            features=dpofeat,
            cas_offinder_result='/tmp/OFFinder_output.txt',
            ref_genome='/tmp/cp_genome', 
            #download_fasta=True,
            custom_genome='/tmp/cp_genome', 
        ) ; 
    se.close()

    otraw=secondpass.predict()

    return otraw

def find_ontargets(bigfeat,blastdb_path) : 
    d_ontarget_wts={ 'wts{:0>6}'.format(e) : wts for e,wts in  enumerate(bigfeat.wide_initial_target.unique()) }
    dr_ontarget_wts={ v : k for k,v in d_ontarget_wts.items() }
    ontarget_wts=[ SeqRecord.SeqRecord(Seq(v),id=k) for k,v in d_ontarget_wts.items() ] 
    SeqIO.write(
        ontarget_wts,
        '/tmp/wts.fasta',
        format='fasta'
    )

    blast_output_headers='qaccver saccver pident length mismatch gapopen qstart qend sstart send evalue bitscore'.split(' ')

    from subprocess import run
    h=run(['blastn','-query','/tmp/wts.fasta','-db',blastdb_path,'-outfmt','6','-out','/tmp/endo_sites.tsv'],
         capture_output=True)

    blout=pd.read_csv('/tmp/endo_sites.tsv',sep='\t',names=blast_output_headers)
    blout=blout.query('mismatch == 0 and qstart == 1 and qend == 74').copy()
    blout['saccver']=blout.saccver.apply(_versionless).map(chrom_acc_convert).astype(str)
    return blout,dr_ontarget_wts

def remove_ontargets(offtargets_full,ontargets,dr_ontarget_wts) : 

    otcolumns=list(offtargets_full.columns)
    offtargets_full['qaccver']=offtargets_full.Target.map(dr_ontarget_wts)
    offtargets_full=offtargets_full.merge(ontargets,on='qaccver')
    def is_same_site(rt) : 
        x,row=rt
        if row.saccver != row.Location :
            return False
        if row.Position > row.sstart and row.Position < row.send : 
            return True
        if row.Position < row.sstart and row.Position > row.send : 
            return True
        return False
            
    offtargets_full['offtarget_is_ontarget']=list(map(is_same_site,offtargets_full.iterrows()))
    offtargets_full=offtargets_full.query('not offtarget_is_ontarget')

    return offtargets_full[otcolumns]

def find_offtargets(bigfeat, genome_path, blastdb_path) : 

    repackage_fgz(genome_path,'/tmp/cp_genome')
    codf=prep_cas_offinder(bigfeat)
    dpofeat=calc_dpofeatures(bigfeat)
    ontargets,dr_ontarget_wts=find_ontargets(bigfeat,blastdb_path)

    offtargets_full=run_dpo(dpofeat)
    offtargets_full=remove_ontargets(offtargets_full,ontargets,dr_ontarget_wts)

    return offtargets_full



    



    


