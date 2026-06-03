import numpy as np
import codonprime
import spliceai


from keras.models import load_model
from pkg_resources import resource_filename
from spliceai.utils import one_hot_encode

from codonprime.pypegpermuter import qrc

import contextlib
import io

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

#TODO sequence_is_sense needs come from the batchsequencedf, and needs to indicate
# whether the sequence is the sense strand or not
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

####def assess_splice_disruption(wts,wts_ed,hs,start) :

####    sai_input_endo,sai_input_dest,flipped=_prepare_splice_context(wts,wts_ed,hs,start)
####    pevent_endo,pevent_dest,delta_error=_assess_splice_disruption_single(sai_input_endo,sai_input_dest)
####    devent=pevent_dest-pevent_endo
####    dmag=np.abs(devent)

####    endo_array=np.array(list(sai_input_endo)[5000:-5000])
####    dest_array=np.array(list(sai_input_dest)[5000:-5000])
####    #endo_array=np.array(list(sai_input_endo.strip('N')))
####    #dest_array=np.array(list(sai_input_dest.strip('N')))
####    mmat=np.argwhere(endo_array != dest_array)

####    rr,cc=np.indices(dmag.shape)
####    left_bound=mmat.min()-50
####    right_bound=mmat.max()+50

####    dmag[ (rr < left_bound) | (rr > right_bound) ]=-1000
####    biggest_delta=dmag.max()
####    if biggest_delta > 0.5 : 
####        site_of_biggest_delta=np.unravel_index(dmag.argmax(),dmag.shape)
####        if devent[site_of_biggest_delta] > 0 : 
####            flavorchange='gain'
####        else : 
####            flavorchange='loss'
####        if site_of_biggest_delta[1] == 0 :
####            flavor='acceptor'
####        else :
####            flavor='donor' 
####        splice_summary=' '.join([flavor,flavorchange])
####        derr=delta_error[site_of_biggest_delta]
####    else : 
####        splice_summary='no change'
####        derr=0.0

####    return biggest_delta,splice_summary,derr

####def _prepare_splice_context(wts,wts_ed,hs,start,context_size=5000) :

####    # the number 100 is chosen here due to the padding used past the end of each CDS
####    # in the HybridSeq object NOT ANYMORE!!!!

####    # the SpliceAI delta score is the 
####    # maximum change in probability of an acceptor
####    # or donor event within 50nt of the variant

####    # clearly, the model benefits from larger context and  I will give it that

####    endo_sai_context_left=hs.ntseq[max(start-context_size,0):start]
####    endo_sai_context_right=hs.ntseq[start+len(wts):min(start+len(wts)+context_size,len(hs.ntseq))]
####    sai_core_endo=endo_sai_context_left+wts+endo_sai_context_right
####    sai_core_dest=endo_sai_context_left+wts_ed+endo_sai_context_right

####    padding_left=(5000-len(endo_sai_context_left))*'N'
####    padding_right=(5000-len(endo_sai_context_right))*'N'
####    if hs.strand == '-' :
####        sai_input_endo=padding_right+spu.qrc(sai_core_endo)+padding_left
####        sai_input_dest=padding_right+spu.qrc(sai_core_dest)+padding_left
####        flipped=True
####    else : 
####        sai_input_endo=padding_left+sai_core_endo+padding_right
####        sai_input_dest=padding_left+sai_core_dest+padding_right
####        flipped=False

####    return sai_input_endo,sai_input_dest,flipped
