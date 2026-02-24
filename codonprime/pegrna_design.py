"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21

CodonPrime pegRNA prediction script.

This script performs the following steps:
1. Parse input sequences.
2. Design strict and flexible pegRNAs for a given amino acid substitution.
3. Predict amino acid editing efficiency of designed pegRNAs using the CodonPrime Transformer model.
"""

### set parameters first ###

# set all PBS lengths which should be predicted; more PBS lengths leads to longer prediction time; default 7-15 bp
PBSlengthrange = range(7,16)

# set all RToverhang lengths which should be predicted; more RToverhang lengths leads to longer prediction time; default 3-19 bp
RToverhanglengthrange = range(3,20)

# set maximum distance of edit to PAM; longer distance leads to longer prediction time; default 25
windowsize_max=25

WIDE_WINDOW_LEN = 74
WINDOW_UPSTREAM = 5

# run number to run
run_num = 0

# set maximum length of deletion/insertion/replacement; performance is validated in the paper up to 15bp; default 40
length_limit=40

### end of parameter delcaration ###


import re
from Bio.Seq import Seq
from Bio.SeqUtils import MeltingTemp as mt

import pandas as pd
import os
import time
#import torch.multiprocessing as mp #NOTE
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# --- quick toggle: search-only mode (skip features/model) ---
CP_SEARCH_ONLY = os.getenv("CP_SEARCH_ONLY", "0") == "1"
CP_FEATURE_ONLY  = os.getenv("CP_FEATURE_ONLY", "0") == "1"

#mp.set_start_method("spawn", force=True)#NOTE
import argparse
import warnings
from Bio import BiopythonDeprecationWarning
from pathlib import Path
from genet.predict.Nuclease import SpCas9

warnings.filterwarnings("ignore", category=BiopythonDeprecationWarning)
warnings.filterwarnings("ignore", "Function deprecated please use \"design_primers\" instead", category=UserWarning)

from .utilities import *
from .dataset import *
from .predict_outcome import CodonPrimeModel

def primesequenceparsing(sequence: str) -> object:
    """
    Function which takes target sequence with desired edit as input and
    editing characteristics as output. Edit within brackets () and original
    equence separated by backslash from edited sequence: (A/G) == A to G mutation.
    Placeholder for deletions and insertions is '-'.

    Parameters
    ----------
    sequence : str
        Target sequence with desired edit in brackets ().
    """

    sequence = sequence.replace('\n','')  # remove any spaces or linebreaks in input
    sequence = sequence.replace(' ','')
    sequence = sequence.upper()
    if sequence.count('(') != 1:
        print(sequence)
        print('More or less than one bracket found in sequence! Please check your input sequence.')
        raise ValueError("Invalid sequence format: Expected exactly one set of parentheses to indicate the edit.")

    five_prime_seq = sequence.split('(')[0]
    three_prime_seq = sequence.split(')')[1]

    sequence_set = set(sequence)
    if '/' in sequence_set:
        original_base = sequence.split('/')[0].split('(')[1]
        edited_base = sequence.split('/')[1].split(')')[0]

        # edit flanking bases should *not* be included in the brackets
        if (original_base[0] == edited_base[0]) or (original_base[-1] == edited_base[-1]):
            if original_base[0] == "-":
                raise ValueError(f"Invalid sequence format: '({original_base}/{edited_base})' Deletion or insertion expected.")
            print(sequence)
            print('Flanking bases should not be included in brackets! Please check your input sequence.')
            raise ValueError("Invalid sequence format: Flanking bases should not be included in brackets. (E.g., NNNA(G/T)CNNN and not NNN(AGC/ATC)NNN.)")
    elif '+' in sequence_set:  #insertion
        original_base = '-'
        edited_base = sequence.split('+')[1].split(')')[0]
    elif '-' in sequence_set:  #deletion
        original_base = sequence.split('-')[1].split(')')[0]
        edited_base = '-'

    # ignore "-" in final sequences (deletions or insertions)
    if original_base == '-':
        original_seq = five_prime_seq + three_prime_seq
        if edited_base != '-':
            mutation_type = 'Insertion'
            correction_length = len(edited_base)
            if correction_length > length_limit:
                print(f'The chosen insertion is {correction_length}bp long. Only insertions up to {length_limit}bp are currently supported by default! Please check your input sequence.')
                raise ValueError(f"Invalid insertion length ({correction_length}): Only insertions up to {length_limit}bp are currently supported by default.")
        else:
            print(sequence)
            raise ValueError("Invalid sequence format: Deletion or insertion expected.")
    else:
        original_seq = five_prime_seq + original_base + three_prime_seq
        if edited_base == '-':
            mutation_type = 'Deletion'
            correction_length = len(original_base)
            if correction_length > length_limit:
                print(f'The chosen deletion is {correction_length}bp long. Only deletions up to {length_limit}bp are currently supported by default! Please check your input sequence.')
                raise ValueError(f"Invalid deletion length ({correction_length}): Only deletions up to {length_limit}bp are currently supported by default.")
        elif len(original_base) == 1 and len(edited_base) == 1:
            if isDNA(original_base) and isDNA(edited_base):  # check if only AGCT is in bases
                mutation_type = '1bpReplacement'
                correction_length = len(original_base)
            else:
                print(sequence)
                print('Non DNA bases found in sequence! Please check your input sequence.')
                raise ValueError("Non-DNA bases detected in sequence. Please use only ATGC.")
        elif len(original_base) > 1 or len(edited_base) > 1:
            if isDNA(original_base) and isDNA(edited_base):  # check if only AGCT is in bases
                mutation_type = 'MultibpReplacement'
                if len(original_base) == len(
                        edited_base):  # only calculate correction length if replacement does not contain insertion/deletion
                    correction_length = len(original_base)
                    if correction_length > length_limit:
                        print(f'The chosen replacement is {correction_length}bp long. Only replacements up to {length_limit}bp are currently supported by default! Please check your input sequence.')
                        raise ValueError(f"Invalid replacement length ({correction_length}): Only replacements up to {length_limit}bp are currently supported by default.")
                else:
                    print(sequence)
                    print('Only 1bp replacements or replacements of equal length (before edit/after edit) are currently supported! Please check your input sequence.')
                    raise ValueError("Only 1bp replacements or replacements of equal length (before edit/after edit) are currently supported.")
            else:
                print(sequence)
                print('Non DNA bases found in sequence! Please check your input sequence.')
                raise ValueError("Non-DNA bases detected in sequence. Please use only ATGC.")

    if edited_base == '-':
        edited_seq = five_prime_seq + three_prime_seq
    else:
        edited_seq = five_prime_seq + edited_base.lower() + three_prime_seq

    if isDNA(edited_seq) and isDNA(original_seq):  # check whether sequences only contain AGCT
        pass
    else:
        raise ValueError("Non-DNA bases detected in sequence. Please use only ATGC.")

    basebefore_temp = five_prime_seq[
                      -1:]  # base before the edit, could be changed with baseafter_temp if Rv strand is targeted (therefore the "temp" attribute)
    baseafter_temp = three_prime_seq[:1]  # base after the edit

    editposition_left = len(five_prime_seq)
    editposition_right = len(three_prime_seq)

    if mutation_type in {'1bpReplacement','MultibpReplacement'} : # MK 1/9/26
        edited_seq=edited_seq.upper()
        edited_seq=''.join([ ce if co == ce else ce.lower() for co,ce in zip(original_seq,edited_seq) ])

    return original_base, edited_base, original_seq, edited_seq, editposition_left, editposition_right, mutation_type, correction_length, basebefore_temp, baseafter_temp


def editorcharacteristics(editor):
    if editor == 'PE2-NGG':
        PAM = '(?=GG)'
        numberN = 1
        PAM_length = len(PAM) - 4 + numberN # 3 in this case
        variant = 'PE2-NGG'
        protospacerlength = 20
        PAM_side = 'right'
        primescaffoldseq = 'GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC'
        #primescaffoldseq = 'GTTTCAGAGCTATGCTGGAAACAGCATAGCAAGTTGAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC'
        # primescaffoldseq = 'GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC'
    return PAM, numberN, variant, protospacerlength, PAM_side, primescaffoldseq, PAM_length


def isDNA(sequence):
    """ Check whether sequence contains only DNA bases. """
    onlyDNA = True
    diff_set = set(sequence) - set('ACTGatgc')
    if diff_set:
        onlyDNA = False
        print('Non-DNA bases detected. Please use ATGC.')
        print(sequence)
        raise ValueError(f"Non-DNA bases detected: {diff_set}. Please use only ATGC.")
    return onlyDNA


def multideepeditpositionfunc(originalbases, editedbases, deepeditposition):
    '''Gives position when having multiple edits; e.g. CAG to GAT would be [0,2]. But we want to add the absolute not relative position, therefore we add the deepeditposition (based on wide_initial_target) on top.'''
    multideepeditlist = []
    for i in range(len(originalbases)):
        if originalbases[i] != editedbases[i]:
            multideepeditlist.append(deepeditposition+i)
    return multideepeditlist


class SeqFeatExtractor:
    def __init__(self, scaffold=""):
        self.scaffold = scaffold

    @staticmethod
    def max_poly(seq, base):
        """Longest run of a given base in a sequence."""
        max_count, count = 0, 0
        for char in seq:
            if char == base:
                count += 1
                max_count = max(max_count, count)
            else:
                count = 0
        return max_count

    @staticmethod
    def gc_count(seq):
        return seq.count("G") + seq.count("C")

    @staticmethod
    def calculate_mfe(seq, is_dna=True):
        """Minimum Free Energy folding (ViennaRNA)."""
        if pd.isna(seq) or not seq:
            return None
        if is_dna:
            seq = str(Seq(seq).transcribe())
        fc = fold_compound(seq)
        _, mfe_value = fc.mfe()
        return mfe_value

    def add_lengths(self, df):
        df['RTlength'] = df.RTT_rc.apply(len)
        df['PBSlength'] = df.PBS_rc.apply(len)
        df['extlength'] = df['RTlength'] + df['PBSlength']
        df['RToverhanglength'] =  df.RHA_rc.apply(len)

        return df

    def add_poly_features(self, df):
        for region in ['RTT', 'PBS', 'RHA']:
            for base in ['A', 'C', 'G', 'T']:
                col = f"poly{base}_{region}"
                df[col] = df.apply(lambda row: self.max_poly(row[region], base), axis=1)
        return df

    def add_gc_features(self, df):
        df['nGC_PBS'] = df['PBS_rc'].apply(self.gc_count)
        df['nGC_RTT'] = df['RTT_rc'].apply(self.gc_count)
        df['nGC_ext'] = df['Extension_rc'].apply(self.gc_count)
        df['nGC_RHA'] = df['RHA_rc'].apply(self.gc_count)

        df['fGC_PBS'] = df['PBS_rc'].apply(lambda s: 100 * gc_fraction(s))
        df['fGC_RTT'] = df['RTT_rc'].apply(lambda s: 100 * gc_fraction(s))
        df['fGC_ext'] = df['Extension_rc'].apply(lambda s: 100 * gc_fraction(s))
        df['fGC_RHA'] = df['RHA_rc'].apply(lambda s: 100 * gc_fraction(s))

        return df

    def add_tm_features(self, df):
        #df['Tm_wtRTT_RTT'] = df.apply(self.calculate_tm_mismatched, axis=1)
        df['Tm_PBS'] = df['PBS_rc'].apply(lambda s: mt.Tm_NN(Seq(s), nn_table=mt.DNA_NN1))
        df['Tm_RTT'] = df['RTT_rc'].apply(lambda s: mt.Tm_NN(Seq(s), nn_table=mt.DNA_NN1))
        #df['Tm_wtRTT'] = df['wtRTT'].apply(lambda s: mt.Tm_NN(Seq(s), nn_table=mt.DNA_NN1))
        return df

    def add_spcas9_score(self, df):
        sgRNA_30 = df['wide_initial_target'].apply(lambda s: s[:30])
        out = SpCas9().predict(sgRNA_30)
        df['DeepSpCas9_score'] = out['SpCas9']
        return df

    def add_mfe_features(self, df):
        df['MFE_1'] = df.apply(lambda row: self.calculate_mfe('G' + row['sgRNA']), axis=1)
        df['MFE_2'] = df['RTT'].apply(self.calculate_mfe)
        df['MFE_3'] = df['PBS'].apply(self.calculate_mfe)
        df['MFE_4'] = df['Extension'].apply(self.calculate_mfe)
        df['MFE_8'] = df['sgRNA'].apply(lambda s: self.calculate_mfe(s + self.scaffold))
        df['MFE_9'] = df['Extension'].apply(lambda s: self.calculate_mfe(self.scaffold + s))
        df['MFE_10'] = df.apply(lambda row: self.calculate_mfe(row['sgRNA'] + self.scaffold + row['Extension']), axis=1)
        return df


    def add_Tm_Wallace(self, df):
        """
        Compute melting temperature using Wallace rule for several sequence regions
        and individual base changes, and add them as new columns in the dataframe.
        """
        def compute_tm_wallace(row):
            protospacermt = mt.Tm_Wallace(Seq(row['sgRNA']))
            extensionmt = mt.Tm_Wallace(Seq(row['Extension']))
            RTmt = mt.Tm_Wallace(Seq(row['RTT']))
            RToverhangmt = mt.Tm_Wallace(Seq(row['RHA']))
            PBSmt = mt.Tm_Wallace(Seq(row['PBS']))

            # Handle indels (indicated by "-")
            if row['Original_base'] == '-':
                original_base_mt = 0
                original_base_mt_nan = 1
            else:
                original_base_mt = mt.Tm_Wallace(Seq(row['Original_base']))
                original_base_mt_nan = 0

            if row['Edited_base'] == '-':
                edited_base_mt = 0
                edited_base_mt_nan = 1
            else:
                edited_base_mt = mt.Tm_Wallace(Seq(row['Edited_base']))
                edited_base_mt_nan = 0

            return pd.Series([
                protospacermt, extensionmt, RTmt, RToverhangmt, PBSmt,
                original_base_mt, edited_base_mt,
                original_base_mt_nan, edited_base_mt_nan
            ])

        tm_cols = [
            'protospacermt', 'extensionmt', 'RTmt', 'RToverhangmt', 'PBSmt',
            'original_base_mt', 'edited_base_mt',
            'original_base_mt_nan', 'edited_base_mt_nan'
        ]
        df[tm_cols] = df.apply(compute_tm_wallace, axis=1)

        return df


# Conditional import for runprediction (deepcas9); do not change
runprediction = None

# Add trained models to sys.path to be able to import DeepCas9_TestCode
import sys
# Get the absolute path of the directory where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))
# Construct the correct path to the 'trained_models' directory
trained_models_path = os.path.join(script_dir, 'trained_models')
# Append this path to sys.path
sys.path.append(trained_models_path)

def import_runprediction():
    """Import runprediction function from DeepCas9_TestCode if not already imported."""
    global runprediction
    if runprediction is None:
        from DeepCas9_TestCode import runprediction

def deepcas9(deepcas9seqlist):
    """Perform DeepCas9 prediction on 30bp stretches of protospacer + targetseq for each protospacer."""
    import_runprediction()
    usecase = 'commandline'
    deepcas9scorelist = runprediction(deepcas9seqlist, usecase)
    print('deepcas9 calculating...')
    deepcas9scorelist = [round(x, 2) for x in deepcas9scorelist]
    return deepcas9scorelist


def nickingguide(original_seq, PAMposition, protospacerlength):
    """Define nickingguide and corresponding 30bp stretch for DeepCas9."""
    nickprotospacer = original_seq[PAMposition - 1 - protospacerlength:PAMposition - 1]
    nickdeepcas9 = original_seq[PAMposition - 1 - protospacerlength - 4 - (20 - protospacerlength):PAMposition - 1 + 6]

    return nickprotospacer, nickdeepcas9


def parallel_batch_analysis(inp_dir, inp_fname, out_dir, num_proc_arg, nicking, ngsprimer, run_ids=[0]):
    """Perform pegRNA predictions in batch-mode."""
    batchsequencedf = pd.read_csv(os.path.join(inp_dir, inp_fname))
    log_entries = []
    if 'editseq' in batchsequencedf:
        if 'sequence_name' in batchsequencedf:
            if len(batchsequencedf.sequence_name.unique()) == len(batchsequencedf.sequence_name):
                print(f'... Designing pegRNAs for {len(batchsequencedf)} sequences ...')
                try:
                    # make sequence_name column to string even if there are only numbers
                    batchsequencedf['sequence_name'] = batchsequencedf['sequence_name'].astype(str)
                    run_processing_parallel(batchsequencedf, out_dir, num_proc_arg, nicking, ngsprimer, run_ids, log_entries)
                except Exception as e:
                    print(f"Exception: {e}")
                    print('***\n Error :( Check your input format is compatible with CodonPrime!)')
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

    # only take filename without path (splitting with "/" and taking last element)
    log_inp_fname = inp_fname.split("/")[-1]

    # Create the log filename with date and time
    log_filename = f"{current_time}_{log_inp_fname[:-4]}_batch_logfile.csv"

    # Ensure the log directory exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(script_dir, 'log')
    os.makedirs(log_dir, exist_ok=True)

    # Save the log file in the specified directory
    log_df.to_csv(os.path.join(log_dir, log_filename), index=False)


def pegRNA_searching(
    dfrow,
    editor='PE2-NGG',
    PBSlength_variants=PBSlengthrange,
    RTseqoverhang_variants=RToverhanglengthrange,
    windowsize=windowsize_max,
    include_nicking=True,
):
    """Stage 1: enumerate pegRNA candidates + core sequences (no Tm/features yet)."""
    if isinstance(dfrow['editseq'], pd.Series):
        sequence = dfrow['editseq'].values[0]
        name = dfrow['sequence_name'].values[0]
    else:
        sequence = dfrow['editseq']
        name = dfrow['sequence_name']

    (original_base, edited_base, original_seq, edited_seq,
     editposition_left, editposition_right, mutation_type,
     correction_length, basebefore_temp, baseafter_temp) = primesequenceparsing(sequence)

    if (editposition_left < 99) or (editposition_right < 99):
        raise ValueError("Insufficient flanking sequence: need ≥100 bp on both sides of the edit.")

    sequence = sequence.upper()
    PAM, numberN, variant, protospacerlength, PAM_side, primescaffoldseq, PAM_length = editorcharacteristics(editor)

    if mutation_type == 'Deletion':
        correction_type = 'Deletion'
    elif mutation_type == 'Insertion':
        correction_type = 'Insertion'
    elif mutation_type in ('1bpReplacement', 'MultibpReplacement'):
        correction_type = 'Replacement'
    else:
        raise ValueError("Editing type currently not supported for pegRNA prediction.")

    rows = []
    nicking_rows = []

    # We only consider 'Fw' targeting as in your current code
    target_strand = 'Fw'
    editposition = editposition_left

    # PAM positions on original & edited (for nicking)
    X = [m.start() for m in re.finditer(PAM, original_seq)]
    X = [x for x in X if 25 <= x < len(original_seq) - 4]  # margin for DeepCas9 seq
    edited_PAMs = [m.start() for m in re.finditer(PAM, edited_seq.upper())]
    edited_PAMs = [x for x in edited_PAMs if 25 <= x < len(edited_seq) - 4]

    # Optional: precompute nicking guides (no DeepCas9 score here; score later if desired)
    if include_nicking and edited_PAMs:
        for p in edited_PAMs:
            editedPAM_int = p - editposition - numberN
            editedPAM = editedPAM_int + editposition + numberN
            editedstart = editedPAM + (len(PAM) - 7) - 3
            editednickpos_to_edit = editedstart - editposition
            nproto, ndeep = nickingguide(edited_seq, p, protospacerlength)
            # classify PE3b window
            pe3bwindow = list(range(-5, 17)); pe3bwindow.remove(-3)
            pe3b = 'PE3b' if editednickpos_to_edit in pe3bwindow else 'No_PE3b'
            pam_disrupt = 'Nicking_PAM_disrupt' if editednickpos_to_edit in (-5, -4) else 'No_nicking_PAM_disrupt'
            nicking_rows.append({
                'Nicking-Protospacer': nproto,
                'Nicking-Position-to-edit': editednickpos_to_edit,
                'PE3b': pe3b,
                'Nicking-PAMdisrupt': pam_disrupt,
            })

    # Search candidate pegRNAs around the edit
    if not X:
        return name, pd.DataFrame(), pd.DataFrame(nicking_rows)

    editingWindow = range(0 - windowsize + 3, 4)  # nick ≤ windowsize away from edit
    for x in X:
        X_int = x - editposition - numberN
        if X_int not in editingWindow:
            continue

        XPAM = X_int + editposition + numberN
        # protospacer end and start (PAM on right; nick at protospacer pos -3)
        protospacer_end = XPAM + (len(PAM) - 7)
        protospacer_start = protospacer_end - protospacerlength
        protospacer = original_seq[protospacer_start:protospacer_end]
        #protospacer = ('G' + protospacer)  # force G at +1 as you had

        # 74-nt windows starting 4 nt upstream of protospacer start
        window_start = max(0, protospacer_start - WINDOW_UPSTREAM)
        window_end = window_start + WIDE_WINDOW_LEN
        wide_initial_target = original_seq[window_start:window_end]
        wide_mutated_target = edited_seq[window_start:window_end]

        deepcas9seq = wide_initial_target[0:30]
        # position of protospacer start inside the 74nt window
        startposition = protospacer_start - window_start  # equals WINDOW_UPSTREAM if fully in-bounds

        # dictionaries per RTT length
        RTseq = {}
        RTseq_rev = {}
        RToverhang = {}
        RToverhang_rev = {}
        RTseqlen = {}

        start = protospacer_end - 3  # nick site inside genomic sequence
        for rto in RTseqoverhang_variants:
            stop = editposition + len(edited_base) + rto
            if edited_base == '-':  # deletion
                stop -= 1
            RTseq[rto] = edited_seq[start:stop]
            RTseqlen[rto] = len(RTseq[rto])
            RToverhang[rto] = edited_seq[stop - rto:stop]
            RTseq_rev[rto] = str(Seq(RTseq[rto]).reverse_complement())
            RToverhang_rev[rto] = str(Seq(RToverhang[rto]).reverse_complement())

        # build PBS and full pegRNA for each PBS length
        for pbs in PBSlength_variants:
            pbs_start = protospacer_end - 3 - pbs
            pbs_end = protospacer_end - 3
            PBSseq = original_seq[pbs_start:pbs_end]
            PBSrev = str(Seq(PBSseq).reverse_complement())

            for rto in RTseqoverhang_variants:
                pegRNA = protospacer + primescaffoldseq + RTseq_rev[rto] + PBSrev

                # deep-learning edit positions
                deepeditposition = startposition + protospacerlength - 3 + ((X_int - 3) * -1)
                if mutation_type == 'MultibpReplacement':
                    deepeditlist = multideepeditpositionfunc(original_base, edited_base, deepeditposition)
                else:
                    deepeditlist = [deepeditposition]

                # locations inside the 74nt window
                proto_loc = [startposition, startposition + protospacerlength]
                pbs_loc = [startposition + protospacerlength - 3 - pbs,
                           startposition + protospacerlength - 3]

                if correction_type == 'Replacement':
                    RT_init_loc = [startposition + protospacerlength - 3,
                                   startposition + protospacerlength - 3 + len(RTseq[rto])]
                    RT_mut_loc = [startposition + protospacerlength - 3,
                                  startposition + protospacerlength - 3 + len(RTseq[rto])]
                elif correction_type == 'Deletion':
                    RT_init_loc = [startposition + protospacerlength - 3,
                                   startposition + protospacerlength - 3 + len(RTseq[rto]) + correction_length]
                    RT_mut_loc = [startposition + protospacerlength - 3,
                                  startposition + protospacerlength - 3 + len(RTseq[rto])]
                else:  # Insertion
                    RT_init_loc = [startposition + protospacerlength - 3,
                                   startposition + protospacerlength - 3 + len(RTseq[rto]) - correction_length]
                    RT_mut_loc = [startposition + protospacerlength - 3,
                                  startposition + protospacerlength - 3 + len(RTseq[rto])]

                rows.append({
                    'AA_reference': name,
                    'Input_Sequence': sequence,
                    'Original_Sequence': original_seq,
                    'Edited_Sequence': edited_seq,
                    'Mutation_Type': mutation_type,

                    'Correction_Type': correction_type,
                    'Correction_Length': correction_length,
                    'Original_base': original_base,
                    'Edited_base': edited_base,


                    # windows + positions
                    'wide_initial_target': wide_initial_target,
                    'wide_mutated_target': wide_mutated_target,

                    'sgRNA': protospacer,
                    'PBS_rc':PBSseq,
                    'PBS': PBSrev,
                    'RTT_rc': RTseq[rto],
                    'RTT': RTseq_rev[rto],
                    'RHA_rc':RToverhang[rto],
                    'RHA': RToverhang_rev[rto],
                    'Extension_rc': PBSseq + RTseq[rto],
                    'Extension': RTseq_rev[rto] + PBSrev,

                    'Scaffold_Optimized': primescaffoldseq,
                    'pegRNA': pegRNA,
                    'Editor_Variant': variant,

                    'protospacerlocation_only_initial': proto_loc,
                    'PBSlocation': pbs_loc,
                    'RT_initial_location': RT_init_loc,
                    'RT_mutated_location': RT_mut_loc,

                    'Editing_Position': (editposition - (protospacer_end - 3)),  # relative to nick site
                    'deepeditposition': deepeditposition,
                    'deepeditposition_lst': deepeditlist,
                    'RHA_startposition': deepeditlist[-1] + 1
                })

    return name, pd.DataFrame(rows), pd.DataFrame(nicking_rows)


def compute_pegRNA_features(df):
    """Stage 2: add Tm features + RToverhang matches; normalize deletion/insertion Tm edge cases."""
    if df.empty:
        return df
    out = df.copy()
    # Calculate sequence features such as length, Tm and MFE etc
    setfeat_extractor = SeqFeatExtractor(scaffold="GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC")
    out = setfeat_extractor.add_lengths(out)
    out = setfeat_extractor.add_gc_features(out)
    out = setfeat_extractor.add_tm_features(out)
    out = setfeat_extractor.add_spcas9_score(out)
    out = setfeat_extractor.add_Tm_Wallace(out)

    # Melting temps
    return out

def model_predicting(peg_df, run_ids, model_root_dir):
    """Stage 3: Predicting AA editing efficiency."""
    if peg_df.empty:
        return peg_df

    peg_df = peg_df.copy()
    peg_df["seq_id"] = ["seq_" + str(i) for i in range(len(peg_df))]


    pred_dfs = []
    for run_idx in run_ids:
        codonprime_model = CodonPrimeModel(device=get_device(True, 0), wsize=40,
                                scaler_instance=os.path.join(model_root_dir,'ss_{}.pickle'.format(run_idx)),
                                )
        dloader = codonprime_model.prepare_data(df=peg_df, y_ref=[], batch_size=512)
        model_dir = os.path.join(model_root_dir, f"run_{run_idx}")
        pred_df = codonprime_model.predict_from_dloader(dloader, model_dir, y_ref=['AAedit'])
        pred_df["run_num"] = run_idx
        pred_dfs.append(pred_df)

    all_preds = pd.concat(pred_dfs, axis=0, ignore_index=True)
    avg_preds = all_preds.groupby("seq_id", as_index=False).mean(numeric_only=True)
    avg_preds.drop(columns=["run_num"], errors="ignore", inplace=True)

    pred_out = pd.merge(peg_df, avg_preds, on="seq_id", how="left")
    return pred_out


def pegRNAfinder(dfrow, run_ids, queue, pindx, pred_dir, nicking, ngsprimer,model_root_dir,
                 editor='PE2-NGG', PBSlength_variants=PBSlengthrange, windowsize=windowsize_max,
                 RTseqoverhang_variants=RToverhanglengthrange):
    """Orchestrator: search → features → model. Honors CP_SEARCH_ONLY=1 to stop after search."""
    print(f"[pegRNAfinder] using code from: {__file__}")
    error_message = None
    early_exit = False
    try:
        os.makedirs(pred_dir, exist_ok=True)

        # ── Stage 1: SEARCH ─────────────────────────────
        name, raw_df, nick_df = pegRNA_searching(
            dfrow,
            editor=editor,
            PBSlength_variants=PBSlength_variants,
            RTseqoverhang_variants=RTseqoverhang_variants,
            windowsize=windowsize,
            include_nicking=nicking
        )

        if raw_df.empty:
            raise ValueError(f"No PAM (NGG) found within window (nick ≤ {windowsize} nt from edit).")

        # write search outputs
        #raw_df.to_csv(os.path.join(pred_dir, f"{name}_pegRNA_full.csv"), index=False)
        if nicking and not nick_df.empty:
            nick_df.to_csv(os.path.join(pred_dir, f"{name}_nicking_guides.csv"), index=False)

        # ── Early exit path for quick test ──────────────
        if CP_SEARCH_ONLY:
            early_exit = True
            print("[pegRNAfinder] SEARCH_ONLY=1 → stopping after search")
            return  # <-- nothing below runs in this function; finally will still execute

        # ── Stage 2: FEATURES ───────────────────────────
        feat_df = compute_pegRNA_features(raw_df)
        #feat_df.to_csv(os.path.join(pred_dir, f"{name}_pegRNA_full_features.csv"), index=False)

        # ── Early exit path for quick test ──────────────
        if CP_FEATURE_ONLY:
            early_exit = True
            print("[pegRNAfinder] FEATURE_ONLY=1 → stopping after featurecomputing")
            return  # <-- nothing below runs in this function; finally will still execute

        # ── Stage 3: PREDICTION ─────────────────────────
        print("[pegRNAfinder] Running CodonPrime model prediction...")
        pred_df = model_predicting(
            peg_df=feat_df,
            run_ids=run_ids,
            model_root_dir=model_root_dir
        )
        pred_df.to_csv(os.path.join(pred_dir, f"{name}_pegRNA_full_predictions.csv"), index=False)

    except Exception as e:
        error_message = f"[pegRNAfinder] ERROR: {e}"
        print(error_message)

    finally:
        if queue is not None:
            queue.put((pindx, error_message, early_exit))

# editseq_test = 'TTTTGCCTGGAGGTGTCTGGGTCCCTCCCCCACCCGACTACTTCACTCTCTGTCCTCTCTGCCCAGGAGCCCAGGATGTGCGAGTTCAAGTGCTACCCGA(G/C)GTGCGAGGCCAGCTCGGGGGCACCGTGGAGCTGCCGTGCCACCTGCTGCCACCTGTTCCTGGACTGTACATCTCCCTGGTGACCTGGCAGCGCCCAGATGCACCTGCGAACCACCAGAATGTGGCCGC'

def run_processing_parallel(df, pred_dir, num_proc_arg, nicking, ngsprimer, run_ids, log_entries,
                            model_root_dir=None):

    queue = mp.Queue()
    q_processes = []
    if num_proc_arg == 0:
        num_proc = mp.cpu_count()
    elif num_proc_arg <= mp.cpu_count():
        num_proc = num_proc_arg
    else:
        num_proc = mp.cpu_count()


    num_rows = len(df)
    seqnames_lst = []

    for q_i in range(min(num_proc, num_rows)):
        # print('q_i:', q_i)
        row = df.iloc[q_i] # slice a row
        seqnames_lst.append(row['sequence_name'])
        print('processing sequence:', seqnames_lst[-1])
        q_process = create_q_process(dfrow=row,
                                     run_ids=run_ids,
                                     queue=queue,
                                     pindx=q_i,
                                     pred_dir=pred_dir,
                                     nicking=nicking,
                                     ngsprimer=ngsprimer,
                                     model_root_dir=model_root_dir)
        q_processes.append(q_process)
        spawn_q_process(q_process)

    spawned_processes = min(num_proc, num_rows)

    print("*"*25)
    for q_i in range(num_rows):
        join_q_process(q_processes[q_i])
        released_proc_num, error_message, early_exit = queue.get()
        if error_message:
            log_entries.append({'sequence_name': df.iloc[released_proc_num]['sequence_name'], 'editseq': df.iloc[released_proc_num]['editseq'], 'log': error_message})
        # print("released_process_num:", released_proc_num)
        q_processes[q_i] = None # free resources ;)
        if(spawned_processes < num_rows):
            q_i_upd = q_i + num_proc
            # print('q_i:', q_i, 'q_i_updated:', q_i_upd)
            row = df.iloc[q_i_upd]
            seqnames_lst.append(row['sequence_name'])
            print('processing sequence:', seqnames_lst[-1])
            q_process = create_q_process(dfrow=row,
                                         run_ids=run_ids,
                                         queue=queue,
                                         pindx=q_i_upd,
                                         pred_dir=pred_dir,
                                        nicking=nicking,
                                        ngsprimer=ngsprimer,
                                        model_root_dir=model_root_dir)

            q_processes.append(q_process)
            spawn_q_process(q_process)
            spawned_processes = spawned_processes + 1

def remove_col(df, colname):
    if colname in df:
        del df[colname]

def spawn_q_process(q_process):
    print(">>> spawning row computation process")
    q_process.start()

def join_q_process(q_process):
    q_process.join()
    print("<<< joined row computation process")

def create_q_process(dfrow, run_ids, queue, pindx, pred_dir, nicking, ngsprimer, model_root_dir):
    return mp.Process(target=pegRNAfinder, args=(dfrow, run_ids, queue, pindx, pred_dir, nicking, ngsprimer, model_root_dir))

def summarize_top_scoring(out_dir, summary_filename, cell_type, top_n):
    # take all the csv files in the out_dir, sort them by the CodonPrime score and take the top_n. Then store in summary_df
    sort_col = f'CodonPrime_editing_Score_deep_{cell_type}'
    summary_df = pd.DataFrame()
    for file in os.listdir(out_dir):
        if file.endswith('.csv'):
            df = pd.read_csv(os.path.join(out_dir, file))
            df = df.sort_values(by=[sort_col], ascending=False).head(top_n)
            summary_df = pd.concat([summary_df, df], axis=0)
    summary_df.to_csv(os.path.join(out_dir, summary_filename))


if __name__ == "__main__":
    # Get the directory where the script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_root_dir = os.path.join(script_dir, 'trained_models')

    # Set default output and log directories
    default_predictions_dir = os.path.join(script_dir, 'predictions')

    parser = argparse.ArgumentParser(description="Running CodonPrime to design and predict codon-optimized pegRNAs.")

    subparser = parser.add_subparsers(dest='command')
    manual_m = subparser.add_parser('single')
    batch_m = subparser.add_parser('batch')

    # ── Single Mode ──
    manual_m.add_argument("--sequence-name", type=str, required=True,
                          help="Name of the sequence (i.e. unique id for the sequence)")
    manual_m.add_argument("--sequence", type=str, required=True,
                          help="Target sequence to edit (format: xxxxxxxxx(a/g)xxxxxxxxxx)")
    manual_m.add_argument("--use_5folds", action='store_true',
                          help="Use all 5-folds trained models (and average output). Default is to use fold-1 model.")
    manual_m.add_argument("--nicking", action='store_true',
                          help="Additionally, design nicking guides for edit (PE3) with DeepSpCas9 prediction.")
    manual_m.add_argument("--ngsprimer", action='store_true',
                          help="Additionally, design NGS primers for edit based on Primer3 design.")
    manual_m.add_argument("--output-dir", type=str, default=default_predictions_dir,
                          help="Output directory where results are dumped on disk")

    # ── Batch Mode ──
    batch_m.add_argument("--input-fname", type=str, required=True,
                         help="Input filename - a CSV with two columns: {editseq, sequence_name}")
    batch_m.add_argument("--input-dir", type=str, default='./input',
                         help="Directory containing the input CSV file")
    batch_m.add_argument("--output-dir", type=str, default=default_predictions_dir,
                         help="Output directory for prediction results")
    batch_m.add_argument("--use_5folds", action='store_true',
                         help="Use all 5-folds trained models (and average output). Default is fold-1 only.")
    batch_m.add_argument("--nicking", action='store_true',
                         help="Design nicking guides (PE3) with DeepSpCas9.")
    batch_m.add_argument("--ngsprimer", action='store_true',
                         help="Design NGS primers with Primer3.")
    batch_m.add_argument("--cores", type=int, default=0,
                         help="Number of cores for multiprocessing (max 3 to prevent memory issues)")
    batch_m.add_argument("--summarize", action='store_true',
                         help="Summarize the top-scoring pegRNAs (HEK only).")
    batch_m.add_argument("--summarize_number", type=int, default=3,
                         help="How many top-scoring pegRNAs to summarize per sequence (default=3)")

    args = parser.parse_args()

    # ── SINGLE MODE ──
    if args.command == 'single':
        print('[CodonPrime] Running in SINGLE mode')

        df = pd.DataFrame({'sequence_name': [args.sequence_name], 'editseq': [args.sequence]})
        out_dir = Path(args.output_dir).resolve()
        print('Output directory:', out_dir)

        run_ids = list(range(5)) if args.use_5folds else [0]
        log_entries = []
        run_processing_parallel(df, out_dir, 1, nicking=args.nicking,
                                ngsprimer=args.ngsprimer, run_ids=run_ids, log_entries=log_entries)

    # ── BATCH MODE ──
    elif args.command == 'batch':
        print('[CodonPrime] Running in BATCH mode')

        inp_dir = Path(args.input_dir).resolve()
        inp_fname = args.input_fname
        out_dir = Path(args.output_dir).resolve()
        print('Output directory:', out_dir)

        run_ids = list(range(5)) if args.use_5folds else [0]
        num_proc = min(args.cores if args.cores else 3, 3)

        parallel_batch_analysis(inp_dir, inp_fname, out_dir, num_proc,
                                nicking=args.nicking, ngsprimer=args.ngsprimer, run_ids=run_ids)

        # ── Optional summarization ──
        if args.summarize:
            print(f"[CodonPrime] Summarizing top {args.summarize_number} scoring pegRNAs (HEK only)...")
            current_time = time.strftime("%Y%m%d_%H%M")
            summary_filename = f"{current_time}_summary_HEK_batch_summary.csv"
            summarize_top_scoring(out_dir, summary_filename, celltype='HEK', top_n=args.summarize_number)
            print(f"[CodonPrime] Summary written to: {summary_filename}")

        print("[CodonPrime] Batch processing complete!")

    else:
        print('Please specify how to run CodonPrime: either "single" or "batch"')
