"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21

CodonPrime pegRNA design (substitutions only).

Input contexts are already oriented by pypegpermuter.py. Both genomic
strands are supplied as separate contexts; this module searches only the
forward orientation of each context. No additional 5' G is added.

This module generates and validates sequences. Compatibility wrappers
delegate feature extraction and prediction to the shared CodonPrime pipeline.
Coordinates in target windows are zero-based and end-exclusive, except
edit_pos (one-based from the nick).
"""

import re
import warnings
from numbers import Integral

import pandas as pd
from Bio.Seq import Seq


# Existing design parameters.
PBSlengthrange = range(7, 16)
RToverhanglengthrange = range(3, 20)
windowsize_max = 25
WIDE_WINDOW_LEN = 74
WINDOW_UPSTREAM = 5
length_limit = 40

RAW_INPUT_COLUMNS = [
    "wide_initial_target", "wide_mutated_target", "sgRNA", "pbs", "rtt",
    "edit_len", "edit_pos", "edit_type", "designed_protospacer_start",
    "designed_edit_index",
]

# Preserve the design columns used by the existing toolkit and CLI.
DESIGN_COLUMNS = [
    "AA_reference", "Input_Sequence", "Original_Sequence", "Edited_Sequence",
    "Mutation_Type", "Correction_Type", "Correction_Length", "Original_base",
    "Edited_base", *RAW_INPUT_COLUMNS, "PBS_rc", "PBS", "RTT_rc", "RTT",
    "RHA_rc", "RHA", "Extension_rc", "Extension", "Scaffold_Optimized",
    "pegRNA", "Editor_Variant", "protospacerlocation_only_initial",
    "PBSlocation", "RT_initial_location", "RT_mutated_location",
    "Editing_Position", "deepeditposition", "deepeditposition_lst",
    "RHA_startposition",
]
NICKING_COLUMNS = [
    "Nicking-Protospacer", "Nicking-Position-to-edit", "PE3b",
    "Nicking-PAMdisrupt",
]


def isDNA(sequence):
    """Validate DNA sequence characters (case-insensitive)."""
    if not isinstance(sequence, str) or set(sequence.upper()) - set("ACGT"):
        raise ValueError("Non-DNA bases detected. Please use only A, C, G, T.")
    return True


def primesequenceparsing(sequence):
    """Parse LEFT(WT/MUT)RIGHT for a nonempty equal-length substitution.

    The bracketed span starts and ends at changed bases, as in contexts
    trimmed by pypegpermuter.fix_vc. Unchanged internal bases are allowed.
    Edited_Sequence marks only changed bases in lowercase.
    The return signature is unchanged from the original implementation.
    """
    if not isinstance(sequence, str):
        raise ValueError("editseq must be a DNA string.")
    sequence = "".join(sequence.split()).upper()
    match = re.fullmatch(r"([ACGT]*)\(([ACGT]+)/([ACGT]+)\)([ACGT]*)", sequence)
    if match is None:
        raise ValueError("Expected LEFT(WT/MUT)RIGHT with one substitution and only A/C/G/T.")
    five_prime_seq, original_base, edited_base, three_prime_seq = match.groups()
    if len(original_base) != len(edited_base):
        raise ValueError("Only equal-length nucleotide substitutions are supported.")
    if original_base == edited_base:
        raise ValueError("WT and edited bases are identical; no substitution specified.")
    if original_base[0] == edited_base[0] or original_base[-1] == edited_base[-1]:
        raise ValueError("Trim unchanged flanking bases from the bracketed edit.")
    correction_length = len(original_base)
    if correction_length > length_limit:
        raise ValueError(f"Replacement exceeds the {length_limit}-nt edit length limit.")
    mutation_type = "1bpReplacement" if correction_length == 1 else "MultibpReplacement"
    original_seq = five_prime_seq + original_base + three_prime_seq
    edited_seq = five_prime_seq + "".join(
        new if old == new else new.lower()
        for old, new in zip(original_base, edited_base)
    ) + three_prime_seq
    return (
        original_base, edited_base, original_seq, edited_seq,
        len(five_prime_seq), len(three_prime_seq), mutation_type,
        correction_length, five_prime_seq[-1:], three_prime_seq[:1],
    )


def editorcharacteristics(editor):
    """Keep the original editor configuration and return signature."""
    if editor != "PE2-NGG":
        raise ValueError(f"Unsupported editor: {editor!r}. Expected PE2-NGG.")
    PAM = "(?=GG)"
    numberN = 1
    PAM_length = 3
    variant = "PE2-NGG"
    protospacerlength = 20
    PAM_side = "right"
    primescaffoldseq = "GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC"
    return PAM, numberN, variant, protospacerlength, PAM_side, primescaffoldseq, PAM_length


def multideepeditpositionfunc(originalbases, editedbases, deepeditposition):
    """Return the zero-based coordinates of the actual changed bases."""
    if len(originalbases) != len(editedbases):
        raise ValueError("Only equal-length substitutions are supported.")
    return [deepeditposition + i for i, (a, b) in enumerate(
        zip(originalbases.upper(), editedbases.upper())) if a != b]


def nickingguide(original_seq, PAMposition, protospacerlength):
    """Legacy helper; PAMposition is the first G in NGG."""
    end = PAMposition - 1
    start = end - protospacerlength
    return original_seq[start:end], original_seq[start - 4:end + 6]


def validate_pegRNA_design(row):
    """Check substitution geometry and sequence consistency without models.

    Raises ValueError on an invalid candidate. Returns True on success.
    This checks the supplied oriented target, not biological efficacy or
    upstream codon-permutation correctness.
    """
    wt = row["wide_initial_target"].upper()
    mut = row["wide_mutated_target"].upper()
    sgRNA = row["sgRNA"].upper()
    pbs = row["pbs"].upper()
    rtt = row["rtt"].upper()
    s = row["designed_protospacer_start"]
    e = row["designed_edit_index"]
    edit_len = row["edit_len"]
    edit_pos = row["edit_pos"]
    for seq in (wt, mut, sgRNA, pbs, rtt):
        isDNA(seq)
    if len(wt) != WIDE_WINDOW_LEN or len(mut) != WIDE_WINDOW_LEN:
        raise ValueError("WT and MUT windows must both have WIDE_WINDOW_LEN bases.")
    if row["edit_type"] != "Sub" or not 1 <= edit_len <= length_limit:
        raise ValueError("Invalid substitution type or length.")
    if len(sgRNA) != 20 or not 0 <= s <= len(wt) - 23:
        raise ValueError("Invalid 20-nt protospacer coordinates.")
    if wt[s:s + 20] != sgRNA or wt[s + 21:s + 23] != "GG":
        raise ValueError("Spacer or NGG PAM does not match the WT target.")
    nick = s + 17
    pbs_start = nick - len(pbs)
    rt_end = nick + len(rtt)
    if not (0 <= pbs_start < nick <= e < e + edit_len <= rt_end <= len(wt)):
        raise ValueError("PBS, edit or RTT is outside its required target coordinates.")
    if edit_pos != e - nick + 1:
        raise ValueError("edit_pos must be one-based and RTT-relative.")
    if str(Seq(pbs).reverse_complement()) != wt[pbs_start:nick]:
        raise ValueError("PBS reverse complement does not match the WT target.")
    if str(Seq(rtt).reverse_complement()) != mut[nick:rt_end]:
        raise ValueError("RTT reverse complement does not match the MUT target.")
    differences = multideepeditpositionfunc(wt, mut, 0)
    if not differences or differences[0] != e or differences[-1] != e + edit_len - 1:
        raise ValueError("Substitution span does not match WT/MUT differences.")
    if differences != row["deepeditposition_lst"]:
        raise ValueError("Changed-base coordinates do not match WT/MUT differences.")
    if wt[:nick] + str(Seq(rtt).reverse_complement()) + wt[rt_end:] != mut:
        raise ValueError("RTT does not reconstruct the complete intended mutant target.")
    if row["RHA_rc"].upper() != mut[e + edit_len:rt_end]:
        raise ValueError("RTT homology region does not match the downstream mutant target.")
    if row["RHA_startposition"] != e + edit_len:
        raise ValueError("Incorrect homology-region start.")
    if row["pegRNA"].upper() != sgRNA + row["Scaffold_Optimized"].upper() + rtt + pbs:
        raise ValueError("Incorrect spacer-scaffold-RTT-PBS assembly.")
    return True


def pegRNA_searching(
    dfrow,
    editor="PE2-NGG",
    PBSlength_variants=PBSlengthrange,
    RTseqoverhang_variants=RToverhanglengthrange,
    windowsize=windowsize_max,
    include_nicking=True,
):
    """Generate pegRNAs from one already oriented substitution context.

    Input: mapping/Series (or one-row DataFrame) with editseq, sequence_name.
    Returns: (name, pegRNA_dataframe, legacy_nicking_dataframe).
    The existing nick-to-first-edit search range (0..windowsize, zero-based)
    is preserved. Candidates outside the fixed target windows are skipped.
    No model-specific feature calculations or prediction are performed.

    Optional nicking output preserves the old position-based annotations
    for compatibility only. It is not a validated PE3/PE3b pairing or score.
    """
    if isinstance(dfrow, pd.DataFrame):
        if len(dfrow) != 1:
            raise ValueError("pegRNA_searching expects exactly one context.")
        dfrow = dfrow.iloc[0]
    sequence = dfrow["editseq"]
    name = dfrow["sequence_name"]
    (original_base, edited_base, original_seq, edited_seq,
     editposition_left, editposition_right, mutation_type, correction_length,
     _, _) = primesequenceparsing(sequence)
    sequence = "".join(sequence.split()).upper()
    # Retain the original minimum-flank threshold (99 bases).
    if min(editposition_left, editposition_right) < 99:
        raise ValueError("Insufficient flanking sequence: need at least 99 nt on both sides.")
    if not isinstance(windowsize, Integral) or isinstance(windowsize, bool) or windowsize < 0:
        raise ValueError("windowsize must be a nonnegative integer.")
    PBSlength_variants = tuple(PBSlength_variants)
    RTseqoverhang_variants = tuple(RTseqoverhang_variants)
    for label, values in (("PBS", PBSlength_variants), ("RT overhang", RTseqoverhang_variants)):
        if not values or any(not isinstance(v, Integral) or isinstance(v, bool) or v <= 0 for v in values):
            raise ValueError(f"{label} lengths must be nonempty positive integer values.")
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate {label} lengths supplied.")

    PAM, numberN, variant, protospacerlength, _, primescaffoldseq, _ = editorcharacteristics(editor)
    editposition = editposition_left
    edit_end = editposition + correction_length
    rows = []
    nicking_rows = []
    # These metadata are copied only if the caller supplies them; gene
    # sense is not equivalent to genomic reference strand.
    strand_metadata = {key: dfrow[key] for key in ("sequence_is_sense", "genomic_strand") if key in dfrow}
    skipped = 0

    # Preserve the existing optional nicking output, without scoring it.
    if include_nicking:
        for m in re.finditer(PAM, edited_seq.upper()):
            p = m.start()
            if not 25 <= p < len(edited_seq) - 4:
                continue
            editednickpos_to_edit = p - numberN - 3 - editposition
            nproto, _ = nickingguide(edited_seq, p, protospacerlength)
            pe3b = "PE3b" if -5 <= editednickpos_to_edit <= 16 and editednickpos_to_edit != -3 else "No_PE3b"
            pam_disrupt = "Nicking_PAM_disrupt" if editednickpos_to_edit in (-5, -4) else "No_nicking_PAM_disrupt"
            nicking_rows.append({
                "Nicking-Protospacer": nproto,
                "Nicking-Position-to-edit": editednickpos_to_edit,
                "PE3b": pe3b,
                "Nicking-PAMdisrupt": pam_disrupt,
            })

    # pypegpermuter.py supplies both genomic orientations separately.
    # All coordinates below are on the supplied PAM-containing strand.
    for m in re.finditer(PAM, original_seq):
        x = m.start()  # first G of NGG
        if not 25 <= x < len(original_seq) - 4:
            continue
        protospacer_end = x - numberN
        protospacer_start = protospacer_end - protospacerlength
        start = protospacer_end - 3  # nick / first RTT base
        if not 0 <= editposition - start <= windowsize:
            continue
        protospacer = original_seq[protospacer_start:protospacer_end]
        window_start = protospacer_start - WINDOW_UPSTREAM
        window_end = window_start + WIDE_WINDOW_LEN
        if window_start < 0 or window_end > len(original_seq) or edit_end > window_end:
            skipped += len(PBSlength_variants) * len(RTseqoverhang_variants)
            continue
        wide_initial_target = original_seq[window_start:window_end]
        wide_mutated_target = edited_seq[window_start:window_end]
        startposition = protospacer_start - window_start
        deepeditposition = editposition - window_start
        deepeditlist = multideepeditpositionfunc(original_base, edited_base, deepeditposition)
        nick = start - window_start

        # Keep the original PBS-major / RHA-minor candidate order.
        for pbs_length in PBSlength_variants:
            pbs_start = start - pbs_length
            if pbs_start < window_start:
                skipped += len(RTseqoverhang_variants)
                continue
            PBSseq = original_seq[pbs_start:start]
            PBSrev = str(Seq(PBSseq).reverse_complement())
            for rto in RTseqoverhang_variants:
                stop = edit_end + rto
                if stop > window_end:
                    skipped += 1
                    continue
                RTseq = edited_seq[start:stop]
                RTseq_rev = str(Seq(RTseq).reverse_complement())
                RToverhang = edited_seq[edit_end:stop]
                RToverhang_rev = str(Seq(RToverhang).reverse_complement())
                rt_loc = [nick, stop - window_start]
                row = {
                    "AA_reference": name,
                    "Input_Sequence": sequence,
                    "Original_Sequence": original_seq,
                    "Edited_Sequence": edited_seq,
                    "Mutation_Type": mutation_type,
                    "Correction_Type": "Replacement",
                    "Correction_Length": correction_length,
                    "Original_base": original_base,
                    "Edited_base": edited_base,
                    # Raw model input, independent of feature extraction.
                    "wide_initial_target": wide_initial_target,
                    "wide_mutated_target": wide_mutated_target,
                    "sgRNA": protospacer,
                    "pbs": PBSrev,
                    "rtt": RTseq_rev,
                    "edit_len": correction_length,
                    "edit_pos": editposition - start + 1,
                    "edit_type": "Sub",
                    "designed_protospacer_start": startposition,
                    "designed_edit_index": deepeditposition,
                    # Legacy sequence and coordinate columns.
                    "PBS_rc": PBSseq,
                    "PBS": PBSrev,
                    "RTT_rc": RTseq,
                    "RTT": RTseq_rev,
                    "RHA_rc": RToverhang,
                    "RHA": RToverhang_rev,
                    "Extension_rc": PBSseq + RTseq,
                    "Extension": RTseq_rev + PBSrev,
                    "Scaffold_Optimized": primescaffoldseq,
                    "pegRNA": protospacer + primescaffoldseq + RTseq_rev + PBSrev,
                    "Editor_Variant": variant,
                    "protospacerlocation_only_initial": [startposition, startposition + protospacerlength],
                    "PBSlocation": [pbs_start - window_start, nick],
                    "RT_initial_location": rt_loc.copy(),
                    "RT_mutated_location": rt_loc.copy(),
                    "Editing_Position": editposition - start,  # legacy zero-based value
                    "deepeditposition": deepeditposition,
                    "deepeditposition_lst": deepeditlist.copy(),
                    "RHA_startposition": deepeditlist[-1] + 1,
                    **strand_metadata,
                }
                validate_pegRNA_design(row)
                rows.append(row)
    if skipped:
        warnings.warn(f"{name}: skipped {skipped} candidates outside the fixed target windows.", RuntimeWarning, stacklevel=2)
    return (
        name,
        pd.DataFrame(rows, columns=DESIGN_COLUMNS + list(strand_metadata)),
        pd.DataFrame(nicking_rows, columns=NICKING_COLUMNS),
    )


# =============================================================
# Stage 2: Feature extraction (shared training/inference implementation)
# =============================================================

def compute_pegRNA_features(df):
    """Extract unnormalized features using the shared CodonPrime pipeline.

    Accepts the output of pegRNA_searching. No training scaler or model
    checkpoint is needed at this stage. Keep legacy GC column names for
    callers that still expect them.
    """
    if df.empty:
        return df.copy()

    from .data_preprocess import SeqInfoExtractor, SeqFeatExtractor
    from .predict_outcome import CodonPrimeModel

    scaffold = editorcharacteristics("PE2-NGG")[5]
    codonprime_model = CodonPrimeModel(
        device="cpu",
        wsize=40,
        seqinfo_extractor=SeqInfoExtractor(),
        seqfeat_extractor=SeqFeatExtractor(scaffold=scaffold),
    )
    out = codonprime_model._build_feature_df_from_raw(df)

    # Column-name compatibility only; the old triage model still needs
    # validation against the new feature definitions before use.
    out["nGC_RHA"] = out["nGC_RToverhang"]
    out["fGC_RHA"] = out["fGC_RToverhang"]
    return out


# =============================================================
# Stage 3: CodonPrimeTX inference (shared scaler and dataloader)
# =============================================================

def model_predicting(peg_df, run_ids, model_root_dir):
    """Predict from Stage 2 features, without extracting them again.

    model_root_dir must contain ClinVar_scaler.pkl and the selected run_N
    directories. The output retains the design/feature columns, per-run
    predictions, ensemble mean/std and the legacy CLI ranking column.
    """
    if peg_df.empty:
        return peg_df.copy()

    from pathlib import Path
    import numpy as np
    from .predict_outcome import CodonPrimeModel
    from .utilities import ReaderWriter, get_device

    run_ids = list(run_ids)
    if (not run_ids or len(set(run_ids)) != len(run_ids)
            or any(not isinstance(i, Integral) or isinstance(i, bool)
                   or i not in range(5) for i in run_ids)):
        raise ValueError("run_ids must contain distinct run numbers from 0 to 4.")

    model_root_dir = Path(model_root_dir)
    scaler_path = model_root_dir / "ClinVar_scaler.pkl"
    if not scaler_path.is_file():
        raise FileNotFoundError(scaler_path)
    normalizer_info = ReaderWriter.read_data(str(scaler_path))
    codonprime_model = CodonPrimeModel(
        device=get_device(True, 0),
        wsize=40,
        normalizer_dict=normalizer_info["normalizer_dict"],
    )
    if (list(normalizer_info["feature_list"]) != codonprime_model.seqfeat_list
            or list(normalizer_info["extra_seqfeat_cols"]) != codonprime_model.extra_seqfeat_cols):
        raise ValueError("ClinVar scaler feature schema does not match CodonPrimeTX.")

    peg_df = peg_df.copy().reset_index(drop=True)
    if "seq_id" not in peg_df:
        peg_df["seq_id"] = [f"seq_{i}" for i in range(len(peg_df))]
    if peg_df["seq_id"].isna().any() or not peg_df["seq_id"].is_unique:
        raise ValueError("seq_id must be unique and nonmissing.")

    # Features were already computed in Stage 2. Normalize and construct
    # the dataloader once, then reuse it for each selected checkpoint.
    dloader, df_proc, feature_names = codonprime_model.prepare_data(
        df=peg_df, y_ref=[], batch_size=512, return_processed_df=True,
    )
    if list(feature_names) != codonprime_model.expected_seqfeat_colnames:
        raise ValueError("Prediction tensor feature order mismatch.")
    if (not df_proc["seq_id"].is_unique
            or set(df_proc["seq_id"]) != set(peg_df["seq_id"])):
        raise ValueError("Preprocessing changed the input sequence IDs.")
    out = df_proc.set_index("seq_id").loc[peg_df["seq_id"]].reset_index()

    run_cols = []
    for run_idx in run_ids:
        model_dir = model_root_dir / f"run_{run_idx}"
        name = f"CodonPrimeTX_run_{run_idx}"
        pred_df = codonprime_model.predict_from_dloader(
            dloader, model_dir=str(model_dir), y_ref=[name],
        )
        if (not pred_df["seq_id"].is_unique
                or set(pred_df["seq_id"]) != set(out["seq_id"])):
            raise ValueError(f"Prediction IDs do not match input IDs for run {run_idx}.")
        col = f"pred_{name}"
        out[col] = out["seq_id"].map(pred_df.set_index("seq_id")[col])
        run_cols.append(col)

    if not np.isfinite(out[run_cols].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite CodonPrimeTX predictions.")
    out["pred_CodonPrimeTX_mean"] = out[run_cols].mean(axis=1)
    out["pred_CodonPrimeTX_std"] = (
        out[run_cols].std(axis=1) if len(run_cols) > 1 else 0.0
    )
    # Legacy CLI ranking/output alias; not a separate AA-edit prediction head.
    out["pred_AAedit"] = out["pred_CodonPrimeTX_mean"]
    return out
