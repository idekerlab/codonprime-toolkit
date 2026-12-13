"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21
"""

import re
import itertools
import os
import pandas as pd
import numpy as np
from scipy import stats
from prettytable import PrettyTable
from tqdm import tqdm
from Bio import pairwise2
from Bio.pairwise2 import format_alignment
from Bio.Seq import Seq
import time
import argparse
import warnings
from Bio import BiopythonDeprecationWarning
from pathlib import Path

from Bio.SeqUtils import gc_fraction
from Bio.SeqUtils import MeltingTemp as mt
from Bio.SeqUtils.MeltingTemp import Tm_Wallace
from RNA import fold_compound
from genet.predict.Nuclease import SpCas9


class SeqInfoExtractor:
    """
    Sequence information extractor.

    Input sequence convention:
    - All nucleotide sequences are written in the 5' to 3' direction.
    - wide_initial_target and wide_mutated_target are oriented along
      the PAM-containing (nicked) DNA strand.
    - sgRNA is the original spacer sequence encoded in the pegRNA.
    - pbs and rtt are the actual PBS and RTT sequences encoded in
      the pegRNA, in pegRNA orientation.
    - The pegRNA architecture is:
      5'-sgRNA-scaffold-RTT-PBS-3'.

    Important sgRNA convention:
    - sgRNA is kept as the original vector/pegRNA guide sequence.
    - If sgRNA has an added 5' base that is not present in the WT target,
      sgRNA is NOT modified.
    - sgRNA_5G_added is marked True when sgRNA[1:] is found on the WT target.
    - protospacerlocation_only_initial uses sgRNA[1:] only when
      sgRNA_5G_added == True.
    - Tm, MFE, SpCas9, and other vector/pegRNA features should use
      the original sgRNA.

    Naming convention:
    - sgRNA is the original vector/pegRNA guide sequence.
    - PBS, RTT, wtRTT, RToverhang, and ext are in pegRNA orientation.
    - PBS_rc, RTT_rc, wtRTT_rc, RToverhang_rc, and ext_rc are in
      target-sequence orientation.
    - PBS_rc is the reverse complement of PBS.
    - RTT_rc is the reverse complement of RTT.
    - ext = RTT + PBS.
    - ext_rc = PBS_rc + RTT_rc.

    Orientation handling:
    - Input pbs and rtt must already be in pegRNA orientation.
    - No automatic orientation inference is performed.
    - Sequence matching is used for validation, not orientation conversion.

    Coordinate convention:
    - deepeditposition and deepeditposition_lst are 0-based.
    - All sequence locations are [start, end], 0-based, end-exclusive.
    - edit_pos, edit_pos_lst, and RToverhang_rc_starting_pos are
      1-based and RTT-relative.
    - When slicing with edit_pos-style values, convert to 0-based internally.

    PBS/RTT location convention:
    - Assumes standard SpCas9 nick positioning.
    - Nick position = protospacer end - 3.
    - PBS_rc ends at the nick site on the WT target.
    - RTT_rc starts at the nick site on the MUT target.
    - WT and MUT share the same upstream coordinate system.

    Optional inputs:
    - designed_protospacer_start is a zero-based WT guide coordinate.
    - designed_edit_index is a 0-based full-target editing coordinate.
    - When provided for insertions or deletions, it is used instead of
      the first-mismatch position to resolve indel position ambiguity.
    """

    REQUIRED_INPUT_COLS = [
        "wide_initial_target",
        "wide_mutated_target",
        "sgRNA",
        "pbs",
        "rtt",
        "edit_len",
        "edit_pos",
        "edit_type",
    ]

    @staticmethod
    def clean_seq(seq):
        if pd.isna(seq):
            return ""

        seq = str(seq).upper().replace(" ", "").replace("\n", "")

        return "" if seq == "NAN" else seq

    @staticmethod
    def rc(seq):
        seq = SeqInfoExtractor.clean_seq(seq)

        if seq == "":
            return np.nan

        return str(Seq(seq).reverse_complement())

    @staticmethod
    def get_element_location(target_seq, query_seq):
        target_seq = SeqInfoExtractor.clean_seq(target_seq)
        query_seq = SeqInfoExtractor.clean_seq(query_seq)

        if target_seq == "" or query_seq == "":
            return [np.nan, np.nan]

        start = target_seq.find(query_seq)

        if start == -1:
            return [np.nan, np.nan]

        return [start, start + len(query_seq)]

    @staticmethod
    def infer_sgRNA_target_status(row):
        wt = SeqInfoExtractor.clean_seq(
            row["wide_initial_target"]
        )

        sg = SeqInfoExtractor.clean_seq(
            row["sgRNA"]
        )

        if sg in wt:
            return pd.Series({
                "sgRNA_found_on_target": True,
                "sgRNA_5G_added": False,
            })

        sg_trimmed = sg[1:]

        if len(sg_trimmed) > 0 and sg_trimmed in wt:
            return pd.Series({
                "sgRNA_found_on_target": False,
                "sgRNA_5G_added": True,
            })

        return pd.Series({
            "sgRNA_found_on_target": False,
            "sgRNA_5G_added": False,
        })

    @staticmethod
    def get_sgRNA_for_location(row):
        sg = SeqInfoExtractor.clean_seq(row["sgRNA"])

        return (
            sg[1:]
            if bool(row.get("sgRNA_5G_added", False))
            else sg
        )

    def check_required_inputs(self, df):
        missing_cols = [
            col for col in self.REQUIRED_INPUT_COLS
            if col not in df.columns
        ]

        if missing_cols:
            raise ValueError(
                f"Missing required columns: {missing_cols}"
            )

        wt_len = (
            df["wide_initial_target"].astype(str).str.len()
        )

        mut_len = (
            df["wide_mutated_target"].astype(str).str.len()
        )

        print(
            f"Input check passed. "
            f"WT length: {wt_len.min()}-{wt_len.max()}, "
            f"MUT length: {mut_len.min()}-{mut_len.max()}."
        )

    def report_sgRNA_status(self, df):
        n_total = len(df)
        n_direct = int(df["sgRNA_found_on_target"].sum())
        n_added = int(df["sgRNA_5G_added"].sum())
        n_found = n_direct + n_added

        if n_direct == n_total:
            print(
                f"All sgRNAs ({n_total}/{n_total}) were found "
                f"directly on WT target sequences."
            )

        elif n_found == n_total:
            print(
                f"All sgRNAs ({n_total}/{n_total}) were found "
                f"on WT target sequences; "
                f"{n_added} sgRNAs have an added 5' base "
                f"and use sgRNA[1:] for location."
            )

        else:
            print(
                f"{n_found}/{n_total} sgRNAs were found "
                f"on WT target sequences; "
                f"{n_added} sgRNAs have an added 5' base "
                f"and use sgRNA[1:] for location."
            )

    # ========================================================
    # UPDATED: PBS/RTT orientation
    # ========================================================

    def finalize_pbs_rtt_orientation(self, df):
        """
        Input pbs and rtt must be in pegRNA orientation.

        PBS and RTT retain their original input orientation.
        PBS_rc and RTT_rc are in target-sequence orientation.

        No automatic orientation inference is performed.
        """

        df = df.copy()

        def fix_row(row):

            PBS = self.clean_seq(row["pbs"])
            RTT = self.clean_seq(row["rtt"])

            if not PBS or not RTT:
                raise ValueError(
                    f"Empty PBS or RTT: "
                    f"{row.get('seq_id', row.name)}"
                )

            PBS_rc = self.rc(PBS)
            RTT_rc = self.rc(RTT)

            return pd.Series([
                PBS,
                RTT,
                PBS_rc,
                RTT_rc
            ])

        df[[
            "PBS",
            "RTT",
            "PBS_rc",
            "RTT_rc"
        ]] = df.apply(
            fix_row,
            axis=1
        )

        df = df.drop(columns=["pbs", "rtt"])

        print(
            "PBS/RTT input orientation preserved. "
            "PBS_rc/RTT_rc generated for target mapping."
        )

        return df

    @staticmethod
    def convert_edit_type_to_correction_type(edit_type):
        edit_type = str(edit_type).lower()

        if "ins" in edit_type:
            return "Insertion"

        if "del" in edit_type:
            return "Deletion"

        if (
            "sub" in edit_type
            or "snp" in edit_type
            or "replacement" in edit_type
        ):
            return "Replacement"

        return np.nan

    # ========================================================
    # UPDATED: Resolve indel position ambiguity
    # ========================================================

    @staticmethod
    def extract_deepeditposition_info(row):
        """
        Infer substitution positions from sequence differences.

        For insertions and deletions:
        - Use designed_edit_index when provided.
        - Validate that the designed position reproduces
          the edited sequence.
        - Otherwise retain the original first-mismatch convention.
        """

        wt = SeqInfoExtractor.clean_seq(
            row["wide_initial_target"]
        )

        mut = SeqInfoExtractor.clean_seq(
            row["wide_mutated_target"]
        )

        edit_type = str(row["edit_type"]).lower()

        # ----------------------------------------------------
        # Replacement
        # ----------------------------------------------------

        if (
            "sub" in edit_type
            or "snp" in edit_type
            or "replacement" in edit_type
        ):

            diff_lst = [
                i for i, (w, m) in enumerate(zip(wt, mut))
                if w != m
            ]

            return pd.Series({
                "deepeditposition":
                    diff_lst[0] if diff_lst else np.nan,

                "deepeditposition_lst": diff_lst,
            })

        # ----------------------------------------------------
        # Insertion and deletion
        # ----------------------------------------------------

        if "ins" in edit_type or "del" in edit_type:

            designed_pos = row.get(
                "designed_edit_index",
                np.nan
            )

            # Prefer the original designed position

            if pd.notna(designed_pos):

                pos = int(designed_pos)
                edit_len = int(row["edit_len"])

                # Validate insertion

                if "ins" in edit_type:

                    valid = (
                        edit_len > 0
                        and len(mut) == len(wt) + edit_len
                        and 0 <= pos <= len(wt)
                        and mut[:pos] + mut[pos + edit_len:] == wt
                    )

                # Validate deletion

                else:

                    valid = (
                        edit_len > 0
                        and len(mut) == len(wt) - edit_len
                        and 0 <= pos <= len(wt) - edit_len
                        and wt[:pos] + wt[pos + edit_len:] == mut
                    )

                if float(designed_pos) != pos or not valid:

                    raise ValueError(
                        f"Invalid designed editing position: "
                        f"seq_id={row.get('seq_id', row.name)}, "
                        f"edit_type={edit_type}, "
                        f"edit_len={edit_len}, "
                        f"designed_pos={designed_pos}"
                    )

            # Preserve original behavior if the designed
            # coordinate is unavailable

            else:

                pos = 0

                while (
                    pos < min(len(wt), len(mut))
                    and wt[pos] == mut[pos]
                ):
                    pos += 1

            return pd.Series({
                "deepeditposition": pos,
                "deepeditposition_lst": [pos],
            })

        raise ValueError(
            f"Unknown edit_type: {row['edit_type']}"
        )

    @staticmethod
    def extract_original_and_edited_base(row):

        wt = SeqInfoExtractor.clean_seq(
            row["wide_initial_target"]
        )

        mut = SeqInfoExtractor.clean_seq(
            row["wide_mutated_target"]
        )

        edit_type = str(row["edit_type"]).lower()
        edit_len = int(row["edit_len"])
        pos = int(row["deepeditposition"])

        if "ins" in edit_type:

            return pd.Series({
                "original_base": "-",
                "edited_base": mut[pos:pos + edit_len]
            })

        if "del" in edit_type:

            return pd.Series({
                "original_base": wt[pos:pos + edit_len],
                "edited_base": "-"
            })

        if (
            "sub" in edit_type
            or "snp" in edit_type
            or "replacement" in edit_type
        ):

            diff_positions = row["deepeditposition_lst"]

            return pd.Series({
                "original_base": "".join(
                    [wt[i] for i in diff_positions]
                ),

                "edited_base": "".join(
                    [mut[i] for i in diff_positions]
                ),
            })

        raise ValueError(
            f"Unknown edit_type: {row['edit_type']}"
        )

    # ========================================================
    # NEW: Resolve PBS/RTT location ambiguity
    # ========================================================

    def resolve_protospacer_location(self, row):
        """Resolve the genomic guide location before mapping PBS and RTT.

        designed_protospacer_start, when provided, is a zero-based
        coordinate on the WT target. Otherwise preserve unique matches;
        resolve repeated matches only if one has an NGG PAM and matching
        nick-anchored PBS/RTT sequences. Never choose an arbitrary repeat.
        """
        wt = self.clean_seq(row["wide_initial_target"])
        mut = self.clean_seq(row["wide_mutated_target"])
        guide = self.get_sgRNA_for_location(row)
        seq_id = row.get("seq_id", row.name)

        if not guide:
            raise ValueError(f"Empty guide: {seq_id}")

        designed_start = row.get("designed_protospacer_start", np.nan)
        if pd.notna(designed_start):
            try:
                start = int(designed_start)
                if float(designed_start) != start:
                    raise ValueError("noninteger start")
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    f"Invalid designed protospacer start: {seq_id}"
                ) from exc

            end = start + len(guide)
            if not (0 <= start < end <= len(wt)) or wt[start:end] != guide:
                raise ValueError(
                    f"Designed protospacer does not match WT: {seq_id}"
                )
            # PBS/RTT geometry is validated in get_pbs_rtt_locations.
            # Explicit coordinates do not assume a particular PAM variant.
            return [start, end]

        starts = []
        start = wt.find(guide)
        while start != -1:
            starts.append(start)
            start = wt.find(guide, start + 1)

        if not starts:
            raise ValueError(f"Protospacer not found: {seq_id}")

        if len(starts) == 1:
            return [starts[0], starts[0] + len(guide)]

        pbs_rc = self.clean_seq(row["PBS_rc"])
        rtt_rc = self.clean_seq(row["RTT_rc"])
        valid = []

        for start in starts:
            end = start + len(guide)
            nick = end - 3
            pbs_start = nick - len(pbs_rc)
            rtt_end = nick + len(rtt_rc)
            pam = wt[end:end + 3]

            if (
                len(pam) == 3 and pam[1:] == "GG"
                and pbs_rc and rtt_rc
                and 0 <= pbs_start < nick <= len(wt)
                and 0 <= nick < rtt_end <= len(mut)
                and wt[:nick] == mut[:nick]
                and wt[pbs_start:nick] == pbs_rc
                and mut[nick:rtt_end] == rtt_rc
            ):
                valid.append([start, end])

        if len(valid) != 1:
            raise ValueError(
                f"Cannot resolve repeated protospacer: {seq_id}; "
                f"matches={starts}, valid_locations={valid}. "
                "Provide designed_protospacer_start."
            )

        return valid[0]

    def get_pbs_rtt_locations(self, row):
        """
        Determine PBS and RTT locations relative to the SpCas9 nick site.

        All locations are 0-based and end-exclusive.

        PBS_rc ends at the nick site on WT.
        RTT_rc starts at the nick site on MUT.

        Assumes:
        - Standard SpCas9 nick positioning.
        - WT and MUT are in PAM-containing strand orientation.
        - WT and MUT share the same upstream coordinate system.
        """

        wt = self.clean_seq(
            row["wide_initial_target"]
        )

        mut = self.clean_seq(
            row["wide_mutated_target"]
        )

        PBS_rc = self.clean_seq(
            row["PBS_rc"]
        )

        RTT_rc = self.clean_seq(
            row["RTT_rc"]
        )

        seq_id = row.get("seq_id", row.name)

        # ----------------------------------------------------
        # 1. Get protospacer location
        # ----------------------------------------------------

        proto_start, proto_end = (
            row["protospacerlocation_only_initial"]
        )

        if pd.isna(proto_start) or pd.isna(proto_end):

            raise ValueError(
                f"Protospacer not found: {seq_id}"
            )

        proto_start = int(proto_start)
        proto_end = int(proto_end)

        guide = self.get_sgRNA_for_location(row)

        if (
            not guide
            or wt[proto_start:proto_end] != guide
        ):

            raise ValueError(
                f"Invalid protospacer location: {seq_id}"
            )

        # Protospacer ambiguity was resolved before this validation.

        # ----------------------------------------------------
        # 2. Determine nick position
        # ----------------------------------------------------

        nick_pos = proto_end - 3

        # ----------------------------------------------------
        # 3. Determine PBS and RTT locations
        # ----------------------------------------------------

        pbs_start = nick_pos - len(PBS_rc)
        pbs_end = nick_pos

        rtt_start = nick_pos
        rtt_end = nick_pos + len(RTT_rc)

        # ----------------------------------------------------
        # 4. Validate sequence boundaries
        # ----------------------------------------------------

        if not (
            0 <= pbs_start < pbs_end <= len(wt)
            and
            0 <= rtt_start < rtt_end <= len(mut)
        ):

            raise ValueError(
                f"Invalid PBS/RTT boundaries: {seq_id}"
            )

        # WT and MUT must share the same sequence before nick

        if wt[:nick_pos] != mut[:nick_pos]:

            raise ValueError(
                f"WT/MUT upstream mismatch: {seq_id}"
            )

        # ----------------------------------------------------
        # 5. Validate PBS at its designed location
        # ----------------------------------------------------

        if wt[pbs_start:pbs_end] != PBS_rc:

            raise ValueError(
                f"PBS location mismatch: {seq_id}\n"
                f"PBS_rc: {PBS_rc}\n"
                f"WT region: {wt[pbs_start:pbs_end]}\n"
                f"Location: {[pbs_start, pbs_end]}"
            )

        # ----------------------------------------------------
        # 6. Validate RTT at its designed location
        # ----------------------------------------------------

        if mut[rtt_start:rtt_end] != RTT_rc:

            raise ValueError(
                f"RTT location mismatch: {seq_id}\n"
                f"RTT_rc: {RTT_rc}\n"
                f"MUT region: {mut[rtt_start:rtt_end]}\n"
                f"Location: {[rtt_start, rtt_end]}"
            )

        return pd.Series({
            "PBSlocation": [
                pbs_start,
                pbs_end
            ],

            "RT_mutated_location": [
                rtt_start,
                rtt_end
            ]
        })

    @staticmethod
    def get_RT_initial_location(row):

        mut_start, mut_end = row["RT_mutated_location"]

        if pd.isna(mut_start) or pd.isna(mut_end):

            return [np.nan, np.nan]

        edit_type = str(row["edit_type"]).lower()
        edit_len = int(row["edit_len"])
        deep_pos = int(row["deepeditposition"])

        if (
            "sub" in edit_type
            or "snp" in edit_type
            or "replacement" in edit_type
        ):

            return [mut_start, mut_end]

        if "ins" in edit_type:

            if mut_start <= deep_pos < mut_end:

                return [
                    mut_start,
                    mut_end - edit_len
                ]

            if mut_start > deep_pos:

                return [
                    mut_start - edit_len,
                    mut_end - edit_len
                ]

            return [mut_start, mut_end]

        if "del" in edit_type:

            if mut_start <= deep_pos <= mut_end:

                return [
                    mut_start,
                    mut_end + edit_len
                ]

            if mut_start > deep_pos:

                return [
                    mut_start + edit_len,
                    mut_end + edit_len
                ]

            return [mut_start, mut_end]

        return [np.nan, np.nan]

    @staticmethod
    def extract_wtRTT_rc(row):

        wt = SeqInfoExtractor.clean_seq(
            row["wide_initial_target"]
        )

        loc = row["RT_initial_location"]

        if not isinstance(loc, (list, tuple)) or len(loc) != 2:

            return ""

        start, end = loc

        if pd.isna(start) or pd.isna(end):

            return ""

        return wt[int(start):int(end)]

    @staticmethod
    def extract_edit_pos_lst(row):

        edit_type = str(row["edit_type"]).lower()

        if (
            "sub" in edit_type
            or "snp" in edit_type
            or "replacement" in edit_type
        ):

            wtRTT_rc = SeqInfoExtractor.clean_seq(
                row["wtRTT_rc"]
            )

            RTT_rc = SeqInfoExtractor.clean_seq(
                row["RTT_rc"]
            )

            return [
                i + 1
                for i, (w, m) in enumerate(
                    zip(wtRTT_rc, RTT_rc)
                )
                if w != m
            ]

        if "ins" in edit_type or "del" in edit_type:

            return [int(row["edit_pos"])]

        return []

    @staticmethod
    def extract_RToverhang_rc_starting_pos(row):

        edit_type = str(row["edit_type"]).lower()
        edit_pos_lst = row["edit_pos_lst"]
        edit_len = int(row["edit_len"])

        if (
            not isinstance(edit_pos_lst, list)
            or len(edit_pos_lst) == 0
        ):

            return np.nan

        if (
            "sub" in edit_type
            or "snp" in edit_type
            or "replacement" in edit_type
        ):

            return max(edit_pos_lst) + 1

        if "ins" in edit_type:

            return edit_pos_lst[0] + edit_len

        if "del" in edit_type:

            return edit_pos_lst[0]

        return np.nan

    def extract_RToverhang(self, row):

        RTT_rc = self.clean_seq(
            row["RTT_rc"]
        )

        start_1based = row[
            "RToverhang_rc_starting_pos"
        ]

        if RTT_rc == "" or pd.isna(start_1based):

            return pd.Series({
                "RToverhang_rc": "",
                "RToverhang": ""
            })

        start_0based = int(start_1based) - 1

        if start_0based < 0:

            return pd.Series({
                "RToverhang_rc": "",
                "RToverhang": ""
            })

        RToverhang_rc = RTT_rc[start_0based:]
        RToverhang = self.rc(RToverhang_rc)

        return pd.Series({
            "RToverhang_rc": RToverhang_rc,
            "RToverhang": RToverhang,
        })

    # ========================================================
    # Main sequence information extraction
    # ========================================================

    def extract_seqinfo(self, df):

        df = df.copy()

        self.check_required_inputs(df)

        # ----------------------------------------------------
        # 1. Clean input sequences
        # ----------------------------------------------------

        df["wide_initial_target"] = (
            df["wide_initial_target"].apply(self.clean_seq)
        )

        df["wide_mutated_target"] = (
            df["wide_mutated_target"].apply(self.clean_seq)
        )

        df["sgRNA"] = (
            df["sgRNA"].apply(self.clean_seq)
        )

        # ----------------------------------------------------
        # 2. Determine sgRNA status
        # ----------------------------------------------------

        df[[
            "sgRNA_found_on_target",
            "sgRNA_5G_added"
        ]] = df.apply(
            self.infer_sgRNA_target_status,
            axis=1,
        )

        self.report_sgRNA_status(df)

        # ----------------------------------------------------
        # 3. Standardize PBS/RTT naming and orientation
        # ----------------------------------------------------

        df = self.finalize_pbs_rtt_orientation(df)

        # ----------------------------------------------------
        # 4. Determine correction type and length
        # ----------------------------------------------------

        df["Correction_Type"] = (
            df["edit_type"].apply(
                self.convert_edit_type_to_correction_type
            )
        )

        df["Correction_Length"] = (
            df["edit_len"].astype(int)
        )

        df["Correction_Length_effective"] = (
            df["edit_len"].astype(int)
        )

        # ----------------------------------------------------
        # 5. Determine editing positions
        # ----------------------------------------------------

        df[[
            "deepeditposition",
            "deepeditposition_lst"
        ]] = df.apply(
            self.extract_deepeditposition_info,
            axis=1,
        )

        # For replacements, the effective length counts actual changed
        # nucleotides rather than the full designed correction span.
        # Insertions and deletions retain the designed indel length.
        replacement_mask = df["Correction_Type"].eq("Replacement")
        df.loc[replacement_mask, "Correction_Length_effective"] = (
            df.loc[replacement_mask, "deepeditposition_lst"].map(len)
        )

        # ----------------------------------------------------
        # 6. Extract original and edited nucleotides
        # ----------------------------------------------------

        df[[
            "original_base",
            "edited_base"
        ]] = df.apply(
            self.extract_original_and_edited_base,
            axis=1,
        )

        # ----------------------------------------------------
        # 7. Determine protospacer location
        # ----------------------------------------------------

        df["protospacerlocation_only_initial"] = df.apply(
            self.resolve_protospacer_location,
            axis=1,
        )

        # ----------------------------------------------------
        # 8. UPDATED: Determine PBS/RTT locations
        #    relative to the nick site
        # ----------------------------------------------------

        df[[
            "PBSlocation",
            "RT_mutated_location"
        ]] = df.apply(
            self.get_pbs_rtt_locations,
            axis=1
        )

        print(
            f"PBS and RTT locations validated: "
            f"{len(df)}/{len(df)}."
        )

        # ----------------------------------------------------
        # 9. Determine WT RTT location and sequence
        # ----------------------------------------------------

        df["RT_initial_location"] = df.apply(
            self.get_RT_initial_location,
            axis=1
        )

        df["wtRTT_rc"] = df.apply(
            self.extract_wtRTT_rc,
            axis=1
        )

        df["wtRTT"] = df["wtRTT_rc"].apply(
            lambda s: self.rc(s)
            if self.clean_seq(s) != "" else ""
        )

        # ----------------------------------------------------
        # 10. Determine RTT-relative editing positions
        # ----------------------------------------------------

        df["edit_pos_lst"] = df.apply(
            self.extract_edit_pos_lst,
            axis=1
        )

        # ----------------------------------------------------
        # 11. Extract RT overhang
        # ----------------------------------------------------

        df["RToverhang_rc_starting_pos"] = df.apply(
            self.extract_RToverhang_rc_starting_pos,
            axis=1,
        )

        df[[
            "RToverhang_rc",
            "RToverhang"
        ]] = df.apply(
            self.extract_RToverhang,
            axis=1,
        )

        # ----------------------------------------------------
        # 12. Construct extension sequences
        # ----------------------------------------------------

        df["ext"] = df.apply(
            lambda row:
                self.clean_seq(row["RTT"])
                + self.clean_seq(row["PBS"]),
            axis=1,
        )

        df["ext_rc"] = df.apply(
            lambda row:
                self.clean_seq(row["PBS_rc"])
                + self.clean_seq(row["RTT_rc"]),
            axis=1,
        )

        print("Finished extracting sequence information.")

        return df

# =============================================================
# Sequence feature extractor
# =============================================================

class SeqFeatExtractor:
    """
    Feature extractor for pegRNA / prime-editing sequence features.

    Expected input columns from SeqInfoExtractor:
    - sgRNA, PBS, RTT, wtRTT, RToverhang, ext
        are in pegRNA orientation.

    - PBS_rc, RTT_rc, wtRTT_rc, RToverhang_rc, ext_rc
        are in target-sequence orientation.

    Coordinate convention:
    - edit_pos_lst is 1-based and RTT-relative.
    - RToverhang_rc_starting_pos is 1-based and RTT_rc-relative.
    - deepeditposition is 0-based and target-sequence-relative.

    Notes:
    - RToverhangmatches is computed in target orientation using:
        RToverhang_rc + wide_mutated_target.
    - Tm/GC features are computed from pegRNA-orientation sequences.
    - MFE features are available but not automatically added.
    """

    def __init__(self, scaffold=""):
        self.scaffold = scaffold

    @staticmethod
    def clean_seq(seq):
        if pd.isna(seq):
            return ""

        seq = str(seq).upper().replace(" ", "").replace("\n", "")

        if seq == "NAN":
            return ""

        return seq

    @staticmethod
    def max_poly(seq, base):
        seq = SeqFeatExtractor.clean_seq(seq)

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
        seq = SeqFeatExtractor.clean_seq(seq)

        return seq.count("G") + seq.count("C")

    @staticmethod
    def safe_gc_fraction(seq):
        seq = SeqFeatExtractor.clean_seq(seq)

        if len(seq) == 0:
            return 0

        return (
            100
            * (seq.count("G") + seq.count("C"))
            / len(seq)
        )

    @staticmethod
    def safe_tm_nn(seq):
        seq = SeqFeatExtractor.clean_seq(seq)

        if len(seq) == 0:
            return np.nan

        try:
            return mt.Tm_NN(
                Seq(seq),
                nn_table=mt.DNA_NN1
            )

        except Exception:
            return np.nan

    @staticmethod
    def safe_tm_wallace(seq):
        seq = SeqFeatExtractor.clean_seq(seq)

        if len(seq) == 0:
            return np.nan

        try:
            return mt.Tm_Wallace(Seq(seq))

        except Exception:
            return np.nan

    @staticmethod
    def calculate_tm_mismatched(row):
        """
        Tm between RTT and wtRTT in pegRNA orientation.
        """

        RTT = SeqFeatExtractor.clean_seq(
            row.get("RTT", "")
        )

        wtRTT = SeqFeatExtractor.clean_seq(
            row.get("wtRTT", "")
        )

        if len(RTT) == 0 or len(wtRTT) == 0:
            return np.nan

        try:
            return mt.Tm_NN(
                Seq(RTT),
                c_seq=Seq(wtRTT),
                nn_table=mt.DNA_NN1
            )

        except Exception:

            mismatches = sum(
                1 for a, b in zip(RTT, wtRTT)
                if a != b
            )

            base_tm = SeqFeatExtractor.safe_tm_nn(RTT)

            if pd.isna(base_tm):
                return np.nan

            return base_tm - mismatches

    @staticmethod
    def calculate_mfe(seq, is_dna=True):
        """
        Minimum free energy folding.
        Requires ViennaRNA fold_compound.
        """

        seq = SeqFeatExtractor.clean_seq(seq)

        if len(seq) == 0:
            return None

        if is_dna:
            seq = str(Seq(seq).transcribe())

        fc = fold_compound(seq)
        _, mfe_value = fc.mfe()

        return mfe_value

    def add_lengths(self, df):

        df["RTlength"] = df["RTT"].apply(
            lambda s: len(self.clean_seq(s))
        )

        df["PBSlength"] = df["PBS"].apply(
            lambda s: len(self.clean_seq(s))
        )

        df["extlength"] = df["ext"].apply(
            lambda s: len(self.clean_seq(s))
        )

        df["RToverhanglength"] = df["RToverhang"].apply(
            lambda s: len(self.clean_seq(s))
        )

        return df

    def add_poly_features(self, df):

        for region in ["RTT", "PBS", "RToverhang"]:

            for base in ["A", "C", "G", "T"]:

                df[f"poly{base}_{region}"] = (
                    df[region].apply(
                        lambda s: self.max_poly(s, base)
                    )
                )

        return df

    def add_gc_features(self, df):

        df["nGC_PBS"] = df["PBS"].apply(
            self.gc_count
        )

        df["nGC_RTT"] = df["RTT"].apply(
            self.gc_count
        )

        df["nGC_ext"] = df["ext"].apply(
            self.gc_count
        )

        df["nGC_RToverhang"] = df["RToverhang"].apply(
            self.gc_count
        )

        df["nGC_edited_base"] = df["edited_base"].apply(
            self.gc_count
        )

        df["fGC_PBS"] = df["PBS"].apply(
            self.safe_gc_fraction
        )

        df["fGC_RTT"] = df["RTT"].apply(
            self.safe_gc_fraction
        )

        df["fGC_ext"] = df["ext"].apply(
            self.safe_gc_fraction
        )

        df["fGC_RToverhang"] = df["RToverhang"].apply(
            self.safe_gc_fraction
        )

        df["fGC_edited_base"] = df["edited_base"].apply(
            self.safe_gc_fraction
        )

        return df

    def add_tm_features(self, df):

        df["Tm_wtRTT_RTT"] = df.apply(
            self.calculate_tm_mismatched,
            axis=1
        )

        df["Tm_PBS"] = df["PBS"].apply(
            self.safe_tm_nn
        )

        df["Tm_RTT"] = df["RTT"].apply(
            self.safe_tm_nn
        )

        df["Tm_ext"] = df["ext"].apply(
            self.safe_tm_nn
        )

        df["Tm_RToverhang"] = df["RToverhang"].apply(
            self.safe_tm_nn
        )

        df["Tm_wtRTT"] = df["wtRTT"].apply(
            self.safe_tm_nn
        )

        return df

    def add_spcas9_score(self, df):

        sgRNA_30 = df["wide_initial_target"].apply(
            lambda s: self.clean_seq(s)[:30]
        )

        out = SpCas9().predict(sgRNA_30)

        df["DeepSpCas9_score"] = out["SpCas9"]

        return df

    def add_pam_feature(self, df):
        """
        PAM-proximal edit indicator.

        Uses edit_pos_lst, which is 1-based and RTT-relative.

        PAM = 1 if any edited position is 5 or 6.
        """

        df["PAM"] = df["edit_pos_lst"].apply(
            lambda lst: (
                1
                if isinstance(lst, list)
                and any(pos in [5, 6] for pos in lst)
                else 0
            )
        )

        return df

    def add_mfe_features(self, df):
        """
        Optional MFE features.
        Run this manually only when ViennaRNA is available.
        """

        df["MFE_1"] = df.apply(
            lambda row: self.calculate_mfe(
                "G" + self.clean_seq(row["sgRNA"])
            ),
            axis=1
        )

        df["MFE_2"] = df["RTT"].apply(
            self.calculate_mfe
        )

        df["MFE_3"] = df["PBS"].apply(
            self.calculate_mfe
        )

        df["MFE_4"] = df["ext"].apply(
            self.calculate_mfe
        )

        df["MFE_8"] = df["sgRNA"].apply(
            lambda s: self.calculate_mfe(
                self.clean_seq(s) + self.scaffold
            )
        )

        df["MFE_9"] = df["ext"].apply(
            lambda s: self.calculate_mfe(
                self.scaffold + self.clean_seq(s)
            )
        )

        df["MFE_10"] = df.apply(
            lambda row: self.calculate_mfe(
                self.clean_seq(row["sgRNA"])
                + self.scaffold
                + self.clean_seq(row["ext"])
            ),
            axis=1
        )

        return df

    @staticmethod
    def occurrences(string, sub):

        string = SeqFeatExtractor.clean_seq(string)
        sub = SeqFeatExtractor.clean_seq(sub)

        if len(string) == 0 or len(sub) == 0:
            return 0

        count = 0
        start = 0

        while True:

            start = string.find(sub, start) + 1

            if start > 0:
                count += 1

            else:
                return count

    def RToverhangmatches(
        self,
        RToverhang_rc,
        edited_seq,
        RT_mutated_location
    ):
        """
        Count overlapping RT overhang matches in the edited target.

        RT_mutated_location is 0-based and end-exclusive.
        RToverhang_rc is the terminal portion of RTT_rc.
        Search the intended overhang and up to 15 downstream bases.
        Include the intended match in the count.
        """
        RToverhang_rc = self.clean_seq(RToverhang_rc)
        edited_seq = self.clean_seq(edited_seq)

        if len(RToverhang_rc) == 0:
            return 0

        overhang_len = len(RToverhang_rc)
        rt_start, rt_end = parse_range(RT_mutated_location)

        # Convert to full mutated target coordinates.
        start_0based = rt_end - overhang_len

        if not (
            0 <= rt_start <= start_0based < rt_end <= len(edited_seq)
        ):
            raise ValueError(
                f"Invalid RT overhang location: "
                f"RT_mutated_location={RT_mutated_location}, "
                f"overhang_len={overhang_len}"
            )

        if edited_seq[start_0based:rt_end] != RToverhang_rc:
            raise ValueError(
                f"RT overhang sequence mismatch:\n"
                f"Expected: {RToverhang_rc}\n"
                f"Observed: {edited_seq[start_0based:rt_end]}"
            )

        search_window = edited_seq[start_0based:rt_end + 15]

        return self.occurrences(search_window, RToverhang_rc)

    def add_RToverhang_feature(self, df):
        """Add RToverhangmatches using full-target coordinates."""
        df["RToverhangmatches"] = df.apply(
            lambda row: self.RToverhangmatches(
                row["RToverhang_rc"],
                row["wide_mutated_target"],
                row["RT_mutated_location"]
            ),
            axis=1
        )

        return df

    def add_Tm_Wallace(self, df):
        """
        Wallace-rule Tm features.

        Uses pegRNA-orientation sequences:
        - sgRNA
        - ext
        - RTT
        - RToverhang
        - PBS
        """

        def compute_tm_wallace(row):

            protospacermt = self.safe_tm_wallace(
                row.get("sgRNA", "")
            )

            extensionmt = self.safe_tm_wallace(
                row.get("ext", "")
            )

            RTmt = self.safe_tm_wallace(
                row.get("RTT", "")
            )

            RToverhangmt = self.safe_tm_wallace(
                row.get("RToverhang", "")
            )

            PBSmt = self.safe_tm_wallace(
                row.get("PBS", "")
            )

            if row.get("original_base", "") == "-":

                original_base_mt = 0
                original_base_mt_nan = 1

            else:

                original_base_mt = self.safe_tm_wallace(
                    row.get("original_base", "")
                )

                original_base_mt_nan = 0

            if row.get("edited_base", "") == "-":

                edited_base_mt = 0
                edited_base_mt_nan = 1

            else:

                edited_base_mt = self.safe_tm_wallace(
                    row.get("edited_base", "")
                )

                edited_base_mt_nan = 0

            return pd.Series([
                protospacermt,
                extensionmt,
                RTmt,
                RToverhangmt,
                PBSmt,
                original_base_mt,
                edited_base_mt,
                original_base_mt_nan,
                edited_base_mt_nan
            ])

        tm_cols = [
            "protospacermt",
            "extensionmt",
            "RTmt",
            "RToverhangmt",
            "PBSmt",
            "original_base_mt",
            "edited_base_mt",
            "original_base_mt_nan",
            "edited_base_mt_nan"
        ]

        df[tm_cols] = df.apply(
            compute_tm_wallace,
            axis=1
        )

        return df


# =============================================================
# Utility functions for sequence alignment
# =============================================================

def get_char(seq):
    chars = list(seq)

    return pd.Series(chars)


def get_startend_pos(pos):

    if isinstance(pos, list):
        return [int(x) for x in pos]

    if isinstance(pos, tuple):
        return [int(x) for x in pos]

    if isinstance(pos, np.ndarray):
        return [int(x) for x in pos.tolist()]

    if isinstance(pos, str):
        return [
            int(x.strip())
            for x in pos.strip('[]').split(',')
            if x.strip()
        ]

    raise TypeError(
        f"Unsupported type for deepeditposition_lst: {type(pos)}"
    )


def parse_range(x):

    if isinstance(x, list):
        return [int(v) for v in x]

    if isinstance(x, tuple):
        return [int(v) for v in x]

    if isinstance(x, np.ndarray):
        return [int(v) for v in x.tolist()]

    if isinstance(x, str):
        return [
            int(v.strip())
            for v in x.strip('[]').split(',')
            if v.strip()
        ]

    return [-1, -1]


# =============================================================
# Manual WT and MUT sequence alignment
# =============================================================

def align_wt_mut_seqs_manual(sdf):

    if isinstance(sdf, pd.DataFrame):
        sdf = sdf.squeeze()

    correction_type = sdf['Correction_Type']

    if (
        'Correction_Length_effective' in sdf
        and not pd.isna(sdf['Correction_Length_effective'])
    ):

        correction_len = int(
            sdf['Correction_Length_effective']
        )

    else:

        correction_len = int(
            sdf['Correction_Length']
        )

    editpos_lst = get_startend_pos(
        sdf['deepeditposition_lst']
    )

    ewindow_st = int(editpos_lst[0])

    if correction_type in {'Insertion', 'Deletion'}:

        sdf['Correction_Length_effective'] = correction_len

    elif correction_type == 'Replacement':

        correction_len = len(editpos_lst)

        sdf['Correction_Length_effective'] = correction_len

    else:

        raise ValueError(
            f"Unknown Correction_Type: {correction_type}"
        )

    w = str(sdf['wide_initial_target']).upper()
    m = str(sdf['wide_mutated_target']).upper()

    # ---------------------------------------------------------
    # Insertion
    # ---------------------------------------------------------

    if correction_type == 'Insertion':

        w_repr = (
            w[:ewindow_st]
            + '-' * correction_len
            + w[ewindow_st:]
        )

        if (
            w[ewindow_st:]
            != m[ewindow_st + correction_len:]
        ):

            m_repr = m + '-' * correction_len

        else:

            m_repr = m

    # ---------------------------------------------------------
    # Deletion
    # ---------------------------------------------------------

    elif correction_type == 'Deletion':

        m_repr = (
            m[:ewindow_st]
            + '-' * correction_len
            + m[ewindow_st:]
        )

        if (
            w[ewindow_st + correction_len:]
            != m[ewindow_st:]
        ):

            w_repr = w + '-' * correction_len

        else:

            w_repr = w

    # ---------------------------------------------------------
    # Replacement
    # ---------------------------------------------------------

    else:

        w_repr = w
        m_repr = m

    sdf['wide_initial_target_align'] = w_repr
    sdf['wide_mutated_target_align'] = m_repr

    return sdf


# =============================================================
# Prime editing sequence processor
# =============================================================

class PESeqProcessor:

    def __init__(self):

        self.target_cols = [
            'seq_id',
            'wide_initial_target',
            'wide_mutated_target',
            'deepeditposition',
            'deepeditposition_lst',
            'Correction_Type',
            'Correction_Length',
            'Correction_Length_effective',
            'protospacerlocation_only_initial',
            'PBSlocation',
            'RT_initial_location',
            'RT_mutated_location'
        ]

    def _prepare_input_df(self, df):

        df = df.copy()

        if 'Correction_Length_effective' not in df.columns:

            df['Correction_Length_effective'] = (
                df['Correction_Length']
            )

        return df

    def align_seqs(
        self,
        df,
        init_seq_colname,
        mut_seq_colname
    ):

        df = df.copy()

        for colname in [
            init_seq_colname,
            mut_seq_colname
        ]:

            df[colname] = (
                df[colname].astype(str).str.upper()
            )

        tqdm.pandas(desc='aligning sequences')

        a_df = (
            df.groupby(by='seq_id')
            .progress_apply(align_wt_mut_seqs_manual)
        )

        a_df.reset_index(inplace=True, drop=True)

        df = df.drop(
            columns=['Correction_Length_effective'],
            errors='ignore'
        )

        r_df = pd.merge(
            left=df,
            right=a_df[
                [
                    'seq_id',
                    'wide_initial_target_align',
                    'wide_mutated_target_align',
                    'Correction_Length_effective'
                ]
            ],
            how='inner',
            on='seq_id'
        )

        return r_df

    def mark_annotations(self, df):

        col_name_map = {
            'protospacerlocation_only_initial': 'Protos',
            'PBSlocation': 'PBS',
            'RT_initial_location': 'RT_init',
            'RT_mutated_location': 'RT_mut'
        }

        df = df.copy()

        tcols = [
            'protospacerlocation_only_initial',
            'PBSlocation',
            'RT_initial_location',
            'RT_mutated_location'
        ]

        for colname in tqdm(
            tcols,
            total=len(tcols),
            desc='marking annotations'
        ):

            range_df = df[colname].apply(parse_range)

            start_pos = range_df.apply(
                lambda x: int(x[0])
            )

            stop_pos = range_df.apply(
                lambda x: int(x[-1])
            )

            df[f'start_{col_name_map[colname]}'] = start_pos

            df[f'end_{col_name_map[colname]}'] = stop_pos

            flag = False

            if colname == 'RT_initial_location':

                cond = (
                    df['Correction_Type'] == 'Insertion'
                )

                flag = True

            elif colname == 'RT_mutated_location':

                cond = (
                    df['Correction_Type'] == 'Deletion'
                )

                flag = True

            if flag:

                df.loc[
                    cond,
                    f'end_{col_name_map[colname]}'
                ] += (
                    df.loc[
                        cond,
                        'Correction_Length_effective'
                    ].astype(int)
                )

        cond = (
            (df['Correction_Type'] == 'Insertion')
            & (
                df['deepeditposition'].astype(int)
                < df['end_Protos']
            )
        )

        df.loc[cond, 'end_Protos'] = (
            df.loc[cond, 'end_Protos']
            + df.loc[
                cond,
                'Correction_Length_effective'
            ].astype(int)
        )

        range_df = df['deepeditposition_lst'].apply(
            parse_range
        )

        start_pos = range_df.apply(
            lambda x: int(x[0])
        )

        stop_pos = range_df.apply(
            lambda x: int(x[-1])
        )

        for seq_type in ('init', 'mut'):

            df[f'start_EWindow_{seq_type}'] = start_pos
            df[f'end_EWindow_{seq_type}'] = stop_pos

            if seq_type == 'init':

                cond = (
                    df['Correction_Type'] == 'Insertion'
                )

            else:

                cond = (
                    df['Correction_Type'] == 'Deletion'
                )

            df.loc[
                cond,
                f'end_EWindow_{seq_type}'
            ] += (
                df.loc[
                    cond,
                    'Correction_Length_effective'
                ].astype(int)
            )

            df.loc[
                ~cond,
                f'end_EWindow_{seq_type}'
            ] = (
                df.loc[
                    ~cond,
                    f'start_EWindow_{seq_type}'
                ]
            )

        df['start_EWindow_Protos'] = df['end_Protos']
        df['end_EWindow_Protos'] = df['end_Protos']

        cond = (
            (df['Correction_Type'] == 'Insertion')
            & (
                df['deepeditposition'].astype(int)
                < df['end_Protos']
            )
        )

        df.loc[
            cond,
            'start_EWindow_Protos'
        ] = (
            df.loc[
                cond,
                'deepeditposition'
            ].astype(int)
        )

        df.loc[
            cond,
            'end_EWindow_Protos'
        ] = (
            df.loc[cond, 'start_EWindow_Protos']
            + df.loc[
                cond,
                'Correction_Length_effective'
            ].astype(int)
        )

        return df

    def add_seq_annotations(
        self,
        data_df,
        num_cols,
        align_symbol
    ):

        data_df = data_df.copy()

        num_seqs = data_df.shape[0]

        tcolnames = [
            'Protos',
            'PBS',
            'RT_init',
            'RT_mut'
        ]

        for colname in tqdm(
            tcolnames,
            total=len(tcolnames),
            desc='creating annotation matrices'
        ):

            start_pos = (
                data_df[f'start_{colname}'].astype(int)
            )

            stop_pos = (
                data_df[f'end_{colname}'].astype(int)
            )

            arr = np.full(
                (num_seqs, num_cols),
                0
            )

            if colname in {
                'RT_init',
                'RT_mut',
                'Protos'
            }:

                if colname == 'Protos':

                    suffix = 'Protos'

                else:

                    suffix = colname.split('_')[-1]

                start_ewindow = (
                    data_df[
                        f'start_EWindow_{suffix}'
                    ].astype(int)
                )

                stop_ewindow = (
                    data_df[
                        f'end_EWindow_{suffix}'
                    ].astype(int)
                )

                for i in tqdm(
                    range(num_seqs),
                    total=num_seqs,
                    desc=f'adding annotation for {colname}'
                ):

                    r = int(start_pos.iloc[i])
                    c = int(stop_pos.iloc[i])

                    e = int(start_ewindow.iloc[i])
                    s = int(stop_ewindow.iloc[i])

                    arr[i, r:e] = 1
                    arr[i, e:s] = align_symbol
                    arr[i, s:c] = 1

            else:

                for i in tqdm(
                    range(num_seqs),
                    total=num_seqs,
                    desc=f'adding annotation for {colname}'
                ):

                    r = int(start_pos.iloc[i])
                    c = int(stop_pos.iloc[i])

                    arr[i, r:c] = 1

            arr_df = pd.DataFrame(arr)

            arr_df.columns = [
                f'{colname}{i}'
                for i in range(0, num_cols)
            ]

            data_df = pd.concat(
                [data_df, arr_df],
                axis=1
            )

        data_df['start_seq'] = data_df['start_Protos']

        data_df['end_seq'] = data_df['end_RT_mut']

        return data_df

    def split_matrices(self, df, num_cols):

        tcolnames = []

        for colname in [
            'Protos',
            'PBS',
            'RT_init'
        ]:

            tcolnames += [
                f'{colname}{i}'
                for i in range(0, num_cols)
            ]

        for colname in [
            'Protos',
            'PBS',
            'RT_init',
            'seq'
        ]:

            for prefix in ['start', 'end']:

                tcolnames += [
                    f'{prefix}_{colname}'
                ]

        proc_init_df = df[tcolnames]

        tcolnames = []

        for colname in [
            'PBS',
            'RT_mut'
        ]:

            tcolnames += [
                f'{colname}{i}'
                for i in range(0, num_cols)
            ]

        for colname in [
            'PBS',
            'RT_mut',
            'seq'
        ]:

            for prefix in ['start', 'end']:

                tcolnames += [
                    f'{prefix}_{colname}'
                ]

        proc_mut_df = df[tcolnames]

        return proc_init_df, proc_mut_df

    def process_init_mut_seq_visual(
        self,
        df,
        init_seq_colname,
        mut_seq_colname,
        align_symbol=2
    ):

        df = self._prepare_input_df(df)

        tdf = df[self.target_cols].copy()

        tdf = self.align_seqs(
            tdf,
            init_seq_colname,
            mut_seq_colname
        )

        tdf = self.mark_annotations(tdf)

        max_num_cols = (
            tdf[
                f'{init_seq_colname}_align'
            ].str.len().max()
        )

        tdf = self.add_seq_annotations(
            tdf,
            max_num_cols,
            align_symbol
        )

        return tdf

    def process_init_mut_seqs(
        self,
        df,
        init_seq_colname,
        mut_seq_colname,
        align_symbol=2
    ):

        seqid_colname = 'seq_id'

        df = self._prepare_input_df(df)

        tdf = df[self.target_cols].copy()

        tdf = self.align_seqs(
            tdf,
            init_seq_colname,
            mut_seq_colname
        )

        tdf = self.mark_annotations(tdf)

        max_num_cols = (
            tdf[
                f'{init_seq_colname}_align'
            ].str.len().max()
        )

        tdf = self.add_seq_annotations(
            tdf,
            max_num_cols,
            align_symbol
        )

        proc_init_df, proc_mut_df = self.split_matrices(
            tdf,
            max_num_cols
        )

        tqdm._instances.clear()

        pbar = tqdm(total=4)

        init_df, num_init_cols = self.process_perbase_df(
            tdf,
            seqid_colname,
            f'{init_seq_colname}_align'
        )

        pbar.update(1)

        mut_df, num_mut_cols = self.process_perbase_df(
            tdf,
            seqid_colname,
            f'{mut_seq_colname}_align'
        )

        pbar.update(2)

        proc_seq_init_df = pd.concat(
            [proc_init_df, init_df],
            axis=1
        )

        pbar.update(3)

        proc_seq_mut_df = pd.concat(
            [proc_mut_df, mut_df],
            axis=1
        )

        pbar.update(4)

        pbar.close()

        self.validate_df(proc_seq_init_df)
        self.validate_df(proc_seq_mut_df)

        return (
            tdf,
            proc_seq_init_df,
            num_init_cols,
            proc_seq_mut_df,
            num_mut_cols
        )

    def process_perbase_df(
        self,
        df,
        seqid_colname,
        seq_colname
    ):

        pbar = tqdm(total=4)

        baseseq_df = df[seq_colname].apply(get_char)

        num_cols = baseseq_df.shape[1]

        baseseq_df.columns = [
            f'B{i}'
            for i in range(0, num_cols)
        ]

        pbar.update(2)

        baseseq_letters_df = baseseq_df.copy()

        baseseq_letters_df.columns = [
            f'L{i}'
            for i in range(0, num_cols)
        ]

        baseseq_df.replace(
            ['A', 'C', 'T', 'G', '-', 'N'],
            [0, 1, 2, 3, 4, 5],
            inplace=True
        )

        baseseq_df = baseseq_df.fillna(5)

        baseseq_letters_df = (
            baseseq_letters_df.fillna('N')
        )

        pbar.update(3)

        base_df = pd.concat(
            [
                df[[seqid_colname, seq_colname]],
                baseseq_letters_df,
                baseseq_df
            ],
            axis=1
        )

        base_df.reset_index(
            inplace=True,
            drop=True
        )

        pbar.update(4)

        pbar.close()

        return base_df, num_cols

    def validate_df(self, df):

        assert df.isna().any().sum() == 0


# =============================================================
# DataFrame validation
# =============================================================

def validate_df(df):

    print(
        'number of NA:',
        df.isna().any().sum()
    )


# =============================================================
# Editing alignment validation
# =============================================================

def check_editing_alignment_correctness(
    df,
    correction_len_colname="Correction_Length_effective",
    strict=False
):

    viol_seqs = []

    for gr_id, gr in tqdm(df.groupby("seq_id")):

        sdf = gr.squeeze()

        correction_type = sdf["Correction_Type"]

        correction_len = int(
            sdf[correction_len_colname]
        )

        indx_positions = get_startend_pos(
            sdf["deepeditposition_lst"]
        )

        indx_pos = int(indx_positions[0])

        w_repr = sdf["wide_initial_target_align"]
        m_repr = sdf["wide_mutated_target_align"]

        try:

            # =================================================
            # Check aligned sequence lengths
            # =================================================

            note = "same_length"

            assert len(w_repr) == len(m_repr)

            # =================================================
            # Check upstream sequence identity
            # =================================================

            note = "edit_position"

            assert (
                w_repr[:indx_pos]
                == m_repr[:indx_pos]
            )

            # =================================================
            # Insertion and deletion
            # =================================================

            if correction_type in {
                "Insertion",
                "Deletion"
            }:

                if correction_type == "Insertion":

                    gap_seq = w_repr
                    other_seq = m_repr

                else:

                    gap_seq = m_repr
                    other_seq = w_repr

                # Check the intended alignment gap

                note = "correction_len"

                padding_str = gap_seq[
                    indx_pos:
                    indx_pos + correction_len
                ]

                assert (
                    padding_str
                    == "-" * correction_len
                )

                # Determine downstream comparison boundary

                downstream_start = (
                    indx_pos + correction_len
                )

                if strict:

                    # Check the entire downstream sequence

                    downstream_end = None

                    # No additional alignment gaps allowed

                    note = "unexpected_gaps"

                    assert (
                        gap_seq.count("-")
                        == correction_len
                    )

                    assert "-" not in other_seq

                else:

                    # Original behavior for fixed-length targets

                    downstream_end = (
                        len(w_repr) - correction_len
                    )

                # Check downstream sequence identity

                note = "downstream_mismatch"

                assert (
                    w_repr[
                        downstream_start:
                        downstream_end
                    ]
                    ==
                    m_repr[
                        downstream_start:
                        downstream_end
                    ]
                )

            # =================================================
            # Replacement
            # =================================================

            elif correction_type == "Replacement":

                note = "correction_len"

                assert (
                    len(indx_positions)
                    == correction_len
                )

                pos_set = set(indx_positions)

                for i in range(len(w_repr)):

                    if i in pos_set:

                        note = "edit_pos_!="

                        assert (
                            w_repr[i] != m_repr[i]
                        )

                    else:

                        note = "edit_pos_=="

                        assert (
                            w_repr[i] == m_repr[i]
                        )

            else:

                note = "unknown_correction_type"

                raise ValueError(
                    f"Unknown Correction_Type: "
                    f"{correction_type}"
                )

        except Exception:

            viol_seqs.append((
                gr_id,
                correction_type,
                correction_len,
                note
            ))

    viol_seqs_df = pd.DataFrame(
        viol_seqs,
        columns=[
            "seq_id",
            "correction_type",
            "correction_len",
            "issue"
        ]
    )

    return viol_seqs_df