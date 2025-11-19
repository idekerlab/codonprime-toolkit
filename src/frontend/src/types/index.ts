// Query builder types
export interface DirectQueryInput {
  /** Gene symbol, e.g. "KRAS" */
  gene: string;
  /** 1-based residue position */
  residueNumber: number;
  /** Desired amino acid at that position (single-letter code) */
  targetAminoAcid: string;
}

export interface ClinvarQueryInput {
  /** ClinVar Variation ID supplied by the user (numeric portion or full VCV string) */
  variationId: number | string;
}

export interface CosmicQueryInput {
  /** COSMIC GenomicMutationID or COSV accession entered by the user */
  mutationId: number | string;
}
