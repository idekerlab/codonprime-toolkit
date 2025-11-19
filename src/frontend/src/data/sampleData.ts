// Sample data loaded from the Python script output
import { SampleData } from "../types";

export const sampleData: SampleData = {
  test_summary: {
    total_tests: 1,
    successful_tests: 1,
    failed_tests: 0,
  },
  test_results: [
    {
      test_case: {
        name: "PIK3CA_R38C",
        identifier: "PIK3CA",
        res_number: 38,
        dest_aa: "C",
        description: "PIK3CA gene, residue 38, Arg to Cys mutation",
      },
      raw_results_count: 5,
      formatted_results: [
        {
          peg_id: "PIK3CA_38_C_0_5",
          sg_rna: "TGGTTATTAATGTAGCCTCA",
          pbs: "GTTATTAATGTAGCC",
          rtt: "TCGCAGAGGCATTCT",
          unedited_codon: "CGT",
          edited_codon: "TGC",
          aa_editing_efficiency: 19.4,
          nt_editing_efficiency: 18.7,
          type: "flex-codon",
          original_sequence: "TTATTAATGTAGCCTCACGG...",
          mutated_sequence: "TTATTAATGTAGCCTCACGG...",
          sequence_length: 220,
          gene: "PIK3CA",
          residue_number: 38,
          target_amino_acid: "C",
          design_index: 0,
        },
        {
          peg_id: "PIK3CA_38_C_0_3",
          sg_rna: "TGGTTATTAATGTAGCCTCA",
          pbs: "GTTATTAATGTAGCC",
          rtt: "TCGCATAGGCATTCTA",
          unedited_codon: "CGT",
          edited_codon: "TGC",
          aa_editing_efficiency: 15.4,
          nt_editing_efficiency: 15.3,
          type: "flex-codon",
          original_sequence: "TTATTAATGTAGCCTCACGG...",
          mutated_sequence: "TTATTAATGTAGCCTCACGG...",
          sequence_length: 220,
          gene: "PIK3CA",
          residue_number: 38,
          target_amino_acid: "C",
          design_index: 1,
        },
        {
          peg_id: "PIK3CA_38_C_0_4",
          sg_rna: "TGGTTATTAATGTAGCCTCA",
          pbs: "GTTATTAATGTAGCC",
          rtt: "TCGCACAGGCATTCTAA",
          unedited_codon: "CGT",
          edited_codon: "TGC",
          aa_editing_efficiency: 7.3,
          nt_editing_efficiency: 7.2,
          type: "flex-codon",
          original_sequence: "TTATTAATGTAGCCTCACGG...",
          mutated_sequence: "TTATTAATGTAGCCTCACGG...",
          sequence_length: 220,
          gene: "PIK3CA",
          residue_number: 38,
          target_amino_acid: "C",
          design_index: 2,
        },
        {
          peg_id: "PIK3CA_38_C_0_1",
          sg_rna: "TTATTAATGTAGCCTCACGG",
          pbs: "TGTAGCCTCA",
          rtt: "CAGAGGCATTCTAAA",
          unedited_codon: "CGT",
          edited_codon: "TGT",
          aa_editing_efficiency: 0.0,
          nt_editing_efficiency: 0.0,
          type: "strict-codon",
          original_sequence: "TTATTAATGTAGCCTCACGG...",
          mutated_sequence: "TTATTAATGTAGCCTCACGG...",
          sequence_length: 220,
          gene: "PIK3CA",
          residue_number: 38,
          target_amino_acid: "C",
          design_index: 3,
        },
      ],
      status: "success",
    },
  ],
  generated_at: "2024-01-01T00:00:00Z",
  data_source: "mock_data_based_on_mockup",
};

// Helper function to get the first successful result
export const getFirstSuccessfulResult = () => {
  const successfulResult = sampleData.test_results.find(
    (result) => result.status === "success"
  );
  return successfulResult?.formatted_results || [];
};

// Helper function to get summary statistics
export const getSummaryStats = () => {
  const results = getFirstSuccessfulResult();
  const strictCodonCount = results.filter(
    (r) => r.type === "strict-codon"
  ).length;
  const flexCodonCount = results.filter((r) => r.type === "flex-codon").length;
  const avgAaEfficiency =
    results.reduce((sum, r) => sum + r.aa_editing_efficiency, 0) /
    results.length;
  const avgNtEfficiency =
    results.reduce((sum, r) => sum + r.nt_editing_efficiency, 0) /
    results.length;

  return {
    total_designs: results.length,
    strict_codon_count: strictCodonCount,
    flex_codon_count: flexCodonCount,
    average_aa_efficiency: Math.round(avgAaEfficiency * 10) / 10,
    average_nt_efficiency: Math.round(avgNtEfficiency * 10) / 10,
  };
};
