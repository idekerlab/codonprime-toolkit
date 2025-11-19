import React, { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import {
  ClinvarQueryInput,
  CosmicQueryInput,
  DirectQueryInput,
} from "../types";
import "./InputParameters.css";

type QuerySource = "direct" | "clinvar" | "cosmic";

const INITIAL_DIRECT_INPUT: DirectQueryInput = {
  gene: "",
  residueNumber: 0,
  targetAminoAcid: "",
};

const INITIAL_CLINVAR_INPUT: ClinvarQueryInput = {
  variationId: "",
};

const INITIAL_COSMIC_INPUT: CosmicQueryInput = {
  mutationId: "",
};

const HELP_ITEM_GROUPS: Record<QuerySource, readonly string[]> = {
  direct: [
    "directGene",
    "directResidue",
    "directInitialResidue",
    "directTargetResidue",
  ],
  clinvar: ["clinvarId"],
  cosmic: ["cosmicId"],
};

const FORM_HELP_ITEMS = [
  {
    id: "sourceType",
    label: "Source of coding variants",
    content: (
      <>
        Select whether you want to design directly or load parameters from
        ClinVar or COSMIC datasets.{" "}
        <a
          href="https://www.ncbi.nlm.nih.gov/clinvar/"
          target="_blank"
          rel="noreferrer"
        >
          ClinVar docs
        </a>{" "}
        |{" "}
        <a
          href="https://cancer.sanger.ac.uk/cosmic"
          target="_blank"
          rel="noreferrer"
        >
          COSMIC docs
        </a>
      </>
    ),
  },
  {
    id: "directGene",
    label: "Gene name",
    content: (
      <>
        HGNC gene symbol, e.g. KRAS or TP53.{" "}
        <a href="https://www.genenames.org/" target="_blank" rel="noreferrer">
          HGNC lookup
        </a>
      </>
    ),
  },
  {
    id: "directResidue",
    label: "Residue #",
    content: (
      <>
        1-based amino acid residue number to edit (positive integer).{" "}
        <a
          href="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2737829/"
          target="_blank"
          rel="noreferrer"
        >
          Residue numbering overview
        </a>
      </>
    ),
  },
  {
    id: "directInitialResidue",
    label: "Initial residue",
    content: (
      <>
        Optional single-letter amino acid currently at that residue (e.g. G for
        Glycine).{" "}
        {/* <a
          href="https://www.bioinformatics.org/sms/iupac.html"
          target="_blank"
          rel="noreferrer"
        >
          Amino acid chart
        </a> */}
      </>
    ),
  },
  {
    id: "directTargetResidue",
    label: "Mutated residue",
    content: (
      <>
        Single-letter amino acid to install at the residue, e.g. D for Aspartic
        acid.{" "}
        {/* <a
          href="https://www.bioinformatics.org/sms/iupac.html"
          target="_blank"
          rel="noreferrer"
        >
          Amino acid chart
        </a> */}
      </>
    ),
  },
  {
    id: "clinvarId",
    label: "ClinVar Variation ID",
    content: (
      <>
        ClinVar Variation ID (numeric or VCV accession).{" "}
        <a
          href="https://www.ncbi.nlm.nih.gov/clinvar/docs/identifiers/"
          target="_blank"
          rel="noreferrer"
        >
          Search ClinVar
        </a>
      </>
    ),
  },
  {
    id: "cosmicId",
    label: "COSMIC mutation identifier",
    content: (
      <>
        COSMIC GenomicMutationID (numeric) or COSV accession.{" "}
        <a
          href="https://cancer.sanger.ac.uk/cosmic/search"
          target="_blank"
          rel="noreferrer"
        >
          Search COSMIC
        </a>
      </>
    ),
  },
] as const;

export type InputSummary = {
  title: string;
  lines: string[];
};

export const INITIAL_SUMMARY: InputSummary = {
  title: "Direct query preview",
  lines: ["Gene: —", "Residue #: —", "Target AA: —", "Initial AA: —"],
};

type InputParametersProps = {
  onSummaryChange: (summary: InputSummary) => void;
};

const InputParameters: React.FC<InputParametersProps> = ({
  onSummaryChange,
}) => {
  const renderLabel = (id: string, text: string) => (
    <label htmlFor={id} className="field-label">
      <span>{text}</span>
    </label>
  );

  const [sourceType, setSourceType] = useState<QuerySource>("direct");
  const [directInput, setDirectInput] =
    useState<DirectQueryInput>(INITIAL_DIRECT_INPUT);
  const [directResidueRaw, setDirectResidueRaw] = useState<string>("");
  const [directInitialResidue, setDirectInitialResidue] = useState<string>("");

  const [clinvarInput, setClinvarInput] = useState<ClinvarQueryInput>(
    INITIAL_CLINVAR_INPUT
  );
  const [cosmicInput, setCosmicInput] =
    useState<CosmicQueryInput>(INITIAL_COSMIC_INPUT);
  const [isHelpOpen, setIsHelpOpen] = useState(false);
  const helpButtonRef = useRef<HTMLButtonElement | null>(null);
  const helpPopoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!isHelpOpen) {
      return;
    }

    const handleClickAway = (event: MouseEvent) => {
      if (
        helpPopoverRef.current?.contains(event.target as Node) ||
        helpButtonRef.current?.contains(event.target as Node)
      ) {
        return;
      }
      setIsHelpOpen(false);
    };

    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setIsHelpOpen(false);
        helpButtonRef.current?.focus();
      }
    };

    document.addEventListener("mousedown", handleClickAway);
    document.addEventListener("keydown", handleEscape);

    return () => {
      document.removeEventListener("mousedown", handleClickAway);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [isHelpOpen]);

  const { isSubmitDisabled, activeSummary } = useMemo(() => {
    switch (sourceType) {
      case "direct": {
        const hasBasics =
          directInput.gene.trim() &&
          directResidueRaw.trim() &&
          directInput.targetAminoAcid.trim();
        return {
          isSubmitDisabled: !hasBasics,
          activeSummary: {
            title: "Direct query preview",
            lines: [
              `Gene: ${directInput.gene || "—"}`,
              `Residue #: ${directResidueRaw || "—"}`,
              `Target AA: ${directInput.targetAminoAcid || "—"}`,
              `Initial AA: ${directInitialResidue || "—"}`,
            ],
          },
        };
      }
      case "clinvar": {
        return {
          isSubmitDisabled: !String(clinvarInput.variationId).trim(),
          activeSummary: {
            title: "ClinVar query preview",
            lines: [
              `Variation ID: ${String(clinvarInput.variationId).trim() || "—"}`,
            ],
          },
        };
      }
      case "cosmic":
      default: {
        return {
          isSubmitDisabled: !String(cosmicInput.mutationId).trim(),
          activeSummary: {
            title: "COSMIC query preview",
            lines: [
              `Mutation ID: ${String(cosmicInput.mutationId).trim() || "—"}`,
            ],
          },
        };
      }
    }
  }, [
    sourceType,
    directInput.gene,
    directInput.targetAminoAcid,
    directResidueRaw,
    directInitialResidue,
    clinvarInput.variationId,
    cosmicInput.mutationId,
  ]);

  useEffect(() => {
    onSummaryChange(activeSummary);
  }, [activeSummary, onSummaryChange]);

  const helpItemsToDisplay = useMemo(() => {
    const relevantIds = new Set([
      "sourceType",
      ...HELP_ITEM_GROUPS[sourceType],
    ]);

    return FORM_HELP_ITEMS.filter(({ id }) => relevantIds.has(id));
  }, [sourceType]);

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    const payload =
      sourceType === "direct"
        ? {
            ...directInput,
            residueNumber: Number(directResidueRaw),
            initialAminoAcid: directInitialResidue,
          }
        : sourceType === "clinvar"
        ? clinvarInput
        : cosmicInput;

    // Placeholder: integrate with API when endpoints are ready.
    console.debug("Submitting CodonPrime request", {
      source: sourceType,
      payload,
    });
  };

  const renderDirectFields = () => (
    <>
      {renderLabel("direct-gene", "Gene name")}
      <input
        id="direct-gene"
        name="direct-gene"
        type="text"
        placeholder="e.g. KRAS"
        value={directInput.gene}
        onChange={(event) =>
          setDirectInput((prev) => ({
            ...prev,
            gene: event.target.value.toUpperCase(),
          }))
        }
      />

      {renderLabel("direct-residue", "Residue #")}
      <input
        id="direct-residue"
        name="direct-residue"
        type="number"
        min={1}
        placeholder="e.g. 12"
        value={directResidueRaw}
        onChange={(event) => {
          const nextValue = event.target.value;
          setDirectResidueRaw(nextValue);
          const parsed = Number(nextValue);
          if (Number.isFinite(parsed)) {
            setDirectInput((prev) => ({ ...prev, residueNumber: parsed }));
          }
        }}
      />

      {renderLabel("direct-initial-aa", "Initial residue (optional)")}
      <input
        id="direct-initial-aa"
        name="direct-initial-aa"
        type="text"
        placeholder="e.g. G"
        value={directInitialResidue}
        onChange={(event) =>
          setDirectInitialResidue(event.target.value.toUpperCase())
        }
      />

      {renderLabel("direct-target-aa", "Mutated residue")}
      <input
        id="direct-target-aa"
        name="direct-target-aa"
        type="text"
        placeholder="e.g. D"
        value={directInput.targetAminoAcid}
        onChange={(event) =>
          setDirectInput((prev) => ({
            ...prev,
            targetAminoAcid: event.target.value.toUpperCase(),
          }))
        }
      />
    </>
  );

  const renderClinvarFields = () => (
    <>
      {renderLabel("clinvar-variation", "ClinVar Variation ID")}
      <input
        id="clinvar-variation"
        name="clinvar-variation"
        type="text"
        placeholder="e.g. 375965"
        value={clinvarInput.variationId}
        onChange={(event) =>
          setClinvarInput({
            variationId: event.target.value.trim(),
          })
        }
      />
      <small className="hint-text">
        Accepts the numeric ID or full VCV accession.
      </small>
    </>
  );

  const renderCosmicFields = () => (
    <>
      {renderLabel("cosmic-mutation", "COSMIC mutation identifier")}
      <input
        id="cosmic-mutation"
        name="cosmic-mutation"
        type="text"
        placeholder="e.g. 189724533"
        value={cosmicInput.mutationId}
        onChange={(event) =>
          setCosmicInput({
            mutationId: event.target.value.trim(),
          })
        }
      />
      <small className="hint-text">
        Provide a GenomicMutationID or COSV accession.
      </small>
    </>
  );

  return (
    <section className="form-section" aria-label="Query builder">
      <form onSubmit={handleSubmit}>
        <div className="form-header">
          <h3 style={{ marginTop: 0 }}>Input parameters</h3>
          <div className="form-help">
            <button
              type="button"
              className="help-trigger"
              aria-expanded={isHelpOpen}
              aria-controls="field-help-popover"
              aria-label="Toggle field help"
              onClick={() => setIsHelpOpen((prev) => !prev)}
              ref={helpButtonRef}
            >
              <span aria-hidden="true">?</span>
            </button>
            {isHelpOpen && (
              <div
                id="field-help-popover"
                role="dialog"
                aria-label="Field guidance"
                className="help-popover"
                ref={helpPopoverRef}
              >
                <div className="help-popover-header">
                  <span>Field guidance</span>
                  <button
                    type="button"
                    className="help-close"
                    aria-label="Close help"
                    onClick={() => setIsHelpOpen(false)}
                  >
                    ×
                  </button>
                </div>
                <dl className="help-popover-list">
                  {helpItemsToDisplay.map(({ id, label, content }) => (
                    <React.Fragment key={id}>
                      <dt>{label}</dt>
                      <dd>{content}</dd>
                    </React.Fragment>
                  ))}
                </dl>
              </div>
            )}
          </div>
        </div>

        {renderLabel("source-type", "Source of coding variants")}
        <select
          id="source-type"
          name="source-type"
          value={sourceType}
          onChange={(event) => setSourceType(event.target.value as QuerySource)}
        >
          <option value="direct">Direct</option>
          <option value="clinvar">ClinVar</option>
          <option value="cosmic">COSMIC</option>
        </select>

        {sourceType === "direct" && renderDirectFields()}
        {sourceType === "clinvar" && renderClinvarFields()}
        {sourceType === "cosmic" && renderCosmicFields()}

        <button type="submit" disabled={isSubmitDisabled}>
          Run CodonPrime
        </button>
      </form>
    </section>
  );
};

export default InputParameters;
