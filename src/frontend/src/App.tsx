import React, { useState } from "react";
import logoSrc from "./assets/codonprime-logo.png";
import "./App.css";
import InputParameters, {
  INITIAL_SUMMARY,
  InputSummary,
} from "./components/InputParameters";

const App: React.FC = () => {
  const [activeSummary, setActiveSummary] =
    useState<InputSummary>(INITIAL_SUMMARY);

  return (
    <div className="App">
      <header className="App-header">
        <img src={logoSrc} alt="CodonPrime logo" className="logo" />
        <div className="header-copy">
          <h1>CodonPrime</h1>
          <p>
            CodonPrime incorporates genetic code flexibility into pegRNA design,
            enabling precise and efficient introduction of coding variants.
          </p>
        </div>
      </header>

      <main className="main-content">
        <div className="container">
          <InputParameters onSummaryChange={setActiveSummary} />
          <section className="table-section" aria-label="Results preview">
            <h3 style={{ marginTop: 0 }}>{activeSummary.title}</h3>
            <ul className="preview-list">
              {activeSummary.lines.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            <p className="preview-footnote">
              Results, tables, and sequence visualizations will appear here once
              the analysis service is connected.
            </p>
          </section>
        </div>
      </main>
    </div>
  );
};

export default App;
