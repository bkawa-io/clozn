import { useEffect } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/spline-sans";
import "@fontsource-variable/spline-sans-mono";
import "../styles/tokens.css";
import "../styles/base.css";
import "../styles/shell.css";
import { useHashRoute } from "../app/useHashRoute";
import { decodeContextInvestigationQuery, decodeContextInvestigationReader } from "../data/contextInvestigation";
import { InspectReader, LeanContextPanel } from "../features/inspect/Inspect";
import evidence from "./flagship.json";
import { leanDemoJob, leanDemoReader, leanDemoRunId } from "./leanFlagship";
import "./demo.css";

const runId = evidence.reader.run_id;
const queries = new Map(Object.entries(evidence.queries));
const repo = "https://github.com/bkawa-io/clozn";
const sourceCount = evidence.reader.measurement.source_universe.length;
const demoReader = decodeContextInvestigationReader(evidence.reader, "Recorded example", runId);

async function savedQuery(_id: string, request: { answerStart: number; answerEnd: number }) {
  const saved = queries.get(`${request.answerStart}:${request.answerEnd}`);
  if (!saved) throw new Error("Choose a highlighted passage from the recorded answer.");
  return decodeContextInvestigationQuery(saved, "Recorded passage");
}

function Demo() {
  const location = useHashRoute();
  const showLeanContext = window.location.hash.startsWith("#/lean-context");
  useEffect(() => {
    if (showLeanContext) document.querySelector<HTMLElement>(".demo-page")?.scrollTo(0, 0);
  }, [showLeanContext]);
  const route = location.surface === "inspect" && location.runId === runId
    ? location : { surface: "inspect" as const, runId };

  return <div className="studio-shell demo-shell">
    <header className="studio-topbar">
      <a className="studio-brand" href="./"><i aria-hidden="true"/><strong>CLOZN</strong></a>
      <nav aria-label="Project">
        {showLeanContext
          ? <a href="#/demo">Context Effects</a>
          : <span aria-current="page">Context Effects</span>}
        {showLeanContext
          ? <span aria-current="page">Lean Context</span>
          : <a href="#/lean-context">Lean Context</a>}
        <a href={`${repo}#install-from-source`}>Run locally ↗</a>
        <a href={repo}>GitHub ↗</a>
      </nav>
    </header>
    <main className={`studio-workspace demo-page${showLeanContext ? " is-tool-view" : ""}`}>
      {!showLeanContext && <>
        <section className="demo-intro" aria-labelledby="demo-title">
          <span>CLOZN / Context attribution for local LLMs</span>
          <h1 id="demo-title">Context attribution for local LLM answers.</h1>
          <p>
            CLOZN removes one context passage at a time, re-scores the recorded answer, and maps the
            change back to the text. Select a highlighted answer passage below to see which context
            supported—or suppressed—it.
          </p>
        </section>
        <section className="demo-explorer" id="demo">
          <header className="demo-example-intro">
            <div>
              <span>Recorded example</span>
              <strong>Zephyr Basin landing recommendation</strong>
            </div>
            <p>Select highlighted answer text to trace its strongest linked context.</p>
            <code>{sourceCount} measured context spans</code>
          </header>
          <div className="inspect-surface">
            <section className="inspect-instrument" aria-label="Recorded context effects">
              <InspectReader
                reader={demoReader}
                route={route}
                querySelection={savedQuery}
                initialAnswerLens="influence"
                showOverview={false}
                enableHoverPreview={false}
              />
            </section>
          </div>
        </section>
      </>}
      {showLeanContext && <section className="demo-explorer is-tool-view">
        <div className="inspect-surface lean-context-surface demo-lean-surface">
          <header className="inspect-heading demo-heading">
            <div>
              <h2>Lean Context</h2>
              <code>Libraries as heat-resilience infrastructure · 5 messages</code>
            </div>
          </header>
          <section className="inspect-instrument lean-context-instrument" aria-label="Recorded lean context">
            <LeanContextPanel
              reader={leanDemoReader}
              route={{ surface: "inspect", runId: leanDemoRunId, view: "lean-context" }}
              initialJob={leanDemoJob}
              allowSearch={false}
            />
          </section>
        </div>
      </section>}
    </main>
  </div>;
}

document.documentElement.dataset.theme = "clozn-dark";
createRoot(document.getElementById("root")!).render(<Demo/>);
