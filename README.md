diff --git a/root/.copilot/session-state/fa2a4920500a43158af04b5e2b344113/files/README.md b/root/.copilot/session-state/fa2a4920500a43158af04b5e2b344113/files/README.md
create file mode 100644
index 0000000..0000000
--- a/dev/null
+++ b/root/.copilot/session-state/fa2a4920500a43158af04b5e2b344113/files/README.md
copilot:whole-file-v1
@@ -1,0 +1,92 @@
+# Cyclone-Resilient Medical Logistics in the GBM Delta
+
+**Research status:** proposal and simulation design; no empirical model results are claimed.
+
+## Overview
+
+This project will develop and evaluate a reproducible simulation for allocating essential medical supplies after a cyclone disrupts roads, electricity, and health services in the Ganges–Brahmaputra–Meghna (GBM) delta. The motivating case is Cyclone Remal (May 2024). The intended supplies include oral rehydration salts, intravenous fluids, water-purification products, and temperature-sensitive vaccines.
+
+The central question is whether decentralized multi-agent reinforcement learning (MARL) can improve medical-supply delivery and service coverage over transparent, non-learning baselines under uncertain demand and infrastructure outages. This is a proposed study: any performance improvements, including cold-chain recovery, are hypotheses to test—not established findings.
+
+## Research questions
+
+1. Under what levels of road disruption, demand uncertainty, and depot-power loss does MARL improve delivery time and unmet medical demand compared with rule-based and centralized optimization baselines?
+2. How do coordination, communication constraints, and inventory-sharing policies affect equitable coverage of remote communities?
+3. What conditions are required to maintain cold-chain service, and how sensitive are results to backup-power availability and restoration time?
+
+## Scope and separation of studies
+
+The primary project is post-cyclone medical logistics and power-aware cold-chain simulation. The occupational heat-strain causal-inference concept (work/rest schedules, acclimatization, and injury outcomes) is a separate research question and is not part of this repository's primary estimand or simulator. It should be developed as a separate study or added only after a clear scientific rationale and data source are specified.
+
+## Planned methods
+
+### Simulation environment
+
+Represent communities, depots, health facilities, and supply points as nodes in a time-varying transport graph. Simulate road-edge availability and travel time, community-level demand, depot inventories, delivery vehicles, communication limits, and depot power/cold-chain status. Record the provenance, license, spatial resolution, and assumptions for every input dataset.
+
+### Policies to compare
+
+- **Rule-based baseline:** nearest-feasible depot / priority-based dispatch.
+- **Centralized baseline:** constrained optimization using known or forecast demand and network state; document solver, objective, and compute limits.
+- **IPPO:** independent PPO policy per agent.
+- **MAPPO:** centralized training with decentralized execution.
+
+Use the same simulator, action constraints, demand scenarios, and evaluation seeds across policies. Include ablations for communication, coordination, and power-restoration actions where implemented.
+
+### Evaluation outcomes
+
+- Time to first delivery and time to fulfill demand.
+- Demand-weighted coverage and unmet demand, reported by community and remoteness group.
+- Priority-supply shortages and inventory waste/expiry, if modeled.
+- Cold-chain uptime and temperature excursion duration, only if supported by an explicit thermal model.
+- Runtime, feasibility rate, and performance under held-out disruption scenarios.
+
+Report paired-seed comparisons, uncertainty intervals, scenario-level results, and limitations. Do not equate simulated coverage with real-world clinical outcomes.
+
+## Data and evidence
+
+The initial event evidence is based on humanitarian situation reports. UNICEF's June 2024 report describes Cyclone Remal impacts and immediate needs; the September 2024 report covers Remal and subsequent floods. Event totals vary by reporting date, geography, and definition, so cite the exact source and avoid combining incompatible counts.
+
+- [UNICEF Bangladesh Humanitarian Situation Report No. 5: Cyclone Remal (9 June 2024)](https://www.unicef.org/media/158136/file/Bangladesh-Humanitarian-SitRep-No.5-(Cyclone-REMAL)-09-June-2024.pdf.pdf)
+- [UNICEF Bangladesh Situation Report No. 3: Cyclone Remal and Floods (11 September 2024)](https://www.unicef.org/media/161731/file/BangladeshSituationRepNo.3(CycloneRemalandFloods)11Sep2024.pdf.pdf)
+
+Potential geospatial inputs include OpenStreetMap roads and facilities, satellite-derived flood extent, gridded population, and elevation. Dataset selection is not final: record source URL, access date, license, version, geographic coverage, and known gaps in `docs/data-sources.md` before analysis. Do not imply that any candidate dataset has already been downloaded or validated.
+
+## Reproducibility
+
+The repository will pin software dependencies, store configurations separately from code, fix and record random seeds, and keep large or sensitive source data out of Git. Synthetic/demo inputs should be clearly labeled. Each experiment should save its configuration, code revision, seed, metrics, and logs.
+
+## Planned repository structure
+
+```text
+.
+├── README.md
+├── docs/                 # Research protocol, data sources, assumptions, and limitations
+├── configs/              # Scenario and training configurations
+├── data/                 # Documented data access instructions; large data kept external
+├── src/
+│   ├── data/             # Ingestion and preprocessing
+│   ├── env/              # Network, demand, inventory, and power simulation
+│   ├── agents/           # IPPO and MAPPO implementations
+│   ├── baselines/        # Rule-based and centralized optimization policies
+│   └── evaluation/       # Metrics, scenario sweeps, and plots
+├── tests/                # Unit and reproducibility tests
+└── pyproject.toml        # Dependencies and project tooling
+```
+
+## Development sequence
+
+1. Finalize the primary research question, assumptions, and measurable outcomes.
+2. Document and validate available data, licenses, and spatial coverage.
+3. Build a deterministic simulator and test its network, inventory, demand, and outage logic.
+4. Implement rule-based and centralized baselines before training MARL.
+5. Add IPPO and MAPPO with constrained actions and reproducible training.
+6. Evaluate across held-out scenarios, compare paired seeds, and report uncertainty and failure cases.
+
+## Limitations and responsible use
+
+This is a research simulation, not a clinical decision system or operational dispatch tool. Simulated demand and infrastructure damage may not represent affected communities accurately. Model performance depends on data quality, assumptions, and scenario design; results require local validation and consultation before any operational use. Report equity across communities and do not treat missing data as evidence of low need.
+
+## Status
+
+Project scaffold and research protocol: to be established. Models, experiments, and results: not yet implemented.
