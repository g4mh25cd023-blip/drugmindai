# AI Drug Repurposing System
Disease -> targets (Open Targets) -> approved drugs (ChEMBL + PubChem) -> ML drug-target interaction
prediction -> ADMET/toxicity (RDKit + Tox21 models) -> ranked candidates -> dashboard + PDF/CSV report.

## Run
    pip install -r requirements.txt
    streamlit run app.py
Needs internet (first run downloads the approved-drug library and Tox21, then caches in ./.cache).

## Data sources (all live, nothing hardcoded)
- Open Targets Platform GraphQL: disease search, target-disease association scores, UniProt IDs
- ChEMBL REST: target mapping, measured bioactivities (training labels, active = pChEMBL >= 6),
  approved small-molecule library (max_phase=4), known drug indications
- PubChem PUG REST: CID, formula, weight, XLogP for top candidates
- Tox21 (MoleculeNet, 12 assays): training data for toxicity models

## Method
1. One Random Forest per target on Morgan (ECFP4) fingerprints, trained on that target's ChEMBL
   bioactivities. 5-fold cross-validated ROC-AUC is reported; molecules already in training use
   out-of-fold probabilities so they are not scored on data they were fit on.
2. DTI score = noisy-OR over targets of (Open Targets association x predicted probability).
3. ADMET: RDKit descriptors (Lipinski, Veber, QED, TPSA), Brenk/PAINS structural alerts, and
   Random Forest Tox21 models (12 endpoints). Absorption/BBB flags are rule-based heuristics.
4. Final score = weighted sum of DTI (normalised), ADMET score, and safety (1 - tox risk); weights are adjustable.

## Limitations
Computational hypotheses only. Predictions need experimental validation; pChEMBL >= 6 is a coarse
activity threshold; Tox21 models are screening-level, not regulatory-grade.
