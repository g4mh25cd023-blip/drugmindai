import io
from datetime import date
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _table(rows, widths=None):
    ss = getSampleStyleSheet()["BodyText"]; ss.fontSize = 7.5; ss.leading = 9
    t = Table([[Paragraph(str(c), ss) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                           ("GRID", (0, 0), (-1, -1), .25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def make_pdf(disease, targets, models, cands, params):
    buf = io.BytesIO(); st = getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=30, rightMargin=30, topMargin=30, bottomMargin=30)
    E = [Paragraph(f"Drug Repurposing Report: {disease}", st["Title"]),
         Paragraph(f"Generated {date.today().isoformat()} | weights DTI/ADMET/Safety = "
                   f"{params['w'][0]:.2f}/{params['w'][1]:.2f}/{params['w'][2]:.2f}", st["Normal"]), Spacer(1, 10),
         Paragraph("Disease-associated targets (Open Targets)", st["Heading2"]),
         _table([["Symbol", "Name", "UniProt", "Association"]] +
                [[r.symbol, r["name"], r.uniprot, f"{r.assoc:.3f}"] for _, r in targets.iterrows()],
                [70, 330, 80, 70]), Spacer(1, 10),
         Paragraph("Drug-target interaction models (Random Forest, ECFP4, ChEMBL bioactivity)", st["Heading2"]),
         _table([["Target", "ChEMBL ID", "Training molecules", "Actives (pChEMBL>=6)", "CV ROC-AUC"]] +
                [[m["symbol"], m["chembl"], m["n"], m["n_active"], f"{m['auc']:.3f}"] for m in models]),
         Spacer(1, 10), Paragraph("Ranked candidates", st["Heading2"]),
         _table([["#", "Drug", "ChEMBL", "PubChem CID", "Score", "DTI", "ADMET", "Tox risk", "Top target", "Evidence",
                  "Alerts"]] +
                [[i + 1, r["name"], r.chembl_id, r.cid if r.cid == r.cid and r.cid else "-", f"{r.final:.3f}",
                  f"{r.dti:.3f}", f"{r.admet_score:.2f}", f"{r.tox:.2f}", r.top_target, r.evidence,
                  r.alerts or "none"] for i, (_, r) in enumerate(cands.iterrows())]),
         Spacer(1, 10), Paragraph("Methods & limitations", st["Heading2"]),
         Paragraph("Targets and association scores: Open Targets Platform. Drugs: approved small molecules from "
                   "ChEMBL, annotated with PubChem. Per-target Random Forest classifiers on Morgan fingerprints "
                   "predict probability of pChEMBL >= 6. ADMET: RDKit descriptors, Brenk/PAINS alerts and Tox21 "
                   "Random Forest models; absorption/BBB are rule-based heuristics. Results are computational "
                   "hypotheses and require experimental and clinical validation.", st["Normal"])]
    doc.build(E); return buf.getvalue()
