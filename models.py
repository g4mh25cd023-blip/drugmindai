"""ML: drug-target interaction models, Tox21 toxicity models, RDKit ADMET."""
import numpy as np, pandas as pd, joblib
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from .data import CACHE, tox21_df

RDLogger.DisableLog("rdApp.*")
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_lfc = rdMolStandardize.LargestFragmentChooser()
_p = FilterCatalogParams()
_p.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK); _p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
_alerts = FilterCatalog(_p)
TOX_ENDPOINTS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
                 "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]


def clean_mol(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return _lfc.choose(m) if m else None
    except Exception: return None


def fp_matrix(mols):
    return np.array([_gen.GetFingerprintAsNumPy(m) for m in mols], dtype=np.uint8)


def prepare_library(df):
    mols = [clean_mol(s) for s in df.smiles]
    keep = [i for i, m in enumerate(mols) if m is not None]
    lib = df.iloc[keep].reset_index(drop=True)
    lib["smiles"] = [Chem.MolToSmiles(mols[i]) for i in keep]
    return lib, fp_matrix([mols[i] for i in keep])


def train_dti(acts, thr=6.0):
    d = acts.dropna(subset=["smiles", "pchembl"])
    if d.empty: return None
    d = d.groupby("chembl_id", as_index=False).agg(smiles=("smiles", "first"), pchembl=("pchembl", "median"))
    mols = [clean_mol(s) for s in d.smiles]
    d = d[[m is not None for m in mols]].reset_index(drop=True)
    d["y"] = (d.pchembl >= thr).astype(int)
    if len(d) < 40 or d.y.sum() < 10 or (len(d) - d.y.sum()) < 10: return None
    X = fp_matrix([m for m in mols if m is not None])
    rf = RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=0)
    k = int(min(5, d.y.sum(), len(d) - d.y.sum()))
    oof = cross_val_predict(rf, X, d.y, cv=StratifiedKFold(k, shuffle=True, random_state=0),
                            method="predict_proba")[:, 1]
    auc = roc_auc_score(d.y, oof); rf.fit(X, d.y)
    return dict(model=rf, auc=auc, n=len(d), n_active=int(d.y.sum()),
                oof=dict(zip(d.chembl_id, oof)), known=dict(zip(d.chembl_id, d.pchembl)))


def predict_dti(info, lib, X):
    p = info["model"].predict_proba(X)[:, 1]  # molecules seen in training use out-of-fold probability
    return np.array([info["oof"].get(c, v) for c, v in zip(lib.chembl_id, p)])


def load_tox_models():
    f = CACHE / "tox21_models.joblib"
    if f.exists(): return joblib.load(f)
    df = tox21_df(); mols = [clean_mol(s) for s in df.smiles]
    ok = np.array([m is not None for m in mols]); df = df[ok].reset_index(drop=True)
    X = fp_matrix([m for m in mols if m is not None]); out = {}
    for ep in TOX_ENDPOINTS:
        m = df[ep].notna().values; y = df.loc[m, ep].astype(int).values
        Xtr, Xte, ytr, yte = train_test_split(X[m], y, test_size=0.2, stratify=y, random_state=0)
        rf = RandomForestClassifier(200, class_weight="balanced_subsample", n_jobs=-1, random_state=0,
                                    min_samples_leaf=2).fit(Xtr, ytr)
        out[ep] = dict(model=rf, auc=roc_auc_score(yte, rf.predict_proba(Xte)[:, 1]), n=int(m.sum()))
    joblib.dump(out, f); return out


def tox_predict(tox, mols):
    X = fp_matrix(mols)
    return pd.DataFrame({ep: tox[ep]["model"].predict_proba(X)[:, 1] for ep in TOX_ENDPOINTS})


def admet_profile(mol):
    mw, logp, tpsa = Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol)
    hbd, hba, rot = Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol), Lipinski.NumRotatableBonds(mol)
    viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    veber = rot <= 10 and tpsa <= 140
    qed = QED.qed(mol)
    alerts = sorted({e.GetDescription() for e in _alerts.GetMatches(mol)})
    score = float(np.mean([qed, 1 - viol / 4, float(veber), 1 - min(len(alerts), 3) / 3]))
    return dict(mw=mw, logp=logp, tpsa=tpsa, hbd=hbd, hba=hba, rotb=rot, qed=qed, lipinski_viol=viol,
                veber_ok=veber, oral_absorption="Likely" if veber and viol <= 1 else "Doubtful",
                bbb="Likely" if tpsa < 90 and mw < 450 else "Unlikely",
                alerts="; ".join(alerts), n_alerts=len(alerts), admet_score=score)


def tox_risk(row):
    return float(np.mean(sorted(row.values, reverse=True)[:3]))
