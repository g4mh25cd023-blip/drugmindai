"""Live data access: Open Targets, ChEMBL, PubChem, Tox21."""
import time
from pathlib import Path
from urllib.parse import quote
import pandas as pd
import requests

CACHE = Path(".cache"); CACHE.mkdir(exist_ok=True)
OT = "https://api.platform.opentargets.org/api/v4/graphql"
CH = "https://www.ebi.ac.uk/chembl/api/data"
PC = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
TOX21 = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
S = requests.Session(); S.headers["User-Agent"] = "DrugRepurposingAI/1.0"


def _get(url, params=None, tries=3):
    for i in range(tries):
        try:
            r = S.get(url, params=params, timeout=90)
            if r.status_code == 200: return r.json()
            if r.status_code == 404: return None
        except (requests.RequestException, ValueError): pass
        time.sleep(1.5 * (i + 1))
    return None


def _paged(path, params, key, max_pages=50):
    url, out, pages = f"{CH}/{path}", [], 0
    while url and pages < max_pages:
        j = _get(url, params)
        if not j: break
        out += j.get(key, [])
        nxt = j.get("page_meta", {}).get("next")
        url, params, pages = ("https://www.ebi.ac.uk" + nxt if nxt else None), None, pages + 1
    return out


def _gql(query, variables):
    for i in range(3):
        try:
            r = S.post(OT, json={"query": query, "variables": variables}, timeout=90)
            if r.status_code == 200 and "data" in r.json(): return r.json()["data"]
        except (requests.RequestException, ValueError): pass
        time.sleep(1.5 * (i + 1))
    raise RuntimeError("Open Targets API unavailable")


def search_diseases(q):
    d = _gql("""query($q:String!){search(queryString:$q,entityNames:["disease"],page:{index:0,size:8}){
      hits{id name description}}}""", {"q": q})
    return [h for h in d["search"]["hits"]]


def disease_targets(efo_id, n=20):
    d = _gql("""query($id:String!,$n:Int!){disease(efoId:$id){name description
      associatedTargets(page:{index:0,size:$n}){rows{score target{id approvedSymbol approvedName
      proteinIds{id source}}}}}}""", {"id": efo_id, "n": n})["disease"]
    rows = []
    for r in d["associatedTargets"]["rows"]:
        t = r["target"]; ids = t.get("proteinIds") or []
        up = next((p["id"] for p in ids if p["source"] == "uniprot_swissprot"), None)
        rows.append(dict(symbol=t["approvedSymbol"], name=t["approvedName"], ensembl=t["id"],
                         uniprot=up, assoc=r["score"]))
    return pd.DataFrame(rows)


def chembl_target(uniprot):
    j = _get(f"{CH}/target.json", {"target_components__accession": uniprot, "target_type": "SINGLE PROTEIN"})
    t = (j or {}).get("targets") or []
    return t[0]["target_chembl_id"] if t else None


def chembl_activities(target_id, max_rows=4000):
    acts = _paged("activity.json", {"target_chembl_id": target_id, "pchembl_value__isnull": "false",
                                    "limit": 1000}, "activities", max_pages=max_rows // 1000)
    return pd.DataFrame([dict(chembl_id=a["molecule_chembl_id"], smiles=a.get("canonical_smiles"),
                              pchembl=float(a["pchembl_value"])) for a in acts if a.get("pchembl_value")])


def approved_library():
    f = CACHE / "approved.csv"
    if f.exists(): return pd.read_csv(f)
    mols = _paged("molecule.json", {"max_phase": 4, "molecule_type": "Small molecule", "limit": 1000}, "molecules")
    df = pd.DataFrame([dict(chembl_id=m["molecule_chembl_id"], name=m.get("pref_name"),
                            smiles=m["molecule_structures"]["canonical_smiles"])
                       for m in mols if (m.get("molecule_structures") or {}).get("canonical_smiles")])
    if df.empty: raise RuntimeError("Could not download approved drugs from ChEMBL")
    df = df.dropna(subset=["name"]).drop_duplicates("chembl_id")
    df.to_csv(f, index=False); return df


def indications(chembl_ids):
    out = {}
    for i in range(0, len(chembl_ids), 40):
        ids = ",".join(chembl_ids[i:i + 40])
        for r in _paged("drug_indication.json", {"molecule_chembl_id__in": ids, "limit": 1000},
                        "drug_indications", max_pages=3):
            e = out.setdefault(r["molecule_chembl_id"], dict(efo=set(), mesh=set()))
            if r.get("efo_id"): e["efo"].add(r["efo_id"].replace(":", "_"))
            if r.get("mesh_heading"): e["mesh"].add(r["mesh_heading"])
    return out


def pubchem_info(name):
    j = _get(f"{PC}/compound/name/{quote(name)}/property/MolecularFormula,MolecularWeight,XLogP/JSON")
    time.sleep(0.25)
    try:
        p = j["PropertyTable"]["Properties"][0]
        return dict(cid=p["CID"], formula=p.get("MolecularFormula"), pc_mw=p.get("MolecularWeight"),
                    xlogp=p.get("XLogP"))
    except (TypeError, KeyError, IndexError):
        return dict(cid=None, formula=None, pc_mw=None, xlogp=None)


def tox21_df():
    f = CACHE / "tox21.csv.gz"
    if not f.exists():
        r = S.get(TOX21, timeout=120); r.raise_for_status(); f.write_bytes(r.content)
    return pd.read_csv(f)
