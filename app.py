import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw
from repurpose import data, models as M
from repurpose.report import make_pdf

st.set_page_config(page_title="AI Drug Repurposing", page_icon="🧬", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.5rem}
.hero{background:linear-gradient(120deg,#0f766e,#1d4ed8);color:#fff;padding:1.2rem 1.5rem;border-radius:14px;margin-bottom:1rem}
.hero h1{margin:0;font-size:1.7rem}.hero p{margin:.2rem 0 0;opacity:.9}
div[data-testid=stMetric]{background:#f1f5f9;border-radius:12px;padding:.7rem 1rem}
div[data-testid=stMetric] *{color:#0f172a!important}
</style><div class="hero"><h1>🧬 AI-Powered Drug Repurposing</h1>
<p>Open Targets · ChEMBL · PubChem · RDKit · scikit-learn</p></div>""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False, ttl=86400)
def c_search(q): return data.search_diseases(q)
@st.cache_data(show_spinner=False, ttl=86400)
def c_targets(i, n): return data.disease_targets(i, n)
@st.cache_data(show_spinner=False)
def c_chembl_target(u): return data.chembl_target(u)
@st.cache_data(show_spinner=False)
def c_acts(t): return data.chembl_activities(t)
@st.cache_data(show_spinner=False)
def c_pubchem(n): return data.pubchem_info(n)
@st.cache_resource(show_spinner=False)
def c_library():
    return M.prepare_library(data.approved_library())
@st.cache_resource(show_spinner=False)
def c_tox(): return M.load_tox_models()
@st.cache_resource(show_spinner=False)
def c_dti(t): return M.train_dti(c_acts(t))


def run(disease, n_models, shortlist, w):
    with st.status("Running pipeline…", expanded=True) as s:
        s.write("🎯 Fetching disease-associated targets (Open Targets)")
        T = c_targets(disease["id"], max(n_models * 4, 15)); T = T.dropna(subset=["uniprot"])
        s.write("📚 Loading approved-drug library (ChEMBL)"); lib, X = c_library()
        infos, preds = [], {}
        for _, t in T.iterrows():
            if len(infos) >= n_models: break
            tid = c_chembl_target(t.uniprot)
            if not tid: continue
            s.write(f"🤖 Training interaction model for {t.symbol} ({tid})")
            info = c_dti(tid)
            if info is None: continue
            info.update(symbol=t.symbol, chembl=tid, assoc=t.assoc); infos.append(info)
            preds[t.symbol] = M.predict_dti(info, lib, X)
        if not infos: s.update(label="No target had enough bioactivity data", state="error"); return None
        P = pd.DataFrame(preds); A = np.array([i["assoc"] for i in infos])
        df = lib.copy(); df = pd.concat([df, P.add_prefix("p_")], axis=1)
        df["dti"] = 1 - np.prod(1 - P.values * A, axis=1)
        df["top_target"] = P.columns[np.argmax(P.values * A, axis=1)]
        df["evidence"] = ["Known active (ChEMBL)" if any(i["known"].get(c, 0) >= 6 for i in infos)
                          else "Predicted (novel)" for c in df.chembl_id]
        df = df.sort_values("dti", ascending=False).head(shortlist).reset_index(drop=True)
        s.write("🧪 ADMET + Tox21 toxicity prediction"); tox = c_tox()
        mols = [M.clean_mol(x) for x in df.smiles]
        ad = pd.DataFrame([M.admet_profile(m) for m in mols]); TX = M.tox_predict(tox, mols)
        df = pd.concat([df, ad], axis=1); df["tox"] = TX.apply(M.tox_risk, axis=1)
        df = pd.concat([df, TX.add_prefix("tox_")], axis=1)
        s.write("💊 Checking known indications (ChEMBL)")
        ind = data.indications(df.chembl_id.tolist()); eid = disease["id"]
        df["indicated"] = [eid in ind.get(c, {}).get("efo", set()) for c in df.chembl_id]
        df["known_uses"] = ["; ".join(sorted(ind.get(c, {}).get("mesh", []))[:4]) for c in df.chembl_id]
        df["dti_n"] = df.dti / df.dti.max()
        df["final"] = w[0] * df.dti_n + w[1] * df.admet_score + w[2] * (1 - df.tox)
        df = df.sort_values("final", ascending=False).reset_index(drop=True)
        s.write("🔬 Annotating top candidates (PubChem)")
        pc = [c_pubchem(n) for n in df.name.head(30)]
        pc += [dict(cid=None, formula=None, pc_mw=None, xlogp=None)] * (len(df) - len(pc))
        df = pd.concat([df, pd.DataFrame(pc)], axis=1)
        s.update(label="Pipeline complete", state="complete", expanded=False)
    return dict(disease=disease["name"], targets=T, models=infos, cands=df, tox=tox, w=w)


with st.sidebar:
    st.header("1 · Disease")
    q = st.text_input("Search disease", "rheumatoid arthritis")
    hits = c_search(q) if q.strip() else []
    sel = st.selectbox("Match", hits, format_func=lambda h: h["name"]) if hits else None
    st.header("2 · Settings")
    n_models = st.slider("Targets to model", 1, 8, 4)
    shortlist = st.slider("Shortlist for ADMET", 50, 400, 150, 50)
    st.caption("Ranking weights")
    w = [st.slider("DTI", 0.0, 1.0, 0.6), st.slider("ADMET", 0.0, 1.0, 0.2), st.slider("Safety", 0.0, 1.0, 0.2)]
    w = [x / (sum(w) or 1) for x in w]
    go_btn = st.button("🚀 Run analysis", type="primary", disabled=sel is None)
    if go_btn:
        try: st.session_state.res = run(sel, n_models, shortlist, w)
        except Exception as e: st.error(f"Pipeline failed: {e}")

res = st.session_state.get("res")
if not res: st.info("Search a disease in the sidebar and press **Run analysis**."); st.stop()
C, T = res["cands"], res["targets"]
hide = st.toggle("Hide drugs already indicated for this disease (pure repurposing)", True)
V = C[~C.indicated] if hide else C
V = V.reset_index(drop=True)
k = st.columns(4)
k[0].metric("Targets modelled", len(res["models"])); k[1].metric("Candidates scored", len(C))
k[2].metric("Best CV AUC", f"{max(m['auc'] for m in res['models']):.2f}")
k[3].metric("Top candidate", V.name[0] if len(V) else "-")
tabs = st.tabs(["🎯 Targets", "🏆 Candidates", "🔍 Drug profile", "📈 Models", "📄 Report"])

with tabs[0]:
    fig = px.bar(T.head(20).iloc[::-1], x="assoc", y="symbol", orientation="h", color="assoc",
                 color_continuous_scale="Teal", hover_data=["name", "uniprot"], labels=dict(assoc="Association score"))
    st.plotly_chart(fig); st.dataframe(T, hide_index=True)

show = ["name", "chembl_id", "cid", "final", "dti", "admet_score", "tox", "top_target", "evidence", "indicated",
        "known_uses", "qed", "mw", "alerts"]
with tabs[1]:
    st.dataframe(V[show].head(100), hide_index=True, column_config={
        "final": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.3f"),
        "dti": st.column_config.NumberColumn("DTI", format="%.3f"),
        "admet_score": st.column_config.NumberColumn("ADMET", format="%.2f"),
        "tox": st.column_config.NumberColumn("Tox risk", format="%.2f")})
    f = px.scatter(V.head(100), x="dti", y="tox", size="qed", color="admet_score", hover_name="name",
                   color_continuous_scale="Viridis", labels=dict(dti="Interaction score", tox="Toxicity risk"))
    st.plotly_chart(f)

with tabs[2]:
    if V.empty: st.warning("No candidates to show."); st.stop()
    name = st.selectbox("Drug", V.name.head(100)); r = V[V.name == name].iloc[0]
    a, b = st.columns([1, 2])
    a.image(Draw.MolToImage(Chem.MolFromSmiles(r.smiles), size=(380, 280)))
    a.caption(f"{r.chembl_id} · PubChem CID {int(r.cid) if r.cid == r.cid and r.cid else 'n/a'} · {r.formula or ''}")
    a.write(f"**Known uses:** {r.known_uses or '—'}")
    a.write(f"**Structural alerts:** {r.alerts or 'none'}")
    b.write(f"Oral absorption: **{r.oral_absorption}** · BBB: **{r.bbb}** · Lipinski violations: "
            f"**{r.lipinski_viol}** · Veber: **{'pass' if r.veber_ok else 'fail'}**")
    tx = pd.Series({e: r[f"tox_{e}"] for e in M.TOX_ENDPOINTS})
    b.plotly_chart(px.bar(tx, labels=dict(value="Predicted probability", index="Tox21 assay"),
                          title="Toxicity (Tox21 models)").update_layout(showlegend=False))
    pt = [(m["symbol"], r[f"p_{m['symbol']}"]) for m in res["models"]]
    b.plotly_chart(px.bar(pd.DataFrame(pt, columns=["Target", "P(active)"]), x="Target", y="P(active)",
                          range_y=[0, 1], title="Predicted target interaction"))

with tabs[3]:
    st.subheader("Drug-target models (5-fold CV)")
    st.dataframe(pd.DataFrame([{k: m[k] for k in ("symbol", "chembl", "n", "n_active", "auc")}
                               for m in res["models"]]), hide_index=True)
    st.subheader("Tox21 models (20% hold-out)")
    st.dataframe(pd.DataFrame([dict(assay=e, n=v["n"], auc=v["auc"]) for e, v in res["tox"].items()]),
                 hide_index=True)

with tabs[4]:
    n = st.slider("Candidates in report", 5, 50, 20); top = V.head(n)
    st.download_button("⬇️ PDF report", make_pdf(res["disease"], T, res["models"], top, res),
                       f"repurposing_{res['disease'].replace(' ', '_')}.pdf", "application/pdf")
    st.download_button("⬇️ CSV (all candidates)", C.drop(columns=["smiles"]).to_csv(index=False),
                       "candidates.csv", "text/csv")
