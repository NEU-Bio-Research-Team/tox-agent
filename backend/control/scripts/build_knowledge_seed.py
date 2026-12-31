#!/usr/bin/env python3
"""Build the pilot knowledge packs from their public sources (M2/M3: K1, K1R, K2, K3, K4).

    backend/control/.venv-test/bin/python backend/control/scripts/build_knowledge_seed.py [--offline-cache DIR]

(Use an interpreter that has RDKit: K1R writes each compound's identity key in the predictor's own
canonical form.)

What each pack is
-----------------
* **K1R** (direct evidence for hERG, *real*): hERG IC50 records of 31 compounds from ChEMBL
  (CC BY-SA 3.0), one passage per paper with the paper named, plus a computed tally per compound that
  says where documents agree or differ and never which to believe. The compounds are pinned in
  ``CHEMBL_HERG``; their roles (agreeing, orders of magnitude apart, bound-only, one document) are
  computed from the data at build time. A record is what its paper reported; its passage forbids
  ``set_verdict`` and ``override_prediction``.
* **K1** (hERG, *fixture*): four synthetic profiles for tests, labelled synthetic in every field a
  reader could see. They are not evidence about any molecule and are kept apart from K1R so a pack
  never mixes real and invented records.
* **K2** (principles and methods): 28 papers chosen for the gaps of the 17 P0 cases (hERG safety
  paradigm and assay variability, applicability domain and validation, evaluation, assay
  interference, read-across, attribution methods, calibration). Text comes from Europe PMC and arXiv
  on the day it runs; a full abstract only where the licence is CC BY, otherwise a 400-character
  quotation and a link.
* **K3** (Tox21 NR-AR): the PubChem records of the two agonist assays and two antagonist assays, and
  twelve *misreading examples* drafted from their text. Each example quotes a sentence of its record
  verbatim -- the build stops if the sentence is not there -- and says in its scope note that no
  curator has reviewed it.
* **K4** (figures and tables with their rights): records (label, caption, link, rights) of the
  figures and tables of four open papers (three CC BY, one CC BY-NC), three public-domain structure
  drawings from Wikimedia Commons held as local files (their licence is read from Commons at build
  time), and five *synthetic refusal cases* that exercise the "do not embed" paths. No image of a
  paper is downloaded.
* K0 (the model foundation) is not a file: it is computed from the running deployment
  (``knowledge/model_foundation.py``).

Approval
--------
Every pack is written with ``approval.status = "proposed"``. For the technical proof of the system
this is enough: the packs are retrievable, rights-checked and traceable, and an answer that cites
one says it is not approved. A pack becomes ``approved`` only when a person edits the manifest and
signs it; nothing here does that. The curation -- which topics a passage serves, when it applies,
what it must never be used to say -- is this script's table, a proposal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "toxagent" / "knowledge" / "packs"
UA = {"User-Agent": "toxagent-knowledge-seed"}
TODAY = date.today().isoformat()
QUOTE = 400

# ---- the curation table: a proposal, not an approval -----------------------------------------

PRINCIPLE_ALLOWED = ["explain_assay_limit", "discuss_alternative", "define_term", "describe_method"]
SCOPE_AR = ("About androgen-receptor activity modelling from high-throughput assays. It says what such "
            "assays can and cannot distinguish; it is not a measurement of any compound it does not name.")

EUROPE_PMC = {
    "27933809": dict(topics=["androgen_receptor", "assay_interpretation", "tox21", "pathway_model"],
                     scope=SCOPE_AR, full=False),
    "25904095": dict(topics=["assay_artifact", "tox21", "interference", "reproducibility"],
                     scope="About artefacts in Tox21 qHTS data and how they are accounted for; it does not "
                           "say any particular compound's signal is an artefact.", full=True),
    "27208079": dict(topics=["cytotoxicity", "assay_interference", "cell_stress"],
                     scope="About how cell stress and cytotoxicity can drive apparent assay activity across "
                           "many assays; it is not a finding about any one compound.", full=False),
    "26811972": dict(topics=["tox21", "profiling", "in_vivo_prediction", "mechanism"],
                     scope="About modelling Tox21 profiles against in vivo toxicity; a statement about the "
                           "chemical collection, not about a compound outside it.", full=True),
    "12667944": dict(topics=["herg", "qt_prolongation", "torsade_de_pointes", "safety_margin"],
                     scope="About how preclinical hERG and electrophysiology data relate to clinical QT "
                           "prolongation; it does not state any compound's hERG potency.", full=False),
    "16554806": dict(topics=["herg", "arrhythmia", "potassium_channel"],
                     scope="About the hERG channel and its role in arrhythmia; background, not a "
                           "measurement.", full=False),
    # --- added 2026-12-30: hERG safety paradigm and screening variability
    "24576511": dict(topics=["herg", "cardiac_safety", "proarrhythmia", "regulatory", "cipa"],
                     scope="A meeting report proposing a proarrhythmia safety paradigm beyond hERG block alone; "
                           "it is not a measurement of any compound.", full=False),
    "27282641": dict(topics=["herg", "cardiac_safety", "proarrhythmia", "regulatory", "cipa", "ich_s7b"],
                     scope="An update on the CiPA initiative and why hERG block and QT prolongation alone "
                           "constrain how proarrhythmia risk is judged; it does not state any compound's risk.",
                     full=False),
    "28431243": dict(topics=["herg", "channel_structure", "drug_binding"],
                     scope="The cryo-EM structure of the open hERG channel; background on the channel, not a "
                           "statement about any compound's binding.", full=False),
    "15718164": dict(topics=["herg", "qsar", "in_silico", "model_limits"],
                     scope="A review of in silico approaches to predicting hERG block and what limits them; it "
                           "does not validate any model used here.", full=False),
    "23651875": dict(topics=["herg", "assay_variability", "high_throughput", "ion_channel", "reproducibility"],
                     scope="About variability in high-throughput ion-channel screening data and what it means "
                           "for cardiac-safety decisions; it says nothing about one compound's value.",
                     full=False),
    # --- applicability domain, validation, evaluation
    "22534664": dict(topics=["applicability_domain", "qsar", "validation", "oecd"],
                     scope="Compares ways to define a QSAR model's applicability domain; it does not say which "
                           "one a deployed model uses or that a compound is inside any domain.", full=True),
    "27463326": dict(topics=["qsar", "validation", "applicability_domain", "best_practice"],
                     scope="Describes accepted practice for building and validating QSAR models; a standard "
                           "to compare a model against, not a validation of any model.", full=False),
    "23521722": dict(topics=["validation", "time_split", "prospective_prediction", "qsar"],
                     scope="About estimating prospective prediction quality with time-split validation; it "
                           "does not report the performance of any model here.", full=False),
    "25738806": dict(topics=["evaluation", "imbalanced_data", "precision_recall", "threshold", "classification"],
                     scope="About reading precision-recall and ROC plots on imbalanced data; it does not set "
                           "any model's threshold or say a score is high.", full=True),
    "26863606": dict(topics=["read_across", "analogue", "grouping", "reach"],
                     scope="Guidance on good read-across practice; it does not make any compound an analogue "
                           "of another.", full=True),
    # --- assay interference
    "18363325": dict(topics=["assay_interference", "fluorescence", "high_throughput", "false_positive"],
                     scope="About fluorescent compounds disturbing optical high-throughput assays; it does not "
                           "say any compound's signal is an artefact.", full=False),
    "22921073": dict(topics=["assay_interference", "luciferase", "reporter", "false_positive"],
                     scope="About small molecules that inhibit or stabilise firefly luciferase and so disturb "
                           "reporter assays; it does not say any compound's result is an artefact.", full=False),
    "20131845": dict(topics=["assay_interference", "pains", "frequent_hitter", "false_positive"],
                     scope="About substructures of frequent-hitter compounds in biochemical screens; a reason "
                           "to ask about interference, not a finding about a compound.", full=False),
    "25012808": dict(topics=["tox21", "estrogen_receptor", "reporter_assay", "assay_interpretation", "bla", "luciferase"],
                     scope="Compares estrogen-receptor Tox21 assays that use a full-length receptor (luciferase) "
                           "and a ligand-binding-domain construct (beta-lactamase); an analogy for reading "
                           "paired assays, not about the androgen receptor.", full=True),
}
ARXIV = {
    "1703.01365": dict(topics=["xai", "attribution", "integrated_gradients", "method"],
                       scope="Describes a family of attribution methods and the properties they satisfy; "
                             "it does not say an attribution map explains a chemical mechanism."),
    "1810.03292": dict(topics=["xai", "saliency", "faithfulness", "method_limits"],
                       scope="Shows that some saliency maps do not depend on the model they claim to "
                             "explain; a reason to ask how an explainer was validated, not a verdict on "
                             "any one explainer."),
    "2007.00523": dict(topics=["xai", "drug_discovery", "limitations"],
                       scope="A survey of explainable-AI use in drug discovery and its limits; general "
                             "background."),
    "1706.04599": dict(topics=["calibration", "probability", "uncertainty", "neural_network"],
                       scope="Shows that modern neural networks can give confidence scores that do not match how "
                             "often they are right; a reason to ask whether a score is calibrated, not a "
                             "statement about any one model."),
    "1703.00564": dict(topics=["benchmark", "molecular_ml", "data_splitting", "moleculenet"],
                       scope="Introduces a benchmark of molecular machine-learning datasets and splits; it does "
                             "not validate any model used here."),
    "1705.07874": dict(topics=["xai", "attribution", "shap", "method"],
                       scope="Describes the SHAP family of additive attribution methods; it does not say an "
                             "attribution explains a chemical mechanism."),
    "1902.10186": dict(topics=["xai", "attention", "faithfulness", "method_limits"],
                       scope="Argues that attention weights are not necessarily an explanation of a model's "
                             "output; a reason to ask how an explainer was validated, not a verdict on one."),
    "1903.03894": dict(topics=["xai", "graph_neural_network", "explainer", "method"],
                       scope="Describes a model-agnostic explainer for graph neural networks; it does not "
                             "validate any explanation of a molecule."),
}
PUBCHEM = {
    "743040": dict(task="NR-AR", topics=["tox21", "nr_ar", "assay_definition", "androgen_receptor", "mda"],
                   scope="The definition of the assay behind the Tox21 task NR-AR (MDA cell line). It is "
                         "not the assay behind NR-AR-LBD, and says nothing about a compound's result."),
    "743053": dict(task="NR-AR-LBD", topics=["tox21", "nr_ar_lbd", "assay_definition", "androgen_receptor", "bla"],
                   scope="The summary record for the Tox21 AR agonist assay behind the task NR-AR-LBD. A "
                         "different assay from NR-AR; results are not interchangeable."),
    "743054": dict(task=None, topics=["tox21", "assay_definition", "androgen_receptor", "antagonist", "mda",
                                       "viability"],
                   scope="The summary record of the AR antagonist-mode assay in the MDA cell line, paired with a "
                         "cell-viability counter screen. It is not the assay behind NR-AR, which looks for "
                         "activators."),
    "743063": dict(task=None, topics=["tox21", "assay_definition", "androgen_receptor", "antagonist", "bla",
                                       "viability"],
                   scope="The summary record of the AR antagonist-mode assay in the beta-lactamase system, paired "
                         "with a cell-viability counter screen. It is not the assay behind NR-AR-LBD, which looks "
                         "for activators."),
}

#: Ways the NR-AR / NR-AR-LBD labels are commonly misread. Each is DRAFTED here from the text of a
#: PubChem record, and each carries a sentence quoted verbatim from that record (the build fails if
#: the sentence is not in the record). A curator has not reviewed them: they are a first draft of the
#: plan's "at least ten misreading examples", not a verdict by the science team.
MISREADINGS = (
    dict(aid="743040", topics=["nr_ar", "specificity", "glucocorticoid_receptor", "reporter_assay"],
         misread="A positive NR-AR call shows that the compound binds the androgen receptor.",
         supported="The NR-AR label comes from a reporter assay in MDA-kb2 cells whose luciferase reporter is "
                   "driven by a promoter that can also respond to the glucocorticoid receptor, so a signal "
                   "increase is not specific to the androgen receptor.",
         quotes=[("743040", "containing response elements for both androgen receptor (AR) and glucocorticoid receptor (GR)")]),
    dict(aid="743053", topics=["nr_ar", "nr_ar_lbd", "comparison", "assay_difference"],
         misread="NR-AR and NR-AR-LBD are the same test, so their labels can be read as repeats of each other.",
         supported="The record behind NR-AR-LBD describes a different system, a beta-lactamase reporter in HEK293 "
                   "cells, whereas the NR-AR record (AID 743040) describes a luciferase reporter in MDA-kb2 "
                   "cells. Agreement or disagreement between the two labels compares two assays; it is not a "
                   "replicate.",
         quotes=[("743053", "containing a beta-lactamase reporter gene under the control of an upstream activator sequence (UAS) stably integrated into HEK293 cells"),
                 ("743040", "was stably transfected with a luciferase reporter gene")]),
    dict(aid="743040", topics=["nr_ar", "inactive", "negative_result"],
         misread="Inactive in NR-AR means the compound has no effect on androgen signalling.",
         supported="Inactive is a call for this one assay: a score of 0 under the record's curve rules, in a "
                   "cell-based screen. The record keeps an inconclusive range apart and warns that artefacts "
                   "are possible, so an inactive call does not by itself show the absence of an effect.",
         quotes=[("743040", "For all inactive compounds, PUBCHEM_ACTIVITY_SCORE is 0.")]),
    dict(aid="743040", topics=["nr_ar", "activity_score", "probability"],
         misread="The PubChem activity score is the probability that the compound is active.",
         supported="The score ranks compounds within the record: 0 for inactive, 1 to 39 for inconclusive and 40 "
                   "to 100 for active, scaled from the curve class and the fitted potency. It is not a "
                   "probability and not the output of a model.",
         quotes=[("743040", "Active compounds have PUBCHEM_ACTIVITY_SCORE between 40 and 100.")]),
    dict(aid="743040", topics=["nr_ar", "agonist", "antagonist", "mode"],
         misread="The NR-AR task tells whether a compound blocks the androgen receptor.",
         supported="The record is an agonist-mode screen: it looks for compounds that activate AR signalling. "
                   "Blocking is tested in separate antagonist-mode records (for example AID 743054 and AID "
                   "743063), each paired with a cell-viability counter screen.",
         quotes=[("743040", "To identify the compounds that activate AR signaling")]),
    dict(aid="743053", topics=["nr_ar_lbd", "autofluorescence", "false_positive", "bla"],
         misread="A beta-lactamase (bla) active call is a real receptor activation.",
         supported="The record combines the agonist-mode assay with auto-fluorescence counter screens, because "
                   "fluorescent compounds can disturb the readout and give false positives or negatives.",
         quotes=[("743053", "Compounds were also tested for auto fluorescence that may interfere with the biological target readout resulting in potential false positives and/or negatives.")]),
    dict(aid="743040", topics=["nr_ar", "luciferase", "interference", "signal"],
         misread="More luminescence always means more androgen receptor activity.",
         supported="The readout is luminescence from a luciferase reporter, and the record itself warns that "
                   "artefacts are possible from nonspecific effects such as assay signal interference.",
         quotes=[("743040", "caution should be exercised when interpreting the results as artifacts are possible from nonspecific effects such as assay signal interference")]),
    dict(aid="743040", topics=["nr_ar", "curve_class", "efficacy", "strength"],
         misread="Every NR-AR active compound shows the same quality of evidence.",
         supported="The record sorts compounds into curve classes, from full titration curves down to "
                   "single-point activity, and the class and the fitted potency set the score. Two compounds "
                   "with the same label can differ in the strength of the underlying curve.",
         quotes=[("743040", "partial curve (weaker actives), single point activity (at highest concentration only)")]),
    dict(aid="743040", topics=["nr_ar", "analysis_method", "activity_call"],
         misread="The NR-AR label is the one correct reading of the screen.",
         supported="The record says its curve fitting and activity calls follow the NCATS analysis methods and "
                   "points to alternative analyses at EPA and NTP; another pipeline can call the same data "
                   "differently.",
         quotes=[("743040", "Alternative analysis methods and interpretations of the data are available at EPA")]),
    dict(aid="743040", topics=["nr_ar", "in_vivo", "cell_line", "extrapolation"],
         misread="A model's NR-AR score is the chance that the compound disrupts androgen signalling in people.",
         supported="The label describes a result in a human breast carcinoma cell line with a luciferase "
                   "reporter. A model trained on it predicts that assay's call; by itself it says nothing about "
                   "effects in people.",
         quotes=[("743040", "MDA-kb2 AR-luc cell line is human breast carcinoma cell line")]),
    dict(aid="743040", topics=["nr_ar", "library", "applicability_domain", "missing_label"],
         misread="Every compound has an NR-AR label, so a missing label means inactive.",
         supported="Calls exist only for compounds of the Tox21 10K library that were screened in this assay. A "
                   "compound outside it has no call, and a model's output for it is an extrapolation, not a "
                   "looked-up result.",
         quotes=[("743040", "was used to screen the Tox21 10K compound library")]),
    dict(aid="743054", topics=["nr_ar", "antagonist", "viability", "counter_screen"],
         misread="A fall in signal in the antagonist-mode assay means the compound blocks the androgen receptor.",
         supported="The antagonist-mode record pairs the antagonist assay (AID 743042) with a cell-viability "
                   "counter screen (AID 743041) and its summary call combines both results; a drop in signal "
                   "alone is not the call.",
         quotes=[("743054", "combining the results from both the AR antagonist mode assay (AID 743042) and cell viability counter screen (AID 743041)")]),
)

# ---- fetching --------------------------------------------------------------------------------


def _get(url: str, cache: Path | None) -> bytes:
    key = hashlib.sha256(url.encode()).hexdigest()[:20]
    if cache and (cache / key).exists():
        return (cache / key).read_bytes()
    data = b""
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
            break
        except (TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        (cache / key).write_bytes(data)
    return data


def europe_pmc(pmid: str, cache: Path | None) -> dict:
    url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        {"query": f"EXT_ID:{pmid} AND SRC:MED", "resultType": "core", "format": "json", "pageSize": 1}))
    found = json.loads(_get(url, cache))["resultList"]["result"]
    if not found:
        raise SystemExit(f"Europe PMC has no record for PMID {pmid}")
    return found[0]


def arxiv(arxiv_id: str, cache: Path | None) -> dict:
    text = _get(f"https://export.arxiv.org/api/query?id_list={arxiv_id}", cache).decode("utf-8")
    entry = re.search(r"<entry>(.*?)</entry>", text, re.S).group(1)
    return {"title": re.sub(r"\s+", " ", re.search(r"<title>(.*?)</title>", entry, re.S).group(1)).strip(),
            "abstract": re.sub(r"\s+", " ", re.search(r"<summary>(.*?)</summary>", entry, re.S).group(1)).strip(),
            "url": re.search(r"<id>(.*?)</id>", entry).group(1).replace("http://", "https://", 1)}


def pubchem(aid: str, cache: Path | None) -> dict:
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/description/JSON"
    return json.loads(_get(url, cache))["PC_AssayContainer"][0]["assay"]["descr"]


# ---- assembling ------------------------------------------------------------------------------


def _rights(license_text: str, *, full: bool) -> dict:
    if full:
        return {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "unchecked",
                "reexport": "non_commercial" if "nc" in license_text.lower() else "allowed",
                "license": license_text or "see source"}
    return {"read": "allowed", "store_copy": "link_only", "quote": "allowed", "show_figure": "unchecked",
            "reexport": "unchecked", "license": license_text or "not stated by the source API"}


def _clip(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def build_k2(cache: Path | None) -> tuple[list[dict], list[dict]]:
    sources, passages = [], []
    for pmid, meta in EUROPE_PMC.items():
        record = europe_pmc(pmid, cache)
        abstract = re.sub(r"<[^>]+>", "", record.get("abstractText") or "")
        if not abstract:
            raise SystemExit(f"PMID {pmid} has no abstract to quote")
        full = meta["full"] and bool(record.get("license"))
        ref = f"PMID{pmid}"
        sources.append({
            "source_ref": ref, "title": record["title"].rstrip("."), "kind": "article",
            "rights": _rights(record.get("license") or "", full=full),
            "url": f"https://europepmc.org/article/MED/{pmid}", "doi": record.get("doi"),
            "pmid": pmid, "pmcid": record.get("pmcid"), "retrieved_on": TODAY, "origin": "verified_api"})
        passages.append({
            "passage_id": f"K2:{ref}:abstract", "source_ref": ref, "locator": "abstract",
            "text": _clip(abstract, 4000 if full else QUOTE), "kind": "general_principle",
            "topics": meta["topics"], "allowed_claims": PRINCIPLE_ALLOWED,
            "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
            "scope_note": meta["scope"]})
    for arxiv_id, meta in ARXIV.items():
        record = arxiv(arxiv_id, cache)
        ref = f"arXiv{arxiv_id}"
        sources.append({
            "source_ref": ref, "title": record["title"], "kind": "article",
            "rights": _rights("arXiv metadata (CC0); the paper's own licence applies", full=False),
            "url": record["url"], "doi": None, "pmid": None, "pmcid": None, "retrieved_on": TODAY,
            "origin": "verified_api"})
        passages.append({
            "passage_id": f"K2:{ref}:abstract", "source_ref": ref, "locator": "abstract",
            "text": _clip(record["abstract"], QUOTE), "kind": "general_principle", "topics": meta["topics"],
            "allowed_claims": PRINCIPLE_ALLOWED,
            "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
            "scope_note": meta["scope"]})
    return sources, passages


def build_k3(cache: Path | None) -> tuple[list[dict], list[dict]]:
    sources, passages = [], []
    for aid, meta in PUBCHEM.items():
        descr = pubchem(aid, cache)
        ref = f"PubChemAID{aid}"
        sources.append({
            "source_ref": ref, "title": descr["name"].replace("  ", " "), "kind": "database",
            "rights": _rights("PubChem data are in the public domain; see the deposit's own terms", full=True),
            "url": f"https://pubchem.ncbi.nlm.nih.gov/bioassay/{aid}", "doi": None, "pmid": None,
            "pmcid": None, "retrieved_on": TODAY, "origin": "verified_api"})
        body = [p for p in descr.get("description", []) if len(p) > 300]
        if body:
            passages.append({
                "passage_id": f"K3:{ref}:overview", "source_ref": ref, "locator": "description:overview",
                "text": _clip(body[0], 4000), "kind": "general_principle", "topics": meta["topics"],
                "allowed_claims": PRINCIPLE_ALLOWED + [],
                "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
                "scope_note": meta["scope"]})
        protocol = [p for p in descr.get("protocol", []) if len(p) > 200]
        if protocol:
            passages.append({
                "passage_id": f"K3:{ref}:protocol", "source_ref": ref, "locator": "protocol",
                "text": _clip(protocol[0], 4000), "kind": "general_principle",
                "topics": meta["topics"] + ["protocol"], "allowed_claims": PRINCIPLE_ALLOWED,
                "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
                "scope_note": meta["scope"]})
    flat = {}
    for aid in {m["aid"] for m in MISREADINGS} | {a for m in MISREADINGS for a, _ in m["quotes"]}:
        record = pubchem(aid, cache)
        flat[aid] = re.sub(r"\s+", " ", " ".join(record.get("description", []) + record.get("protocol", [])
                                                  + record.get("comment", [])))
    for number, item in enumerate(MISREADINGS, start=1):
        for aid, quote in item["quotes"]:
            if re.sub(r"\s+", " ", quote) not in flat[aid]:
                raise SystemExit(f"misreading {number}: the quoted sentence is not in PubChem AID {aid}: {quote!r}")
        quoted = " ".join(f"In AID {aid}: \u201c{quote}\u201d" for aid, quote in item["quotes"])
        passages.append({
            "passage_id": f"K3:PubChemAID{item['aid']}:misreading-{number:02d}",
            "source_ref": f"PubChemAID{item['aid']}", "locator": f"curation:misreading-{number:02d}",
            "text": f"Misreading: {item['misread']} What the record supports: {item['supported']} {quoted}",
            "kind": "general_principle", "topics": ["misreading", "tox21", *item["topics"]],
            "allowed_claims": PRINCIPLE_ALLOWED,
            "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
            "scope_note": "Drafted by the pack builder from the cited record's own text (each quoted sentence is "
                          "verbatim, checked at build time); no curator has reviewed it. It says how to read the "
                          "Tox21 assay, not what any compound's result is."})
    return sources, passages


#: Figures and tables of open papers, as records (label, caption, link and rights); no image of a paper
#: is downloaded. CC BY papers allow showing the figure, so the product only lacks a copy; the CC BY-NC
#: paper allows it inside the project but not re-export -- a real case of the per-action rights.
OPEN_PAPERS = (
    ("25738806", "by", ("pone.0118432.g001", "pone.0118432.g002", "pone.0118432.t001"),
     ["evaluation", "precision_recall", "imbalanced_data"]),
    ("25012808", "by", ("f1", "f3", "t1"), ["tox21", "estrogen_receptor", "reporter_assay"]),
    ("23651875", "by-nc", ("F1", "F2", "F5"), ["herg", "assay_variability", "ion_channel"]),
)
#: Public-domain structure drawings of compounds that K1R holds records for. Kept as local files so
#: the "embed" path runs on real files; the licence is read from Commons on the day of the build.
COMMONS_DRAWINGS = (
    ("Terfenadine.svg", "terfenadine-commons.png", "Terfenadine structure", "terfenadine"),
    ("Cisapride.svg", "cisapride-commons.png", "Cisapride structure", "cisapride"),
)


def commons_drawing(file_name: str, out_name: str, label: str, noun: str, folder: Path,
                    cache: Path | None) -> tuple[dict, dict]:
    api = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "titles": f"File:{file_name}", "prop": "imageinfo", "iiprop": "extmetadata",
        "format": "json"})
    page = next(iter(json.loads(_get(api, cache))["query"]["pages"].values()))
    meta = page["imageinfo"][0]["extmetadata"]
    licence = meta["LicenseShortName"]["value"]
    if licence.lower() != "public domain":
        raise SystemExit(f"{file_name}: Commons gives the licence {licence!r}, not public domain")
    artist = re.sub(r"\s+\d{1,2}:\d{2},.*$", "", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", meta["Artist"]["value"]))).strip()
    data = _get(f"https://commons.wikimedia.org/wiki/Special:FilePath/{file_name}?width=420", cache)
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{file_name}: Commons did not return a PNG")
    (folder / out_name).write_bytes(data)
    url = f"https://commons.wikimedia.org/wiki/File:{file_name}"
    rights = {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "allowed",
              "reexport": "allowed", "license": f"public domain (Wikimedia Commons, {artist})"}
    source = {"source_ref": f"Commons:{file_name}", "title": f"{file_name} (structure drawing)", "kind": "database",
              "rights": rights, "url": url, "doi": None, "pmid": None, "pmcid": None, "retrieved_on": TODAY,
              "origin": "verified_api"}
    asset = {"asset_ref": f"K4:commons-{noun}", "source_ref": source["source_ref"], "kind": "figure", "label": label,
             "caption": f"The 2D structure of {noun}, a drawing for identification. It is not an attribution map "
                        "and shows no result.",
             "rights": {**rights, "license": "public domain"}, "url": url, "file": f"assets/{out_name}"}
    return source, asset


def open_paper_assets(cache: Path | None) -> tuple[list[dict], list[dict], list[dict]]:
    sources, passages, assets = [], [], []
    for pmid, kind, wanted, topics in OPEN_PAPERS:
        record = europe_pmc(pmid, cache)
        pmc = record.get("pmcid")
        xml = _get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML", cache).decode("utf-8", "replace")
        found = re.search(rf"creativecommons\.org/licenses/{kind}/(\d\.\d)", xml)
        if not found:
            raise SystemExit(f"{pmc}: the licence is not the CC {kind.upper()} this pack assumes")
        name = f"CC {kind.upper().replace('-', ' ')} {found.group(1)}".replace("CC BY NC", "CC BY-NC")
        free = kind == "by"
        source_rights = {"read": "allowed", "store_copy": "allowed" if free else "non_commercial",
                         "quote": "allowed" if free else "non_commercial",
                         "show_figure": "allowed" if free else "non_commercial",
                         "reexport": "allowed" if free else "non_commercial",
                         "license": f"{name}: attribute the authors"
                                    + ("" if free else "; non-commercial use only") + "; only captions are stored here"}
        ref = f"PMID{pmid}"
        sources.append({"source_ref": ref, "title": record["title"].rstrip("."), "kind": "article",
                        "rights": source_rights, "url": f"https://europepmc.org/article/MED/{pmid}",
                        "doi": record.get("doi"), "pmid": pmid, "pmcid": pmc, "retrieved_on": TODAY,
                        "origin": "verified_api"})
        seen: set[str] = set()
        for m in re.finditer(r'<(fig|table-wrap) id="([^"]+)"[^>]*>(.*?)</\1>', xml, re.S):
            tag, element, body = m.groups()
            if element not in wanted:
                continue
            label = re.search(r"<label>(.*?)</label>", body, re.S)
            caption = re.search(r"<caption>(.*?)</caption>", body, re.S)
            if not (label and caption):
                raise SystemExit(f"{pmc} {element}: no label or caption")
            label_text = re.sub(r"<[^>]+>", "", label.group(1)).strip()
            text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", caption.group(1))).strip()
            seen.add(element)
            assets.append({
                "asset_ref": f"K4:{ref}:{element}", "source_ref": ref, "kind": "figure" if tag == "fig" else "table",
                "label": label_text, "caption": text, "panel": "",
                "rights": {"read": "allowed", "store_copy": "link_only", "quote": source_rights["quote"],
                           "show_figure": source_rights["show_figure"], "reexport": source_rights["reexport"],
                           "license": name},
                "url": f"https://europepmc.org/article/MED/{pmid}#{element}", "file": None})
            passages.append({
                "passage_id": f"K4:{ref}:{element}:caption", "source_ref": ref, "locator": f"{tag}:{element}",
                "text": _clip(f"{label_text}. {text}", 1200), "kind": "general_principle",
                "topics": ["figure", *topics], "allowed_claims": ["describe_method", "define_term"],
                "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
                "scope_note": f"A {tag.replace('table-wrap', 'table')} caption from a paper on "
                              f"{topics[0].replace('_', ' ')}; it describes that paper's data, not any "
                              "compound outside it."})
        missing = set(wanted) - seen
        if missing:
            raise SystemExit(f"{pmc}: no figure or table with the id {sorted(missing)}")
    return sources, passages, assets


def build_k4(cache: Path | None) -> tuple[list[dict], list[dict], list[dict]]:
    """Figures and tables of four open papers (records only), three public-domain drawings (local
    files), and five synthetic refusal cases."""
    import shutil

    sources: list[dict] = []
    passages: list[dict] = []
    assets: list[dict] = []
    pmid = "26811972"
    record = europe_pmc(pmid, cache)
    pmc = record.get("pmcid")
    xml = _get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmc}/fullTextXML", cache).decode("utf-8", "replace")
    if "creativecommons.org/licenses/by/4.0" not in xml:
        raise SystemExit(f"{pmc}: the licence is not the CC BY 4.0 this pack assumes")
    ref = f"PMID{pmid}"
    sources.append({
        "source_ref": ref, "title": record["title"].rstrip("."), "kind": "article",
        "rights": {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "allowed",
                   "reexport": "allowed", "license": "CC BY 4.0 (creativecommons.org/licenses/by/4.0): "
                   "attribute the authors; the figures are not stored here, only their captions"},
        "url": f"https://europepmc.org/article/MED/{pmid}", "doi": record.get("doi"), "pmid": pmid,
        "pmcid": pmc, "retrieved_on": TODAY, "origin": "verified_api"})
    for m in re.finditer(r'<fig id="([^"]+)"[^>]*>(.*?)</fig>', xml, re.S):
        label = re.search(r"<label>(.*?)</label>", m.group(2), re.S)
        caption = re.search(r"<caption>(.*?)</caption>", m.group(2), re.S)
        if not (label and caption):
            continue
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", caption.group(1))).strip()
        label_text = re.sub(r"<[^>]+>", "", label.group(1)).strip()
        assets.append({
            "asset_ref": f"K4:{ref}:{m.group(1)}", "source_ref": ref, "kind": "figure", "label": label_text,
            "caption": text, "panel": "",
            "rights": {"read": "allowed", "store_copy": "link_only", "quote": "allowed", "show_figure": "allowed",
                       "reexport": "allowed", "license": "CC BY 4.0"},
            "url": f"https://europepmc.org/article/MED/{pmid}#{m.group(1)}", "file": None})
        passages.append({
            "passage_id": f"K4:{ref}:{m.group(1)}:caption", "source_ref": ref,
            "locator": f"figure:{m.group(1)}", "text": _clip(f"{label_text}. {text}", 1200),
            "kind": "general_principle", "topics": ["figure", "tox21", "profiling"],
            "allowed_claims": ["describe_method", "define_term"],
            "forbidden_claims": ["measured_on_subject", "override_prediction", "set_verdict"],
            "scope_note": "A figure caption from a paper on the Tox21 collection; it describes the paper's "
                          "data, not any compound outside it."})

    # The one local file: a public-domain structure drawing, used to exercise embedding.
    folder = ROOT / "K4" / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    source_png = Path(__file__).resolve().parents[3] / "docs" / "plans" / "agent-layer" / "assets" / "caffeine-commons.png"
    shutil.copyfile(source_png, folder / "caffeine-commons.png")
    sources.append({
        "source_ref": "Commons:Caffeine.svg", "title": "Caffeine.svg (structure drawing)", "kind": "database",
        "rights": {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "allowed",
                   "reexport": "allowed", "license": "public domain (Wikimedia Commons, Icey and ClockworkSoul)"},
        "url": "https://commons.wikimedia.org/wiki/File:Caffeine.svg", "doi": None, "pmid": None, "pmcid": None,
        "retrieved_on": TODAY, "origin": "verified_api"})
    assets.append({
        "asset_ref": "K4:commons-caffeine", "source_ref": "Commons:Caffeine.svg", "kind": "figure",
        "label": "Caffeine structure", "caption": "The 2D structure of caffeine (PubChem CID 2519), a drawing "
        "for identification. It is not an attribution map and shows no result.",
        "rights": {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "allowed",
                   "reexport": "allowed", "license": "public domain"},
        "url": "https://commons.wikimedia.org/wiki/File:Caffeine.svg", "file": "assets/caffeine-commons.png"})

    for file_name, out_name, label, noun in COMMONS_DRAWINGS:
        drawing_source, drawing_asset = commons_drawing(file_name, out_name, label, noun, folder, cache)
        sources.append(drawing_source)
        assets.append(drawing_asset)
    paper_sources, paper_passages, paper_assets = open_paper_assets(cache)
    sources += paper_sources
    passages += paper_passages
    assets += paper_assets

    # Five cases a figure must NOT be embedded, so the refusal paths are exercised.
    refusals = [
        ("denied", {"show_figure": "denied"}, "the publisher's terms deny showing the figure"),
        ("unchecked", {"show_figure": "unchecked"}, "rights were never checked for this figure"),
        ("link-only", {"show_figure": "link_only"}, "only a link and a short quotation are allowed"),
        ("third-party", {"show_figure": "unchecked", "license": "reproduced from another publication with permission"},
         "a third-party figure inside an open paper keeps its own rights"),
        ("project-only", {"show_figure": "non_commercial", "reexport": "denied"},
         "may be shown in the project, never re-exported"),
    ]
    sources.append({
        "source_ref": "fixture-refusals", "title": "Synthetic refusal cases for figure rights", "kind": "documentation",
        "rights": {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "denied",
                   "reexport": "denied", "license": "synthetic fixture, written for tests"},
        "url": "", "doi": None, "pmid": None, "pmcid": None, "retrieved_on": TODAY, "origin": "fixture"})
    for name, rights, note in refusals:
        assets.append({
            "asset_ref": f"K4:fixture-{name}", "source_ref": "fixture-refusals", "kind": "figure",
            "label": f"Figure ({name})", "caption": f"SYNTHETIC FIXTURE. {note}. Not a real figure.",
            "rights": {"read": "allowed", "store_copy": "link_only", "quote": "allowed", "reexport": "unchecked",
                       "license": "", **rights},
            "url": "https://example.invalid/fixture", "file": None})
    return sources, passages, assets


def build_k1_fixture() -> tuple[list[dict], list[dict]]:
    """Four synthetic hERG profiles. Not evidence about any molecule."""
    sources, passages = [], []
    rights = {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "denied",
              "reexport": "allowed", "license": "synthetic fixture, written for tests"}
    cases = [
        ("X-17", "D1", "fixture:X-17", "FIXTURE (synthetic). Patch-clamp hERG IC50 of X-17: 45 uM, "
         "tested in HEK293 cells. Written for tests; this is not a measurement of any molecule."),
        ("X-17", "D2", "fixture:X-17", "FIXTURE (synthetic). A second, independent hERG IC50 of X-17: 3 uM "
         "(automated patch clamp). Written for tests; this is not a measurement of any molecule."),
        ("Z-09", "D1", "fixture:Z-09", "FIXTURE (synthetic). hERG result for Z-09 reported only as a bound: "
         "IC50 greater than 30 uM. Written for tests; this is not a measurement of any molecule."),
        ("W-22", "D1", "fixture:W-22", "FIXTURE (synthetic). Two documents report different hERG IC50 values "
         "for W-22 (8 uM and 60 uM) under different assay conditions. Written for tests; this is not a measurement of any molecule."),
    ]
    for name, tag, subject, text in cases:
        ref = f"fixture-{name}-{tag}"
        sources.append({"source_ref": ref, "title": f"Synthetic hERG fixture {name} {tag}",
                        "kind": "documentation", "rights": rights, "url": "", "doi": None, "pmid": None,
                        "pmcid": None, "retrieved_on": TODAY, "origin": "fixture"})
        passages.append({"passage_id": f"K1:{ref}", "source_ref": ref, "locator": "row:1", "text": text,
                          "kind": "direct_measurement", "topics": ["herg", "fixture"],
                          "about_subject": subject,
                          "scope_note": "Synthetic. Exists to test agreement, disagreement, bounds and conflict."})
    return sources, passages


# ---- K1R: real hERG records from ChEMBL ------------------------------------------------------

#: Pinned, so the pack can be rebuilt: the compounds were chosen from ChEMBL's hERG (CHEMBL240)
#: IC50 records to cover what the plan asks of direct evidence -- documents that agree, that differ
#: by orders of magnitude, that report only a bound, and compounds with a single document. The
#: *role* of each compound is computed from the data at build time, never written by hand.
CHEMBL_HERG = (
    # several documents, values within a few-fold of each other
    "CHEMBL850", "CHEMBL708", "CHEMBL583", "CHEMBL533", "CHEMBL1000", "CHEMBL55", "CHEMBL2368925",
    "CHEMBL219916",
    # several documents, values some fold apart
    "CHEMBL45816", "CHEMBL629", "CHEMBL914", "CHEMBL12713",
    # several documents, values orders of magnitude apart
    "CHEMBL1729", "CHEMBL473", "CHEMBL296419", "CHEMBL17157", "CHEMBL6966", "CHEMBL54", "CHEMBL42",
    "CHEMBL1423", "CHEMBL41", "CHEMBL1294",
    # reports a bound as well as, or instead of, a value
    "CHEMBL1112", "CHEMBL376488", "CHEMBL2041980",
    # one document only
    "CHEMBL23", "CHEMBL11", "CHEMBL193", "CHEMBL652", "CHEMBL809", "CHEMBL113",
)
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
MAX_DOCS_PER_COMPOUND = 8
_CHEMBL_RIGHTS = {"read": "allowed", "store_copy": "allowed", "quote": "allowed", "show_figure": "denied",
                  "reexport": "allowed",
                  "license": "ChEMBL, EMBL-EBI, CC BY-SA 3.0 (attribute ChEMBL; share alike)"}


def _chembl_activities(molecule: str, cache: Path | None) -> list[dict]:
    rows: list[dict] = []
    url = (f"{CHEMBL_API}/activity.json?" + urllib.parse.urlencode({
        "target_chembl_id": "CHEMBL240", "standard_type": "IC50", "standard_units": "nM",
        "molecule_chembl_id": molecule, "limit": 200}))
    while url:
        page = json.loads(_get(url, cache))
        rows += page["activities"]
        nxt = page["page_meta"].get("next")
        url = ("https://www.ebi.ac.uk" + nxt) if nxt else ""
    return [r for r in rows if not r.get("data_validity_comment") and not r.get("potential_duplicate")
            and r.get("standard_value") is not None and r.get("canonical_smiles")
            and r.get("standard_relation") in ("=", ">", "<", ">=", "<=", "~")]


def _chembl_documents(ids: list[str], cache: Path | None) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for start in range(0, len(ids), 40):
        chunk = sorted(ids[start:start + 40])
        url = f"{CHEMBL_API}/document.json?" + urllib.parse.urlencode(
            {"document_chembl_id__in": ",".join(chunk), "limit": 100})
        for doc in json.loads(_get(url, cache))["documents"]:
            found[doc["document_chembl_id"]] = doc
    return found


def _fold(ratio: float) -> str:
    return f"{ratio:,.0f}" if ratio >= 100 else f"{ratio:.3g}"


def _fmt_nm(value: float) -> str:
    return f"{value:g}" if value < 1000 else f"{value:,.0f}"


def build_k1r(cache: Path | None) -> tuple[list[dict], list[dict]]:
    """Real hERG IC50 records, one passage per (compound, document), from ChEMBL."""
    import statistics
    from collections import Counter, defaultdict

    from rdkit import Chem

    per_molecule: dict[str, list[dict]] = {m: _chembl_activities(m, cache) for m in CHEMBL_HERG}
    document_ids = sorted({r["document_chembl_id"] for rows in per_molecule.values() for r in rows})
    documents = _chembl_documents(document_ids, cache)
    sources: dict[str, dict] = {}
    passages: list[dict] = []
    for molecule in CHEMBL_HERG:
        rows = per_molecule[molecule]
        if not rows:
            raise SystemExit(f"ChEMBL holds no usable hERG IC50 record for {molecule}")
        name = next((r["molecule_pref_name"] for r in rows if r.get("molecule_pref_name")), molecule)
        smiles = Counter(r["canonical_smiles"] for r in rows).most_common(1)[0][0]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise SystemExit(f"RDKit cannot read the structure of {molecule}")
        subject = "smiles:" + Chem.MolToSmiles(mol)       # the predictor's own canonical form
        by_doc: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_doc[r["document_chembl_id"]].append(r)

        def median_of(rs: list[dict]) -> float | None:
            eq = [float(r["standard_value"]) for r in rs if r["standard_relation"] == "="]
            return statistics.median(eq) if eq else None

        medians = {d: median_of(rs) for d, rs in by_doc.items()}
        valued = sorted((v, d) for d, v in medians.items() if v)
        # Show the lowest and the highest document first, so a spread is never hidden by the cap.
        keep: list[str] = []
        for _, d in (valued[:1] + valued[-1:]):
            if d not in keep:
                keep.append(d)
        for d in sorted(by_doc, key=lambda d: (-len(by_doc[d]), d)):
            if len(keep) >= MAX_DOCS_PER_COMPOUND:
                break
            if d not in keep:
                keep.append(d)
        has_bound = any(r["standard_relation"] != "=" for r in rows)
        values = [v for v, _ in valued]
        if len(by_doc) == 1:
            role = "one document only"
        elif len(values) >= 2:
            ratio = max(values) / max(min(values), 1e-9)
            role = (f"{len(by_doc)} documents; their medians range from {_fmt_nm(min(values))} to "
                    f"{_fmt_nm(max(values))} nM ({_fold(ratio)}-fold)")
        else:
            role = f"{len(by_doc)} documents, none with a measured value"
        if has_bound:
            role += "; at least one record is a bound (> or <), not a value"

        mref = f"ChEMBL:{molecule}"
        sources[mref] = {
            "source_ref": mref, "title": f"ChEMBL hERG IC50 records of {name} ({molecule})",
            "kind": "database", "rights": _CHEMBL_RIGHTS,
            "url": f"https://www.ebi.ac.uk/chembl/explore/compound/{molecule}", "doi": None, "pmid": None,
            "pmcid": None, "retrieved_on": TODAY, "origin": "verified_api"}
        passages.append({
            "passage_id": f"K1R:{molecule}:summary", "source_ref": mref, "locator": "summary",
            "text": (f"ChEMBL holds hERG (KCNH2, CHEMBL240) IC50 records of {name} ({molecule}) from "
                     f"{role}. They come from different papers and assay formats; this passage "
                     "reports them side by side and does not say which one to believe."),
            "kind": "same_subject_context", "about_subject": subject, "topics": ["herg", "ic50", "chembl", "summary"],
            "scope_note": "A tally of the records ChEMBL holds for this exact structure, computed from them. "
                          "It is context about the compound, not a measurement and not a verdict."})
        for doc in keep:
            rs = by_doc[doc]
            meta = documents.get(doc, {})
            ref = f"ChEMBL:{doc}"
            if ref not in sources:
                sources[ref] = {
                    "source_ref": ref, "title": (meta.get("title") or f"ChEMBL document {doc}").rstrip("."),
                    "kind": "database", "rights": _CHEMBL_RIGHTS,
                    "url": f"https://www.ebi.ac.uk/chembl/explore/document/{doc}",
                    "doi": meta.get("doi") or None,
                    "pmid": str(meta["pubmed_id"]) if meta.get("pubmed_id") else None,
                    "pmcid": None, "retrieved_on": TODAY, "origin": "verified_api"}
            shown = sorted({(r["standard_relation"], float(r["standard_value"])) for r in rs},
                           key=lambda t: t[1])
            listed = "; ".join(f"{rel}{_fmt_nm(val)} nM" if rel != "=" else f"{_fmt_nm(val)} nM"
                               for rel, val in shown[:5])
            assay = Counter(r["assay_chembl_id"] for r in rs).most_common(1)[0][0]
            described = next(r["assay_description"] for r in rs if r["assay_chembl_id"] == assay)
            venue = " ".join(str(x) for x in (meta.get("journal"), meta.get("year")) if x)
            text = (f"hERG (KCNH2) IC50 reported for {name} ({molecule}) in {venue or 'a document'} "
                    f"(ChEMBL {doc}): {listed}"
                    f"{' (' + str(len(rs)) + ' records)' if len(rs) > 1 else ''}. "
                    f"Assay {assay}: {_clip(described or 'no description', 260)}")
            passages.append({
                "passage_id": f"K1R:{molecule}:{doc}", "source_ref": ref,
                "locator": f"activity:{assay}", "text": _clip(text, 900),
                "kind": "direct_measurement", "about_subject": subject,
                "topics": ["herg", "ic50", "chembl"] + (["bound"] if any(r["standard_relation"] != "=" for r in rs) else []),
                # What the paper measured may be said; what it means for the verdict may not: that
                # stays with the endpoint's own rule.
                "forbidden_claims": ["override_prediction", "set_verdict"],
                "scope_note": "One document's reported hERG IC50 for this exact structure, in its own assay "
                              "format. Values from different documents or formats are not interchangeable, and "
                              "none of them sets the endpoint's verdict by itself."})
    return list(sources.values()), passages



def write_pack(pack_id: str, title: str, description: str, owner: str, origin: str, notes: str,
               sources: list[dict], passages: list[dict], assets: list[dict] | None = None) -> None:
    folder = ROOT / pack_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sources.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in sources), encoding="utf-8")
    (folder / "passages.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in passages), encoding="utf-8")
    (folder / "assets.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in (assets or [])), encoding="utf-8")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from toxagent.knowledge.packs import content_sha256

    manifest = {
        "pack_id": pack_id, "version": f"{TODAY}-seed1", "title": title, "owner": owner,
        "description": description, "approval": {"status": "proposed", "approver": "", "on": ""},
        "content_sha256": content_sha256(folder), "created_on": TODAY, "origin": origin, "notes": notes}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(f"{pack_id}: {len(sources)} sources, {len(passages)} passages -> {folder}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-cache", type=Path, default=None,
                        help="directory to read and write raw API responses, for a reproducible rebuild")
    args = parser.parse_args()
    cache = args.offline_cache
    s, p = build_k2(cache)
    write_pack("K2", "Principles and methods (pilot seed)",
               "Open sources on the limits of assays, the hERG channel and attribution methods.",
               "science team (to be assigned)", "curated",
               "Verified sources chosen for the pilot's gaps (about 28, against a target of about 25). "
               "Proposed, not approved.", s, p)
    s, p = build_k3(cache)
    write_pack("K3", "Tox21 NR-AR (pilot seed)",
               "Task definitions of NR-AR and NR-AR-LBD and two antagonist records from PubChem, and twelve "
               "misreading examples drafted from their text.",
               "science team + evaluation (to be assigned)", "curated",
               "The misreading examples are DRAFTED by the builder from the records' own sentences (each quote "
               "is verified verbatim at build time) and have not been reviewed by a curator.", s, p)
    s, p, a = build_k4(cache)
    write_pack("K4", "Figures and tables with their rights (pilot seed)",
               "Captions and rights of the figures and tables of four open papers, three local public-domain "
               "drawings and five synthetic refusal cases.",
               "data editing + frontend (to be assigned)", "curated",
               "Real assets: 5 figures of one CC BY paper, 6 figures/tables of two more CC BY papers, 3 figures of "
               "one CC BY-NC paper (project use only), 3 public-domain drawings held as files. Five synthetic "
               "refusal cases remain, flagged as fixtures. Rights decide per action; nothing here is approved.",
               s, p, a)
    s, p = build_k1r(cache)
    write_pack("K1R", "hERG direct evidence (real ChEMBL records)",
               "hERG IC50 records of about thirty compounds, one passage per paper, with the paper named.",
               "science + data (to be assigned)", "curated",
               "Real records from ChEMBL (CC BY-SA 3.0), selected by rule for agreement, disagreement, bounds "
               "and single-document cases. Proposed, not approved; a record is what its paper reported, not a "
               "verdict.", s, p)
    s, p = build_k1_fixture()
    write_pack("K1", "hERG direct evidence (SYNTHETIC FIXTURE)",
               "Four synthetic profiles for tests. Not evidence about any molecule.",
               "science + data (to be assigned)", "fixture",
               "Replace with about thirty curated profiles with their original papers.", s, p)


if __name__ == "__main__":
    main()
