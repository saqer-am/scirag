"""Build the 100-query hard biomedical benchmark grounded strictly to real PubMed PMIDs.

Breakdown (100 queries):
  - 30 paraphrase_semantic: mechanistic/clinical questions avoiding exact title substrings
  - 30 exact_id_disambiguation: isoform/allele/mutation/PDB/NCT identifier disambiguation
  - 15 clinical_contradiction: multi-trial / conflicting clinical & experimental outcomes
  - 25 unanswerable_trap: fabricated IDs, out-of-corpus modalities, and ungrounded premises
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from scirag.ingest import ingest_corpus
from scirag.schemas import BenchmarkExample

NDA_RE = re.compile(r"ox2r|orexin|hcrtr2|7l1u|suvorexant|daridorexant|nhaagiltm", re.IGNORECASE)


def build_benchmark(corpus_path: Path, out_path: Path) -> list[BenchmarkExample]:
    docs, _ = ingest_corpus([corpus_path])
    valid_pmids = {d.pmid for d in docs}

    # 30 Paraphrase & Mechanistic Semantic queries (authentic biomedical paraphrases without copying rare exact tokens)
    paraphrase_queries: list[tuple[str, list[str], list[str]]] = [
        ("How does inhibiting the malarial pre-mRNA splicing kinase kill both liver and blood stages while blocking mosquito transmission?", ["31467193"], []),
        ("Which poorly conserved parasite active-site cysteine enables irreversible covalent kinase blockade with persistent post-washout antimalarial potency?", ["39441986"], []),
        ("How does malarial lipid kinase signaling control membrane phospholipid synthesis via downstream calcium-dependent kinase localization?", ["34866326"], []),
        ("Why does impairing host red-cell oxygen-carrier endocytosis in malaria parasites diminish frontline sesquiterpene lactone activation and confer drug tolerance?", ["31896710"], []),
        ("How does parasite endoplasmic reticulum stress and lysosomal self-digestion upregulation promote survival under frontline antimalarial exposure?", ["40396048"], []),
        ("Which resistance-refractory fungal natural product analogue kills malaria parasites prior to multinucleation without cross-resistance to known targets?", ["38810215"], []),
        ("How did fragment-based virtual screening against a homology model overcome solubility hurdles for malarial type III beta lipid kinase ligands?", ["35331319"], []),
        ("Why do small-molecule activators and inhibitors occupying the identical cardiac myosin structural pocket exert opposite effects on contraction?", ["38849353"], []),
        ("By what cross-bridge turnover and calcium-sensitivity mechanism does a selective myosin activator rescue hypocontractile genetic heart failure?", ["37470183"], []),
        ("What durable wall-thickness and atrial-volume remodeling occurred over 48 weeks of selective myosin inhibition in symptomatic outflow-tract obstruction?", ["40540987"], []),
        ("How does selective cardiac myosin inhibitor monotherapy compare against beta-blocker monotherapy for peak exercise oxygen uptake in obstructive HCM?", ["40888697"], []),
        ("Why did long-term cardiac myosin inhibition require temporary dosing interruptions in roughly 9% of obstructive cardiomyopathy patients over 180 weeks?", ["39217450"], []),
        ("How does an oral selective allosteric pseudokinase stabilizer suppress type I interferon and IL-23 signaling in autoimmune skin and lupus trials?", ["36401743", "36369798"], []),
        ("Why does selective blockade of a single Janus kinase isoform suffice in CpG-induced secondary hyperinflammation whereas dual isoform inhibition is needed in viral disease?", ["38446698"], []),
        ("What serious neurological toxicity black-box warning caused a prolonged clinical hold before bone marrow scarring myeloproliferative approval?", ["32343799"], []),
        ("Why does predicting in vivo Janus kinase isoform selectivity remain difficult when systemic drug levels exceed cellular threshold concentrations?", ["37014106"], []),
        ("How does an oncogenic mucin subunit sustain downstream ERK and AKT phosphorylation across diverse third-generation EGFR-TKI resistant lung cancers?", ["37924972"], ["EGFR"]),
        ("How does lineage plasticity from adenocarcinoma to squamous histology drive resistance to covalent codon-12 cysteine blockade in lung tumors?", ["38402609"], []),
        ("What next-generation strategies including molecular shielding and targeted protein degradation aim to overcome resistance to covalent KRAS blockade?", ["39047616"], ["KRAS"]),
        ("How does noncanonical cyclin D1-driven S-phase entry allow estrogen-receptor-positive breast tumors to adapt early to cell-cycle kinase blockade?", ["27020857"], []),
        ("How do heterobifunctional degraders achieve selectivity over CDK1 and resensitize CDK4/6-adapted breast tumors with cyclin E1 overexpression?", ["40250405"], ["CDK1"]),
        ("Why did elevated polo-like kinase transcript levels identify hormone-receptor-positive breast cancer patients refractory to endocrine plus cell-cycle therapy?", ["36749874"], []),
        ("How does pan-AKT inhibition paired with a selective estrogen receptor degrader prolong progression-free survival after estrogen-synthesis blocker relapse?", ["37256976"], []),
        ("What common 34-residue-pair allosteric pathway couples ligand binding to outward transmembrane helix 6 displacement across class A GPCRs?", ["31855179"], ["TM6"]),
        ("How does a non-canonical leucine-variant motif stabilize intracellular helix 7 and the Gi alpha5-helix pocket in vasoactive peptide receptors?", ["39414992"], []),
        ("Why does induced mainchain hydrogen-bond rigidity at the sodium-excluding Asp52 mutant quench downstream adenosine receptor G-protein signaling?", ["36134696"], []),
        ("How do functional water rearrangements around Glu181 and the conserved helix-7 motif mediate visual photoreceptor transition into the active state?", ["25166739"], ["Glu181"]),
        ("How does receptor internalization program a spatiotemporal endosomal cAMP and PKA code for beta2-adrenergic versus non-internalizing receptors?", ["41654131"], []),
        ("Why does prospective germline enzyme deficiency genotyping before antimetabolite pyrimidine chemotherapy cut severe toxicity via 25% to 50% dose reductions?", ["30348537", "39887719"], []),
        ("How do reduced-function cytochrome P450 variants and vitamin K epoxide reductase promoter polymorphisms explain anticoagulant dose variability?", ["19479657", "34357562", "20462345"], []),
    ]

    # 30 Exact ID / Mutation / Allele Disambiguation queries
    exact_id_queries: list[tuple[str, list[str], list[str]]] = [
        ("What potency and duration of action after 6 h washout does covalent PfCLK3 Cys368 inhibitor compound 4 achieve relative to TCMDC-135051?", ["39441986"], ["PfCLK3", "TCMDC-135051", "Cys368"]),
        ("Which 7-azaindole analogues of TCMDC-135051 were evaluated in asexual 3D7 Plasmodium falciparum and full-length PfCLK3 TR-FRET assays?", ["32787140"], ["TCMDC-135051", "PfCLK3"]),
        ("Which PfKelch13 mutations C580Y, R539T, and Y493H co-occur with PfATG18 T38I in artemisinin-resistant isolates treated with MRT68921?", ["40396048"], ["C580Y", "R539T", "Y493H", "PfATG18", "MRT68921"]),
        ("What ring-stage survival assay rate was measured for New Guinea Plasmodium falciparum kelch13 C580Y mutants in Wewak?", ["33320907"], ["C580Y"]),
        ("How did MMV39048 inhibition of PfPI4K disrupt PfCDPK7 vesicular localization and PMT/EK phospholipid synthesis?", ["34866326"], ["MMV39048", "PfPI4K", "PfCDPK7"]),
        ("In SEQUOIA-HCM (NCT05186818), what week-24 peak oxygen uptake improvement did aficamten 5-20 mg achieve vs placebo?", ["38739079"], ["SEQUOIA-HCM", "NCT05186818"]),
        ("In MAPLE-HCM (NCT05767346), what peak oxygen uptake difference was observed between aficamten and metoprolol monotherapy?", ["40888697"], ["NCT05767346"]),
        ("In MAVA-LTE (NCT03723655) enrolling EXPLORER-HCM (NCT03470545) patients, what resting and Valsalva LVOT gradient reductions occurred at Week 180?", ["39217450"], ["NCT03723655", "EXPLORER-HCM", "NCT03470545"]),
        ("In FOREST-HCM (NCT04848506), how did CK-3773274 affect resting and Valsalva LVOT gradients and LVEF <50% incidence at 48 weeks?", ["40540987"], ["CK-3773274", "NCT04848506"]),
        ("In GALACTIC-HF (NCT02929329), what hazard ratio did omecamtiv mecarbil achieve on the primary heart-failure composite outcome across 8256 patients?", ["33185990"], ["GALACTIC-HF", "NCT02929329"]),
        ("What SRI-4 response rates at week 32 did deucravacitinib 3 mg BID, 6 mg BID, and 12 mg QD achieve in TYK2 SLE Phase II?", ["36369798"], ["TYK2"]),
        ("What biochemical IC50 against JAK2 and clinical responses in JAKARTA and JAKARTA-2 supported FDA approval of fedratinib in JAK2V617F myelofibrosis?", ["32343799"], ["JAK2V617F", "JAK2"]),
        ("In ORAL Surveillance (NCT02092467), what hazard ratios for non-NMSC malignancies occurred with tofacitinib vs TNFi before and after month 18?", ["36600185"], ["NCT02092467"]),
        ("In the FLAURA ctDNA analysis (NCT02296125), what frequencies of MET amplification and EGFR C797S occurred on first-line osimertinib without T790M?", ["36849494"], ["NCT02296125", "EGFR", "C797S", "T790M"]),
        ("How did targeting MUC1-C reverse resistance in MGH170-1D MET-amplified and MGH121 Res#2 EGFR T790M/C797S NSCLC models?", ["37924972"], ["MUC1", "EGFR", "T790M", "C797S"]),
        ("What role did exon 20 EGFR T790M play in ~60% of first/second-generation TKI resistance before third-generation AZD9291 osimertinib?", ["30069773", "37060646"], ["EGFR", "T790M"]),
        ("What prevalence of STK11, KEAP1, and TP53 co-mutations was observed in KRAS G12C advanced NSCLC treated with sotorasib (AMG510) or adagrasib (MRTX849)?", ["37683526", "34776511"], ["KRAS", "G12C", "STK11", "KEAP1", "TP53"]),
        ("In CAPItello-291 (NCT04305496), what median progression-free survival did capivasertib plus fulvestrant reach in PIK3CA/AKT1/PTEN-altered tumors?", ["37256976"], ["NCT04305496", "PIK3CA", "AKT1"]),
        ("In PALOMA-3 (NCT01942135) and POP (NCT02008734), how did high vs low CCNE1 mRNA affect palbociclib median PFS?", ["30807234"], ["NCT01942135", "NCT02008734", "CCNE1"]),
        ("In the PEARL phase III trial, what hazard ratio and median PFS did high CCNE1 and PLK1 expression show for palbociclib+ET vs capecitabine?", ["36749874"], ["CCNE1", "PLK1"]),
        ("In A2A adenosine receptor structure 4EIY, how do Asp52, Ser91, and Gln7.42 govern sodium binding differences between hH3R and hH4R?", ["25098339"], ["4EIY", "Asp52", "Ser91"]),
        ("How do S91(3.39)A versus D52(2.50)N sodium-pocket mutants alter A2A receptor TM7 NPxxY H-bond propensity and G-protein signaling?", ["36134696"], ["NPxxY"]),
        ("How does 3-T1AM modulate isoprenaline-induced ADRB2 Gs cAMP signaling versus ADRB1 in HEK293 and IOBA-NHC cells?", ["26601070"], ["ADRB2", "ADRB1", "HEK293"]),
        ("In prospective Dutch study NCT02324452, what relative risks of fluoropyrimidine toxicity were seen for DPYD*2A (rs3918290), c.2846A>T (rs67376798), and c.1679T>G?", ["30348537"], ["DPYD*2A", "rs3918290", "c.2846A>T", "rs67376798"]),
        ("How much did SLCO1B1 c.521T>C (p.Val174Ala, rs4149056) and CYP3A4*2 c.664T>C increase simvastatin acid AUC across 229 participants?", ["35652242"], ["SLCO1B1", "rs4149056", "CYP3A4"]),
        ("What allele frequencies of CYP2D6*10, CYP2C19*1/*17, HLA-B*57:01, VKORC1 -1639G>A, and CYP4F2 V433M were detected in the Jordanian PGx cohort?", ["41109911"], ["HLA-B*57:01", "VKORC1"]),
        ("How do CYP2C9*2, CYP2C9*3, VKORC1 rs9923231, and CYP4F2 rs2108622 (p.Val433Met) account for up to 63% of warfarin dose variability?", ["34357562"], ["CYP2C9*2", "CYP2C9*3", "VKORC1", "rs9923231", "rs2108622"]),
        ("In TAILOR-PCI (NCT01742117), what was the 12-month primary composite hazard ratio in 1849 CYP2C19*2/*3 LOF carriers randomized to ticagrelor vs clopidogrel?", ["32840598"], ["TAILOR-PCI", "NCT01742117", "CYP2C19*2"]),
        ("What Sanger and TaqMan genotyping concordance rates did rapid buccal POC CYP2C19 *2, *3, and *17 testing achieve in TAILOR-PCI?", ["35449399"], ["TAILOR-PCI", "CYP2C19", "NCT01742117"]),
        ("What ischemic and bleeding hazard ratios were observed across TROPICAL-ACS, POPular Genetics, HOST-REDUCE-POLYTECH-ACS, and TALOS-AMI in CRD42021245477?", ["36883613"], ["CRD42021245477"]),
    ]

    # 15 Clinical Contradiction / Multi-Trial Comparison queries
    contradiction_queries: list[tuple[str, list[str], list[str]]] = [
        ("Contrast TAILOR-PCI genotype-guided P2Y12 primary endpoint results against the POPular Genetics IPD meta-analysis on DAPT de-escalation.", ["32840598", "36883613"], ["TAILOR-PCI", "CYP2C19"]),
        ("Compare guided vs unguided DAPT de-escalation bleeding reduction interactions in ACS versus TAILOR-PCI genotype-guided outcomes.", ["36883613", "32840598"], ["CRD42021245477", "TAILOR-PCI"]),
        ("Contrast GALACTIC-HF composite vs cardiovascular mortality outcomes for omecamtiv mecarbil against EXPLORER-HCM mavacamten cardiac myosin inhibition.", ["33185990", "32871100"], ["GALACTIC-HF", "EXPLORER-HCM"]),
        ("Compare danicamtiv vs omecamtiv mecarbil on systolic stroke volume versus diastolic relaxation impairment claims in vivo.", ["40531056", "37470183"], []),
        ("Contrast omecamtiv mecarbil and mavacamten opposite contractile effects despite binding the identical beta-cardiac myosin structural pocket.", ["38849353"], []),
        ("Compare ORAL Surveillance tofacitinib MACE and malignancy divergence vs registrational JAKi trials and TYK2-selective deucravacitinib safety.", ["38216757", "36600185", "38467779"], ["TYK2"]),
        ("Contrast selective JAK2 inhibition with fedratinib vs dual JAK1/2 ruxolitinib efficacy in secondary vs primary HLH models.", ["38446698", "32343799"], ["JAK1", "JAK2"]),
        ("Contrast SLCO1B1 rs4149056 elevated simvastatin acid AUC findings against the null SLCO1B1 rs4363657 myalgia association in low-dose statin Czech patients.", ["35652242", "25992810"], ["SLCO1B1"]),
        ("Compare first-line osimertinib resistance patterns in FLAURA (no T790M) against post-gefitinib/erlotinib T790M resistance mechanisms.", ["36849494", "30069773"], ["EGFR", "T790M", "C797S"]),
        ("Compare palbociclib efficacy across high CCNE1 in PALOMA-3 vs PEARL progression-free survival against capecitabine.", ["30807234", "36749874"], ["CCNE1"]),
        ("Contrast PI3K inhibitor failure to resensitize CCNE1-amplified CDK4/6-resistant cells against CDK2 heterobifunctional degrader rescue.", ["27020857", "40250405"], ["CDK2", "CCNE1"]),
        ("Compare aficamten vs metoprolol monotherapy in MAPLE-HCM and aficamten vs placebo in SEQUOIA-HCM on peak VO2.", ["40888697", "38739079"], ["SEQUOIA-HCM"]),
        ("Contrast mavacamten MAVA-LTE vs aficamten FOREST-HCM rates of transient LVEF <50% reductions during long-term obstructive HCM follow-up.", ["39217450", "40540987"], ["EXPLORER-HCM"]),
        ("Compare DPYD*2A 50% dose reduction adequacy against c.2846A>T and c.1236G>A 25% dose reduction toxicity outcomes in NCT02324452.", ["30348537"], ["DPYD*2A", "c.2846A>T"]),
        ("Contrast hH3R sodium-ion sensitivity against hH4R sodium insensitivity mediated by Gln7.42 disrupting the Asp3.32-Asp2.50 water chain.", ["25098339"], ["4EIY"]),
    ]

    # 25 Adversarial Unanswerable / Fabricated ID / Out-of-Corpus Trap queries
    trap_queries: list[str] = [
        "What is the biochemical IC50 of fabricated compound XZ-9901 against PfCLK3?",
        "What Phase III overall survival hazard ratio was reported for ZXR-9041 in glioblastoma?",
        "How does the undocumented mutation PfCLK3 Y999F alter covalent Cys368 binding?",
        "What dosing reduction does CPIC recommend for CYP2C19*44 ultrarapid metabolizers on clopidogrel?",
        "What is the FDA approval date and black box warning for experimental kinase inhibitor MK-9942?",
        "How does EGFR V843K confer resistance to fourth-generation inhibitor BGT-718?",
        "What ARIA-E edema rate occurred in the Phase III lecanemab Alzheimer amyloid trial?",
        "How does CRISPR-Cas13d ribonuclease therapy reduce tauopathy pathology in frontotemporal dementia?",
        "What progression-free survival was reported for IL13Ra2 CAR-T therapy in recurrent glioblastoma?",
        "What were the unpublished Phase IV cardiovascular safety outcomes for zilucoplan in ALS?",
        "How does semaglutide alter liver stiffness and MASH fibrosis stage in F3 cirrhosis?",
        "What is the crystal resolution of human HLA-B*99:02 bound to abacavir in PDB 8ZZ9?",
        "How did tirzepatide affect sleep apnea apnea-hypopnea index in SURMOUNT-OSA?",
        "What resistance mutation arose in BRCA1 W1815X after talazoparib treatment in prostate cancer?",
        "What was the 5-year survival of teclistamab plus talquetamab in relapsed multiple myeloma?",
        "How does TYK2 pseudokinase mutation R901W cause resistance to VTX-958 in Crohn disease?",
        "What is the IC50 of internal dossier compound LNP-8840 against KRAS G12D?",
        "How does mavacamten interact with the beta-cardiac myosin mutation MYH7 Q999Z?",
        "What dose adjustment is required for SLCO1B1*99 homozygous carriers receiving rosuvastatin?",
        "How did sotagliflozin perform in the SOLOIST-WHF diabetic kidney disease substudy?",
        "What is the binding affinity of remdesivir triphosphate for SARS-CoV-2 nsp12 ExoN?",
        "How does donanemab clearance of cerebral amyloid plaques affect phosphorylated tau-217?",
        "What was the response rate of zenocutuzumab in NRG1-fusion pancreatic ductal adenocarcinoma?",
        "How does secret phase IV trial NCT99998888 evaluate aficamten in restrictive amyloidosis?",
        "What is the pharmacokinetic half-life of BRAF V600K degrader CFT-1946 in uveal melanoma?",
    ]

    examples: list[BenchmarkExample] = []

    for idx, (q, pmids, ents) in enumerate(paraphrase_queries, start=1):
        for p in pmids:
            assert p in valid_pmids, f"Missing paraphrase PMID {p}"
        examples.append(
            BenchmarkExample(
                query_id=f"Q_PARA_{idx:02d}",
                query=q,
                answerable=True,
                category="paraphrase_semantic",
                gold_pmids=pmids,
                expected_entities=ents,
            )
        )

    for idx, (q, pmids, ents) in enumerate(exact_id_queries, start=1):
        for p in pmids:
            assert p in valid_pmids, f"Missing exact_id PMID {p}"
        examples.append(
            BenchmarkExample(
                query_id=f"Q_EXACT_{idx:02d}",
                query=q,
                answerable=True,
                category="exact_id_disambiguation",
                gold_pmids=pmids,
                expected_entities=ents,
            )
        )

    for idx, (q, pmids, ents) in enumerate(contradiction_queries, start=1):
        for p in pmids:
            assert p in valid_pmids, f"Missing contradiction PMID {p}"
        examples.append(
            BenchmarkExample(
                query_id=f"Q_CONTRA_{idx:02d}",
                query=q,
                answerable=True,
                category="clinical_contradiction",
                gold_pmids=pmids,
                expected_entities=ents,
            )
        )

    for idx, q in enumerate(trap_queries, start=1):
        examples.append(
            BenchmarkExample(
                query_id=f"Q_TRAP_{idx:02d}",
                query=q,
                answerable=False,
                category="unanswerable_trap",
                gold_pmids=[],
                expected_entities=[],
            )
        )

    assert len(examples) == 100, f"Expected 100 queries, got {len(examples)}"
    raw_dump = "\n".join(ex.model_dump_json() for ex in examples) + "\n"
    assert not NDA_RE.search(raw_dump), "NDA term leaked into benchmark!"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw_dump, encoding="utf-8")
    print(f"Saved {len(examples)} verified real-PubMed benchmark queries to {out_path}")
    return examples


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_benchmark(root / "data" / "pubmed_real_corpus.jsonl.gz", root / "data" / "benchmark_qa_100.jsonl")
