"""Build literature_comparison.csv.

Usage: python literature_comparison.py <out_dir>
Paper facts come only from the papers themselves (team copies in 'Reference papers/' on the main branch,
read on 2026-12-20) or, for FLamby, from its README BibTeX and benchmark CSVs at commit edacf54. Numbers quoted from
a paper are verbatim. FLamby numbers are read from flamby_benchmark_comparison.csv, so nothing is transcribed by hand.
Fields that could not be verified are written as 'not verified', never guessed.
"""
import sys
from pathlib import Path
import pandas as pd

OUT = Path(sys.argv[1])
fb = pd.read_csv(OUT / "flamby_benchmark_comparison.csv")

COLS = ["id", "authors", "year", "title", "venue", "doi_or_url", "verified_from", "task_and_data", "partition",
        "n_clients", "methods", "metric", "reported_result", "this_project_comparable_result", "comparability", "reason"]
FLAMBY = dict(authors="Ogier du Terrail J, Ayed S-S, Cyffers E, et al. (24 authors)", year=2022,
              title="FLamby: Datasets and Benchmarks for Cross-Silo Federated Learning in Realistic Healthcare Settings",
              venue="Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks track, pp. 5315-5334",
              doi_or_url="https://proceedings.neurips.cc/paper_files/paper/2022/file/232eee8ef411a0a316efa298d7be3c2b-Paper-Datasets_and_Benchmarks.pdf",
              verified_from="BibTeX in third_party/FLamby/README.md and benchmark CSVs third_party/FLamby/flamby/results/ (commit edacf54). "
                            "The CSVs are the repository's benchmark results; whether they equal the figures printed in the paper was not checked.")
rows = []


def flamby_row(i, ds, method_fb, ours, test="Pooled Test", extra=""):
    r = fb[(fb.dataset == ds) & (fb.flamby_method == method_fb) & (fb.test_set.str.startswith(test))].iloc[0]
    mu = f", mu={r.flamby_mu:g}" if str(r.flamby_mu) not in ("", "nan") else ""
    rows.append(dict(FLAMBY, id=i,
                     task_and_data=("Fed-HeartDisease (UCI, 4 hospitals)" if ds == "heart_disease" else "Fed-ISIC2019 (6 acquisition centres)"),
                     partition="real, natural centre split (same official train/test split as this project)",
                     n_clients=4 if ds == "heart_disease" else 6, methods=f"{method_fb}{mu}", metric=f"{r.metric_flamby_definition} on {r.test_set}",
                     reported_result=f"{r.flamby_mean:.4f} +/- {r.flamby_std_ddof1:.4f} (n={int(r.flamby_n_seeds)} seeds, 42-46)",
                     this_project_comparable_result=f"{r.this_project_method}: {r.this_project_mean:.4f} +/- {r.this_project_std_ddof1:.4f} "
                                                    f"(n={int(r.this_project_n_seeds)} seeds, 0-4; FLamby's metric recomputed from saved test predictions)",
                     **extra))


flamby_row(1, "heart_disease", "FedAvg100", "fedavg", extra=dict(comparability="directly comparable",
           reason="Same data, split, model (Linear(13,1)), loss, SGD lr 0.001, batch 4, 100 local updates, 15 rounds, FLamby metric. "
                  "Differences: seeds and software versions only. Gap -0.027 is about one FLamby seed SD (0.027)."))
flamby_row(2, "heart_disease", "FedProx100", "fedprox", extra=dict(comparability="partially comparable",
           reason="Same protocol but FLamby used mu=0.01; this project selected mu=0.001 on validation. Both mu values reproduce FedAvg: "
                  "FLamby's own FedProx100 and FedAvg100 rows are identical for all 25 seed x test entries, as are this project's metrics."))
flamby_row(3, "heart_disease", "Pooled Training", "pooled", extra=dict(comparability="partially comparable",
           reason="Same model and Adam lr 0.001, batch 4, 50 epochs, but FLamby's pooled mode standardises with pooled-training statistics "
                  "(train and 'Pooled Test'), while this project standardises every client with its own training statistics for all methods. "
                  "Not a like-for-like preprocessing; see final_experiment_audit.md finding F3."))
flamby_row(4, "isic2019", "FedAvg100", "fedavg", extra=dict(comparability="partially comparable",
           reason="Same data, split, loss, SGD lr 0.01, batch 64, 100 updates, but FLamby fine-tunes the full EfficientNet-B0 with on-line "
                  "augmentation, while this project trains only the head on a frozen backbone with cached features (10 views). "
                  "FLamby's FedAvg SD across seeds is large (0.114)."))
flamby_row(5, "isic2019", "FedProx100", "fedprox", extra=dict(comparability="partially comparable",
           reason="As row 4; also FLamby used mu=0.001, this project mu=1 (selected on validation)."))
flamby_row(6, "isic2019", "Pooled Training", "pooled", extra=dict(comparability="partially comparable",
           reason="Full fine-tuning (FLamby) vs frozen backbone + linear head (this project). The 0.21 gap is the expected cost of freezing "
                  "the backbone, not evidence of a defect; the frozen-backbone choice is documented in docs/methodology.md."))

rows += [
    dict(id=7, authors="McMahan HB, Moore E, Ramage D, Hampson S, Aguera y Arcas B", year=2017,
         title="Communication-Efficient Learning of Deep Networks from Decentralized Data",
         venue="Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS), PMLR 54:1273-1282",
         doi_or_url="PMLR volume 54, pp. 1273-1282 (as cited in the team abstract; link not checked in this audit)",
         verified_from="Reference [1] of the team abstract (Abstract/Federated Learning-Abstract.pdf on main) and FLamby's FedAvg implementation docstring",
         task_and_data="not re-read in this audit (algorithm paper, not healthcare data)", partition="not compared", n_clients="not compared",
         methods="FedAvg (algorithm source)", metric="not compared", reported_result="not used", this_project_comparable_result="n/a",
         comparability="contextual only", reason="Source of the FedAvg algorithm used via FLamby; no comparable numbers."),
    dict(id=8, authors="Li T, Sahu AK, Zaheer M, Sanjabi M, Talwalkar A, Smith V", year=2020,
         title="Federated Optimization in Heterogeneous Networks", venue="Proceedings of Machine Learning and Systems 2 (MLSys 2020)",
         doi_or_url="MLSys 2020 proceedings, vol. 2 (as cited in the team abstract; link not checked in this audit)",
         verified_from="Reference [2] of the team abstract; cited as FedProx source by ref-4 and ref-5 below",
         task_and_data="not re-read in this audit (algorithm paper, not healthcare data)", partition="not compared", n_clients="not compared",
         methods="FedProx (algorithm source)", metric="not compared", reported_result="not used", this_project_comparable_result="n/a",
         comparability="contextual only", reason="Source of the proximal term mu/2 ||w - w_t||^2; no comparable numbers."),
    dict(id=9, authors="Sivakumar N, Khan AR, Umar S, Ravikumar RN, Bremnavas I, Lunagaria M, Vaghela K, Tejani GG, Sharma SK", year=2025,
         title="A Hybrid Brain Tumor Classification Using FL With FedAvg and FedProx for Privacy and Robustness Across Heterogeneous Data Sources",
         venue="IEEE Access, vol. 13, 2025", doi_or_url="https://doi.org/10.1109/ACCESS.2025.3549440",
         verified_from="Team copy 'Reference papers/base paper.pdf' (main branch)",
         task_and_data="Brain tumour MRI, 4 classes (Kaggle Brain Tumor MRI Dataset: figshare + SARTAJ + Br35H)",
         partition="simulated: one dataset divided into K roughly equal parts", n_clients="5 (K = 5, as stated in the paper's Table 2 text)",
         methods="FedAvg + FedProx, CNN, 10 communication rounds", metric="accuracy",
         reported_result="'with an accuracy of 0.9719' at round 10 (verbatim from the paper's results text)", this_project_comparable_result="n/a",
         comparability="contextual only", reason="Different modality and task, simulated equal-size partitions rather than real institutions; "
                                                 "numbers are not comparable. Same research question (FedAvg vs FedProx under heterogeneity)."),
    dict(id=10, authors="Gholami S, Lim JI, Leng T, Ong SSY, Thompson AC, Alam MN", year=2023,
         title="Federated learning for diagnosis of age-related macular degeneration", venue="Frontiers in Medicine 10:1259017",
         doi_or_url="https://doi.org/10.3389/fmed.2023.1259017", verified_from="Team copy 'Reference papers/Papers/fmed-10-1259017 RF-2.pdf'",
         task_and_data="OCT, normal vs AMD (binary)", partition="three distinct research datasets used as three institutions (DS1-DS3)", n_clients=3,
         methods="FedAvg, FedProx, FedSR, FedMRI, APFL; local and centralized baselines", metric="as reported in the paper (not extracted)",
         reported_result="qualitative (verbatim): 'FL strategies can achieve competitive performance similar to centralized models'",
         this_project_comparable_result="n/a", comparability="contextual only",
         reason="Closest design analogue (dataset-as-institution split; local vs centralized vs FL; FedProx included), but different modality "
                "and data; no numeric comparison is valid."),
    dict(id=11, authors="Keerthika P, Suresh P, Nitesh Kumar AR", year=2026,
         title="Proximal guided hybrid federated learning approach with parameter efficient adaptive intelligence for pneumonia diagnosis",
         venue="Scientific Reports 16:2412 (2026)", doi_or_url="https://doi.org/10.1038/s41598-025-32286-2",
         verified_from="Team copy 'Reference papers/Papers/41598_2025_Article_32286 ref-4.pdf'",
         task_and_data="Chest X-ray pneumonia (Kermany et al., 5,856 images), ViT backbone", partition="simulated clients (non-IID)",
         n_clients="not verified", methods="FedProx + LoRA (FedLoRA-Prox)", metric="accuracy, precision, recall, F1, AUC, communication cost per round",
         reported_result="'88.5% classification accuracy under data heterogeneity' (verbatim, abstract)", this_project_comparable_result="n/a",
         comparability="contextual only", reason="Different modality and task; relevant to this project's communication-cost analysis "
                                                 "(parameter-efficient updates, cf. frozen-backbone head of 10,248 parameters)."),
    dict(id=12, authors="Naganna M, Nayaka GR, Mahadev N, Tapkire M", year=2026,
         title="FedProx-Enhanced Federated Transfer Learning for Heterogeneous 3D Medical Image Classification",
         venue="Journal of Computational and Cognitive Engineering (published online 11 Feb 2026)", doi_or_url="https://doi.org/10.47852/bonviewJCCE62027069",
         verified_from="Team copy 'Reference papers/Papers/JCCE62027069_R3 ref-5.pdf'",
         task_and_data="OrganMNIST, FractureMNIST, NoduleMNIST (3D MedMNIST)", partition="simulated non-IID", n_clients=10,
         methods="transfer learning + FedProx vs FL baselines", metric="accuracy, precision, recall, F1",
         reported_result="'accuracy improvement of up to 18.2' (verbatim, abstract; unit as printed)", this_project_comparable_result="n/a",
         comparability="contextual only", reason="Different data and simulated partitions. Like this project, it pairs a pretrained backbone with FedProx."),
    dict(id=13, authors="Mathew C, Asha P", year=2024,
         title="FedProx: FedSplit Algorithm based Federated Learning for Statistical and System Heterogeneity in Medical Data Communication",
         venue="Journal of Internet Services and Information Security (JISIS) 14(3):353-370", doi_or_url="https://doi.org/10.58346/JISIS.2024.I3.021",
         verified_from="Team copy 'Reference papers/Papers/2024.I3.021 Ref-3.pdf'",
         task_and_data="Experiments on MNIST, FEMNIST, Sent140 and Shakespeare (not medical data, despite the title)",
         partition="simulated (e.g. MNIST over 1,000 devices, power-law sizes)", n_clients="1,000 devices (MNIST setting)",
         methods="FedProx: FedSplit vs FedAvg and others", metric="test accuracy, convergence",
         reported_result="'increasing overall test accuracy by an average of 35%' (verbatim, abstract)", this_project_comparable_result="n/a",
         comparability="contextual only", reason="Non-medical benchmark data and cross-device scale; not comparable."),
    dict(id=14, authors="Pati S, Kumar S, Varma A, Edwards B, et al.; Bakas S (senior)", year=2024,
         title="Privacy preservation for federated learning in health care", venue="Patterns 5 (July 12, 2024), review",
         doi_or_url="https://doi.org/10.1016/j.patter.2024.100974", verified_from="Team copy 'Reference papers/Papers/PIIS2666389924000825 Ref-1.pdf'",
         task_and_data="Review", partition="n/a", n_clients="n/a", methods="n/a", metric="n/a", reported_result="n/a (review)",
         this_project_comparable_result="n/a", comparability="contextual only",
         reason="Supports this project's statement that FL alone is not differential privacy and that simulated FL is not a deployment."),
    dict(id=15, authors="Konti X, Riess H, Giannopoulos M, Shen Y, Pencina MJ, Economou-Zavlanos NJ, Zavlanos MM", year=2024,
         title="Distributionally Robust Clustered Federated Learning: A Case Study in Healthcare", venue="arXiv preprint arXiv:2410.07039v1",
         doi_or_url="https://arxiv.org/abs/2410.07039", verified_from="Team copy 'Reference papers/Papers/robust clustered paper.pdf'",
         task_and_data="Synthetic data and eICU Collaborative Research Database demo (174 hospitals, 3-18 patients each, 57 features)",
         partition="real hospital split (eICU)", n_clients="174 hospitals (eICU)", methods="CS-RCFL (clustered, Wasserstein-robust) vs CFL baselines",
         metric="as reported in the paper (not extracted)", reported_result="not extracted", this_project_comparable_result="n/a",
         comparability="contextual only", reason="Cross-silo heterogeneity with real hospital splits, as here, but different task, data and methods."),
]
df = pd.DataFrame(rows)[COLS]
df.to_csv(OUT / "literature_comparison.csv", index=False, encoding="utf-8")
print(df[["id", "year", "venue", "comparability", "reported_result", "this_project_comparable_result"]].to_string())
