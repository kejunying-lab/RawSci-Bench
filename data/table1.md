| Test | Domain | Record | Operation | Metric | Baseline | Specialist | Best language model |
|---|---|---|---|---|---|---|---|
| Cell type annotation from gene expression | Cells and omics | sc omics | infer | Accuracy | 0.475 | scDiVa 0.986 | Gemini 4 Neon 1 |
| Multiple sclerosis cell type annotation | Cells and omics | sc omics | infer | Accuracy | 0.15 | scGPT 0.856 | Claude Opus 5.5 0.65 |
| Myeloid cell type annotation | Cells and omics | sc omics | infer | Accuracy | 0.225 | ScDiVa 0.683 | Claude Opus 5.5 0.525 |
| Peripheral blood cell microscopy classification | Cells and omics | cell image | infer | Accuracy | 0.2 | ResNet-50 (28x28), run 1 0.957 | Claude Opus 5.5 0.45 |
| German COVID-19 hospitalization nowcasting | Health records and society | epidemiology | complete | Mean seven-quantile WIS (lower is better) | 1,800 | KIT 256 | Gemini 4 Neon 174 |
| GEO-Bench land cover classification [21] | Earth, space and physical systems | geoscience | infer | Global micro-averaged multilabel F1 | 0 | TerraMind ViT Large (fine-tuned) [22, 23] 0.74 | Claude Opus 5.5 0.51 |
| Stargazer Easy radial velocity inference [25] | Earth, space and physical systems | astronomy | infer | Stargazer pass rate | 0 | Classical Pipeline 0.95 | Gemini 4 Neon 0.2 |
| Galaxy morphology from optical imagery | Earth, space and physical systems | astronomy | infer | Accuracy | 0.15 | Zoobot-pretrained ConvNeXt Base with full fine-tuning and seed 42 0.897 | GPT-6.2 Sol 0.65 |
| Land cover from Sentinel-2 RGB imagery | Earth, space and physical systems | geoscience | infer | Accuracy | 0.1 | DINOv3 Web 7B with RGB task readout 0.97 | Gemini 4 Neon 0.875 |
| HINT phase I trial outcomes [26] | Health records and society | trial | intervene | AUROC | 0.5 | SPOT [27] 0.66 | Gemini 4 Neon 0.867 |
| Six-year forecasts for annual time series [28] | Health records and society | time series | forecast | MASE (lower is better) | 10 | TimesFM-FT [29] 3.28 | Claude Opus 5.5 2.37 |
| Probabilistic forecasts of weekly influenza admissions | Health records and society | epidemiology | forecast | Relative weighted interval score on log-transformed admissions (lower is better) | 1 | Google_SAI-FluEns 0.56 | Gemini 4 Neon 0.569 |
| Phase I clinical trial duration | Health records and society | trial | forecast | Mean absolute error in years (lower is better) | 1.29 | TrialBench multimodal model 0.833 | Gemini 4 Neon 0.425 |
| In-hospital mortality from the first 48 hours of ICU observations | Health records and society | ehr | forecast | Event 1 minimum of sensitivity and positive predictive value | 0 | Johnson et al. Bayesian ensemble 0.535 | Claude Opus 5.5 0.5 |
| Pediatric chest X-ray pneumonia detection | Signals and images | med image | infer | AUROC | 0.5 | ResNet-50 (28x28), run 1 0.949 | Gemini 4 Neon 0.877 |
| Ames mutagenicity from molecular structure | Molecules and materials | small molecule | infer | AUROC | 0.5 | ZairaChem 0.871 | Gemini 4 Neon 0.888 |
| Cardiac hERG channel blockade | Molecules and materials | small molecule | infer | AUROC | 0.5 | MapLight + GNN 0.88 | Gemini 4 Neon 0.873 |
| ChemLLMBench molecular naming [10] | Molecules and materials | small molecule | infer | Accuracy | 0 | STOUT 0.55 | Gemini 4 Neon 0.425 |
| Matbench crystal bulk modulus [30] | Molecules and materials | materials | infer | Mean absolute error (lower is better) | 0.29 | coNGN 0.0491 | Gemini 4 Neon 0.0704 |
| Matbench Discovery crystal stability [3] | Molecules and materials | materials | infer | F1 | 0.185 | DPA-4.1-Max-OAM-PFT [31] 0.935 | Claude Opus 5.5 0.364 |
| Buchwald–Hartwig reaction success [32] | Molecules and materials | reaction | intervene | ROC AUC | 0.5 | gradient_boosting_model with QM 0.544 | GPT-6.2 Sol 0.811 |
| MassSpecGym structure identification from tandem spectra [33] | Molecules and materials | spectra | infer | Top-1 molecular graph accuracy | 0 | DualLGD 0.239 | Gemini 4 Neon 0.175 |
| Completion of atom-imbalanced reactions | Molecules and materials | reaction | complete | Top-1 reaction equivalence accuracy | 0 | CRB 0.993 | Gemini 4 Neon 0.925 |
| Androgen receptor inhibitor potency | Molecules and materials | small molecule | intervene | Activity-cliff RMSE (lower is better) | 1.36 | SemiMol 0.671 | Gemini 4 Neon 1.27 |
| Structure elucidation from paired NMR spectra | Molecules and materials | spectra | infer | Top-1 molecular structure accuracy | 0 | NMRPeak 0.543 | Gemini 4 Neon 0.75 |
| Atom mapping across chemical reactions | Molecules and materials | reaction | compute | Reaction-graph isomorphism accuracy | 0.225 | RXNMapper-v2 0.891 | Gemini 4 Neon 0.975 |
| Caco-2 apparent permeability | Molecules and materials | small molecule | infer | Caco-2 mean absolute error (lower is better) | 0.674 | CaliciBoost 0.256 | Claude Opus 5.5 0.425 |
| Natural product identification from tandem mass spectra | Molecules and materials | mass spectrometry | infer | Rank-one connectivity accuracy | 0.111 | Vaniya 0.778 | Gemini 4 Neon 0.944 |
| Formation energy from crystal structure | Molecules and materials | materials | infer | MAE in eV per atom (lower is better) | 0.88 | kgcnn_coGN 0.0271 | Gemini 4 Neon 0.143 |
| Yeast peptide sequencing from tandem spectra | Molecules and materials | spectra | infer | Peptide recall at full coverage | 0 | PrimeNovo 0.7 | Gemini 4 Neon 0.65 |
| Patent reaction precursors | Molecules and materials | reaction | infer | Top-1 exact canonical SMILES accuracy | 0 | ConRetroBert Transfer Frozen-TE FT 0.754 | Gemini 4 Neon 0.5 |
| Patent reaction product | Molecules and materials | reaction | infer | Top-1 exact canonical SMILES accuracy | 0 | Chemformer-Large 0.913 | Claude Opus 5.5 0.975 |
| Molecular lipophilicity (logD) | Molecules and materials | small molecule | infer | Mean absolute error (lower is better) | 1.1 | MiniMol 0.456 | Claude Opus 5.5 0.448 |
| EEG decoding of imagined hand movement [12] | Signals and images | neural | infer | Accuracy | 0.5 | HMT-Net [34] 0.896 | Claude Opus 5.5 0.711 |
| CARE enzyme classification [35] | Sequences | protein seq | infer | Accuracy | 0 | PoinnCARE [36] 0.648 | Claude Opus 5.5 0.825 |
| Genomic Benchmarks mouse enhancer classification [37] | Sequences | dna | infer | Accuracy | 0.5 | ENBED (T2T) [38] 0.903 | Claude Opus 5.5 0.725 |
| Tu and Chen next amino acid prediction [5] | Sequences | protein seq | complete | Accuracy | 0.1 | ProGen3-3B 0.437 | Claude Opus 5.5 0.175 |
| Protein unfolding free energy from sequence [15] | Sequences | protein seq | infer | Mean within-domain Spearman's ρ | 0.0746 | ESMtherm 35M [16] 0.65 | Gemini 4 Neon 0.505 |
| Human gene finding | Sequences | dna | infer | Pooled nucleotide MCC | 0 | AUGUSTUS 0.8 | Claude Opus 5.5 0 |
| RNA chemical mapping from sequence | Sequences | rna | infer | Pooled nucleotide Pearson correlation | 0.241 | EternaFold B 0.736 | Claude Opus 5.5 0.652 |
| Human core promoter detection | Sequences | dna | infer | Matthews correlation coefficient | 0 | EDEN 0.737 | GPT-6.2 Sol 0.0506 |
| Green fluorescent protein fluorescence | Sequences | protein seq | infer | Pooled Spearman correlation | 0 | ProtEGNN(t6) 0.7 | Gemini 4 Neon 0.582 |
| Protein secondary structure | Sequences | protein seq | infer | Pooled per-residue Q3 accuracy | 0.457 | Ankh Large 0.885 | Gemini 4 Neon 0.4 |
| ArchiveII full RNA secondary structure | Sequences | rna | infer | Mean per-strand exact base-pair F1 | 1.37e-14 | BPfold 0.82 | Gemini 4 Neon 0.679 |
| Human protein interaction from sequences | Sequences | protein seq | infer | Accuracy | 0.5 | Sliced Wasserstein Embedding with ESM-2 650M (SWE on TE) 0.657 | GPT-6.2 Sol 0.6 |
| bpRNA-new RNA secondary structure | Sequences | rna | infer | Mean per-strand exact base-pair F1 | 2.56e-14 | BPfold 0.647 | Gemini 4 Neon 0.626 |
| bpRNA TS0 per-strand secondary structure | Sequences | rna | infer | Mean per-strand exact base-pair F1 | 5.74e-14 | BPfold 0.658 | Gemini 4 Neon 0.479 |
| Protein molecular function from sequence | Sequences | protein seq | infer | CAFA3 protein-centric molecular-function F-max | 0.187 | GOLabeler (CAFA3 M141) 0.618 | Gemini 4 Neon 0.65 |
| Developmental enhancer activity from sequence | Sequences | dna | infer | Pearson correlation | 0 | DeepSTARR 0.68 | Gemini 4 Neon 0.343 |
| Protein melting temperature from sequence | Sequences | protein seq | infer | Pooled Spearman rank correlation | -0.11 | ProGen2-xlarge (LoRA, all layers, All, Mean) 0.723 | Gemini 4 Neon 0.37 |
| Protein substitution fitness from sequence | Sequences | protein seq | intervene | Mean within-domain Spearman's ρ | 0.0987 | VenusREM 0.481 | Gemini 4 Neon 0.409 |
| Clinical variant pathogenicity from sequence | Sequences | protein seq | intervene | AUROC | 0.5 | PoET (200M) 0.92 | Gemini 4 Neon 0.889 |
| Brain tumor diagnosis from T1-CE MRI | Signals and images | med image | infer | Accuracy | 0.465 | GoogLeNet transfer (Deepak & Ameer) 0.971 | Claude Opus 5.5 0.925 |
| PathMNIST tissue classification [42] | Signals and images | med image | infer | Macro one-vs-rest ROC AUC | 0.5 | ResNet-50 (28-to-224 resize), run 1 0.993 | Gemini 4 Neon 0.856 |
| Sleep staging from EEG | Signals and images | neural | infer | Epoch accuracy | 0.425 | LGFNet 0.897 | Gemini 4 Neon 0.575 |
| ECG diagnostic superclass classification | Signals and images | physio signal | infer | Macro AUROC | 0.5 | RA-ASFL 0.943 | Gemini 4 Neon 0.865 |
| Four-class motor imagery from scalp EEG | Signals and images | neural | infer | Accuracy | 0.304 | DMB-EDN 0.964 | Claude Opus 5.5 0.44 |
| Dermoscopy lesion diagnosis | Signals and images | med image | infer | Balanced multiclass accuracy | 0.143 | Sun et al. embedding ensemble 0.895 | Gemini 4 Neon 0.729 |
| Human activity from smartphone inertial signals | Signals and images | physio signal | infer | Accuracy | 0.175 | Light-PTNet 0.98 | Gemini 4 Neon 0.725 |
| Abdominal CT organ classification (OrganAMNIST) | Signals and images | med image | infer | Accuracy | 0.175 | ResNet-50 (28x28), run 1 0.934 | GPT-6.2 Sol 0.375 |
| ProteinShake enzyme class from structure [14] | Molecules and materials | structure | infer | Accuracy | 0.55 | Protein Structure Transformer (PST) [43] 0.883 | Claude Opus 5.5 0.9 |
