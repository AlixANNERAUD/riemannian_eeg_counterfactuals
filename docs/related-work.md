# Related work

This file lists external work that is related to the project: the work that the project continues, EEG foundation models, self-supervised and Riemannian EEG networks. It records what each work does, how it relates to the counterfactuals of this project, and what we can reuse.

Status on 15 December 2026:

- For the arXiv papers of the sections on foundation models and networks, we read the abstracts only, not the full texts. A statement marked "(search summary)" comes from a search engine summary of the full text and is not verified.
- For the two GitHub repositories, we read the README, the configuration files and part of the code. We did not run them.

## Work that this project continues

Status on 23 December 2026: we read the texts of this section, except Kobler et al. 2021 (abstract only) and Xu et al. (abstract, introduction and part of the method). The section "Related work" of the memo cites them.

- de Surrel, Venot, Corsi and Yger, "Interpretability of Riemannian tools used in brain computer interfaces", MLSP 2025: <https://hal.science/hal-05245110>. They remove one electrode at a time and measure the Riemannian variance or the accuracy. The electrode-removal map of the project uses this principle. On BNCI2014_001, the MDM loses accuracy without P2, Pz or POz on the subjects with a good accuracy. They suggest an effect of the visual cue.
- Timoz, de Surrel and Yger, "Riemannian adversarial attacks on Symmetric Positive Definite matrices", ICASSP 2026: <https://hal.science/hal-05516788>. Projected gradient descent in an AIRM ball, on an SPDNet, and reconstruction of a signal from the attacked covariance. The attack limits the distance, not the rank.
- Yger, de Surrel, Corsi and Lotte, "Toward Trustworthy Riemannian BCI: Interpreting and Stress-Testing Model Sensitivity", AI4BCI 2026: <https://hal.science/hal-05886228>. A review of the interpretability and of the attacks. One open question is the stability of the explanations.
- Mille, `Counterfactual_SPD` (software): <https://github.com/oceanemille/Counterfactual_SPD>. Counterfactual of the MDM along the geodesic to the mean of the other class, and changes of the variances and covariances electrode by electrode.
- Xu, Grosse-Wentrup and Jayaram, "Tangent space spatial filters for interpretable and efficient Riemannian classification", Journal of Neural Engineering 2020: <https://arxiv.org/abs/1909.10567>. Spatial filters from a linear function in the tangent space.
- Kobler et al., "On the interpretation of linear Riemannian tangent space model parameters in M/EEG", EMBC 2021: <https://doi.org/10.1109/EMBC46164.2021.9630144>. Patterns from the parameters of a linear model in the tangent space.

## EEG foundation models

### Universal Brain Model (facebookresearch/universal-brain)

- Repository: <https://github.com/facebookresearch/universal-brain>, paper in `paper/universal_brain_model.pdf` of the repository. Code under MIT, weights under CC BY-NC.
- One model for EEG, MEG, intracranial EEG, fMRI and fNIRS, pretrained on 113k hours.
- Input (EEG): the signal at 200 Hz, band-pass 0.1-75 Hz, notch at 50 and 60 Hz, robust scaling per channel clipped at ±20, windows of 8 s. The model also reads the 3D position (MNI305, metres) of each channel.
- Tokens: 0.5 s (100 samples) of one channel. A small CNN (`ConvStackPatchCnn`) projects each token. Time and 3D position embeddings are added. Thus the model accepts any montage.
- Encoder: a Transformer with 4 register tokens. Sizes from 6 layers of width 128 (`xtiny`, 1.6M parameters) to 12 layers of width 768 (`base`, 85M parameters). The input projections add about 45M parameters.
- Pretraining: 75 % of the tokens are masked. A Transformer decoder predicts quantized codes of the masked tokens (4 codebooks of 512 codes, cross-entropy) and regresses the log standard deviation of each token. The model also predicts the stimuli (text, speech, images, video).
- Output: one vector per token, shape (windows, channels × patches, width). The mean of the tokens is the window embedding for a linear probe.
- **The pretraining corpus contains our three datasets.** `universal_brain/configs/eeg.yaml` lists `Lee2019EegMi`, `Cho2017Supporting` and `Tangermann2012Review` (BCI Competition IV, which contains BNCI2014_001) in the `extended` subset. Pretraining does not use the labels, but the model saw these subjects. A comparison with our models must state this.
- Relation to this project: a rank-one counterfactual X = C^1/2 exp(rS) C^1/2 is the covariance of the signal x' = A x with A = C^1/2 exp(rS/2) C^-1/2. Thus the counterfactuals can be applied to a model that reads the signal. Not tested.

### MENDR

- Chen et al., "MENDR: Manifold Explainable Neural Data Representations", arXiv 2508.04956 (August 2025): <https://arxiv.org/abs/2508.04956>.
- The authors call it the first Riemannian EEG foundation model. It uses a filter bank (discrete wavelet packet transform) and a "Riemannian Manifold Transformer" that learns SPD matrix embeddings.
- Pretraining on more than 4,000 hours, by reconstruction. (Search summary: masked patches, prediction of the masked Log-Euclidean SPD matrices, loss on the log-eigenvalue difference.)
- Evaluation on clinical tasks. Near state-of-the-art results with fewer parameters, according to the abstract. Motor imagery is not stated.
- Relation to this project: a Riemannian version of a foundation model already exists. It is not a new direction.

### EEG-ReMinD

- Wang et al., "EEG-ReMinD: Enhancing Neurodegenerative EEG Decoding through Self-Supervised State Reconstruction-Primed Riemannian Dynamics", arXiv 2501.08139 (January 2025): <https://arxiv.org/abs/2501.08139>.
- Self-supervised state reconstruction, then attention on Riemannian dynamics of EEG features. Two neurodegenerative disorders. No motor imagery.

## Evaluations of EEG foundation models

### Promises and perils of EEG foundation models

- Maye-Lasserre, Nguyen and Simidjievski, "Promises & Perils of EEG Foundation Models: On the Role of Pretraining", arXiv 2611.37346 (November 2026): <https://arxiv.org/abs/2611.37346>.
- Evaluation of 23 published encoder configurations on 34 datasets, with frozen weights.
- Gains from pretraining are small or absent for motor imagery and event-related potentials.
- Handcrafted spectral and covariance features nearly remove the pretraining gains.
- Pretraining on transformed EEG that keeps only spectra and cross-spectra gives the same benefits as pretraining on the original EEG.
- Relation to this project: for motor imagery, the covariance contains most of the information that a pretrained encoder uses. This supports the choice of covariance models (MDM, SPDNet) as the models that the counterfactuals explain. It also predicts a small gain for a foundation model on our datasets.

### Resting-state psychiatric classification

- "Evaluating Resting-State EEG Foundation Models for Psychiatric Classification: Clinical Specificity, Cohort Composition, and Zero-Shot Cross-Site Transfer", arXiv 2612.05228 (December 2026): <https://arxiv.org/abs/2612.05228>.
- (Search summary) Covariance classification on the SPD manifold is a low-variance baseline, and Riemannian pipelines perform about as well as pretrained foundation models on this task.

## Riemannian networks for EEG

### TSMNet and SPD domain-specific batch normalization

- Kobler et al., "SPD domain-specific batch normalization to crack interpretable unsupervised domain adaptation in EEG", NeurIPS 2022: <https://arxiv.org/abs/2206.01323>. Code: <https://github.com/rkobler/TSMNet>.
- SPDDSMBN normalizes the SPD inputs of each domain (session or subject) to domain-invariant outputs. TSMNet is evaluated across sessions and subjects on six BCI datasets.
- Relation to this project: SPDDSMBN recentres each domain on its own mean. This is the same operation as the cross-subject alignment that the supervisor questioned for online use (sections 8.4, 8.9 and 8.18-8.21 of `RESULTS.md`).

### MAtt

- Pan et al., "MAtt: A Manifold Attention Network for EEG Decoding", NeurIPS 2022. Code: <https://github.com/CECNL/MAtt>.
- Attention on the SPD manifold. The tokens are covariances of short time windows.
- A later preprint, "SPD-MetaFormer is what you need for small-data brain decoding" (arXiv 2610.10952, <https://arxiv.org/abs/2610.10952>), reports that MAtt learns nearly uniform attention weights. Thus its gains may not come from the attention.

### Supervised Transformers on SPD tokens

- Chen et al., "A Unified SPD Token Transformer Framework for EEG Classification: Systematic Comparison of Geometric Embeddings", arXiv 2601.21521 (January 2026): <https://arxiv.org/abs/2601.21521>. Tokens are embeddings of spatial covariance matrices. Comparison of Bures-Wasserstein, Log-Euclidean and Euclidean embeddings on motor imagery, ERP and SSVEP data. The Log-Euclidean Transformer gives the best results, according to the abstract.
- Jin et al., "Towards Robust EEG Decoding Based on Riemannian Self-Attention" (GBWAtt), KDD 2026, arXiv 2606.25456: <https://arxiv.org/abs/2606.25456>. Self-attention with a generalized Bures-Wasserstein metric. Code: <https://github.com/jissc/GBWAtt>.
- SPDTransNet, arXiv 2309.07579: <https://arxiv.org/abs/2309.07579>. Structure-preserving attention on sequences of SPD matrices, for sleep staging.

## Self-supervised learning with SPD geometry

### hello-worlds

- Repository: <https://github.com/Tariolle/hello-worlds>. A 24-hour hackathon project (June 2026), archived. Apache 2.0.
- Two-view self-supervised learning with an anti-collapse regularizer (SIGReg), a 1D CNN encoder, pretraining on TUAB (clinical normal and abnormal EEG), frozen linear probe.
- The SPD matrix is the temporal covariance of 32 learned features, not of the electrodes. The regularizer acts on its Log-Euclidean tangent vector at the identity.
- Result: 0.82 balanced accuracy, but a random encoder already gives about 0.79. The SPD tangent variant gives no reliable gain. The authors report this null result.
- Relation to this project: low. The SPD matrix is not in electrode space, so a counterfactual on it has no spatial filter or pattern. Two ideas are reusable: the AIRM Riemannian t-SNE of the latent covariances (from Thibault de Surrel, <https://github.com/thibaultdesurrel/r_tSNE_in_C>) and the random-encoder control for self-supervised models.

## Gap

We did not find a work that pretrains an SPDNet on several motor imagery datasets and then transfers it to a new dataset. A possible experiment: pretrain on the MOABB motor imagery datasets restricted to common electrodes (a covariance on an electrode subset is the principal submatrix of the full covariance, see section 23 of `results/sweeps/README.md`), then fine-tune on BNCI2014_001. The evaluation above predicts a small gain for motor imagery. This experiment is not planned.
