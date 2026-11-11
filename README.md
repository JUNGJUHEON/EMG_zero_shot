# Meta-Temporal ESZSL for Unseen Hand Gestures on NinaPro DB5

This experiment evaluates named gesture recognition from surface EMG within each participant. The model learns from 12 seen gestures and scores five held-out gestures using their predefined finger-attribute signatures. With whole-repetition validation, the model correctly classified **170 of 300 held-out repetitions (56.67%)** across ten DB5 participants.

## Pipeline

![Meta-Temporal ESZSL pipeline from seen EMG split to unseen gesture prediction](assets/pipeline.png)

1. **Assign repetitions.** The seen library is A1–A8, A11, A12, B5 and B6. For each participant, draw one repetition number using a seed-42-derived random stream and hold out that complete repetition for every seen class. The inner training set contains 60 repetitions and validation contains 12. The test panel contains six repetitions each of B1, B2, B3, B4 and B7, for 30 per participant.
2. **Build temporal EMG inputs.** Estimate the 16 channel offsets on training segments. Subtract the offsets, rectify the signal and apply a second-order 5 Hz Butterworth low-pass filter with forward–backward filtering separately to each contiguous segment. Extract 25 features per channel in 400 ms windows spaced 100 ms apart. Group seven consecutive 400-dimensional feature vectors into a 1 s context. Standardize the features with statistics estimated from training contexts.
3. **Train the encoder for transfer across gestures.** Use a BiGRU to represent each 1 s EMG context. Train it through an ESZSL classifier fitted on support classes and scored on disjoint query classes within the seen library. An auxiliary finger-attribute objective gives the embedding an additional supervision signal. [Encoder training details](#why-train-the-encoder-episodically)
4. **Select the final readout regularizers.** Encode the 12 complete seen validation repetitions with the inner-training encoder. For each γ and λ in {0.001, 0.01, 0.1, 1, 10, 100, 1000}, fit the readout on inner-training embeddings. Average class scores within each validation repetition and select the pair with the highest 12-class validation accuracy. For ties, prefer the pair with the smallest Manhattan distance to (0.01, 0.01) in log10 coordinates, then the ascending grid order.
5. **Fit on all seen repetitions and score unseen gestures.** Refit preprocessing on all 72 seen repetitions and train the final encoder with the same fixed seed and configuration. The reported run reused an archived encoder fitted under this all-seen configuration. Fit the final 64 × 10 ESZSL matrix on all seen embeddings with the selected regularizers. For an unseen context, score the five candidate signatures with the embedding–readout–signature product. Average scores over each complete repetition and predict the largest mean score.

Let $X$ contain the seen embeddings as columns, $Y$ the 0/1 one-hot seen labels, and $S$ the seen signature columns. The final readout is $V$, and $f(z,c)$ is the score for embedding $z$ and candidate gesture $c$.

$$
V = (XX^\top+\gamma I)^{-1}XY S^\top(SS^\top+\lambda I)^{-1},
\qquad
f(z,c)=z^\top V s_c .
$$

The ten attributes are separate flexion and extension coordinates for each finger. The five-letter strings below list the assigned state in index, middle, ring, little and thumb order. For the final readout, cosine similarities among the **known 17-class signature catalog** define the neighbors for 0.05 semantic smoothing. The catalog includes the five test-class signatures. Revised DB5 annotations define the test repetition boundaries and scoring labels. The classifier scores each EMG context using the fitted readout and the fixed candidate signatures.

| Gesture | Role | Assigned signature |
|---|---|---|
| B5 | Seen | EEEEF |
| B6 | Seen | FFFFE |
| B1 | Test | FFFFF |
| B2 | Test | EEFFE |
| B3 | Test | EEFFF |
| B4 | Test | EEEEE |
| B7 | Test | EFFFE |

These strings are the experiment's fixed class descriptors. The ESZSL readout follows the closed-form formulation in Romera-Paredes and Torr (2015). The original paper selects regularizers with held-out training classes. This experiment holds out complete **repetitions within the seen classes**. [ESZSL original paper](https://proceedings.mlr.press/v37/romera-paredes15.html)

## Why train the encoder episodically?

The encoder needs to retain EMG information that can help score a gesture specified by its finger attributes, even when that gesture supplies no examples to the classifier being fitted. The episode design brings that transfer problem into training. The BiGRU uses the order of the seven EMG windows to form one 64-dimensional representation of the context. The classifier then tests whether that representation works across gestures.

Each episode draws eight support classes and four disjoint query classes from the 12 seen classes, with 24 contexts per class. The same encoder maps both sets to embeddings. Fit a temporary ESZSL matrix on the L2-normalized support embeddings and their raw class signatures. Use that matrix to score the query embeddings against the four query signatures. The query EMG and labels contribute to the encoder update, while the temporary ESZSL fit uses only support examples. All 12 classes come from the seen training library. The held-out seen repetitions used for regularizer selection and the five final test gestures have separate roles.

The encoder receives two learning signals. **Query classification cross-entropy** rewards embeddings that remain useful when the readout moves from the support gestures to different gestures described by their signatures. Gradients flow through the ESZSL solve, so the objective shapes the embeddings used to fit the readout as well as the embeddings it scores. **Binary cross-entropy on the ten finger attributes**, averaged across support and query and weighted by 0.25, encourages the embedding to retain information about the assigned flexion and extension coordinates. These targets come from the gesture signature table. The final prediction uses ESZSL scores from the embedding and candidate signatures.

The temporary classifier is recomputed in every episode by solving two regularized linear systems. This makes it possible to adapt the readout to a small support set and backpropagate the query loss through the fit. The two-layer bidirectional GRU uses 256 hidden units per direction and zero dropout. Training runs for 300 episodes with Adam, a learning rate of 0.001 and weight decay of 0.0001. The episode readout uses fixed $\gamma=\lambda=0.01$. The 49-pair validation grid applies to the final ESZSL readout.

The episode design relies on shared attributes between support and query signatures. In this experiment the A-only signatures are one-hot, so disjoint A support and query classes have no attribute overlap and the temporary readout gives zero query scores. B5 and B6 add multi-attribute signatures to the seen library and permit nonzero transfer signals in episodes with shared attributes.

### Related methods

- **Bertinetto et al. (ICLR 2019)** fit a differentiable ridge classifier on support examples and backpropagate the query loss through that fit to train a shared encoder. R2-D2 uses the same classes in support and query within an episode. Here the inner solve is ESZSL, and the shared BiGRU is trained on query gestures outside the episode's support classes. [*Meta-learning with differentiable closed-form solvers*, Fig. 1 and §3](https://www.robots.ox.ac.uk/~vgg/publications/2019/bertinetto19/bertinetto19.pdf)
- **Verma et al. (AAAI 2020)** separate support and query classes within each episode to simulate zero-shot transfer during training. Their ZSML model uses class attributes to generate visual features. Here the encoder maps recorded query EMG to embeddings, and the readout scores them directly against candidate finger-attribute signatures. [*Meta-Learning for Generalized Zero-Shot Learning*, Fig. 1](https://www.cse.iitk.ac.in/users/piyush/papers/metazsl_aaai2020.pdf)
- **Romera-Paredes and Torr (ICML 2015)** provide the closed-form ESZSL compatibility model used for the episode-specific and final readouts. This project combines that model with a temporal BiGRU and auxiliary finger-attribute supervision for NinaPro DB5. [*An embarrassingly simple approach to zero-shot learning*, §3.1, Eq. 5](https://proceedings.mlr.press/v37/romera-paredes15.pdf)

## Results and interpretation

![Confusion matrix for Meta-Temporal ESZSL with whole-repetition validation](assets/confusion_matrix.png)

Each actual class has 60 test repetitions across ten participants. Mean participant accuracy equals pooled accuracy in this run because each participant contributes 30 repetitions. Participant accuracies range from **23.33% (7/30)** to **90.00% (27/30)**.

| Actual class | Correct / total | Recall | Most frequent incorrect prediction |
|---|---:|---:|---|
| B1 | 32/60 | 53.33% | B4, 12/60 |
| B2 | 30/60 | 50.00% | B7, 11/60 |
| B3 | 28/60 | 46.67% | B7, 18/60 |
| B4 | 50/60 | 83.33% | B3, 9/60 |
| B7 | 30/60 | 50.00% | B4, 14/60 |

B4 has the highest recall and also attracts predictions from other classes. The model predicts B4 85 times, of which 50 are correct, for **58.82% precision**. The largest directed confusion is **B3 → B7 (18/60)**. The opposite cell, **B7 → B3**, contains zero repetitions.

Seen validation correctly classified 115 of 120 repetitions (95.83%). Each participant had between 8 and 25 grid pairs tied for the highest validation accuracy. The tie rule selected **γ = λ = 0.01 in all ten cases**. All 300 final predictions matched the fixed-regularizer run. The observed test performance therefore gives the same evidence as the fixed-regularizer configuration on this panel.

This is a retrospective within-participant result on one historically examined DB5 panel and one seed. It evaluates held-out gesture identities using a known candidate catalog and complete presegmented repetitions. The preprocessing and bidirectional encoder use temporal context within each repetition. Generalization to new participants, new sessions or online recognition requires separate evaluation.

## Next step

Test a learned neural compatibility function $g_\theta(z,s_c)$ in place of the closed-form ESZSL readout. It would score an EMG embedding and a candidate's attribute signature together, allowing the same learned scorer to accept a held-out gesture signature. Compare it with the closed-form readout under the same seen data, whole-repetition validation and unseen test protocol. This comparison would measure whether a learned nonlinear scorer improves transfer over the current bilinear compatibility model.

## Data

Obtain NinaPro DB5 from the dataset provider under its distribution terms. This README presents aggregate evaluation counts. [NinaPro DB5 data record](https://doi.org/10.5281/zenodo.1000116)

## Reproduce locally

Use Python 3.12. The runner starts from the original DB5 MAT files. Put each subject's recordings under a directory named `s1` through `s10`, using the filenames distributed with DB5. For example, the first subject has `s1/S1_E1_A1.mat` and `s1/S1_E2_A1.mat`. Use a new output directory for each run.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python code/run_meta_eszsl.py fit --data-root /path/to/DB5 --output results/whole_repetition --workers 3
python code/run_meta_eszsl.py evaluate --data-root /path/to/DB5 --output results/whole_repetition
```

The fit command saves the seen-only validation grid and final fitted model for each participant. The evaluate command verifies the saved fits and file hashes before scoring the five held-out classes. It writes aggregate accuracy, per-participant metrics and per-trial predictions to the local run directory. The reported run used Python 3.12, PyTorch 2.5.1 and CPU execution.
