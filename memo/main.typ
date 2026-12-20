// Project memo: rank-one counterfactual explanations of Riemannian EEG classifiers.
// Build from the repository root: typst compile memo/main.typ

#import "pai2r.typ": *
#import "@preview/cetz:0.5.3"

// Change this value if the memo goes to another course.
#let course = [PAO research project]

#show: pai2r.with(
  title: [Rank-One Counterfactual Explanations of Riemannian EEG Classifiers],
  authors: [Alix Anneraud],
  after-authors: [Supervisor: Florian Yger],
  affiliation: [INSA Rouen Normandy],
  emails: "alix@anneraud.fr",
  mode: "submission",
  paper-type: "Full Paper",
  course: course,
  volume: [2026-2027],
)

#pai-abstract[
  A counterfactual explanation gives a small change of an input that changes the decision of a classifier. We compute counterfactual explanations for two Riemannian classifiers of left-hand and right-hand motor imagery: the minimum distance to mean (MDM) classifier and a Riemannian neural network (SPDNet). The input of both classifiers is the covariance matrix of one electroencephalography (EEG) trial. We constrain the change to rank one in the whitened coordinates of the trial. Thus the counterfactual stays a covariance matrix and changes the power of one virtual source, which we read on the electrodes as a spatial filter and a pattern. On BNCI2014_001 (9 subjects), the strongest axis of the margin gradient flips 97.7% of 3,830 trials for the MDM and 100% of 6,032 trials for the SPDNet, within a budget equal to the distance to the other class mean. For the MDM, it flips at 0.60 times the distance of the geodesic path to the other class mean. A descent on the unit sphere shortens this axis by about 1%. A rank-two change flips at 0.79 (MDM) and 0.74 (SPDNet) times the distance of the optimised rank-one change. Along a rank-one ray, the MDM margin has a finite limit, and the Thompson distance between the class means bounds this limit. On Lee2019_MI (48 subjects) and Cho2017 (52 subjects), the gradient axis flips almost all SPDNet trials and 89.9% and 98.9% of the MDM trials. The rank-one patterns have more energy on the sensorimotor electrodes than random axes on Lee2019_MI, but they are not more concentrated than the filters. A control montage shows that the MDM accuracy gain of 20 sensorimotor electrodes follows the position of the electrodes. An incremental Riemannian mean aligns a new subject without future trials, with a mean loss of at most 0.65 points on Lee2019_MI.
]

#pai-keywords[counterfactual explanation, Riemannian geometry, SPD matrices, EEG, motor imagery, MDM, SPDNet]

= Introduction <introduction>

A motor imagery brain-computer interface classifies the imagined movement of a person from an electroencephalography (EEG) recording. Riemannian classifiers summarise each trial by its spatial covariance matrix and use the geometry of symmetric positive definite (SPD) matrices @barachant2012multiclass. These classifiers are accurate on small data sets, but their decisions are hard to read on the scalp @desurrel2025interpretability.

A counterfactual explanation answers the question "what is the smallest change of this input that changes the decision?" @wachter2017counterfactual. For a covariance matrix, an unconstrained change has two problems. First, the changed matrix can stop being SPD, and then it is not a covariance matrix. Second, a change of all $n(n+1)\/2$ entries does not tell the user which brain activity is responsible.

This project uses two constraints. The change follows the affine-invariant Riemannian metric (AIRM), so the counterfactual stays SPD. The change is of rank one in the whitened coordinates of the trial. A rank-one change multiplies the power of one virtual source and leaves the other directions unchanged. On the electrodes, we read this source as a spatial filter (the combination of electrodes that changes) and a pattern (where the change is visible on the scalp) @haufe2014interpretation.

We explain two classifiers: the minimum distance to mean (MDM) classifier @barachant2012multiclass and an SPDNet @huang2017riemannian. The work asks five questions:

+ Does a rank-one change flip the decision, and how close is it compared with the geodesic to the other class mean, the full gradient and rank two?
+ Do the MDM and the SPDNet give the same rank-one explanation?
+ Which minimum margin can a rank-one change reach?
+ Do the patterns fall on the sensorimotor electrodes, on three data sets?
+ Does the cross-subject alignment of the models stay valid when the alignment uses only past trials?

@background gives the background. @method describes the method. @setup gives the data and the protocol. @results gives the results, and @discussion discusses the limitations. All numbers come from the project repository and its results file. The reproducibility statement at the end gives the commands.

= Background <background>

== Covariance matrices and the affine-invariant metric

Let $x(t) in RR^n$ be the band-pass filtered EEG signal of one trial on $n$ electrodes. We summarise the trial by its sample covariance matrix $C = 1\/T sum_t x(t) x(t)^top$, which is SPD when the electrodes are not linearly dependent. The AIRM gives the distance @pennec2006riemannian
$ delta(A, B) = norm(log(A^(-1\/2) B A^(-1\/2)))_F. $
This distance does not change when the same invertible matrix $W$ transforms both matrices: $delta(W A W^top, W B W^top) = delta(A, B)$. The geodesic from $A$ to $B$ is $A #h(0.1em) \#_t #h(0.1em) B = A^(1\/2) (A^(-1\/2) B A^(-1\/2))^t A^(1\/2)$ for $t in [0, 1]$. The Riemannian (Karcher) mean of a set of matrices minimises the sum of the squared distances to the matrices.

== The two classifiers

The *MDM* classifier @barachant2012multiclass computes one mean per class from the training covariances. It gives a trial the class of the nearest mean in AIRM distance. We define the *margin* of a matrix $X$ for a target class as
$ m(X) = delta(X, M_"current") - delta(X, M_"target"), $
where $M_"current"$ is the mean of the class that the classifier predicts for the original trial and $M_"target"$ is the mean of the other class. The decision flips when $m(X) > 0$.

The *SPDNet* @huang2017riemannian is a neural network whose layers keep SPD matrices. Our network has a BiMap layer (a bilinear mapping $C |-> W^top C W$) that reduces the dimension from $n$ to 16, a Riemannian batch normalisation layer @brooks2019riemannian, a ReEig layer (eigenvalue rectification), a LogEig layer (matrix logarithm) and a linear layer without bias. On BNCI2014_001 ($n = 22$), it has 1,120 parameters. For the SPDNet, the margin is the difference between the logit of the target class and the logit of the other class. The margins of the two models do not have the same unit.

== Counterfactual explanations, filters and patterns

A counterfactual explanation is a point near the input that the classifier assigns to another class @wachter2017counterfactual. Gradient attacks on neural networks, such as the fast gradient method @goodfellow2015explaining and projected gradient descent @madry2018towards, compute similar points, but they constrain the size of the change and not its structure. In EEG, a linear backward model gives a spatial filter. Haufe et al. @haufe2014interpretation show that the filter is not a map of the brain activity: the pattern (the forward model) is. A filter can have large weights on electrodes that only cancel noise.

== Related work

de Surrel et al. @desurrel2025interpretability propose tools to interpret Riemannian methods for brain-computer interfaces. One tool removes one electrode at a time and measures the change of a Riemannian quantity. We apply the same principle to one counterfactual (@maps-method).

Several networks combine SPD matrices and deep learning for EEG. TSMNet uses SPD domain-specific batch normalisation, which recentres each session or subject on its own mean @kobler2022spd. This is the same operation as the recentring of @alignment-method. MAtt applies attention to covariances of short windows @pan2022matt. A later preprint reports that MAtt learns almost uniform attention weights @wang2026spdmetaformer. Other works use Transformers on SPD tokens @chen2026unified @jin2026towards @seraphim2023structure. MENDR @chen2025mendr and EEG-ReMinD @wang2025eegremind are self-supervised models with Riemannian components. For these preprints, we read only the abstracts.

An evaluation of 23 pretrained EEG encoders on 34 data sets reports small or no gains from pretraining for motor imagery, and spectral and covariance features almost remove the gains @mayelasserre2026promises. This result supports the choice of covariance models as the models to explain. We read only its abstract. The pretraining corpus of the multimodal "Universal Brain Model" (repository `facebookresearch/universal-brain`) contains our three data sets, so a comparison with it must state that the model saw these subjects. We did not test foundation models.

= Method <method>

== Rank-one counterfactuals <rank-one>

We express a matrix $X$ relative to the trial $C$ by its *whitened coordinates* $S = log(C^(-1\/2) X C^(-1\/2))$. The AIRM distance between $C$ and $X$ is the Frobenius norm of $S$. A *ray* from $C$ in the unit direction $S$ is
$ X(r) = C^(1\/2) exp(r S) C^(1\/2), quad r >= 0, $ <eq-ray>
and $r$ is the AIRM distance travelled. Every point of the ray is SPD.

A *rank-one direction* is $S = s u u^top$ with $norm(u) = 1$ and $s = plus.minus 1$. With $v = C^(1\/2) u$, the ray becomes
$ X(r) - C = (e^(s r) - 1) v v^top. $ <eq-rank-one>
Thus the change of the covariance is of rank one. We call $v$ the *pattern* and $w = C^(-1\/2) u$ the *filter*. The power of the signal $w^top x(t)$ is multiplied by $e^(s r)$, and the power in all directions $C$-orthogonal to $w$ does not change. @fig-ray shows the geometry in a schematic way.

#figure(
  placement: top,
  cetz.canvas(length: 0.92cm, {
    import cetz.draw: *
    set-style(stroke: (thickness: 0.7pt))
    let boundary-start = (2.9, -0.2)
    let boundary-end = (4.6, 3.5)
    let trial = (2.2, 2.0)
    let current-mean = (0.6, 0.9)
    let target-mean = (6.6, 2.6)
    let reference-flip = (4.03, 2.25)
    let gradient-flip = (3.61, 1.35)
    let rank-one-flip = (3.31, 0.69)
    line(boundary-start, boundary-end, stroke: (paint: gray, thickness: 1.2pt))
    content((4.75, 3.35), text(size: 7pt, fill: gray)[decision boundary], anchor: "west")
    content((0.9, 3.2), text(size: 7pt)[current class], anchor: "west")
    content((5.6, 0.1), text(size: 7pt)[target class], anchor: "west")
    line(trial, target-mean, stroke: (paint: pai-navy, dash: "dashed"))
    line(trial, gradient-flip, stroke: (paint: rgb("#00b894"), thickness: 1pt), mark: (end: ">", fill: rgb("#00b894")))
    line(trial, rank-one-flip, stroke: (paint: rgb("#f47230"), thickness: 1pt), mark: (end: ">", fill: rgb("#f47230")))
    circle(current-mean, radius: 0.07, fill: black)
    circle(target-mean, radius: 0.07, fill: black)
    circle(trial, radius: 0.07, fill: pai-blue, stroke: pai-blue)
    circle(reference-flip, radius: 0.05, fill: pai-navy, stroke: pai-navy)
    content((0.6, 0.65), text(size: 7pt)[$M_"current"$], anchor: "north")
    content((6.6, 2.4), text(size: 7pt)[$M_"target"$], anchor: "north")
    content((2.1, 2.15), text(size: 7pt)[$C$], anchor: "south-east")
    content((5.3, 2.66), text(size: 6.5pt, fill: pai-navy)[geodesic (rank $n$)], anchor: "south")
    content((3.78, 1.38), text(size: 6.5pt, fill: rgb("#00796b"))[full gradient], anchor: "west")
    content((3.48, 0.66), text(size: 6.5pt, fill: rgb("#c0392b"))[rank-one ray, $X(r^*)$], anchor: "west")
  }),
  caption: [Schematic view of the counterfactual directions from a trial $C$ (not a metric drawing). The reference path follows the geodesic to the mean of the other class and flips where it crosses the boundary. The full gradient and the rank-one ray of @eq-ray stop at their first flip, at the distance $r^*$. A counterfactual only has to reach the boundary, not the mean.],
) <fig-ray>

== Directions and flip search <directions>

The gradient of the margin at $S = 0$ gives a symmetric matrix $G$. For the MDM, $G = L_"target" \/ norm(L_"target")_F - L_"current" \/ norm(L_"current")_F$, with $L = log(C^(-1\/2) M C^(-1\/2))$ for each class mean $M$. For the SPDNet, automatic differentiation computes $G$ on a frozen float64 copy of the network. The relative difference with finite differences is at most $10^(-8)$. We compare five directions:

- the *full gradient* $G \/ norm(G)_F$ (rank $n$);
- the *gradient axis*: the eigenvector of $G$ with the largest absolute eigenvalue, with the sign of this eigenvalue (rank one);
- the *dominant axis* of the reference geodesic: the leading eigenvector of the whitened log-map to $M_"target"$ (rank one);
- the same dominant axis with the opposite sign;
- random unit axes (20 draws per trial).

The *reference* is the geodesic from $C$ to $M_"target"$ (rank $n$), the baseline of the earlier project of Océane Mille. On each ray, the search evaluates 65 grid points and then refines the first flip by bisection. The *flip distance* $r^*$ is the AIRM distance from $C$ to the first flip. The *budget* is the AIRM distance from $C$ to $M_"target"$, for both models. A direction that does not flip within the budget is a *failure*. A failure counts as an infinite distance and is never removed from the statistics.

== Optimised axis and rank two

The gradient axis is a local choice. We also minimise $r^*(u)$ over the unit sphere. The implicit function theorem gives the gradient of $r^*$. The descent projects the gradient on the tangent plane and normalises the result @absil2008optimization. It starts at the gradient axis and accepts a step only if $r^*$ decreases.

A unit rank-two direction is $S = U "diag"(cos theta, sin theta) U^top$, with $U$ an $n times 2$ matrix with orthonormal columns (a point of the Stiefel manifold) and $theta$ the angle that sets the ratio and the signs of the two eigenvalues. The *gradient rank two* keeps the two strongest axes of $G$ with their signs. The *optimised rank two* minimises $r^*(U, theta)$ with a polar retraction, an Armijo search and at most 100 accepted steps. We also build a *full-rank counterfactual* $X^*$ by an iterative ascent of the margin (AIRM steps of 0.005, gradient recomputed at each step, stop at the first flip), and we truncate its displacement to its $k$ strongest components.

== Minimum margin and margin limit <limit-method>

A counterfactual exactly on the boundary is fragile. We therefore also require $m(X) > kappa$ for a minimum margin $kappa >= 0$. For the MDM along a rank-one ray with $S = s u u^top$, each distance to a mean $M$ equals $r + log(u^top Q u) + epsilon(r)$, with $Q = C^(s\/2) M^(-s) C^(s\/2)$ and $epsilon(r) -> 0$. The margin thus tends to the finite limit
$ L(u, s) = log (u^top Q_"current" u) / (u^top Q_"target" u). $ <eq-limit>
The best limit over all axes does not depend on the trial. It is the Thompson distance between the two class means, $max_i |log lambda_i|$, where $lambda_i$ are the eigenvalues of $M_"current"^(-1\/2) M_"target" M_"current"^(-1\/2)$. The sign $s = +1$ can reach $log lambda_max$, and the sign $s = -1$ can reach $-log lambda_min$.

== Electrode maps <maps-method>

We compare two maps of one counterfactual $X$ on the electrodes. The *Riemannian map*, built on the electrode-removal principle of de Surrel et al. @desurrel2025interpretability, gives electrode $c$ the share $1 - delta(C^((-c)), X^((-c))) \/ delta(C, X)$, where $(-c)$ removes row and column $c$. The *power map* gives $10 log_10 (X_(i i) \/ C_(i i))$, and we rank the electrodes by its absolute value. We normalise the pattern as $tilde(v)_i = v_i \/ sqrt(C_(i i))$ and the filter as $tilde(w)_i = w_i \/ sqrt((C^(-1))_(i i))$, and then we scale each vector to unit Euclidean norm. The energy of electrode $i$ is $tilde(v)_i^2$ or $tilde(w)_i^2$. The *motor area* is C3, C4 and their 8 neighbours (FC3, C1, C5, CP3, FC4, C2, C6, CP4).

== Cross-subject alignment <alignment-method>

A model trained on other subjects sees a new subject through a shift of the covariances. *Recentring* @zanini2018transfer transforms each covariance as $C |-> M^(-1\/2) C M^(-1\/2)$, where $M$ is the Riemannian mean of the subject. *Riemannian Procrustes analysis* @rodrigues2019procrustes adds a stretch ($C |-> C^p$, so that the dispersion around the mean is 1) and a rotation ($C |-> R C R^top$, $R$ orthogonal). The rotation uses the labels of the first session of the test subject only. The test uses the second session.

The *offline* version uses the mean of the whole second session, so it uses trials recorded after the classified trial. The *causal* versions use only past trials of the second session, without labels. The *incremental mean* recentres trial $n$ with $M_(n-1)$ and then updates $M_n = M_(n-1) \#_(1\/n) C_n$. Other causal versions use exponential forgetting, a fixed block of the first $N$ trials, a fixed block of trials 41 to 80, or a sliding window of the last $W$ trials. A unit test checks that a change of trial $n$ and of the later trials changes no statistic and no prediction before trial $n$.

= Experimental setup <setup>

*Data.* All data come from the Mother of All BCI Benchmarks (MOABB) library @jayaram2018moabb, with left-hand and right-hand motor imagery. BNCI2014_001 @tangermann2012review has 9 subjects, 2 sessions, 22 electrodes and 288 trials per subject. Lee2019_MI @lee2019eeg has 54 subjects, 2 sessions on different days, 62 electrodes and 200 trials per session. We exclude 6 of its subjects (12, 27, 30, 48, 50 and 51): at least one of their trials has a flat electrode, and the covariance of that trial is not SPD or SPD only by rounding. Cho2017 @cho2017eeg has 52 subjects, one session, 64 electrodes and 100 trials per class (120 for 3 subjects). We apply a 7-35 Hz band-pass filter and compute the sample covariance of each trial with pyRiemann @pyriemann. The trial window is 4 s for BNCI2014_001 and Lee2019_MI and 3 s for Cho2017. For subject 1 of BNCI2014_001, all 288 covariances are SPD with a median condition number of $1.36 dot 10^4$, so no regularisation is necessary.

*Montages.* The *sensorimotor montage* has the 20 electrodes FC5, FC3, FC1, FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6, CP5, CP3, CP1, CPz, CP2, CP4 and CP6, as in Ju et al. @ju2024deep (the paper lists C5 twice; we read the last electrode as C6). The *control montage* has 20 electrodes far from the motor cortex: Fp1, Fp2, AF7, AF3, AF4, AF8, F7, Fz, F8, P7, P1, Pz, P2, P8, PO3, POz, PO4, O1, Oz and O2. A fixed rule selected them before any result: among the Fp, AF, F, P, PO and O rows, keep the 20 electrodes farthest from the sensorimotor montage. The covariance of a montage is the principal submatrix of the covariance on all electrodes, because the signals have no new reference.

*Protocol.* The protocol reuses two earlier student projects on the same data. The preprocessing, the MDM, the stratified 80/20 split and the geodesic reference come from `Counterfactual_SPD` by Océane Mille. The SPDNet architecture and settings, the stratified 3-fold cross-validation (`random_state=42`, sessions mixed) and the gradient attacks that inspire our directions come from `spdnet-adversarial-attacks` by Dimitri. We train the SPDNet for 90 epochs with Adam, a learning rate of $10^(-3)$, batches of 8, and a learning rate multiplied by 0.9 every 20 epochs (StepLR(20, 0.9)). Unlike the reference code, we train a new network for each fold, we do not select the epoch on the test fold, and we do not add a softmax before the cross-entropy loss. The counterfactual sweeps use all correctly classified test trials. For the MDM, they use 10 splits per subject (3,830 trials on BNCI2014_001). For the SPDNet, they use 5 splits and 3 network seeds per subject (6,032 trials). The first task of each sweep (subject 1, split 0, seed 42) reproduces the notebooks exactly.

*Statistics.* Paired differences use subjects as units, with a Student 95% interval. Within each data set and each family of comparisons, a Holm correction adjusts the p-values. We call a difference *shown* when its corrected p-value is below 0.05. Otherwise it is *not shown*, which does not mean that the two values are equal. For batches 13 and 14 (the two montages), we recorded the measures, the families and the readings of the results in the repository before the computation.

*Compute.* The sweeps ran on CPU on the Arctic cluster of the Normandy regional computing centre (CRIANN). For example, batch 13 (sensorimotor montage) ran 6,550 tasks in 1 h 34 min.

= Results <results>

== Classification accuracy

@tab-accuracy gives the within-subject accuracy. On BNCI2014_001, the SPDNet is at least as accurate as the MDM on each of the 9 subjects, on average over 5 seeds (per subject values in @appendix-accuracy). On Lee2019_MI, the SPDNet is more accurate on each of the 48 subjects, by 18.3 points on average. Across subjects (leave-one-subject-out, 3 seeds), the accuracy falls to 64.7% for the SPDNet and 57.4% for the MDM, and both models often predict one class for most trials of a new subject. Thus the counterfactual study works within subject.

#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    toprule,
    table.header([Data set (montage)], [Subjects], [MDM], [SPDNet]),
    midrule,
    [BNCI2014_001 (22)], [9], [74.0], [79.7],
    [Lee2019_MI (62)], [48], [57.4], [75.7],
    [Lee2019_MI (sensorimotor 20)], [48], [65.1], [75.9],
    [Lee2019_MI (control 20)], [48], [57.5], [70.2],
    [Cho2017 (64)], [52], [57.1], [66.6],
    [Cho2017 (sensorimotor 20)], [52], [60.9], [65.6],
    [Cho2017 (control 20)], [52], [56.4], [63.4],
    bottomrule,
  ),
  caption: [Within-subject accuracy (%) with stratified 3-fold cross-validation, mean over subjects. SPDNet: mean of 5 network seeds per subject.],
) <tab-accuracy>

The code of the two earlier projects gives the same picture once the protocol is the same. The MDM of Océane Mille gives the same 58 test predictions as our MDM on all 90 (subject, split) pairs. The code of Dimitri as written gives 89.3%, against 79.7% for our SPDNet. The difference comes from the protocol: the same network continues to train from one fold to the next, so it has already seen the test fold, and the code selects the best epoch on the test fold. With a new network for each fold and the last epoch, his code gives 79.3%.

== Rank-one counterfactuals of the MDM <results-mdm>

@fig-directions compares the five directions on the 3,830 correctly classified trials of BNCI2014_001. The gradient axis flips 97.7% of the trials, at a median of 0.60 times the flip distance of the reference geodesic. It is the best rank-one direction on each of the 9 subjects, for the flip rate and for the distance. Half of its 89 failures come from subject 9. The dominant axis of the reference geodesic flips only 61.8% of the trials, from 26.5% (subject 5) to 92.3% (subject 8). The same axis with the opposite sign flips 3.3%, and random axes flip 8.6% of the draws. Thus the direction and its sign both matter. The geodesic is not a close counterfactual: it goes to a point (the mean), but a counterfactual only has to reach the boundary.

#figure(
  placement: top,
  scope: "parent",
  image("figures/mdm-directions.pdf", width: 100%),
  caption: [MDM on BNCI2014_001 (9 subjects $times$ 10 splits, 3,830 correctly classified trials). (a) Share of the trials that flip within the budget. (b) Median flip distance divided by the flip distance of the reference geodesic of the same trial. A failure counts as an infinite distance.],
) <fig-directions>

A lower bound holds for any counterfactual of the MDM: each distance changes by at most one unit per unit of displacement, so no counterfactual is shorter than $|m| \/ 2$. This bound is loose. The gradient axis flips at a median of 11 times the bound, because the real slope of the margin along the gradient axis is 0.18 in median (0.31 along the full gradient), not 2. The bound therefore does not tell whether the gradient axis is almost optimal.

The descent on the sphere answers this question for subject 1 (49 trials). All 49 trials flip. No optimised axis is worse than the gradient axis, but the median gain is only 1.4% (0.986 times the distance of the gradient axis), and the axis turns by at most 19°. The problem is not convex: from the dominant axis, one trial finds a better axis of the opposite sign (1.45 instead of 2.14). For the SPDNet on the 9 subjects, the descent from the gradient axis gains 0.04% in median (at most 2%).

== Counterfactuals of the SPDNet

The gradient axis flips the SPDNet on 100% of the 6,032 trials. On the 4,894 trials that both models classify correctly, it flips at 22.6% of the budget in median, against 31.9% for the MDM gradient axis on the same splits. The same axis with the opposite sign never flips. In the first notebook on the SPDNet (subject 1, split 0, seed 42, 52 trials), an iterative variant (small steps, gradient recomputed) gains almost nothing (0.9997 times the single step), and its total change stays of rank one. The sweeps do not compute this rank-one iterative variant. They compute an iterative counterfactual only at full rank ($X^*$, next subsection).

The two models do not give the same rank-one axis in general. The absolute cosine between the strongest SPDNet axis and the MDM axis has two modes, near 0.8 and near 0.03. What holds is a rank-two description. The SPDNet gradient has two strong axes with opposite signs on 98.5% of the trials: one source gains power and another source loses power. The MDM axis is almost in the plane of these two axes (median absolute cosine 0.84, above 0.5 for 93.5% of the trials). The SPDNet axis that matches the MDM axis has the sign of the MDM eigenvalue for 99.75% of the 4,894 trials. However, the strongest SPDNet axis is the matching axis for only 46% of the trials, and the choice changes with the subject and sometimes with the network seed. Thus a result on one split and one seed, as in our first notebook, does not generalise as it is.

== Rank two and number of components

@fig-rank-two compares rank two with the optimised rank one. The optimised rank two flips at a median of 0.787 (MDM) and 0.744 (SPDNet) times the distance of the optimised rank one, and it is closer on every trial where both flip. The gain comes from the second axis of the gradient, not from the optimisation: the gradient rank two is already at 0.804 and 0.745. The optimisation of the plane gains 1% in median for the MDM and 0.02% for the SPDNet. A first-order estimate explains the ratio. If the margin is linear along each ray, rank two over rank one is about $1 \/ sqrt(1 + rho^2)$, where $rho = |lambda_"small"| \/ |lambda_"large"| <= 1$ is the ratio of the absolute values of the two eigenvalues. The measured ratio divided by this estimate is 1.0001 (MDM) and 1.00007 (SPDNet) in median. The ratio is therefore between $1\/sqrt(2) approx 0.707$ and 1. The full gradient stays closer: the optimised rank two flips 1.28 (MDM) and 1.44 (SPDNet) times farther than the full gradient, in median.

#figure(
  placement: top,
  image("figures/rank-two.pdf", width: 100%),
  caption: [Flip distance divided by the optimised rank-one flip distance of the same trial, on BNCI2014_001. Box: first to third quartile; thick mark: median; whiskers: 5% and 95% quantiles. Dotted line: ratio 1, the optimised rank one. A failure of the direction counts as an infinite ratio. When only the optimised rank one fails, the ratio counts as 0 (MDM: 88 trials for the full gradient and 69 for rank two).],
) <fig-rank-two>

The truncation of the full-rank counterfactual $X^*$ gives the number of components. One component almost always flips within the budget. For the MDM, the strongest component of the gradient flips 97.7% of the trials, and the strongest eigencomponent of $S^*$, the whitened coordinates of $X^*$, flips 99.2%. For the SPDNet, both flip 100% of the trials. But one component is not the shortest change. Rank one flips 1.74 (MDM) and 1.94 (SPDNet) times farther than $X^*$, and 5 to 6 components are necessary to come within 10% of the full-rank distance. $X^*$ is not a hidden low-rank change: the median effective rank of its displacement is 7.1 (MDM) and 8.0 (SPDNet).

== Minimum margin and margin limit

The counterfactuals above are exactly on the boundary: the final margin is of the order of $10^(-7)$ for the MDM and $10^(-6)$ for the SPDNet. The original float32 SPDNet confirms the target class for only about half of them (3,049 to 3,091 of 6,032). A minimum margin $kappa$ makes the counterfactual robust, but it costs distance. With $kappa = 0.05$, the median distance increases by 41%, and the share of MDM trials that reach $kappa$ within the budget falls from 97.7% to 93.4% (81.7% for $kappa = 0.1$, 36.5% for $kappa = 0.25$, 4.5% for $kappa = 0.5$). The median start margin of the correctly classified trials is 0.136.

#figure(
  placement: top,
  scope: "parent",
  image("figures/margin-ceiling.pdf", width: 100%),
  caption: [MDM on BNCI2014_001. (a) Share of the 3,830 trials whose gradient axis reaches the margin $kappa$, for budgets of 1, 2, 3 and 5 times the distance to the other class mean (points), and for an infinite budget from the limit of @eq-limit (diamonds). (b) Thompson distance between the two class means, one point per split. No rank-one ray of a subject has a margin limit above this value.],
) <fig-ceiling>

A larger budget does not solve the problem. @fig-ceiling (a) shows that the gain slows down between 3 and 5 times the budget. The limit of @eq-limit explains this: the measurement at $r = 1000$ agrees with the formula within 0.0045 on all 3,830 trials. With an infinite budget, the gradient axis can reach $kappa = 0.25$ for 80.5% of the trials and $kappa = 0.5$ for 50.7%. The best axis of each trial, given by the Thompson distance, reaches 84.0% and 52.4%. @fig-ceiling (b) shows that the Thompson distance is at most 0.198 for subject 2 and 0.208 for subject 5. Thus no rank-one ray of these subjects has a margin limit above $kappa = 0.25$. For the gradient axis, the measurements also show that the margin never reaches 0.25 at a finite distance. For the other rank-one axes, this is not shown at a finite distance. A change of higher rank could reach 0.25, because their class means are 0.33 to 0.43 apart, but no change reaches 0.5: the margin never exceeds the AIRM distance between the means.

The SPDNet behaves differently. Along an axis with a positive eigenvalue of $G$, its margin grows linearly with $r$. Along an axis with a negative eigenvalue, its margin tends to a finite limit. For the gradient axis, the margin grows on 3,051 of the 6,032 trials, and it tends to a limit on the other 2,981 trials (median limit 26.1 logit units). On 99.2% of the trials, at least one of three directions (the two strongest axes of $G$ and their rank-two combination) has an unbounded margin. On the other 50 trials, both axes have negative eigenvalues, and all three margins are bounded. The linear growth is measured up to $r = 20$ and derived beyond.

The margin threshold is not a probability threshold. At $kappa = 0.25$, the probability that pyRiemann gives to the target class goes from 0.76 to 0.89 (5% to 95% of the trials), because the probability depends on the squared distances.

== Electrode maps <results-maps>

For a rank-one counterfactual, the two electrode maps of @maps-method have a closed form (a Schur complement). The Riemannian map ranks the electrodes by the squared normalised filter $tilde(w)_c^2$, and the absolute power map ranks them by the squared normalised pattern $tilde(v)_c^2$. The computation agrees with the closed form within $1.1 dot 10^(-10)$ on all rank-one counterfactuals of BNCI2014_001 and within $3.8 dot 10^(-10)$ on Cho2017. On Lee2019_MI, the maximum error is $1.5 dot 10^(-10)$ for the SPDNet and $1.7 dot 10^(-6)$ for the MDM. Thus the electrode-removal map shows the filter, not the pattern, although the pattern is the quantity that reads as a location @haufe2014interpretation. About 90% of the normalised change $(X - C)_(i j) \/ sqrt(C_(i i) C_(j j))$ is outside the diagonal (diagonal share 0.114 for the MDM and 0.091 for the SPDNet), so a power map per electrode shows only a small part of the change. On one trial, the two maps rank the electrodes differently (median Spearman correlation 0.31 for the MDM and 0.10 for the SPDNet).

On BNCI2014_001, the patterns put 0.60 (MDM) and 0.54 (SPDNet) of their energy on the motor area (mean over subjects, as in @tab-replication), against 0.49 for random axes and 0.45 for a uniform distribution. For most subjects, the energy is on the right motor area (C4, CP4): 0.43 on the right side against 0.17 on the left side for the MDM. The patterns do not show C3 and C4 together. A rank-one pattern contains only one component. The patterns of one subject are similar, and the patterns of two subjects are not (median absolute cosine 0.62 for the MDM, 0.38 for the SPDNet). For the SPDNet, the whitened axes of the same trial with two seeds have a median absolute cosine of 0.915. A cosine between patterns is a weak test: $v = C^(1\/2) u$ keeps the common part of $C$, and two unrelated axes on the same trial already give about 0.5.

#figure(
  placement: top,
  scope: "parent",
  image("figures/scalp-maps.pdf", width: 100%),
  caption: [Mean energy of the normalised pattern $tilde(v)$, of the normalised filter $tilde(w)$ and of the patterns of random axes, for the gradient axis, all subjects and all target classes pooled. One colour scale per column (data set and model), from 0 to the value in the column title. Blue circles: C3 and C4.],
) <fig-maps>

@tab-replication and @fig-maps extend the maps to Lee2019_MI and Cho2017. On Lee2019_MI, the patterns of both models have more motor energy than random axes (+0.12 and +0.09, Holm $p = 2 dot 10^(-5)$). C4 is the first and C3 the second (MDM) or third (SPDNet) of 62 electrodes in the pooled map. Unlike BNCI2014_001, both sides carry energy. On Cho2017, the effect is smaller and shown for the MDM only (+0.04, Holm $p = 0.019$). It is not shown for the SPDNet (+0.02, interval from −0.00 to +0.04).

The data do not show that the pattern reads better than the filter. On the motor electrodes, the filter has as much or more energy than the pattern in 5 of the 6 (data set, model) cases. Only one of these differences is shown after correction (MDM on Lee2019_MI, Holm $p = 0.008$). The SPDNet on Cho2017 gives more energy to the pattern (Holm $p = 0.013$), but its pooled filter has its energy on edge electrodes (P9, P10, Iz). This energy measure does not test what makes a pattern interpretable: the pattern is the field of the virtual source on the electrodes, while the filter also cancels activity common to several electrodes.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: (auto, auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, left, right, right, right, right, right, right, right),
    toprule,
    table.header(
      table.cell(rowspan: 2)[Data set (subjects)], table.cell(rowspan: 2)[Model], table.cell(rowspan: 2)[Trials],
      table.cell(rowspan: 2)[Flip (%)], table.cell(rowspan: 2)[Rank-one cost],
      table.cell(colspan: 4, align: center)[Energy on the motor area],
      [Pattern], [Filter], [Random], [Uniform],
    ),
    midrule,
    [BNCI2014_001 (9)], [MDM], [3,830], [97.7], [1.68], [0.60], [0.60], [0.49], [0.45],
    [], [SPDNet], [6,032], [100], [1.94], [0.54], [0.58], [0.49], [0.45],
    [Lee2019_MI (48)], [MDM], [23,322], [89.9], [2.22], [0.27], [0.33], [0.16], [0.16],
    [], [SPDNet], [43,708], [99.99], [1.91], [0.25], [0.27], [0.16], [0.16],
    [Cho2017 (52)], [MDM], [12,504], [98.9], [2.89], [0.20], [0.22], [0.16], [0.16],
    [], [SPDNet], [21,111], [100], [2.10], [0.18], [0.15], [0.16], [0.16],
    bottomrule,
  ),
  caption: [Gradient axis on the three data sets with all electrodes. Flip: share of the correctly classified test trials that flip within the budget. Rank-one cost: median flip distance of the gradient axis divided by the flip distance of the full gradient, on the trials where both flip (for the MDM on Lee2019_MI, the 10% of failures are excluded, so the value is probably too low). Energy: mean over subjects of the share of the energy on C3, C4 and their 8 neighbours.],
) <tab-replication>

== Replication of the rank-one result

@tab-replication also gives the flip rates. The SPDNet result replicates: the gradient axis flips all trials of Cho2017 and all but 5 of the 43,708 trials of Lee2019_MI. For the MDM, the gradient axis flips most trials, but fewer on Lee2019_MI: 89.9%, with 15 of 48 subjects below 90%. The flip share of a subject goes with the accuracy of its MDM (Spearman 0.61, computed after the results), except for subject 29. The rank-one cost of the MDM (median over the pooled trials) is higher on Lee2019_MI (2.22) and Cho2017 (2.89) than on BNCI2014_001 (1.68). @results-montages separates the role of the number of electrodes from the role of the data set.

== Cross-subject alignment and its causal version

Recentring each subject on the mean of its test trials, without labels, increases the leave-one-subject-out accuracy from 64.7% to 71.0% (SPDNet) and from 57.4% to 69.9% (MDM) on BNCI2014_001. The bias toward one class disappears. However, part of this effect is mechanical. When we subsample the test subject to 10% to 90% of right-hand trials, the recentred models still predict 0.47 to 0.53 right-hand trials, and the accuracy falls. Recentring on the mean of the test set forces balanced predictions.

#figure(
  placement: top,
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    toprule,
    table.header(
      table.cell(rowspan: 2)[Model], table.cell(rowspan: 2)[Classifier],
      table.cell(colspan: 2, align: center)[BNCI2014_001],
      table.cell(colspan: 2, align: center)[Lee2019_MI],
      [Offline], [Incr.], [Offline], [Incr.],
    ),
    midrule,
    table.cell(rowspan: 2)[Cross,\ recentred], [SPDNet], [72.4], [72.8], [77.1], [76.4],
    [MDM], [71.5], [71.0], [66.5], [66.5],
    table.cell(rowspan: 2)[Cross,\ Procrustes], [SPDNet], [77.9], [78.0], [65.9], [65.7],
    [MDM], [78.2], [78.3], [67.3], [67.1],
    table.cell(rowspan: 2)[Within,\ recentred], [SPDNet], [81.6], [81.2], [74.4], [74.4],
    [MDM], [76.9], [76.2], [65.3], [65.0],
    bottomrule,
  ),
  caption: [Balanced accuracy (%) on the second session, mean over subjects (9 for BNCI2014_001, 48 for Lee2019_MI) and 3 seeds. Offline: the mean of the whole second session. Incr. (incremental): the Riemannian mean of the past trials only. Cross: trained on the other subjects. Within: trained on the first session of the same subject.],
) <tab-alignment>

On the second session, the Procrustes rotation adds 5 to 7 points to the recentred cross-subject models of BNCI2014_001 for 8 of 9 subjects. With 9 subjects, the intervals are wide. With the incremental mean, the paired gain is +5.2 points for the SPDNet (interval from −1.6 to +12.0, Holm $p = 0.62$) and +7.3 points for the MDM (interval from +1.1 to +13.6, Holm $p = 0.36$), so the gain is not shown after correction. The cross-subject model with rotation seems to beat the within-subject model, but this comparison is biased, because only the first model aligns the test session. With the same alignment, the within-subject model is better for the SPDNet (−3.7 points for the cross-subject model). For the MDM, no difference is shown (+1.4 points for the cross-subject model, interval from −0.3 to +3.5).

@tab-alignment gives the causal results. On BNCI2014_001, the incremental mean gives +6.8 (SPDNet) and +11.2 (MDM) points over no alignment, against +6.4 and +11.7 offline. No gap between incremental and offline differs from 0, but with 9 subjects a loss of 2 points cannot be excluded. On Lee2019_MI, the six mean gaps go from −0.65 to +0.05 points. A one-sided non-inferiority test with a margin of 1 point and a Holm correction shows a loss below 1 point for 3 of the 6 (model, classifier) pairs. Two of these 3 pairs are the Procrustes models, and the SPDNet with rotation is 10.7 points below the recentred SPDNet on Lee2019_MI. Thus the Procrustes rotation does not replicate for the SPDNet. The only loss that differs from 0 is the recentred cross-subject SPDNet (−0.65 points), partly on the first trials. The threshold of 0.025 matters: at 0.05, all 6 pairs would be non-inferior.

On BNCI2014_001 (9 subjects, trials 41 to 144), a sliding window of the last 40 trials gives a higher mean accuracy than a fixed block of the first 40 trials for all 6 (model, classifier) pairs (+1.0 to +2.4 points for the SPDNet, +3.1 to +5.0 for the MDM). No difference stays shown after Holm correction. On trials 81 to 144, a later fixed block (trials 41 to 80) falls between the early block and the window (@appendix-causal). This result is compatible with a warm-up effect at the start of the session and with a drift of the covariances. The data do not separate the two causes.

== Twenty-electrode montages <results-montages>

The 20 sensorimotor electrodes increase the MDM accuracy by 7.7 points on Lee2019_MI (interval from +4.9 to +10.5, 40 subjects above, 8 below) and by 3.8 points on Cho2017 (@tab-accuracy). They remove about 41% and 50% of the gap between the SPDNet and the MDM (computed after the results). On Cho2017, a part of this 50% comes from an SPDNet decrease of 1.0 point, which is not shown. No change of the SPDNet accuracy is shown. @fig-montages gives the three paired differences of each primary measure and the reading that the rule fixed before the results.

#figure(
  placement: top,
  scope: "parent",
  image("figures/montage-differences.pdf", width: 100%),
  caption: [Paired differences between the montages on the same subjects, with unadjusted Student 95% intervals. Filled point: difference shown (Holm-corrected $p < 0.05$); empty point: not shown. Thus some empty points have an interval that excludes 0. In parentheses: the reading of the rule recorded before the computation. (a) Cross-validated accuracy. (b) Lee2019_MI, balanced accuracy of the SPDNet with Procrustes rotation minus the recentred SPDNet, offline and incremental alignment. (c) Subject median of the flip distance of the gradient axis divided by the flip distance of the full gradient.],
) <fig-montages>

*Accuracy.* With the control montage, no gain over all electrodes is shown for the MDM, and it is less accurate than with the sensorimotor montage (−7.7 points on Lee2019_MI, −4.5 points on Cho2017 with Holm $p = 0.044$, near the threshold). On Cho2017, this reading rests on the 3-fold cross-validation only: on the 80/20 splits, the difference of −3.2 points is not shown. Thus the MDM gain follows the position of the electrodes, not their number alone. The control montage decreases the SPDNet accuracy (−5.5 and −3.2 points against all electrodes).

*Procrustes rotation.* With 20 sensorimotor electrodes, the SPDNet loss due to the rotation decreases by about 3 points but stays at −7.8 points. With the control montage, the loss is −4.3 points (offline). The rule gives the reading "dimension", but this reading has a strong limit: the recentred SPDNet also loses 11.4 points with the control montage (computed after the results, without a test), and a loss near chance level can be smaller without a better rotation (a floor effect). The rotation optimiser reports "Convergence not reached" in every rotated task with all three montages.

*Rank-one cost.* Here the rank-one cost is the median of each subject, then the mean over subjects, so the values differ from the pooled medians of @tab-replication. With 20 sensorimotor electrodes, the rank-one cost of the MDM falls from 2.45 to 1.72 (Lee2019_MI, 48 of 48 subjects) and from 2.94 to 1.82 (Cho2017, 51 of 52 subjects). For the SPDNet, the decrease is small (−0.08). The control montage gives 80% (Lee2019_MI) and 97% (Cho2017) of the decrease of the sensorimotor montage for the MDM. We computed these two ratios after the results, without an interval. Thus, for the MDM, most of this decrease follows the number of electrodes, not their position. On Lee2019_MI, the sensorimotor montage still costs a little less (+0.15 for the control montage, shown), so the reading is "intermediate". The medians of the three montages are not on the same trials, because the correctly classified trials, the budget and the networks change with the electrodes.

With 20 sensorimotor electrodes, the filter still has more energy on C3 and C4 than the pattern in all 4 (data set, model) cases. The more accurate MDM does not make the pattern more concentrated than the filter.

= Discussion and limitations <discussion>

*What the results show.* A well-chosen rank-one change flips both classifiers on almost all trials, within the distance to the other class mean. The strongest axis of the margin gradient is the best rank-one direction that we tested for the MDM, and a direct optimisation on the sphere shortens it by about 1%. The rank-one explanation is not the shortest change: a rank-two change saves about 21% to 26% of the distance, and a full-rank change is 1.7 to 1.9 times shorter. For the SPDNet, a rank-two description (one source gains power, another loses power) agrees with the MDM, while the strongest single axis does not. For the MDM, the margin along a rank-one ray has a computable limit, and the Thompson distance between the class means bounds it. The electrode-removal map of a rank-one counterfactual measures the filter, not the pattern.

*Limits of the counterfactuals.* The counterfactuals are exactly on the boundary (margin of the order of $10^(-7)$ to $10^(-6)$), and the float32 SPDNet confirms only about half of them. We do not show that the modified covariances are physiologically plausible. The optimisations find local minima from one start point, so the shortest rank-one and rank-two changes are not known, and the $|m| \/ 2$ bound is too loose to limit what remains. The budget is the distance to an MDM class mean, which has no direct meaning for the SPDNet. The number of components $k$ is an upper bound for our constructions (fixed eigenvalues, straight rays), and $X^*$ is the end of an ascent curve, not the closest counterfactual.

*Limits of the electrode maps.* The energy share on a list of electrodes is only one measure of readability. The comparisons with random axes are descriptive on BNCI2014_001 (9 subjects, pairs not independent across splits and seeds). The stability of filters and patterns across splits, seeds and subjects is not shown: patterns of one subject are similar, but the SPDNet axis changes with the training data and sometimes with the seed. On Cho2017, the signals have no new reference, so the common component is large. On the low-accuracy subjects, a link between the patterns and motor imagery is not shown.

*Limits of the alignment results.* The sessions are balanced and the classes alternate within each run, which favours the unlabelled recentring. We did not test long runs of one class. The non-inferiority result on Lee2019_MI depends on the threshold. The Procrustes rotation does not help the SPDNet on Lee2019_MI, and we did not find the cause. On BNCI2014_001, a model trained on other subjects does not beat a model trained on the subject, with the same alignment.

*Limits of the montages.* The control montage is one montage, selected by one rule. Its frontal electrodes record eye movements, and its occipital electrodes record the visual alpha rhythm. Its parietal electrodes (P1, Pz, P2) are near the sensorimotor electrodes, so a small position effect can stay hidden. The property of the sensorimotor electrodes that helps the MDM is not known. The Holm correction applies within each data set and family, not across data sets.

*Open question.* The choice of a minimum margin $kappa$ and of a budget is still open. In rank one, the MDM has a ceiling per trial: with the gradient axis, $kappa = 0.25$ is reachable for 80.5% of the trials and $kappa = 0.5$ for 50.7%, for any budget.

= Conclusion <conclusion>

Rank-one counterfactuals in whitened coordinates give a valid covariance and a reading on the electrodes for each explanation of an MDM or an SPDNet. The gradient axis flips almost all trials on three data sets, but rank one costs 1.7 to 2.9 times the distance of the full gradient, and rank two describes the SPDNet better than rank one. The electrode-removal map shows the filter, and on our data the patterns are not more concentrated on the motor area than the filters. Twenty sensorimotor electrodes help the MDM because of their position, and a causal Riemannian mean keeps the benefit of cross-subject recentring without future trials.

#heading(numbering: none)[Acknowledgements]

Florian Yger supervised this project. The baseline reuses the work of two students on the same data: `Counterfactual_SPD` by Océane Mille (preprocessing, MDM, 80/20 split and geodesic reference counterfactual) and `spdnet-adversarial-attacks` by Dimitri (SPDNet architecture and settings, 3-fold cross-validation, fast gradient and projected gradient descent attacks). The computations used the Arctic cluster of CRIANN.

#heading(numbering: none)[Reproducibility Statement]

The notebooks `01` to `09` give the single-subject results and run on CPU. The scripts of `scripts/sweeps/` run the sweeps on a Slurm cluster. Each task writes one CSV file, and `scripts/sweeps/merge_results.py` merges them into `results/sweeps/` with the code commit of each job. The synthetic tests run without download with `uv run python -m unittest discover -s tests`. The figures of this memo come from the committed tables with `memo/make_figures.py`, and `memo/README.md` gives the commands. We did not compare results between machines: all sweeps ran on the same cluster.

#paper-links(
  code: "https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals",
  data: [MOABB data sets `BNCI2014_001`, `Lee2019_MI` and `Cho2017` (MOABB 1.7.2)],
)

#bibliography("references.bib", title: [References], style: "ieee")

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

#heading(numbering: none, outlined: false)[Appendix]

= Accuracy per subject on BNCI2014_001 <appendix-accuracy>

#figure(
  table(
    columns: (1fr, 1fr, 1fr),
    align: (left, right, right),
    toprule,
    table.header([Subject], [MDM], [SPDNet]),
    midrule,
    [1], [83.0], [86.1],
    [2], [53.8], [60.4],
    [3], [93.4], [96.9],
    [4], [72.6], [76.0],
    [5], [55.6], [63.1],
    [6], [66.0], [72.7],
    [7], [68.8], [82.1],
    [8], [95.1], [96.4],
    [9], [77.4], [83.1],
    midrule,
    [Mean], [74.0], [79.7],
    bottomrule,
  ),
  caption: [Within-subject accuracy (%) on BNCI2014_001, stratified 3-fold cross-validation. SPDNet: mean of 5 network seeds. Seed by seed, the SPDNet is at least as accurate as the MDM on all subjects for 4 of 5 seeds.],
)

= Minimum margin for the MDM

#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    toprule,
    table.header([$kappa$], [Reach (%)], [Optimised / gradient], [Probability]),
    midrule,
    [0], [97.7], [0.990], [0.50],
    [0.05], [93.4], [0.980], [0.57],
    [0.1], [81.7], [0.969], [0.64],
    [0.25], [36.5], [0.949], [0.83],
    [0.5], [4.5], [0.921], [0.97],
    bottomrule,
  ),
  caption: [MDM on BNCI2014_001 (3,830 trials) with a minimum margin $kappa$ and a budget of one distance to the other class mean. Reach: share of the trials whose gradient axis reaches $kappa$ within the budget. Optimised / gradient: median ratio of the flip distance of the optimised axis to the flip distance of the gradient axis, on the trials where both reach $kappa$. Probability: median pyRiemann probability of the target class at the optimised counterfactual.],
)

The gain of the optimised axis increases with $kappa$ and with the budget: at $kappa = 0.5$ and 5 times the budget, the optimised axis is 22.8% shorter than the gradient axis (1,779 trials).

= Causal alignment variants on BNCI2014_001 <appendix-causal>

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right),
    toprule,
    table.header([Model], [Classifier], [Block\ 1-40], [Block\ 41-80], [Window\ 40], [Incr.]),
    midrule,
    table.cell(rowspan: 2)[Cross,\ recentred], [SPDNet], [69.2], [70.1], [70.8], [69.9],
    [MDM], [65.5], [67.1], [69.1], [67.5],
    table.cell(rowspan: 2)[Cross,\ Procrustes], [SPDNet], [74.5], [76.4], [76.7], [76.3],
    [MDM], [73.5], [77.4], [77.6], [76.5],
    table.cell(rowspan: 2)[Within,\ recentred], [SPDNet], [79.1], [81.1], [82.5], [81.2],
    [MDM], [69.8], [74.6], [76.7], [73.2],
    bottomrule,
  ),
  caption: [Balanced accuracy (%) on trials 81 to 144 of the second session, mean of the 9 subjects and 3 seeds. Block: Riemannian mean of a fixed set of past trials. Window 40: Riemannian mean of the 40 previous trials. Incr. (incremental): the Riemannian mean of all past trials. No comparison between these columns stays shown after Holm correction.],
)

= Twenty-electrode montages: Procrustes rotation

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    toprule,
    table.header([Alignment], [All], [Sensorimotor], [Control]),
    midrule,
    [SPDNet, offline], [−11.2], [−7.8], [−4.3],
    [SPDNet, incremental], [−10.7], [−7.8], [−4.6],
    [MDM, offline], [+0.7], [−0.7], [+2.7],
    [MDM, incremental], [+0.6], [−0.9], [+2.4],
    bottomrule,
  ),
  caption: [Lee2019_MI (48 subjects), balanced accuracy of the model with Procrustes rotation minus the recentred model (points). All: 62 electrodes. Sensorimotor and control: 20 electrodes each. For the MDM, no effect of the rotation and no change between the montages is shown.],
)
