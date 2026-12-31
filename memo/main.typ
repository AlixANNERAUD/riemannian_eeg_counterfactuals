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
  Riemannian classifiers of electroencephalography (EEG) signals are accurate on small data sets, but their decisions are hard to read on the scalp. We explain single decisions of two of these classifiers, the minimum distance to mean (MDM) classifier and a Riemannian neural network (SPDNet), on left-hand and right-hand motor imagery. For each trial, we search for a small change of its covariance matrix that changes the decision. We constrain this change to rank one. Thus it changes the power of one virtual source, which we read on the electrodes as a spatial filter and a pattern. On three data sets (109 subjects), a change along the strongest axis of the margin gradient flips 90% to 99% of the trials of the MDM and almost all trials of the SPDNet, within the distance to the other class mean. This change is readable but not minimal: it is 1.7 to 2.9 times as long as a change along the full gradient. The three strongest rank-one components together reduce this factor to 1.2 (MDM) and 1.3 (SPDNet) on BNCI2014_001 (9 subjects). We also show two limits of rank-one explanations. The margin of the MDM along a rank-one change tends to a limit, which the Thompson distance between the class means bounds. A map that removes one electrode at a time shows the filter, not the pattern. Finally, we test the plausibility with criteria fixed before the computation. The counterfactuals change the power of the two motor areas in the expected direction more often than random axes in 5 of 6 (data set, model) cases. But the rank-one counterfactuals of the MDM leave the data of the target class on two data sets. Those of the SPDNet stay inside the data on Lee2019_MI and Cho2017, but their nearest trials change very little. A mixed direction, which also points to the target class, keeps more counterfactuals inside the data at the same rank. For the MDM, this is sufficient with three components on Cho2017, but not on Lee2019_MI. When one class is the feet (BNCI2014_001), the side of the pattern of the MDM changes with the hand, as in the trials. When we add a simulated source to real trials, the pattern identifies its place in almost all correctly classified trials for the MDM and in 89% for the SPDNet (28% for random axes). The rank-one direction is then closer to the exact counterfactual than the full gradient.
]

#pai-keywords[counterfactual explanation, Riemannian geometry, SPD matrices, EEG, motor imagery, MDM, SPDNet]

= Introduction <introduction>

A motor imagery brain-computer interface classifies the imagined movement of a person from an electroencephalography (EEG) recording. Riemannian classifiers summarise each trial by its spatial covariance matrix and use the geometry of symmetric positive definite (SPD) matrices @barachant2012multiclass. These classifiers are accurate on small data sets, but their decisions are hard to read on the scalp @desurrel2025interpretability.

A counterfactual explanation answers the question "what is the smallest change of this input that changes the decision?" @wachter2017counterfactual. For a covariance matrix, an unconstrained change has two problems. First, the changed matrix can stop being SPD, and then it is not a covariance matrix. Second, a change of all $n(n+1)\/2$ entries does not tell the user which brain activity is responsible.

This project uses two constraints. The change follows the affine-invariant Riemannian metric (AIRM), so the counterfactual stays SPD. The change is of rank one, so it multiplies the power of one virtual source and leaves the sources that are uncorrelated with it unchanged. On the electrodes, two vectors describe this source @haufe2014interpretation. The *filter* gives the weighted sum of electrodes that extracts the source from the signal. The *pattern* gives the strength of the source on each electrode. The covariance changes along the pattern, so the pattern shows where the change is on the scalp.

We explain two classifiers: the minimum distance to mean (MDM) classifier @barachant2012multiclass and an SPDNet @huang2017riemannian. The memo asks five questions:

+ Does a rank-one change flip the decision, and how long is it compared with a change of full rank?
+ Do the MDM and the SPDNet give the same rank-one explanation?
+ What do we gain when we combine the strongest rank-one components, and which margin can a rank-one change reach?
+ Do the patterns fall on the motor area, and what does an electrode map of a counterfactual show?
+ Is a counterfactual plausible, that is, does it look like a real trial of the target class?

The contributions are the following:

- a rank-one counterfactual for Riemannian classifiers that needs no optimisation: the eigenvector of the margin gradient with the largest absolute eigenvalue. On three data sets (109 subjects) and two models, it flips most trials, but it costs 1.7 to 2.9 times the distance of the full gradient (@results-mdm to @results-replication);
- a combination of the $k$ strongest rank-one components, each with its own pattern, filter and sign. Two components remove more than half of the additional distance on BNCI2014_001 (@results-components);
- two closed-form results: the limit of the MDM margin along a rank-one change, and the equivalence between the removal of one electrode and the filter (@limit-method, @maps-method and @appendix-derivations);
- a test of the plausibility and of the maps on the three data sets, with criteria fixed before the computation (@results-plausibility);
- a mixed direction of low rank that follows the gradient and the data. We select it on one data set and test it on the two others (@results-mixed);
- a test that changes the task: when one class is the feet, does the map change its place (@results-pairs)?
- a test with a simulated source in real trials, where the place of the source and the exact counterfactual are known (@results-simulation).

= Background <background>

== Covariance matrices and the affine-invariant metric

Let $x(t) in RR^n$, $t = 1, ..., T$, be the EEG signal of one trial on $n$ electrodes. The signal is band-pass filtered, so we take its mean as zero. We summarise the trial by its sample covariance matrix $C = 1\/T sum_t x(t) x(t)^top$. This matrix is SPD when the $n$ electrode signals are linearly independent. The AIRM gives the distance @pennec2006riemannian
$ delta(A, B) = norm(log(A^(-1\/2) B A^(-1\/2)))_F. $
This distance does not change when the same invertible matrix $W$ transforms both matrices: $delta(W A W^top, W B W^top) = delta(A, B)$. The geodesic (shortest path) from $A$ to $B$ is $A #h(0.1em) \#_t #h(0.1em) B = A^(1\/2) (A^(-1\/2) B A^(-1\/2))^t A^(1\/2)$ for $t in [0, 1]$. The Riemannian (Karcher) mean of a set of matrices minimises the sum of the squared distances to the matrices.

== The two classifiers

The *MDM* classifier @barachant2012multiclass computes one mean per class from the training covariances. It gives a trial the class of the nearest mean in AIRM distance. We define the *margin* of a matrix $X$ for a target class as
$ m(X) = delta(X, M_"current") - delta(X, M_"target"), $ <eq-margin>
where $M_"current"$ is the mean of the class that the classifier predicts for the original trial and $M_"target"$ is the mean of the other class. The margin of the original trial is negative. The decision *flips* when $m(X) > 0$.

The *SPDNet* @huang2017riemannian is a neural network whose layers keep SPD matrices. Our network has a BiMap layer $C |-> W^top C W$, where $W$ has 16 orthonormal columns, so it reduces the dimension from $n$ to 16. A Riemannian batch normalisation layer @brooks2019riemannian, a ReEig layer (a lower bound on the eigenvalues), a LogEig layer (matrix logarithm) and a linear layer without bias follow. On BNCI2014_001 ($n = 22$), it has 1,120 parameters. For the SPDNet, the margin is the difference between the logit of the target class and the logit of the other class. The margins of the two models do not have the same unit.

== Filters and patterns

In EEG, a *backward model* extracts a source $w^top x(t)$ from the electrodes with a filter $w$. A *forward model* describes how the source appears on the electrodes, with a pattern. Haufe et al. @haufe2014interpretation show that only the pattern reads as a location, because a filter can have large weights on electrodes that only cancel noise. We give both vectors: the pattern shows where the change is, and the filter shows how to extract the source.

== Related work

*Interpretation of Riemannian classifiers.* de Surrel et al. @desurrel2025interpretability remove one electrode at a time and measure the change of the Riemannian variance of a data set, or of the accuracy of a classifier. We apply the same principle to one counterfactual (@maps-method). Mille et al. adapt permutation feature importance and Shapley values to SPD matrices (submitted work, reviewed in @yger2026toward). These methods give a score to each electrode. For linear classifiers in the tangent space, Xu et al. @xu2020tangent compute spatial filters and Kobler et al. @kobler2021interpretation compute patterns from the parameters of the model. These filters and patterns describe the model. Ours describe the change of one decision.

*Counterfactual explanations.* The earlier project of Océane Mille @mille2026counterfactual computes two counterfactuals for the MDM. The first one follows the geodesic from the trial to the mean of the other class, until the decision changes. The second one changes the variances and the covariances of one electrode after another. We use the first one as our baseline, the reference geodesic. To this baseline, we add three elements: the constraint on the rank, the directions from the gradient of the margin, and the SPDNet. The attack of Timoz et al. (below) already follows a gradient on an SPDNet. For deep networks on EEG signals, Yin et al. @yin2023pioneering exchange cells of a feature map, computed on time-frequency images, between two trials. Inserra et al. @inserra2026explaining search in the latent space of a network that classifies emotions, and decode the result into an EEG window. These two methods do not use covariance matrices. We did not find an earlier counterfactual with a constraint on the rank for the MDM or the SPDNet. For images and tables, Van Looveren and Klaise @vanlooveren2021interpretable add a term to the loss that pulls the counterfactual towards a prototype of the target class. Our mixed direction (@mixed-method) uses the same idea: the prototype is the class mean, and the rank stays low.

*Adversarial attacks.* An attack also computes a point near the input that changes the decision @goodfellow2015explaining @madry2018towards. Timoz et al. @timoz2026riemannian adapt projected gradient descent to SPD matrices and attack an SPDNet on motor imagery data. Their attack follows the Riemannian gradient and stays in an AIRM ball around the trial. For a correctly classified trial, two classes and a cross-entropy loss, its first step from the trial has the direction of our full gradient (@directions). The attack shows that the network is vulnerable. It limits the distance of the change, but not its rank, so one filter and one pattern cannot describe the change. Other networks for covariance matrices exist, for example TSMNet @kobler2022spd and structure-preserving Transformers @seraphim2024structure. We explain an SPDNet because it is simpler and because Timoz et al. use an SPDNet on BNCI2014_001, one of our data sets.

Yger et al. @yger2026toward compare the two approaches: interpretability fixes a change that has a meaning and measures its effect, and an attack searches for the small change that has the largest effect. A rank-one counterfactual is between the two. It searches for the change, but only among the changes of one virtual source.

= Method <method>

== Rank-one counterfactuals <rank-one>

*Whitening* multiplies the signal of the trial by $C^(-1\/2)$. The whitened signal has the identity as covariance: its channels are uncorrelated and have a power of 1. We express a matrix $X$ relative to the trial $C$ by its *whitened coordinates* $S = log(C^(-1\/2) X C^(-1\/2))$. The trial itself is the origin $S = 0$, and the AIRM distance between $C$ and $X$ is the Frobenius norm of $S$. A *ray* from $C$ in the direction $S$, with $norm(S)_F = 1$, is
$ X(r) = C^(1\/2) exp(r S) C^(1\/2), quad r >= 0, $ <eq-ray>
and $r$ is the AIRM distance travelled. Every point of the ray is SPD.

A *rank-one direction* is $S = s u u^top$ with $norm(u) = 1$ and $s = plus.minus 1$. The unit vector $u$ defines a virtual source, $w^top x(t)$ with $w = C^(-1\/2) u$, whose power in the trial is 1. With $v = C^(1\/2) u = C w$, the ray becomes
$ X(r) - C = (e^(s r) - 1) v v^top. $ <eq-rank-one>
Thus the change of the covariance is of rank one. We call $w$ the filter and $v$ the pattern. The equation uses $exp(r s u u^top) = I + (e^(s r) - 1) u u^top$. The change multiplies the power of the source by $e^(s r)$: the power increases if $s = +1$ and decreases if $s = -1$. A signal $z^top x(t)$ that is uncorrelated with the source in the trial ($z^top C w = 0$) keeps its power. @fig-ray shows the geometry in a schematic way.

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
    content((4.12, 2.12), text(size: 6.5pt, fill: pai-navy)[first flip], anchor: "west")
    content((5.3, 2.66), text(size: 6.5pt, fill: pai-navy)[reference geodesic (rank $n$)], anchor: "south")
    content((3.78, 1.38), text(size: 6.5pt, fill: rgb("#00796b"))[full gradient], anchor: "west")
    content((3.48, 0.66), text(size: 6.5pt, fill: rgb("#c0392b"))[rank-one ray, $X(r^*)$], anchor: "west")
  }),
  caption: [Schematic view of the counterfactual directions from a trial $C$ (not a metric drawing). The reference geodesic goes to the mean of the other class and flips where it crosses the boundary. The full gradient (@directions) and the rank-one ray of @eq-rank-one each stop at their own flip distance $r^*$. A counterfactual only has to reach the boundary, not the mean.],
) <fig-ray>

== Directions and flip search <directions>

The gradient of the margin at $S = 0$ is a symmetric matrix $G$. For the MDM, $G = L_"target" \/ norm(L_"target")_F - L_"current" \/ norm(L_"current")_F$, with $L = log(C^(-1\/2) M C^(-1\/2))$ for each class mean $M$. Each term is the unit direction towards one mean: the margin increases when $X$ moves towards the target mean and away from the current mean. For the SPDNet, automatic differentiation computes $G$ on a frozen float64 copy of the network. The relative difference with finite differences is at most $10^(-8)$.

To first order, $m(X(r)) approx m(C) + r chevron.l G, S chevron.r$, where $chevron.l dot, dot chevron.r$ is the Frobenius inner product. For a rank-one direction, the slope is $s u^top G u$. It is largest when $u$ is the eigenvector of $G$ with the largest absolute eigenvalue and $s$ is the sign of this eigenvalue. We call this direction the *gradient axis*. It is the main object of the memo. We compare it with four other directions:

- the *full gradient* $G \/ norm(G)_F$ (rank $n$);
- the *dominant axis* of the reference geodesic: the leading eigenvector of the whitened log-map $L_"target"$ (rank one);
- the same dominant axis with the opposite sign;
- random unit axes (20 draws per trial).

The *reference geodesic* goes from $C$ to $M_"target"$ (rank $n$). It is the first counterfactual of the earlier project of Océane Mille @mille2026counterfactual. On each ray, the search evaluates 65 grid points and then refines the first flip by bisection. The *flip distance* $r^*$ is the AIRM distance from $C$ to the first flip. The *budget* is the full distance from $C$ to $M_"target"$. We use the class means of the MDM for both models, because the SPDNet has no class means. The reference geodesic flips before it reaches the mean, so its flip distance is smaller than the budget. The *rank-one cost* is the flip distance of the gradient axis divided by the flip distance of the full gradient.

A direction that does not flip within the budget is a *failure*. A failure counts as an infinite distance. The only exceptions are the ratios on the trials where both directions flip. The captions of these tables say so, and we give the flip rate next to the ratio.

== Combination of the strongest components <components-method>

The spectral decomposition $G = sum_j lambda_j u_j u_j^top$, with $|lambda_1| >= |lambda_2| >= ...$, writes the gradient as a sum of $n$ rank-one directions. We keep the $k$ strongest components with their eigenvalues and normalise the result. The coefficients are $alpha_j = lambda_j \/ sqrt(lambda_1^2 + ... + lambda_k^2)$. The eigenvectors $u_j$ are orthonormal, so the exponential of the sum changes each component separately, as in @eq-rank-one. The ray is
$ X_k (r) = C + sum_(j=1)^k (e^(r alpha_j) - 1) v_j v_j^top, quad v_j = C^(1\/2) u_j. $ <eq-components>
Thus a combination of $k$ components changes the power of $k$ virtual sources at the same time. The sources are uncorrelated in the trial. Each source has its own pattern $v_j$, filter $w_j = C^(-1\/2) u_j$ and sign. We can therefore read a change of rank $k$ as $k$ separate patterns, not as one $n times n$ matrix. The case $k = 1$ is the gradient axis, and $k = n$ is the full gradient.

To first order, the slope of the margin along $X_k$ is $sqrt(lambda_1^2 + ... + lambda_k^2)$. The first-order estimate of the flip distance, divided by that of the full gradient, is therefore
$ (r_k^*) / (r_n^*) approx sqrt((lambda_1^2 + ... + lambda_n^2) / (lambda_1^2 + ... + lambda_k^2)). $ <eq-estimate>

The gradient is a local choice. We also minimise the flip distance over all axes $u$ of the unit sphere, and over all directions of rank two, with a Riemannian gradient descent @absil2008optimization that starts at the gradient (@appendix-optimisation). Finally, we build an *iterative counterfactual* $X^*$ of full rank: it follows the gradient by small steps (AIRM length 0.005) and computes the gradient again at each step, until the first flip.

== Mixed direction <mixed-method>

The gradient describes the decision of the model. It does not use the position of the counterfactual relative to the data. The reference geodesic goes to the mean of the target class, but it is of full rank. The *mixed direction* gives the same weight to the two:
$ D = G / norm(G)_F + L_"target" / norm(L_"target")_F. $ <eq-mixed>
For the MDM, $G$ is already the difference of the unit directions to the two means (@directions). Thus $D = (1 + 1 / norm(G)_F) hat(L)_"target" - (1 / norm(G)_F) hat(L)_"current"$ with $hat(L) = L / norm(L)_F$: the mixed direction only gives more weight to the target mean. We use @eq-components with the eigenvalues and the eigenvectors of $D$ in place of those of $G$, and we keep the 1 or 3 components with the largest absolute eigenvalues. Each component has a filter, a pattern and a sign, so the explanation has the same form as before. For the SPDNet, $M_"target"$ is the class mean of the MDM. The mixed direction explains the decision and the data together. It is thus less faithful to the model alone than the gradient.

== Minimum margin and margin limit <limit-method>

A counterfactual exactly on the boundary is fragile. We therefore also require $m(X) > kappa$ for a minimum margin $kappa >= 0$. For the MDM, a rank-one ray cannot reach every margin. For a large $r$, both distances of @eq-margin grow like $r$, and $r$ cancels in their difference. The margin tends to the finite limit
$ L(u, s) = log (u^top Q_"current" u) / (u^top Q_"target" u), $ <eq-limit>
with $Q = C^(s\/2) M^(-s) C^(s\/2)$ for each class mean $M$. @appendix-derivations gives the derivation. The best limit over all axes and both signs does not depend on the trial, because $C$ only changes which axis $u$ gives this best limit. It is the Thompson distance @thompson1963certain between the two class means, $max_i |log lambda_i|$, where $lambda_i$ are the eigenvalues of $M_"current"^(-1\/2) M_"target" M_"current"^(-1\/2)$. The AIRM distance is the Euclidean norm of the same values $log lambda_i$, so the Thompson distance is never larger.

== Electrode maps <maps-method>

We compare two maps of one counterfactual $X$ on the electrodes.

- The *electrode-removal map* uses the principle of de Surrel et al. @desurrel2025interpretability. It gives electrode $c$ the score $1 - delta(C^((-c)), X^((-c))) \/ delta(C, X)$, where $(-c)$ removes row and column $c$.
- The *power map* gives $10 log_10 (X_(i i) \/ C_(i i))$. We rank the electrodes by its absolute value.

For a rank-one counterfactual at distance $r$, with $a = e^(s r) - 1$, both maps have a closed form (@appendix-derivations):
$ delta(C^((-c)), X^((-c))) &= abs(log(1 + a (1 - w_c^2 / ((C^(-1))_(c c))))), \
  X_(i i) / C_(i i) &= 1 + a v_i^2 / C_(i i). $ <eq-maps>
The first map depends only on the filter, and the second map depends only on the pattern. The two normalised quantities have a direct meaning. The value $v_i \/ sqrt(C_(i i))$ is the correlation between the source and electrode $i$. The value $w_c^2 \/ (C^(-1))_(c c)$ is the share of the power of the source that a linear combination of the other electrodes cannot reconstruct (@appendix-derivations).

To compare trials, we scale each normalised vector to unit Euclidean norm. We write the results $tilde(v)$ and $tilde(w)$. The *energy* of electrode $i$ is $tilde(v)_i^2$ or $tilde(w)_i^2$. The *motor area* is C3, C4 and their 8 neighbours (FC3, C1, C5, CP3, FC4, C2, C6 and CP4).

= Experimental setup <setup>

*Data.* All data come from the Mother of All BCI Benchmarks (MOABB) library @jayaram2018moabb, with left-hand and right-hand motor imagery. BNCI2014_001 @tangermann2012review has 9 subjects, 2 sessions, 22 electrodes and 288 trials per subject. Lee2019_MI @lee2019eeg has 54 subjects, 2 sessions on different days, 62 electrodes and 200 trials per session. We exclude 6 of its subjects (12, 27, 30, 48, 50 and 51): at least one of their trials has a flat electrode, and the covariance of that trial is not SPD or SPD only by rounding. Cho2017 @cho2017eeg has 52 subjects, one session, 64 electrodes and 100 trials per class (120 for 3 subjects). We apply a 7-35 Hz band-pass filter and compute the sample covariance of each trial with pyRiemann @pyriemann. The trial window is 4 s for BNCI2014_001 and Lee2019_MI and 3 s for Cho2017. For subject 1 of BNCI2014_001, all 288 covariances are SPD with a median condition number of $1.36 dot 10^4$, so no regularisation is necessary.

*Montages.* The *sensorimotor montage* has the 20 electrodes FC5, FC3, FC1, FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6, CP5, CP3, CP1, CPz, CP2, CP4 and CP6, as in Ju et al. @ju2024deep (the paper lists C5 twice; we read the last electrode as C6). The *control montage* has 20 electrodes far from the motor cortex: Fp1, Fp2, AF7, AF3, AF4, AF8, F7, Fz, F8, P7, P1, Pz, P2, P8, PO3, POz, PO4, O1, Oz and O2. A fixed rule selected them before any result: among the Fp, AF, F, P, PO and O rows, keep the 20 electrodes farthest from the sensorimotor montage. The covariance of a montage is the principal submatrix of the covariance on all electrodes, because the signals have no new reference.

*Protocol.* The protocol reuses two earlier student projects on the same data. The preprocessing, the MDM, the 80/20 split and the reference geodesic come from `Counterfactual_SPD` by Océane Mille @mille2026counterfactual. The SPDNet architecture and settings, the 3-fold cross-validation and the gradient attacks that inspire our directions come from `spdnet-adversarial-attacks` by Dimitri Timoz, the code of @timoz2026riemannian. We train the SPDNet for 90 epochs with Adam, a learning rate of $10^(-3)$ (multiplied by 0.9 every 20 epochs) and batches of 8.

We use two evaluations. The accuracy (@tab-accuracy) uses a stratified 3-fold cross-validation with mixed sessions, and 5 network seeds for the SPDNet. The counterfactuals use stratified 80/20 splits and all correctly classified test trials, on all three data sets. For the MDM, we use 10 splits per subject (3,830 trials on BNCI2014_001). For the SPDNet, we use 5 splits and 3 network seeds per subject (6,032 trials). All models are within-subject: the training trials and the test trials come from the same subject.

*Statistics.* Paired differences use subjects as units, with a Student 95% interval. A Holm correction adjusts the p-values inside each family, that is, each set of related tests on one data set. We call a difference *significant* when its corrected p-value is below 0.05. A difference that is not significant does not mean that the two values are equal. The electrode maps use one random axis for each trial number, and all subjects share these axes. The errors of this reference are thus not independent between subjects. For the comparisons with random axes, we therefore add the variance between the axes to the variance between the subjects (two-way clusters @cameron2011robust). We made this correction after we knew the first results.

*Interpretation rule for the montages.* The two experiments with 20 electrodes ask if an effect comes from the number of electrodes or from their position. We recorded the rule before the computation of the control montage. It uses three differences: $d_1$ (sensorimotor minus all electrodes), $d_2$ (control minus all electrodes) and $d_3$ (control minus sensorimotor). A difference has a sign only if it is significant.

- *No effect to separate*: $d_1$ is not significant.
- *Number of electrodes*: $d_2$ has the sign of $d_1$, and $d_3$ does not have the opposite sign.
- *Position*: $d_2$ does not have the sign of $d_1$, and $d_3$ has the opposite sign.
- *Intermediate*: $d_2$ has the sign of $d_1$, and $d_3$ has the opposite sign.
- *Not conclusive*: all other cases.

*Checks of the explanations.* We fixed the measures and the thresholds before the computation. The checks use two stops: the boundary ($m(X) > 0$) and the *typical margin*, which is the median margin of the correctly classified test trials of the target class. The search for the typical margin has a budget of 3 times the distance to the other class mean. We use two measures. The first one is the share of the counterfactuals *inside the data*: the mean distance to the 5 nearest training trials of the target class is at most the 95th percentile of the same distance for the real test trials of this class. Thus about 95% of the real trials are inside, and the threshold is 0.85. The second one is the share of the target class among the 10 nearest training trials, minus the same share for the real trials. The threshold is −0.10. A criterion is met or not met only if the 95% interval is completely on one side of the threshold. The control is a random axis at the same distance, different for each subject and trial. A search also stops when the condition number of $X$ is above $10^(13)$, because the distances are then not reliable. We added this last rule after a numerical failure and before we read a verdict.

Three other checks ask if the maps agree with other information. (1) *Contrast*: we take the power change of C3 in dB minus the power change of C4. Its expected sign is positive when the target is the left hand and negative when the target is the right hand. We compare the share of counterfactuals with this sign with the share for the random axis. The random axis has the sign that increases the margin, so it is not a neutral control. (2) *Visual cue* (BNCI2014_001): we train the models and compute the maps again on the first 2 s, which contain the arrow cue, and on the next 2 s. We compare the energy of the two windows on P1, Pz, P2 and POz, for the three strongest components weighted by their squared eigenvalues. (3) *Electrode removal* (MDM): we remove one electrode, train the MDM again and measure the loss of accuracy, as de Surrel et al. @desurrel2025interpretability. We compute the Spearman correlation between this loss and the map over the electrodes, and we subtract the same correlation for the random axis.

*Test of the mixed direction.* We selected the mixed direction and its equal weights with the MDM on BNCI2014_001, among 7 candidate directions (`results/sweeps/README.md`, section 26). We then fixed the criteria and computed the confirmation on Lee2019_MI and Cho2017. We completed the criteria during this computation, before we read a result. The mean $M_"target"$ and the measure *inside the data* use the same training trials. We therefore add a second measure with the distances to the test trials of the target class, which no direction uses. It does not remove a geometric effect: the mixed direction points to the class mean, and the two measures favour the points near this mean. The gain is the paired difference between the mixed direction and the gradient at the same rank and stop. It is confirmed if it is positive and significant for the two measures on the two data sets. For one rank and stop, the counterfactuals are inside the data only if the 95% interval of each measure is completely at or above the threshold. A gain uses the trials where both searches succeed.

*Test with another task.* BNCI2014_001 also has 144 trials per subject with imagery of the feet, whose motor area is on the midline, near Cz. We train the models again for two more pairs of classes: right hand and feet, and left hand and feet. We fixed the criteria before the computation (`results/sweeps/README.md`, section 27). Criteria (1) and (2) use the energy of the three strongest components, minus the energy of the random axis. (1) *The map follows the hand*: the energy on the left side (C3 and its neighbours) minus the right side is larger for the pair with the right hand than for the pair with the left hand. (2) *The map goes to the midline*: the energy on FCz, Cz and CPz is larger with the feet than for the pair of the two hands. (3) *The sign*: a change toward the feet increases the power of the hand area (C3 or C4) relative to Cz, and a change toward the hand decreases it. For (3), we use the counterfactuals with one and three components at the two stops, and we compare them with the random axis. We make the same comparison for the correlation between the power change and the class difference of the trials. For each model, (1) and (2) with the pattern and the filter are one Holm family of 4 tests. The sign and the correlation are two more families of 4 tests. We also compute (1) and (2) on the power difference between the classes in the trials, without a model.

*Test with a simulated source.* In real recordings, the source of the class difference is not known. We therefore simulate it in the trials of BNCI2014_001. We draw two classes at random in each session and hand, so the imagined hand does not separate them. We add an oscillation (8-13 Hz) to each trial, with the pattern of a radial dipole under C3, C4, Cz, Fz or Pz. The pattern comes from the spherical head model of MNE-Python @gramfort2013meg. The class changes only the power of this source, by 3 dB, and the power also changes at random between the trials (standard deviation of 2 dB). Thus we know the place of the source, and the class difference has one source. We also know the *exact counterfactual* $X^*$ of each trial: the same trial with the source power of the other class. A first design had the source in one class only. It was too easy (accuracy of 0.95 for the MDM), and we replaced it before we computed a map. We selected 3 dB with the accuracy only, on other random draws: the accuracy of the MDM is then 0.73, as for the two hands. We fixed the criteria before the computation (`results/sweeps/README.md`, section 28). (1) *Place*: the share of the correctly classified test trials where the map is more similar to the true pattern than to the patterns of the four other sites. We compare the pattern of the strongest component with a random axis, with the filter, and with the same pattern when the class does not change the source (family of 4 tests). (2) *Counterfactual*: the cosine between the direction $S$ and the direction from $C$ to $X^*$, in the whitened coordinates of $C$. We compare the rank-one direction with a random axis, the geodesic and the full gradient (family of 3 tests). We use 10 random draws of the classes and one network seed.

= Results <results>

== Classification accuracy <results-accuracy>

@tab-accuracy gives the within-subject accuracy. On BNCI2014_001, the SPDNet is at least as accurate as the MDM on each of the 9 subjects (@appendix-accuracy). On Lee2019_MI, it is more accurate on each of the 48 subjects, by 18.3 points on average. With 62 and 64 electrodes, the MDM is close to the chance level (50%) for many subjects. We come back to this point in @results-montages.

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

We work within subject because the models do not transfer directly to a new subject. When we train on the other subjects of BNCI2014_001, the accuracy falls to 64.7% (SPDNet) and 57.4% (MDM), and both models often predict one class for most trials. An alignment of the covariances corrects a large part of this loss, also when it uses only past trials. @appendix-alignment gives this study and the limits of the online use. The explanation also depends on the training data. On BNCI2014_001, we compared the rank-one axes of a recentred cross-subject model and of a within-subject model on the same trials. For the SPDNet, the two axes are not more similar than two random axes (median absolute cosine 0.12, against 0.15). For the MDM, the patterns of the two models are similar (median absolute cosine 0.86), but the patterns of two different trials of the same subject and class are almost as similar (0.82).

== Rank-one counterfactuals of the MDM <results-mdm>

@fig-directions compares the five directions on the 3,830 correctly classified trials of BNCI2014_001. The gradient axis flips 97.7% of the trials. Its median flip distance is 0.60 times that of the reference geodesic. Among the four rank-one directions of the figure, it is the best on each of the 9 subjects, for the flip rate and for the distance. Half of its 89 failures come from subject 9.

Both the axis and its sign matter. The dominant axis of the reference geodesic flips only 61.8% of the trials. The same axis with the opposite sign flips 3.3%, and random axes flip 8.6% of the draws. The geodesic itself is not a close counterfactual: it goes to a point (the mean), but a counterfactual only has to reach the boundary.

#figure(
  placement: top,
  scope: "parent",
  image("figures/mdm-directions.pdf", width: 100%),
  caption: [MDM on BNCI2014_001 (9 subjects $times$ 10 splits, 3,830 correctly classified trials). (a) Share of the trials that flip within the budget. (b) Median flip distance divided by the flip distance of the reference geodesic of the same trial (dashed line: the reference geodesic). A failure counts as an infinite distance.],
) <fig-directions>

The gradient axis is optimal only to first order. A descent on the unit sphere tests if a better axis exists near it. Over the 3,830 trials, the optimised axis is only 1.0% shorter in median (@appendix-margin). Thus the gradient axis is close to a local minimum. The global minimum is not known: the problem is not convex, and on one trial of subject 1, another start point gives a shorter axis with the opposite sign. A lower bound does not help. The margin changes by at most 2 per unit of distance, so no counterfactual is shorter than $|m(C)| \/ 2$. But the gradient axis flips at 11 times this bound in median, because the real slope of the margin along it is only 0.18.

== Counterfactuals of the SPDNet <results-spdnet>

The gradient axis flips the SPDNet on 100% of the 6,032 trials. The same axis with the opposite sign never flips. We compare the two models on the same splits, and we count a trial once per network seed. On the 4,894 cases that both models classify correctly, the SPDNet flips at 22.6% of the budget in median, and the MDM at 31.9%. The descent on the sphere gains almost nothing (0.04% in median).

The two models do not always give the same rank-one axis. The strongest SPDNet axis is either close to the MDM axis (absolute cosine near 0.8) or almost orthogonal to it (near 0.03). On 98.5% of the trials, the two strongest axes of the SPDNet gradient have opposite signs: one source gains power and another source loses power. Their eigenvalues have similar absolute values (median ratio 0.90). Usually, one of the two axes matches the MDM axis, and it has the sign of the MDM axis on 99.75% of the trials. But this axis is the strongest one on only 46% of the trials. Which of the two is the strongest depends on the subject and sometimes on the network seed, not on the difference between the two eigenvalues.

Thus one SPDNet axis alone can hide half of the explanation. The plane of the two axes is more stable: the projection of the MDM axis on this plane has a median length of 0.84 (1 means that the axis is in the plane). This is a first reason to show more than one component.

== Combination of the strongest components <results-components>

#figure(
  placement: top,
  image("figures/components.pdf", width: 100%),
  caption: [Flip distance of the $k$ strongest components of the gradient, divided by the flip distance of the full gradient ($k = 22$), on BNCI2014_001. Line: median over the trials. Band: first to third quartile. Crosses: median of the first-order estimate of @eq-estimate, computed from the eigenvalues only. The flip search goes up to 3 times the budget, and all trials flip.],
) <fig-components>

One component almost always flips the decision, but it is not the shortest change. @fig-components shows what each additional component gives. The first components give most of the gain. The factor to the full gradient falls from 1.68 to 1.31 and 1.19 for the MDM with $k = 1$, 2 and 3, and from 1.94 to 1.44 and 1.27 for the SPDNet. With 5 (MDM) and 6 (SPDNet) components, the change is within 10% of the full gradient for the median trial. With 10 components, it is within 2%.

The eigenvalues of the gradient explain this curve. For the SPDNet, the first-order estimate of @eq-estimate and the measured factor agree within 0.3% for 90% of the trials. For the MDM, the median ratio of the measured factor to the estimate is 0.98 to 0.99 for $k = 1$ to 6, with a larger spread between trials. Thus the eigenvalues predict the typical gain of an additional component without a new flip search.

*One trial, component by component.* @fig-trial shows one trial of subject 1 of BNCI2014_001. It is the first test trial of the first split that both models classify correctly (network seed 42), so we did not select it for its result. The subject imagined a movement of the right hand, and the counterfactual changes the decision to the left hand. The matrix of the full change (a) shows that many entries change, but we cannot read a source in it. The components (b) are readable. For the MDM, the first source is frontal and gains power. The second source is on the left motor area (C3) and gains power. The third source loses power. Its filter is on the right motor area (C2 and CP4), but its pattern is diffuse: it is strongest on CP4 and P2, and only 39% of its energy is on the motor area, against 45% for a uniform map. The signs of the second and the third changes agree with the physiology: the imagination of a hand movement decreases the power on the opposite side of the motor cortex @pfurtscheller1999event, so a left-hand trial has more power on the left side and less power on the right side than a right-hand trial. The second source shows this clearly. The third source shows it only partly, because its pattern does not put it on the motor area. The first component alone does not show it. The first and second sources of the SPDNet (c) are similar to the first and third sources of the MDM. The SPDNet does not give the C3 source of the MDM: the filter of its third source is on P2, and the pattern is strongest on CP3 and CP1. The patterns of the third source of the MDM and of the second source of the SPDNet are also strong on the posterior electrodes P2 and POz. On the same data set, de Surrel et al. @desurrel2025interpretability found that the MDM loses accuracy without P2, Pz or POz on the subjects that it classifies well, and they suggest an effect of the visual cue. @results-plausibility tests the effect of the cue on our maps and shows no significant effect. The two results are not directly comparable: they train the classifier again without the electrode, and the filters of our two components are weak on P2. This is one example, not a statistical result.

#figure(
  placement: top,
  scope: "parent",
  image("figures/reference-trial.pdf", width: 100%),
  caption: [One trial of BNCI2014_001 (subject 1, right hand), changed to the left hand. (a) Change of the covariance at the flip of the full gradient of the MDM, $(X - C)_(i j) \/ sqrt(C_(i i) C_(j j))$. The columns have the same order as the rows. (b, c) The three strongest components of each model. Top: normalised pattern (where the source is visible). Bottom: normalised filter (how to extract the source). Colour: energy of the electrode divided by the uniform energy, red if the source gains power and blue if it loses power. Each row has its own scale. Title: number of the component and factor of its power when the three components flip the decision together. Circles: C3 and C4.],
) <fig-trial>

The components do not all push in the same direction. Among the three strongest components, at least one source gains power and at least one source loses power on all trials of the SPDNet, and on 74% of the trials of the MDM. For this reason, we recommend showing the components side by side, each with its sign, instead of adding their maps: a sum hides opposite changes that fall on the same electrodes.

Two controls support the use of the gradient. First, an optimised direction of rank two gains only 1% (MDM) and 0.02% (SPDNet) over the two strongest components of the gradient (@appendix-optimisation). Second, the iterative counterfactual $X^*$ is not a hidden change of low rank. It is almost as long as the change along the full gradient (median ratio 0.99 for the MDM and 1.00 for the SPDNet). The rank-one change is 1.74 (MDM) and 1.94 (SPDNet) times as long as $X^*$. The median effective rank of $X^*$ is 7.1 (MDM) and 8.0 (SPDNet). The effective rank is $exp(-sum_i p_i log p_i)$, where $p_i$ is the share of component $i$ in the squared norm of the whitened coordinates. It is 1 for one component and $n$ for $n$ equal components.

*The order of the components.* Is the component with the largest $|lambda|$ also the most useful one for the decision? For the gradient, it is, to first order: component $j$ adds $lambda_j^2$ to the squared slope of the margin, so the order by $|lambda|$ is also the order by contribution. For the components of $X^*$, the two orders can differ. We compared them on the same trials. The order by first-order contribution to the margin does not reduce the number of components. The median number to come within 10% of the distance of all components is the same with both orders (5 for the MDM and 6 for the SPDNet). The mean number of components (mean over the trials of each subject, then over the subjects) is 5.88 with the order by $|lambda|$ and 5.89 with the order by contribution for the MDM. It is 6.18 with both orders for the SPDNet. This test compares two orders of the same components. It does not search for the best subset of components.

== Minimum margin and margin limit <results-limit>

The counterfactuals above are exactly on the boundary: their final margin is of the order of $10^(-7)$ for the MDM and $10^(-6)$ for the SPDNet. For the SPDNet, this is below the rounding error of the original float32 network, which confirms the target class for only about half of them. A minimum margin $kappa$ corrects this problem. With $kappa = 0.1$, the float32 network confirms the target class of all 6,032 counterfactuals.

A minimum margin costs distance, and the MDM has a ceiling. Before the change, the median margin of the correctly classified trials of the MDM is $-0.136$. With $kappa = 0.05$, the median flip distance increases by 41%. With $kappa = 0.25$, only 36.5% of the trials reach the margin within the budget (@appendix-margin).

#figure(
  placement: top,
  scope: "parent",
  image("figures/margin-ceiling.pdf", width: 100%),
  caption: [MDM on BNCI2014_001. (a) Share of the 3,830 trials whose gradient axis reaches the minimum margin $kappa$, for budgets of 1, 2, 3 and 5 times the distance to the other class mean (points), and for an infinite budget from the limit of @eq-limit (diamonds). (b) Thompson distance between the two class means, one point per split. No rank-one ray of a subject has a margin limit above this value.],
) <fig-ceiling>

A larger budget does not remove this ceiling. @fig-ceiling (a) shows that the gain slows down between 3 and 5 times the budget. The limit of @eq-limit explains why, and the measured margin at $r = 1000$ agrees with it within 0.0045 on all trials. The limit is not a strict bound at a finite distance, but the excess is small: on 10.3% of the trials, the margin of some axis exceeds the Thompson distance, by at most 0.041. With an infinite budget, the gradient axis reaches $kappa = 0.25$ for only 80.5% of the trials. The obstacle is the distance between the class means. For subjects 2 and 5, the two means are too close: no rank-one ray has a margin limit above 0.21 (@fig-ceiling b). A change of higher rank could reach $kappa = 0.25$ for these subjects, but no change of any rank reaches 0.5, because, by the triangle inequality, the margin never exceeds the AIRM distance between the two means (0.33 to 0.43 for these two subjects).

The SPDNet behaves differently. When the power of the source increases ($s = +1$), the largest eigenvalue grows like $e^r$. The LogEig layer turns it into $r$, so the margin grows linearly. When the power decreases ($s = -1$), $X(r)$ tends to the fixed matrix $C - v v^top$, and the ReEig layer keeps the logarithm finite, so the margin tends to a limit. The gradient axis has $s = +1$ on 3,051 of the 6,032 trials. On 99.2% of the trials, the margin grows without a limit along at least one of three directions: the two strongest axes and their combination. We measured the linear growth up to $r = 20$.

== Replication on two other data sets <results-replication>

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
  caption: [Gradient axis on the three data sets with all electrodes. Flip: share of the correctly classified test trials that flip within the budget. Rank-one cost: median flip distance of the gradient axis divided by the flip distance of the full gradient, on the trials where both flip. This excludes the 2.3%, 10.1% and 1.1% of the MDM trials that need more than the budget, so the value for the MDM on Lee2019_MI is probably too low. Energy: mean over subjects of the share of the energy on C3, C4 and their 8 neighbours, for the pattern and the filter of the gradient axis, for the patterns of random axes and for a uniform distribution ($10\/n$).],
) <tab-replication>

@tab-replication gives the results of the gradient axis on the three data sets. The SPDNet result replicates: the gradient axis flips all trials of Cho2017 and all but 5 of the 43,708 trials of Lee2019_MI. For the MDM, the gradient axis flips 98.9% of the trials of Cho2017 but only 89.9% of the trials of Lee2019_MI, where 15 of 48 subjects are below 90%. The flip rate of a subject goes with the accuracy of its MDM (Spearman correlation 0.61, computed after the results).

The rank-one cost of the SPDNet is about 2 on the three data sets. The rank-one cost of the MDM is higher on Lee2019_MI (2.22) and Cho2017 (2.89) than on BNCI2014_001 (1.68). These two data sets also have three times more electrodes. @results-montages tests the effect of the number of electrodes on the same recordings.

== Electrode maps <results-maps>

*What the maps measure.* @eq-maps shows that the electrode-removal map ranks the electrodes by the filter, and the power map ranks them by the pattern. The computed maps agree with the closed form within $2 dot 10^(-6)$ on all rank-one counterfactuals of the three data sets. The difference is important in practice. On BNCI2014_001, the two maps of the same trial rank the electrodes differently (median Spearman correlation over the trials: 0.31 for the MDM and 0.10 for the SPDNet). The pattern is the quantity that reads as a location @haufe2014interpretation. This result holds for one rank-one counterfactual. It does not show that the data-set quantity of de Surrel et al. @desurrel2025interpretability has the same property.

A power map also misses most of the change. On BNCI2014_001, about 90% of the squared Frobenius norm of the normalised change $(X - C)_(i j) \/ sqrt(C_(i i) C_(j j))$ is outside the diagonal, that is, in the covariances between electrodes. The pattern contains this information, because $v v^top$ gives all the entries.

*Where the patterns are.* On BNCI2014_001, the patterns put 0.60 (MDM) and 0.54 (SPDNet) of their energy on the motor area, against 0.49 for random axes and 0.45 for a uniform distribution. With 9 subjects, the difference from random axes is not significant (Holm $p = 0.46$ and 1.00). For the MDM, most of this energy is on the right side (C4 and CP4). The patterns do not show C3 and C4 together: a rank-one pattern contains only one source. The patterns also differ between subjects (median absolute cosine between two subjects: 0.62 for the MDM and 0.38 for the SPDNet).

#figure(
  placement: top,
  scope: "parent",
  image("figures/scalp-maps.pdf", width: 100%),
  caption: [Mean energy of the normalised pattern $tilde(v)$, of the normalised filter $tilde(w)$ and of the patterns of random axes, for the gradient axis, all subjects and both target classes. The energy is divided by the energy of a uniform distribution ($1\/n$), so 1 means "as in a uniform map" and a darker colour means more energy. All maps have the same scale. The maps show the first component only and do not show the sign of the change. Blue circles: C3 and C4.],
) <fig-maps>

On Lee2019_MI, the patterns of both models have more motor energy than random axes (+0.12 and +0.09, Holm $p = 6 dot 10^(-5)$). In the mean map, C4 is the first of the 62 electrodes, and C3 is the second (MDM) or the third (SPDNet). On Cho2017, the difference is smaller and not significant on the motor area (MDM: +0.04, Holm $p = 0.062$; SPDNet: +0.02, Holm $p = 0.30$). On C3 and C4 alone, it is significant for the MDM (+0.015, Holm $p = 0.034$) but not for the SPDNet (+0.007, Holm $p = 0.30$).

*Pattern against filter.* The data do not show that the pattern is more concentrated on the motor area than the filter. In 5 of the 6 (data set, model) cases, the filter has as much or more energy there, and one of these differences is significant (MDM on Lee2019_MI, Holm $p = 0.008$). In the sixth case (SPDNet on Cho2017), the pattern has more (Holm $p = 0.013$), but the filter has its energy on edge electrodes. A concentrated filter does not mean that the source is there: the filter also cancels the activity that several electrodes share.

== Twenty-electrode montages <results-montages>

We repeat the computations on Lee2019_MI and Cho2017 with 20 sensorimotor electrodes and with 20 control electrodes. @fig-montages gives the differences and their interpretation by the rule of @setup.

#figure(
  placement: top,
  scope: "parent",
  image("figures/montage-differences.pdf", width: 100%),
  caption: [Each point is the value with one montage minus the value with another montage, on the same subjects, with an unadjusted Student 95% interval. (a) Accuracy: a positive value means that the first montage is more accurate. (b) Rank-one cost: a negative value means that the rank-one change costs less with the first montage. Filled point: significant difference (Holm-corrected $p < 0.05$). Empty point: not significant, although some unadjusted intervals exclude 0. In parentheses: the interpretation by the rule of @setup.],
) <fig-montages>

*The accuracy of the MDM follows the position of the electrodes.* The sensorimotor montage increases the accuracy of the MDM by 7.7 points on Lee2019_MI (interval from +4.9 to +10.5) and by 3.8 points on Cho2017. The control montage has the same number of electrodes but gives no significant gain over all electrodes. It is less accurate than the sensorimotor montage, by 7.7 and 4.5 points (on Cho2017, Holm $p = 0.044$, near the threshold). For the SPDNet, the sensorimotor montage gives no significant gain, and the control montage decreases the accuracy (−5.5 and −3.2 points).

*The rank-one cost of the MDM follows mostly the number of electrodes.* Here we take the median of each subject and then the mean over subjects, so the values differ slightly from @tab-replication. With the sensorimotor montage, the rank-one cost of the MDM falls from 2.45 to 1.72 (Lee2019_MI) and from 2.94 to 1.82 (Cho2017). The control montage gives 80% and 97% of this decrease. On Lee2019_MI, the result is intermediate: the position also has a small effect. For the SPDNet, the changes are small (at most 0.08). These comparisons have one weak point: the accuracy changes with the montage, so the three montages do not have the same correctly classified trials.

*On C3 and C4, the filter has more energy than the pattern.* With the sensorimotor montage, this holds in all 4 (data set, model) cases. Thus a more accurate MDM does not make the pattern more concentrated than the filter.

== Checks of the explanations <results-plausibility>

#figure(
  placement: top,
  scope: "parent",
  image("figures/plausibility.pdf", width: 100%),
  caption: [Plausibility from the original trial to the boundary and to the typical margin, mean over the subjects. Vertical axis: share of the counterfactuals inside the data of the target class. Horizontal axis: share of the target class among the 10 nearest training trials, minus the same share for the real trials of this class. Dashed lines: the thresholds of @setup. A plausible counterfactual is in the upper right part of a panel.],
) <fig-plausibility>

*The rank-one counterfactuals of the MDM leave the data.* @fig-plausibility shows the two measures. At the boundary, the share inside the data is 0.69 (interval from 0.56 to 0.83) on BNCI2014_001 and 0.70 (from 0.66 to 0.74) on Lee2019_MI, below the threshold of 0.85. On Cho2017 (0.82, from 0.78 to 0.86), the result is not conclusive. At the typical margin, the neighbours are those of the target class on the three data sets, but the share inside the data falls to 0.41, 0.36 and 0.60. Thus a larger margin gives more target neighbours, but it moves the counterfactual out of the data. These values do not include the failed searches. On Lee2019_MI, the search fails for 10% (boundary) and 16% (typical margin) of the trials.

*On Lee2019_MI and Cho2017, the counterfactuals of the SPDNet stay inside the data, but their neighbours change little.* At the boundary, their share inside the data is 0.91 on Lee2019_MI and 0.93 on Cho2017, above the threshold. This is almost the share of the original trials (0.91 and 0.94). The share of target neighbours increases by only 0.02. The decision changes, but the trial keeps almost the same neighbours. On Cho2017, the SPDNet meets the two criteria, but the original trials already have almost the neighbours of the target class. On BNCI2014_001, no criterion is conclusive for the SPDNet.

*Three components stay inside the data more often than one.* This holds in all 12 cases (data set, model and stop; no test), but the gain is below 0.01 for the SPDNet at the boundary on Lee2019_MI and Cho2017. The neighbours are almost the same with one and three components. For the MDM at the boundary, it is 0.80, 0.79 and 0.89 instead of 0.69, 0.70 and 0.82. On BNCI2014_001 and Lee2019_MI, we do not show that a model meets the two criteria, with one or three components and at either stop. The reference geodesic stays inside the data (0.98 to 1.00), but it is of full rank, and it is longer at the boundary.

*The change has the expected direction.* Imagined movement of one hand decreases the power over the motor cortex on the opposite side @pfurtscheller1999event. At the boundary, the rank-one counterfactuals have the expected sign more often than random axes for the MDM (+0.34, +0.25 and +0.13 on BNCI2014_001, Lee2019_MI and Cho2017, Holm $p < 0.015$) and for the SPDNet on Lee2019_MI and Cho2017 (+0.26 and +0.12, Holm $p < 0.005$). For the SPDNet on BNCI2014_001, the difference is not significant (+0.13, Holm $p = 0.83$).

*Two other checks.* On BNCI2014_001, the maps do not have significantly more posterior energy in the window with the visual cue than in the next window (Holm $p >= 0.59$). With 9 subjects, this does not exclude an effect. For the electrode removal, the filter of the three strongest components agrees with the loss of accuracy better than a random axis on Lee2019_MI and Cho2017 (difference of the Spearman correlations: +0.23 and +0.12, Holm $p < 0.001$). The pattern does so on Lee2019_MI only (+0.19). On BNCI2014_001, no agreement is significant.

== Mixed direction <results-mixed>

#figure(
  placement: top,
  scope: "parent",
  image("figures/mixed-directions.pdf", width: 100%),
  caption: [Share of the counterfactuals inside the data of the target class (training trials) for the gradient and for the mixed direction of @eq-mixed, with one and three components, at the boundary and at the typical margin. Mean over the subjects and 95% interval. Dashed line: the threshold of @setup. We selected the mixed direction on BNCI2014_001, so only the two other data sets confirm it.],
) <fig-mixed>

*The mixed direction keeps more counterfactuals inside the data.* @fig-mixed shows the first measure. The gain is confirmed for the two models, with one and three components and at the two stops (Holm $p < 0.003$ for all the differences and the two measures). For the MDM, it is between 0.05 and 0.13. For the SPDNet, it is between 0.01 and 0.03, because the gradient is already inside the data. The neighbours of the SPDNet counterfactuals have the same verdicts as with the gradient. Thus the mixed direction does not correct the small change of the neighbours.

*For the MDM, this is sufficient on Cho2017 only.* With three components, the mixed counterfactuals of the MDM on Cho2017 are inside the data and have the neighbours of the target class, at the boundary (0.96) and at the typical margin (0.91). The gradient with three components does this at the boundary only. On Lee2019_MI, the share is 0.85 at the boundary (not conclusive, interval from 0.80 to 0.89; 0.89 and inside with the test trials) and 0.65 at the typical margin, below the threshold. One component is not sufficient: at the typical margin, its share is 0.41 on Lee2019_MI and 0.70 on Cho2017. These values do not include the failed searches. With one component on Lee2019_MI, the search fails for 9% (boundary) and 12% (typical margin) of the trials.

*The cost is moderate.* The flip distance is 0.95 to 1.18 times the distance of the gradient. The cosine with the gradient decreases by 0.05 to 0.11. A loss of the expected contrast between C3 and C4 is not significant, but the intervals include a loss of up to 0.06. The map of the power change agrees less with the class difference of the subject than the map of the gradient (correlation lower by up to 0.10, no test).

*The sensorimotor montage also helps the MDM.* With 20 electrodes, the share inside the data is significantly larger in all 8 cases (direction, rank and stop) on Lee2019_MI and in 5 of 8 cases on Cho2017. On Lee2019_MI, however, the mixed direction with one component then loses a part of the expected contrast (−0.04, Holm $p < 0.02$). The montages do not have the same correctly classified trials. We did not run the mixed direction with the control montage, so we do not separate the number of electrodes from their position.

== Another task: one hand and the feet <results-pairs>

#figure(
  placement: top,
  scope: "parent",
  image("figures/class-pairs.pdf", width: 100%),
  caption: [One hand against the other hand or against the feet (BNCI2014_001, means of the 9 subjects). First row: power difference between the classes in the trials, without a model. Other rows: energy of the patterns of the three strongest components, without sign. Circles: C3, Cz and C4. Right: one point per subject for the two measures of @setup, with the mean and the 95% interval (for the models, minus the random axis).],
) <fig-pairs>

*The side of the MDM pattern changes with the hand.* @fig-pairs shows the maps. The left-minus-right energy of the MDM pattern is larger for the pair with the right hand than for the pair with the left hand (+0.28, 95% interval from 0.09 to 0.47, Holm $p = 0.034$). This is true for the 9 subjects. With the left hand alone, the pattern is not clearly on the right side (6 of 9 subjects), as in the trials. The trials without a model give +0.29 for the difference. The value of the SPDNet is close, but it is not significant after the correction (+0.25, from 0.07 to 0.43, Holm $p = 0.053$). The trials show the difference and the SPDNet is accurate (0.87 and 0.88 on the two pairs, 0.83 and 0.81 for the MDM). By the reading that we fixed before the computation, this is evidence against the SPDNet pattern as a place on the scalp. It is weak evidence, because the value is near the threshold. The filter gives no significant difference (Holm $p >= 0.08$).

*A move to the midline is not shown.* The gain of the pattern on the midline is +0.02 for the MDM and +0.03 for the SPDNet. The gain of the filter is +0.11 for the two models. No gain is significant, but 9 subjects do not exclude a small gain. We expected a lower power at Cz with the feet. In the trials, the power at Cz is higher with the feet than with a hand (+0.26 and +0.31 dB), and the power at C3 or C4 is still higher (+0.64 and +0.65 dB). Thus the hand areas separate the classes in this frequency band. Imagery of the feet can increase the power of the hand areas @pfurtscheller2006mu. Our epochs have no rest period, so we cannot separate this increase from a decrease with the hand.

*The sign agrees with the trials of the subject.* The counterfactuals of the SPDNet with three components have the expected sign more often than random axes (+0.24, Holm $p = 0.028$). The difference is not significant for the SPDNet with one component (+0.17) and for the MDM (+0.23 and +0.27, Holm $p >= 0.11$). The power change agrees with the class difference of the subject better than a random axis in all cases (Holm $p <= 0.002$). We made one more observation after the results. In 4 of 18 cases (subject and pair), the trials have the contrast opposite to our expectation. With three components, the mean share of counterfactuals with the expected sign is 96% for the MDM (88% for the SPDNet) in the 14 other cases, and 14% (34%) in these 4 cases. Thus they mostly follow the data of the subject and not our expectation. The test trials are a part of the trials that define the two groups.

== A simulated source with a known place <results-simulation>

#figure(
  placement: top,
  scope: "parent",
  image("figures/simulated-sources.pdf", width: 100%),
  caption: [Simulated source in the real trials of BNCI2014_001 (the class changes its power by 3 dB). Left: potential of the source for the five sites (columns), and energy of the pattern of the strongest component for each model, means of the 9 subjects. Circle: the electrode above the source. Right: one point per subject (mean of the five sites), with the mean and the 95% interval.],
) <fig-simulation>

*The pattern shows the place of the source.* @fig-simulation shows the maps. The pattern identifies the site in almost all correctly classified trials for the MDM and in 89% of them for the SPDNet, against 28% for a random axis. The random axis is above 20%, because the source is a part of $C$ and $C$ gives its shape to every pattern. When the same source is present but does not change with the class, the pattern identifies it in 32% and 29% of the trials only. Thus the map shows the class difference and not only a strong source. The filter identifies the site less often than the pattern (91% for the MDM, 67% for the SPDNet). This agrees with the argument of Haufe et al. @haufe2014interpretation for linear models. It is expected in part, because the measure compares each map with the pattern of a source. All 14 differences of the two families and two models are significant (Holm $p < 0.001$).

*One component is closer to the exact counterfactual than the full gradient.* The cosine is 0.98 (MDM) and 0.69 (SPDNet) for the rank-one direction, and 0.86 and 0.42 for the full gradient. The second and third components do not identify the source more often than a random axis. When the class difference has one source, the constraint of rank one thus also removes components that are not correct. This is expected by construction, and it does not show the same for the two hands. The geodesic to the class mean has a cosine of 0.30 only. As a descriptive result, its counterfactual at the boundary is 2.3 (MDM) and 2.2 (SPDNet) times as far from $X^*$ as the original trial, because it also replaces the properties of the trial that do not depend on the class. For the rank-one direction, this ratio is 0.56 and 0.88. At the typical margin, it is 1.13 for the SPDNet, so this margin is too far.

*The cost of rank one depends on the strength of the class difference.* We computed this ratio after the results: the mean distance of the rank-one counterfactuals divided by the one of the full gradient, for each subject, then the mean over the subjects. For the MDM and one simulated source, it is 2.15 when the class does not change the source, 1.07 at 3 dB and 0.97 at 6 dB. It is 1.76 for the two hands. For the SPDNet, these values are 2.17, 1.89, 1.45 and 1.96. A weak difference with one source thus also has a high cost, and the ratio does not tell if the difference between the hands has several sources.

= Discussion and limitations <discussion>

*What the results show.* A well-chosen rank-one change flips both classifiers on most trials, within the distance to the other class mean. We can compute it directly from the gradient, and an optimisation does not improve it much. The price of the readability is the distance: a rank-one change is 1.7 to 2.9 times as long as a change along the full gradient. A combination of the two or three strongest components is a good compromise. On BNCI2014_001, it removes more than half of the additional distance, and we can show it as two or three patterns with their signs. For the SPDNet, it also shows the two opposite changes that one axis hides.

*Limits of the counterfactuals.* The counterfactuals are exactly on the boundary, so a small perturbation can cancel them. A larger margin should correct this, but along the gradient it moves the counterfactuals of the MDM out of the data (@results-plausibility). A readable change, a short change and a plausible trial are thus three different objectives, and we do not show that the rank-one counterfactual reaches the third one on BNCI2014_001 and Lee2019_MI. The mixed direction reduces this problem, and we recommend it with three components when the plausibility is important. It does not solve the problem for the MDM on Lee2019_MI. A part of its gain is expected by construction, because it points to the class mean. On Cho2017, the mixed counterfactuals of the MDM with three components are more central than a typical real trial. For the SPDNet, a small change that flips the decision and keeps the neighbours looks like an adversarial attack. This is an interpretation that we did not test. Our plausibility measures use the AIRM distance, which is also the distance of the MDM, and they favour points near the class mean. The optimisations find local minima, so the shortest rank-one change is not known. The number of components that we find necessary is an upper bound, because an optimised combination could need fewer components. The budget is the distance to an MDM class mean, which has no direct meaning for the SPDNet.

*Limits of the electrode maps.* The mean maps of @fig-maps have no sign and mix the subjects, although the patterns differ between subjects. The energy on a list of electrodes is only one measure of readability. The comparisons with random axes are descriptive on BNCI2014_001 (9 subjects). The maps show the first component only, and @fig-trial is only one trial.

*Limits of the other task.* The test with the feet uses one data set with 9 subjects and has no replication. The three pairs of classes share trials. The models learn from the trials, so a map that agrees with the trials is faithful to the data, but this does not prove the physiological source.

*Limits of the simulation.* The test with the simulated source is favourable. The source is one radial dipole in a spherical head, it does not move, and the five sites are far from each other. The power difference between the classes, without a model, also gives the site in all cases. The maps of the MDM depend mostly on the two class means, so the maps of different trials are not independent. The test shows that the method finds a source of this type. It does not show the place of the real source. It does not remove the evidence of @results-pairs against the pattern of the SPDNet, and it does not settle the comparison between the pattern and the filter on real trials.

*Limits of the montages.* The control montage is one montage, selected by one rule. Its frontal electrodes record eye movements, and its occipital electrodes record the visual alpha rhythm. We do not know which property of the sensorimotor electrodes helps the MDM. The Holm correction applies within each data set and family, not across data sets.

*Next steps.* Four questions are open. Can a counterfactual of low rank stay inside the data for the MDM on all the electrodes of Lee2019_MI? In the example of @fig-trial, one component of the MDM gains power on the left motor area, and another component loses power on the right side with a diffuse pattern. Do most trials and subjects show these two opposite changes? Which minimum margin $kappa$ makes a counterfactual useful for a user? Which explanation is the right one when two models, or two network seeds, give different axes for the same trial?

= Conclusion <conclusion>

A rank-one counterfactual explains one decision of a Riemannian classifier by the power of one virtual source, with a filter, a pattern and a sign. The strongest axis of the margin gradient gives this counterfactual without an optimisation and flips 90% to 100% of the trials on three data sets. It is readable but not minimal, and a combination of two or three components removes more than half of the additional distance on BNCI2014_001. Two closed-form results state the limits of these explanations: the Thompson distance between the class means bounds the limit of the MDM margin along a rank-one change, and a map that removes one electrode at a time shows the filter, not the pattern. The change has the expected direction on the motor area in 5 of 6 cases, but we do not show that it gives a plausible trial of the other class on BNCI2014_001 and Lee2019_MI. A mixed direction, which adds the direction of the target class mean to the gradient, keeps more counterfactuals inside the data at the same rank. This gain is confirmed on two data sets, but it is not sufficient for the MDM on Lee2019_MI. When we replace one hand by the feet, the side of the MDM pattern changes with the hand. A move of the maps to the midline is not shown, and the trials do not show the expected decrease of power there. With one simulated source, the pattern of the strongest component shows the correct place. The rank-one direction is then closer to the exact counterfactual than the full gradient and the geodesic. This supports the use of the pattern as a map when the class difference has one clear source.

#heading(numbering: none)[Acknowledgements]

Florian Yger supervised this project. The baseline reuses the work of two students on the same data: `Counterfactual_SPD` by Océane Mille (preprocessing, MDM, 80/20 split and geodesic reference counterfactual) and `spdnet-adversarial-attacks` by Dimitri Timoz (SPDNet architecture and settings, 3-fold cross-validation, fast gradient and projected gradient descent attacks). The computations used the Arctic cluster of CRIANN.

#heading(numbering: none)[Reproducibility Statement]

The notebooks `01` to `09` give the single-subject results and run on CPU. The scripts of `scripts/sweeps/` run the sweeps on a Slurm cluster. Each task writes one CSV file, and `scripts/sweeps/merge_results.py` merges them into `results/sweeps/` with the code commit of each job. The synthetic tests run without download with `uv run python -m unittest discover -s tests`. The figures of this memo come from the committed tables with `memo/make_figures.py`, and `memo/README.md` gives the commands. All sweeps ran on the CPU nodes of the same cluster, so we did not compare results between machines.

#paper-links(
  code: "https://github.com/AlixANNERAUD/riemannian_eeg_counterfactuals",
  data: [MOABB data sets `BNCI2014_001`, `Lee2019_MI` and `Cho2017` (MOABB 1.7.2)],
)

#bibliography("references.bib", title: [References], style: "ieee")

#counter(heading).update(0)
#set heading(numbering: "A.1", supplement: [Appendix])

#heading(numbering: none, outlined: false)[Appendix]

= Derivations <appendix-derivations>

*Limit of the MDM margin (@eq-limit).* Take $s = +1$. By @eq-rank-one, $M^(-1\/2) X(r) M^(-1\/2) = M^(-1\/2) C M^(-1\/2) + (e^r - 1) y y^top$ with $y = M^(-1\/2) v$. For a large $r$, the largest eigenvalue of this matrix is $e^r norm(y)^2 (1 + o(1))$. By interlacing, the other $n - 1$ eigenvalues stay between two positive constants. The distance is the norm of the logarithms of the eigenvalues, so
$ delta(X(r), M) = r + log(v^top M^(-1) v) + o(1), $
and $v^top M^(-1) v = u^top C^(1\/2) M^(-1) C^(1\/2) u = u^top Q u$. The difference of the two distances cancels $r$ and gives @eq-limit. For $s = -1$, the same argument applies to the inverse matrices, because $delta(X, M) = delta(X^(-1), M^(-1))$ and $X(r)^(-1) = C^(-1) + (e^r - 1) w w^top$.

*Best limit.* For $s = +1$, the limit is $log (v^top M_"current"^(-1) v) \/ (v^top M_"target"^(-1) v)$. The matrix $C^(1\/2)$ is invertible, so $v = C^(1\/2) u$ takes all directions when $u$ changes. The maximum of this generalised Rayleigh quotient is $log lambda_max$, where $lambda_i$ are the eigenvalues of $M_"current"^(-1\/2) M_"target" M_"current"^(-1\/2)$. For $s = -1$, the maximum is $-log lambda_min$. The larger of the two values is the Thompson distance. It does not contain $C$.

*Electrode maps (@eq-maps).* Let $a = e^(s r) - 1$, and let $v_(-c)$ be the pattern without its entry $c$. The removal of electrode $c$ gives $X^((-c)) = C^((-c)) + a v_(-c) v_(-c)^top$. This is again a rank-one change, so only one eigenvalue of the whitened matrix differs from 1, and
$ delta(C^((-c)), X^((-c))) = abs(log(1 + a v_(-c)^top (C^((-c)))^(-1) v_(-c))). $
The Schur complement gives $v_(-c)^top (C^((-c)))^(-1) v_(-c) = v^top C^(-1) v - (C^(-1) v)_c^2 \/ (C^(-1))_(c c)$. With $v^top C^(-1) v = 1$ and $C^(-1) v = w$, we get the first line of @eq-maps. The quantity $v_(-c)^top (C^((-c)))^(-1) v_(-c)$ is also the share of the source power that the best linear combination of the other electrodes explains. Thus $w_c^2 \/ (C^(-1))_(c c)$ is the share that they cannot reconstruct. The distance decreases when $w_c^2 \/ (C^(-1))_(c c)$ increases, for both signs of $a$. Thus the score of electrode $c$ increases with the normalised filter. The second line is the diagonal of @eq-rank-one.

= Accuracy per subject and comparison with the earlier code <appendix-accuracy>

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

The code of the two earlier projects gives the same results when the protocol is the same. The MDM of Océane Mille gives the same 58 test predictions as our MDM on all 90 (subject, split) pairs. The code of Dimitri Timoz as written gives 89.3%, against 79.7% for our SPDNet. The difference comes from the protocol. The same network continues to train from one fold to the next, so it has already seen the test fold, and the code selects the best epoch on the test fold. With a new network for each fold and the last epoch, his code gives 79.3%.

= Optimised axis and minimum margin for the MDM <appendix-margin>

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
  caption: [MDM on BNCI2014_001 (3,830 trials) with a minimum margin $kappa$ and a budget of one distance to the other class mean. Reach: share of the trials whose gradient axis reaches $kappa$ within the budget. Optimised / gradient: median ratio of the flip distance of the optimised axis to the flip distance of the gradient axis, on the trials where both reach $kappa$. Probability: median probability of the target class at the optimised counterfactual (pyRiemann: softmax of the negative squared distances).],
)

The gain of the optimised axis increases with $kappa$ and with the budget: at $kappa = 0.5$ and 5 times the budget, the optimised axis is 22.8% shorter than the gradient axis (1,779 trials). The margin threshold is not a probability threshold. At $kappa = 0.25$, the probability of the target class goes from 0.76 to 0.89 (5% to 95% of the trials), because it depends on the squared distances.

= Optimised directions of rank one and rank two <appendix-optimisation>

The flip distance $r^*(u)$ solves $m(X(r, u)) = 0$, so implicit differentiation gives its gradient, $nabla_u r^* = -(partial_u m) \/ (partial_r m)$. The descent projects this gradient on the tangent space of the sphere, takes a step and normalises the result @absil2008optimization. It accepts a step only if $r^*$ decreases.

A direction of rank two is $S = U "diag"(cos theta, sin theta) U^top$, where $U$ is an $n times 2$ matrix with orthonormal columns and $theta$ sets the ratio and the signs of the two eigenvalues. The descent starts at the two strongest components of $G$, with $theta = "atan2"(lambda_2, lambda_1)$, and takes at most 100 steps.

#figure(
  placement: top,
  image("figures/rank-two.pdf", width: 100%),
  caption: [Flip distance divided by the optimised rank-one flip distance of the same trial, on BNCI2014_001. Box: first to third quartile; thick mark: median; whiskers: 5% and 95% quantiles. Dotted line: ratio 1, the optimised rank one. A failure of the direction counts as an infinite ratio. The optimised rank one fails on 89 trials of the MDM and on no trial of the SPDNet. When only the optimised rank one fails, the ratio counts as 0 (88 trials for the full gradient and 69 for rank two).],
) <fig-rank-two>

@fig-rank-two shows that the gain of rank two comes from the second component of the gradient, not from the optimisation. The optimised rank two flips at 0.787 (MDM) and 0.744 (SPDNet) times the distance of the optimised rank one. The two strongest components of the gradient already give 0.804 and 0.745.

= Cross-subject alignment and online use <appendix-alignment>

*Question.* A model trained on other subjects sees a new subject through a shift of the covariances. An alignment on the mean of the test session corrects this shift, but this mean uses trials recorded after the classified trial. Is the alignment still useful when it uses only past trials?

*Methods.* *Recentring* transforms each covariance as $C |-> M^(-1\/2) C M^(-1\/2)$, where $M$ is the Riemannian mean of the subject. Zanini et al. @zanini2018transfer proposed this transformation with another matrix $M$, estimated from a reference state such as the rest between the trials. TSMNet @kobler2022spd normalises the matrices of each session in a similar way inside the network. *Riemannian Procrustes analysis* @rodrigues2019procrustes adds two steps. In our version, the stretch $C |-> C^p$ sets the dispersion (the mean squared distance to the mean) to 1. The rotation $C |-> R C R^top$ brings the class means of each training subject close to the class means of the test subject. It uses the labels of the first session of the test subject only. The test uses the second session.

The *offline* version uses the mean of the whole second session. The *incremental* version uses only past trials, without labels: it recentres trial $n$ with $M_(n-1)$ and then updates $M_n = M_(n-1) \#_(1\/n) C_n$. A unit test checks that a change of trial $n$ and of the later trials changes no prediction before trial $n$.

#figure(
  placement: top,
  scope: "parent",
  table(
    columns: (1fr, auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, right, right, right, right, right, right),
    toprule,
    table.header(
      table.cell(rowspan: 2)[Training and alignment], table.cell(rowspan: 2)[Classifier],
      table.cell(colspan: 3, align: center)[BNCI2014_001],
      table.cell(colspan: 3, align: center)[Lee2019_MI],
      [None], [Offline], [Incr.], [None], [Offline], [Incr.],
    ),
    midrule,
    table.cell(rowspan: 2)[Cross, recentred], [SPDNet], [66.0], [72.4], [72.8], [71.0], [77.1], [76.4],
    [MDM], [59.8], [71.5], [71.0], [59.7], [66.5], [66.5],
    table.cell(rowspan: 2)[Cross, Procrustes], [SPDNet], [66.0], [77.9], [78.0], [71.0], [65.9], [65.7],
    [MDM], [59.8], [78.2], [78.3], [59.7], [67.3], [67.1],
    table.cell(rowspan: 2)[Within, recentred], [SPDNet], [74.3], [81.6], [81.2], [67.8], [74.4], [74.4],
    [MDM], [73.1], [76.9], [76.2], [60.1], [65.3], [65.0],
    bottomrule,
  ),
  caption: [Balanced accuracy (%) on the second session, mean over subjects (9 for BNCI2014_001, 48 for Lee2019_MI) and 3 seeds. None: no alignment (the same value for the two cross-subject rows). Offline: the mean of the whole second session. Incr. (incremental): the Riemannian mean of the past trials only. Cross: trained on the other subjects. Within: trained on the first session of the same subject.],
) <tab-alignment>

*Most of the gain does not need future trials.* @tab-alignment gives the results. On BNCI2014_001, the incremental recentring gives +6.8 (SPDNet) and +11.2 points (MDM) over no alignment, against +6.4 and +11.7 for the offline version. On Lee2019_MI, the six mean differences between the incremental and the offline versions go from −0.65 to +0.05 points. One of these losses is significant: the recentred cross-subject SPDNet loses 0.65 points (Holm $p = 0.009$).

We then test if the incremental version loses less than 1 point on Lee2019_MI (one-sided non-inferiority test). The test rejects a loss of 1 point or more when the Holm-corrected p-value is below 0.025, which corresponds to a 95% interval. This loss is excluded for 3 of the 6 (model, classifier) pairs: the within-subject SPDNet and the two Procrustes models. For the 3 other pairs, the corrected p-value is 0.032 to 0.035. With 9 subjects, BNCI2014_001 cannot exclude a loss of 2 points.

*The rotation does not replicate.* On BNCI2014_001, the rotation adds 5.2 (SPDNet) and 7.3 points (MDM) to the incremental recentring, but this gain is not significant (Holm $p = 0.62$ and 0.36). On Lee2019_MI, the rotated SPDNet is 10.7 points below the recentred SPDNet. We did not find the cause. The optimiser of the rotation reports "Convergence not reached" in all tasks. With the 20 sensorimotor electrodes, the loss is smaller but remains (7.8 points).

*The better model depends on the data set.* A fair comparison aligns the test session of both models. On BNCI2014_001 with the offline version, the rotated cross-subject SPDNet is 3.7 points below the recentred within-subject SPDNet. For the MDM, the difference is not significant. On Lee2019_MI, the recentred cross-subject SPDNet has a higher mean accuracy than the recentred within-subject SPDNet (77.1% against 74.4% offline). We did not plan a test of this last difference.

*Limits for the online use.* First, the recentring favours balanced predictions. We tested this with the offline version only. When the test subject has 10% to 90% of right-hand trials, the recentred models still predict a right-hand share of 0.47 to 0.53, and the accuracy falls. The balanced accuracy stays better than without alignment. Second, the classes are balanced in our sessions. We did not test long runs of one class, which can occur online. Third, the incremental version is weaker at the start of a session. On trials 1 to 10 of Lee2019_MI, the recentred cross-subject SPDNet classifies 68.9% of the trials correctly, against 74.4% offline.
