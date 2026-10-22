"""Prototype : contrefactuels de rang 1 pour SPDNet, même protocole que le MDM (notebook 05).

Usage (depuis la racine du dépôt, sujet 1 déjà en cache MOABB) :

    python scripts/spdnet_rank1_spike.py --out <dossier de sortie> [--cache covariances.npz]

Étapes : (1) SPDNet comme au notebook 04, puis gelé ; (2) contrôle du gradient
par différences finies ; (3) directions comparées à budget égal (1× et 3×) ;
(4) variante itérative ; (5) un exemple lu sur les électrodes. Chaque chiffre
est imprimé ; les tableaux détaillés sont écrits en CSV dans ``--out``.
Prototype exploratoire : rien ici n'est un protocole validé.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ce dépôt en premier

import numpy as np
import pandas as pd
import torch
from pyriemann.classification import MDM
from sklearn.preprocessing import LabelEncoder

from utilities.classification import (
    build_spdnet, classification_metrics, compute_covariances, predict_spdnet,
    split_by_session, train_spdnet,
)
from utilities.counterfactuals import (
    compare_rank_one_directions, dominant_rank_one, mdm_margin_gradient, pattern_and_filter,
)
from utilities.spdnet_counterfactuals import (
    compare_spdnet_directions, finite_difference_check, freeze_spdnet_float64,
    iterative_rank_one, reeig_headroom, spdnet_logits, spdnet_margin_gradient,
)

SUBJECT_ID, TRAIN_SESSION, TEST_SESSION = 1, '0train', '1test'
SEED, EPOCHS, LEARNING_RATE, BATCH_SIZE = 42, 100, 1e-3, 128
GRID_SIZE, TOLERANCE, N_RANDOM = 65, 1e-6, 20


def load_data(cache: Path | None):
    if cache is not None and cache.exists():
        data = np.load(cache, allow_pickle=True)
        return data['covariances'], data['y'], pd.DataFrame(data['metadata'].item()), list(data['channels'])
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import FilterBankMotorImagery

    paradigm = FilterBankMotorImagery(filters=[(7, 35)], events={'left_hand': 1, 'right_hand': 2})
    epochs, labels, metadata = paradigm.get_data(dataset=BNCI2014_001(), subjects=[SUBJECT_ID], return_epochs=True)
    metadata = metadata.reset_index(drop=True)
    covariances, y = compute_covariances(epochs.get_data()), np.asarray(labels)
    if cache is not None:
        np.savez(cache, covariances=covariances, y=y, channels=np.array(epochs.ch_names),
                 metadata=np.array(metadata[['subject', 'session']].to_dict('list'), dtype=object))
    return covariances, y, metadata, list(epochs.ch_names)


def summarise(table: pd.DataFrame, names, title: str) -> None:
    """Taux de succès par classe de départ, et distance médiane / budget (échec = infini)."""
    print(f'\n=== {title} ({len(table)} essais) ===')
    rows = []
    for name in names:
        if name == 'random':
            success, ratio = table['random_success_fraction'], table['random_median_distance'] / table['budget']
        else:
            success, ratio = table[f'{name}_success'].astype(float), table[f'{name}_distance'] / table['budget']
        row = {'direction': name}
        for label, group in table.groupby('initial_label'):
            row[f'succès depuis {label} (%)'] = round(100 * success[group.index].mean(), 1)
        row['succès total (%)'] = round(100 * success.mean(), 1)
        row['médiane dist./budget (échec=inf)'] = round(ratio.fillna(np.inf).median(), 3)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    covariances, y, metadata, channels = load_data(args.cache)
    train_idx, test_idx = split_by_session(metadata, y, SUBJECT_ID, TRAIN_SESSION, TEST_SESSION)
    X_train, X_test, y_train, y_test = covariances[train_idx], covariances[test_idx], y[train_idx], y[test_idx]

    # 1. SPDNet exactement comme au notebook 04, puis gelé (copie float64).
    encoder = LabelEncoder().fit(y_train)
    spdnet = build_spdnet(input_dim=X_train.shape[1], n_outputs=2, seed=SEED)
    spdnet, _, seconds = train_spdnet(spdnet, X_train, encoder.transform(y_train), epochs=EPOCHS,
                                      learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE, seed=SEED, device='cpu')
    pred32 = predict_spdnet(spdnet, X_test, device='cpu')
    metrics = classification_metrics(encoder.transform(y_test), pred32)
    print(f"[1] SPDNet float32 : accuracy {metrics['accuracy']:.3f} ({seconds:.1f} s)\n{metrics['confusion_matrix']}")
    model = freeze_spdnet_float64(spdnet)
    pred64 = spdnet_logits(model, X_test).argmax(axis=1)
    print(f'    Copie float64 (seuil ReEig float32 conservé) : mêmes prédictions sur {np.sum(pred64 == pred32)} / {len(X_test)}')
    headroom = np.array([reeig_headroom(model, C) for C in X_test])
    print(f'    Plus petite valeur propre entrant dans ReEig / seuil : couche 1 min {headroom[:, 0].min():.3g}, '
          f'couche 2 min {headroom[:, 1].min():.3g} ; essais avec un ratio < 1 (coude actif) : '
          f'{np.sum(headroom.min(axis=1) < 1)} / {len(X_test)}')

    # 2. Gradient : contrôle par différences finies sur quelques essais bien classés.
    y_int = encoder.transform(y_test)
    correct = np.flatnonzero(pred64 == y_int)
    rng = np.random.default_rng(0)
    print('\n[2] Pente le long d\'une direction : gradient (autograd) vs différences finies (float64)')
    for index in correct[:5]:
        C, target = X_test[index], 1 - int(pred64[index])
        G = spdnet_margin_gradient(model, C, target)
        H = rng.standard_normal(G.shape)
        for label, direction in (('gradient', G), ('hasard', H + H.T)):
            predicted, measured = finite_difference_check(model, C, target, direction)
            errors = ', '.join(f'h={h:g}: {abs(m - predicted) / abs(predicted):.1e}' for h, m in measured.items())
            print(f'    essai {index:3d} {label:8s} pente {predicted:+.4f} ; écart relatif {errors}')
        # Gradient calculé avec le réseau float32 : à quel point diffère-t-il ?
        G32 = spdnet_margin_gradient(spdnet.cpu().eval(), C, target)
        cosine = np.sum(G * G32) / np.linalg.norm(G) / np.linalg.norm(G32)
        u64 = dominant_rank_one(G)[1]; u32 = dominant_rank_one(G32)[1]
        print(f'    essai {index:3d} float32 vs float64 : cos(gradients) {cosine:.6f}, |cos(axes rang 1)| {abs(u64 @ u32):.6f}')

    # 3. Directions comparées à budget égal (centres MDM appris sur 0train).
    mdm = MDM(metric='riemann').fit(X_train, y_train)
    centres = {int(c): mdm.covmeans_[list(mdm.classes_).index(encoder.classes_[c])] for c in (0, 1)}
    names = ['reference', 'gradient', 'gradient_rank1', 'gradient_rank1_flipped', 'random']
    tables = {}
    for factor in (1, 3):
        start = time.perf_counter()
        table = pd.DataFrame(compare_spdnet_directions(
            model, X_test, y_int, centres, budget_factor=factor, n_random=N_RANDOM, seed=0,
            grid_size=factor * GRID_SIZE, tolerance=TOLERANCE))
        table['initial_label'] = encoder.inverse_transform(table['initial_class'])
        print(f"\n[3] Budget {factor}× : {time.perf_counter() - start:.0f} s, statuts {table['status'].value_counts().to_dict()}")
        if (table['status'] != 'ok').any():
            print(table.loc[table['status'] != 'ok', ['trial_index', 'error']].to_string())
        table = table[table['status'] == 'ok'].reset_index(drop=True)
        summarise(table, names, f'SPDNet, budget {factor}× distance au centre MDM opposé')
        common = table['gradient_rank1_success'].astype(bool) & table['random_median_distance'].notna() & table['reference_success'].astype(bool)
        print(f'    Essais communs (gradient_rank1, reference et >=1 tirage aléatoire basculent) : {common.sum()} ; '
              'médiane dist./budget : ' + ', '.join(
                  f"{n} {(table.loc[common, c] / table.loc[common, 'budget']).median():.3f}"
                  for n, c in (('gradient_rank1', 'gradient_rank1_distance'), ('random', 'random_median_distance'),
                               ('reference', 'reference_distance'), ('gradient', 'gradient_distance'))))
        both = table['gradient_rank1_success'].astype(bool) & table['reference_success'].astype(bool)
        print(f"    gradient_rank1 / reference (essais où les deux basculent, {both.sum()}) : médiane "
              f"{(table.loc[both, 'gradient_rank1_distance'] / table.loc[both, 'reference_distance']).median():.3f}")
        print(f"    Au moins 1 tirage aléatoire sur {N_RANDOM} bascule : {(table['random_success_fraction'] > 0).sum()} / {len(table)}")
        if factor == 1:
            print(f"    Part de longueur du gradient portée par son axe le plus fort : médiane {table['gradient_rank1_share'].median():.2f} ; "
                  f"écart relatif entre les 2 plus fortes intensités : médiane {table['spectral_gap'].median():.2f}, "
                  f"< 0,05 pour {(table['spectral_gap'] < 0.05).sum()} essais")
            print(f"    Marge de départ (logits) : médiane {table['initial_margin'].median():.2f} ; "
                  f"budget : médiane {table['budget'].median():.2f}")
        table.to_csv(args.out / f'spdnet_directions_budget{factor}x.csv', index=False)
        tables[factor] = table

    # Même calcul pour le MDM, avec dist./budget (le notebook 05 donne dist./référence).
    start = time.perf_counter()
    mdm_table = pd.DataFrame(compare_rank_one_directions(mdm, X_test, y_test, n_random=N_RANDOM, seed=0,
                                                         grid_size=GRID_SIZE, tolerance=TOLERANCE))
    mdm_table['initial_label'] = mdm_table['initial_class']
    print(f'\n[3b] MDM, même protocole ({time.perf_counter() - start:.0f} s)')
    summarise(mdm_table, ['reference', 'gradient', 'gradient_rank1', 'random'], 'MDM, budget 1×')
    mdm_table.to_csv(args.out / 'mdm_directions_budget1x.csv', index=False)

    # 4. Variante itérative (pas de rang 1, gradient recalculé), sur les essais bien classés.
    start = time.perf_counter()
    rows = []
    one_shot = tables[3].set_index('trial_index')
    for index in one_shot.index:
        budget = one_shot.loc[index, 'budget'] / 3
        result = iterative_rank_one(model, X_test[index], int(one_shot.loc[index, 'target_class']),
                                    step=budget / (GRID_SIZE - 1), max_steps=3 * (GRID_SIZE - 1))
        rows.append({'trial_index': index, 'budget': budget, **{k: v for k, v in result.items() if k != 'covariance'}})
    iterative = pd.DataFrame(rows).set_index('trial_index')
    iterative.to_csv(args.out / 'spdnet_iterative.csv')
    print(f'\n[4] Itératif (pas = budget/64, au plus 3× budget de chemin) : {time.perf_counter() - start:.0f} s')
    ok = iterative['success'].astype(bool)
    print(f"    Succès {ok.sum()} / {len(iterative)} ; dans 1× budget (distance au départ) : {(iterative['distance'] <= iterative['budget']).sum()}")
    print(f"    Distance/budget médiane (échec=inf) : itératif {(iterative['distance'] / iterative['budget']).fillna(np.inf).median():.3f}, "
          f"rayon gradient_rank1 (3×) {(one_shot['gradient_rank1_distance'] / one_shot['budget'] * 3).fillna(np.inf).median():.3f}")
    paired = ok & one_shot['gradient_rank1_success'].astype(bool)
    ratio = iterative.loc[paired, 'distance'] / one_shot.loc[paired, 'gradient_rank1_distance']
    print(f'    Itératif / rayon gradient_rank1 (essais où les deux basculent, {paired.sum()}) : médiane {ratio.median():.3f}, '
          f'itératif plus proche dans {(ratio < 1).sum()} cas')
    print(f"    Changement total itératif : rang effectif médian {iterative.loc[ok, 'effective_rank'].median():.0f}, "
          f"part de longueur de l'axe le plus fort médiane {iterative.loc[ok, 'dominant_share'].median():.2f}, "
          f"nombre de pas médian {iterative.loc[ok, 'steps'].median():.0f}")

    # 5. Un exemple : premier essai bien classé par SPDNet ET par le MDM.
    mdm_pred = mdm.predict(X_test)
    index = int(next(i for i in correct if mdm_pred[i] == y_test[i]))
    C, target = X_test[index], 1 - int(pred64[index])
    row = tables[1].set_index('trial_index').loc[index]
    print(f'\n[5] Essai {index} : {y_test[index]} → cible {encoder.classes_[target]} ; '
          f"rayon gradient_rank1 SPDNet : {'bascule à ' + format(row['gradient_rank1_distance'], '.3f') if row['gradient_rank1_success'] else 'échec'} "
          f"(budget {row['budget']:.3f})")
    eig_s, u_s, _ = dominant_rank_one(spdnet_margin_gradient(model, C, target))
    eig_m, u_m, _ = dominant_rank_one(mdm_margin_gradient(mdm, C, encoder.classes_[target]))
    for label, eigenvalue, u in (('SPDNet', eig_s, u_s), ('MDM', eig_m, u_m)):
        v, w = pattern_and_filter(C, u)
        for kind, vec in (('motif v', v), ('filtre w', w)):
            profile = vec**2 / np.sum(vec**2)
            top = np.argsort(profile)[::-1][:4]
            print(f"    {label:6s} ({'augmente' if eigenvalue > 0 else 'diminue'}) {kind:8s} : "
                  + ', '.join(f'{channels[i]} {profile[i]:.0%}' for i in top))
    print(f'    |cos| entre les axes rang 1 SPDNet et MDM (coordonnées blanchies) : {abs(u_s @ u_m):.2f}')
    cosines = [abs(dominant_rank_one(spdnet_margin_gradient(model, X_test[i], 1 - int(pred64[i])))[1]
                   @ dominant_rank_one(mdm_margin_gradient(mdm, X_test[i], encoder.classes_[1 - int(pred64[i])]))[1])
               for i in correct if mdm_pred[i] == y_test[i]]
    print(f'    Même |cos| sur les {len(cosines)} essais bien classés par les deux : médiane {np.median(cosines):.2f}')


if __name__ == '__main__':
    main()
