"""R5-diag1: what does a new class learn from 5 shots (representation), at the round-4 defaults?

Repeats bench.py's 5-shot part (tasks 1-4, then 5 labelled shots each of classes 8, 9 + one sleep; same RNG draws
as bench, so FEW5 / FEW5_old_drop must match the bench JSON), then looks at the new classes' representation:
  * units recruited by the 8/9 shots (on any glimpse) and how often they win on test 8/9 images (recall code, no excitability bias),
  * where the fast readout row A[c] of a new class puts its weight (on its own units vs old classes' units),
  * learning code vs recall code of each shot: the readout binds the label to the code seen while learning
    (with the excitability bias that favours newborn units); recall uses the code without it. Overlap of winners.
  * where wrong test 8/9 images go,
  * what-ifs (diagnostic only, not mechanisms): (a) rebind A[8], A[9] to the mean recall code of the shots,
    (b) the same over the shots plus 4 shifted glimpses each, (c) shots learned with no excitability bias.
Writes results/fewrep_<tag>_<data>_<seed>_val.json.

    python tools/fewrep.py --data mnist --seed 0 --tag defaults
"""
import argparse, copy, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from data import load, TASKS
from bench import make_model, run_stream, acc_on
from fewdiag import parse_set


def winners(H):
    return [set(np.nonzero(h)[0]) for h in H]


def score(m, Xev, yev, old, new, all_cls, base_old):
    return dict(FEW5=acc_on(m, Xev, yev, new, all_cls), old_drop=base_old - acc_on(m, Xev, yev, old, all_cls))


def rebind(m, X, y, new):
    M = copy.deepcopy(m)
    H, _ = M.encode(X)
    for c in new:
        M.A[c] = H[y == c].mean(0)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='mnist'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='defaults'); ap.add_argument('--set', nargs='*', default=[])
    ap.add_argument('--cap', type=int, default=None, help='images per class (smoke test only)')
    ap.add_argument('--dump', action='store_true', help='also save model probs + V1 codes for offline readout what-ifs')
    a = ap.parse_args()
    ov = parse_set(a.set)
    Xtr, ytr, Xev, yev = load(a.data, 'val')
    np.random.seed(a.seed)
    all_cls, old, new = list(range(10)), list(range(8)), [8, 9]
    base = make_model('sparc', a.seed, ov, dim=Xtr.shape[1])
    run_stream(base, Xtr, ytr, Xev, yev, a.cap, tasks=TASKS[:4], log=False)
    base_old = acc_on(base, Xev, yev, old, old)
    rng = np.random.RandomState(a.seed + 100)
    pool8, pool9 = np.where(ytr == 8)[0], np.where(ytr == 9)[0]
    for k in (1, 5):                                   # same draw order as bench.py (k=1 first)
        i8, i9 = rng.choice(pool8, k, replace=False), rng.choice(pool9, k, replace=False)
    shots = np.stack([i8, i9], 1).ravel()
    m = copy.deepcopy(base)
    learn_codes, born_c = [], np.full(m.N, -1)
    for i in shots:
        u0 = m.used
        m.learn(Xtr[i:i + 1], ytr[i:i + 1])
        born_c[u0:m.used] = ytr[i]                     # units recruited by this shot (on any of its glimpses)
        x = m._pre(Xtr[i:i + 1]); av = x @ m.W[:m.used].T
        learn_codes.append((m._code(av)[0], m._code(av, recall=True)[0]))   # code with / without the bias
    used_after_shots = int(m.used)
    bi = np.where(born_c[:m.used] >= 0)[0]
    Wb, cb = m.W[bi].copy(), born_c[bi]
    m.end_task()
    # sleep may merge (and so reorder) units; shot units are fresh, so merge_protect keeps their weights exactly
    born_c = np.full(m.N, -1)
    for w, c in zip(Wb, cb):
        hit = np.where(np.all(m.W[:m.used] == w, 1))[0]
        if len(hit):
            born_c[hit[0]] = c
    lost = int(len(bi) - (born_c >= 0).sum())
    res = dict(data=a.data, seed=a.seed, split='val', tag=a.tag, overrides=ov, base_old_acc=base_old,
               used_before=int(base.used), used_after_shots=used_after_shots, used_after_sleep=int(m.used))
    res['shot_units_not_found_after_sleep'] = lost
    res.update(score(m, Xev, yev, old, new, all_cls, base_old))
    # learning vs recall code of each shot (just after it was learned)
    jac = [len(set(np.nonzero(l)[0]) & set(np.nonzero(r)[0])) / max(1, len(set(np.nonzero(l)[0]) | set(np.nonzero(r)[0])))
           for l, r in learn_codes]
    res['shot_code_jaccard_learn_vs_recall'] = float(np.mean(jac))
    born = {c: np.where(born_c[:m.used] == c)[0] for c in new}
    uc = np.where(m.A[:, :m.used].max(0) > 0, m.A[:, :m.used].argmax(0), -1)
    per = {}
    for c in new:
        mc = yev == c
        H, av = m.encode(Xev[mc])
        Hw = H[:, :m.used] > 0
        own = np.isin(np.arange(m.used), born[c])
        Ac = np.maximum(m.A[c, :m.used], 0)
        p = m.predict(Xev[mc], all_cls)
        wrong = p[p != c]
        best_own = av[:, own].max(1) if own.any() else np.full(len(av), np.nan)
        best_old = av[:, uc < 8].max(1)
        per[str(c)] = dict(
            n_born=int(own.sum()), n_readout_label=int((uc == c).sum()),
            test_winner_share_born=float(Hw[:, own].sum(1).mean() / m.k),
            test_frac_any_born_winner=float(Hw[:, own].any(1).mean()),
            test_winner_share_old_label=float(Hw[:, uc < 8].sum(1).mean() / m.k),
            test_best_act_born=float(np.nanmean(best_own)), test_best_act_old=float(best_old.mean()),
            A_mass_on_born=float(Ac[own].sum() / (Ac.sum() + 1e-8)),
            acc=float((p == c).mean()),
            wrong_to={str(int(k)): int(v) for k, v in zip(*np.unique(wrong, return_counts=True))})
    res['per_class'] = per
    # what-ifs
    wi = {}
    wi['rebind_recall_code'] = score(rebind(m, Xtr[shots], ytr[shots], new), Xev, yev, old, new, all_cls, base_old)
    rs = np.random.RandomState(a.seed + 7)
    m.rng, keep = rs, m.rng
    Xg = np.concatenate([Xtr[shots]] + [np.concatenate([m._shift(Xtr[i:i + 1]) for i in shots]) for _ in range(4)])
    m.rng = keep
    yg = np.tile(ytr[shots], 5)
    wi['rebind_recall_code_5views'] = score(rebind(m, Xg, yg, new), Xev, yev, old, new, all_cls, base_old)
    M = copy.deepcopy(base); g0 = M.ie_gamma; M.ie_gamma = 0.0
    for i in shots:
        M.learn(Xtr[i:i + 1], ytr[i:i + 1])
    M.ie_gamma = g0; M.end_task()
    wi['shots_without_bias'] = score(M, Xev, yev, old, new, all_cls, base_old)
    # (d) one prototype unit per new class = mean of its shots' input codes (what a unit refined by all 5 shots
    #     would hold), readout rebound to the shots' recall codes; its best match on test images of its class
    for views, yv, key in ((Xtr[shots], ytr[shots], 'proto_unit'), (Xg, yg, 'proto_unit_5views')):
        M = copy.deepcopy(m); P = M._pre(views); pj = {}
        for c in new:
            j = M.used; M.W[j] = P[yv == c].mean(0); M.W[j] /= np.linalg.norm(M.W[j]) + 1e-8
            M.n[j] = int((yv == c).sum()); M.r[j] = M.r_eff[j] = M.k / M.used; M.used += 1; pj[c] = j
        Mr = rebind(M, Xtr[shots], ytr[shots], new)
        wi[key] = score(Mr, Xev, yev, old, new, all_cls, base_old)
        for c in new:
            av = M._pre(Xev[yev == c]) @ M.W[:M.used].T
            H = M._code(av, recall=True)
            wi[key][f'act_{c}'] = float(av[:, pj[c]].mean())
            wi[key][f'wins_{c}'] = float((H[:, pj[c]] > 0).mean())
    # (e) ceilings (diagnostic): is the 5-shot gap representation or sample size?
    #   rebind_full: A[8], A[9] = mean recall code of ALL training 8 / 9 images (IT frozen as after the shots)
    pool = np.concatenate([pool8, pool9])
    wi['rebind_all_train'] = score(rebind(m, Xtr[pool], ytr[pool], new), Xev, yev, old, new, all_cls, base_old)
    #   nearest class mean on the V1 code (input to IT): old classes from all their training images, new from
    #   5 shots or from all their training images; acc on new test classes (all 10 allowed) and on old classes
    F = m._pre(Xtr); Fe = m._pre(Xev)
    mu = np.stack([F[ytr == c].mean(0) for c in all_cls])
    for nm, src in (('v1_ncm_5shot', 'shots'), ('v1_ncm_all', 'all')):
        Mu = mu.copy()
        if src == 'shots':
            for c in new:
                Mu[c] = F[shots][ytr[shots] == c].mean(0)
        Mu /= np.linalg.norm(Mu, axis=1, keepdims=True)
        pr = (Fe @ Mu.T).argmax(1)
        pr_old = (Fe @ Mu[old].T).argmax(1)
        mo, mn = np.isin(yev, old), np.isin(yev, new)
        wi[nm] = dict(FEW5=float((pr[mn] == yev[mn]).mean()),
                      old_drop=float((pr_old[mo] == yev[mo]).mean() - (pr[mo] == yev[mo]).mean()),
                      old_acc=float((pr[mo] == yev[mo]).mean()))
    res['whatif'] = wi
    if a.dump:
        np.savez_compressed(os.path.join(ROOT, 'results', f'fewrep_{a.tag}_{a.data}_{a.seed}_val_dump.npz'),
                            p_after=m.class_probs(Xev, all_cls), p_base_old=base.class_probs(Xev, old), yev=yev,
                            Fe=Fe.astype(np.float16), mu_all=mu, F_shots=F[shots], y_shots=ytr[shots],
                            hip_cnt=np.bincount(m.h_lab[:m.h_n], minlength=m.C), nc=m.nc)
    out = os.path.join(ROOT, 'results', f'fewrep_{a.tag}_{a.data}_{a.seed}_val' + (f'_cap{a.cap}' if a.cap else '') + '.json')
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1)); print('wrote', out)


if __name__ == '__main__':
    main()
