"""SPARC: Sparse, Predictive, Adaptive-Resonance network with Consolidation.

All plasticity is local (pre activity, post activity, broadcast scalar modulators).
No autograd, no backprop through layers. Batch 1, single pass. No raw-input storage.

Brain mapping (see docs/design-v1.md / ARCHITECTURE.md):
  V1        experience-dependent simple-cell dictionary, critical period via 1/usage learning rate
  IT        adaptive-resonance prototypes: refine on match, recruit on mismatch (ACh/NE-gated vigilance)
  fast      fly mushroom-body style readout: only the labelled class's synapses from active units change
  hippo     bounded store of sparse IT codes (index + values + label), write probability rises with surprise
  sleep     interleaved, class-balanced replay trains a slow cortical readout (complementary learning
            systems); structural consolidation merges redundant prototypes (sleep pressure = full budget)
"""
import numpy as np
from v1 import V1
from v2 import V2


def _unit(x, axis=-1):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


def _softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class SPARC:
    name = 'sparc'
    batch_size = 1

    def __init__(self, seed=0,
                 # IT layer
                 n_it=3000, k_it=15, rho=0.80, center=True, refine=True, adapt_z=1.0, adapt_tau=500,
                 # V1
                 v1='learned', v1_K=64, v1_k=3, v1_grid=4, v1_eta_min=0.002, v1_cp=12000,
                 hemi=False, hemi_grid=2, hemi_w=1.0,
                 rethink=0.1, conflict=0.5,
                 v2=False, v2_K=128, v2_k=5, v2_grid=4, v2_cp=20000, v2_concat=False,
                 it_lvq=0.0, glimpses=3, glimpse_shift=2, trace_w=0.5, retrieval_reopen=False,
                 epi=0.0, epi_beta=20.0, epi_gate=0.0, epi_margin=None, epi_temp=0.01,
                 engram_tag=False, syn_meta=False, refine_gate=True, gate_glimpses=False,
                 # structural consolidation
                 merge_frac=0.25, merge_at_task_end=True,
                 # hippocampus + sleep (hip_M=0 disables)
                 hip_M=1000, hip_gain=1.0, sleep_epochs=3, sleep_eta=0.5, downscale=0.0,
                 mix='conf', beta=20.0, n_cls=10, match_track=True,
                 correct=True, err_theta=0.5, reopen=0.2, ltd=1.0, sleep_clean=True, clean_theta=0.9,
                 lab_tau=50.0, arbitrate=True, unc_tau=200.0,
                 ie_gamma=0.05, ie_tau=2000.0, cls_gate=50.0, ie_sleep='down', ie_rec=1.0, ie_recall=False, mt_reset=False, hip_err=False, rep_recent=None, merge_protect='used', integrate=None, int_n=10, int_cls=None, v1p=0.0, v1p_beta=50.0, v1p_n=None, early_ltp=False, e_tau=1000.0, tag_z=None,
                 kc_n=0, kc_fan=10, kc_k=200, kc_beta=20.0):
        self.rng = np.random.RandomState(seed)
        self.N, self.k, self.rho, self.C = n_it, k_it, rho, n_cls
        self.center, self.refine, self.adapt_z, self.adapt_tau = center, refine, adapt_z, adapt_tau
        self.merge_frac, self.merge_at_task_end = merge_frac, merge_at_task_end
        self._v1cfg = dict(v1=v1, v1_K=v1_K, v1_k=v1_k, v1_grid=v1_grid, v1_eta_min=v1_eta_min,
                           hemi=hemi, hemi_grid=hemi_grid)
        self.v1_cp = v1_cp   # critical period: V1 plasticity closes after v1_cp images (0 = never closes)
        self.hemi_w = hemi_w
        # rethink loop: ACC-like conflict detection -> PFC-like top-down gain on discriminative IT units
        # -> second look (one extra pass at most)
        self.rethink, self.conflict = rethink, conflict
        self.n_rethink = 0
        self.kc_fan = kc_fan
        self._v2cfg = dict(v2=v2, K=v2_K, k=v2_k, grid=v2_grid, concat=v2_concat)
        self.v2_cp = v2_cp   # V2 critical period closes later than V1's (hierarchical maturation)
        # error-driven IT tuning (category learning reshapes IT selectivity; dopamine-gated LTP/LTD):
        # on a wrong prediction, active units voting for a wrong class move away from the input
        self.it_lvq = it_lvq
        # eye movements: each image is seen as a few shifted glimpses in a row (saccade-like); a trace rule
        # (Foldiak 1991) pulls the previous glimpse's winners toward the current view -> shift invariance
        self.glimpses, self.glimpse_shift, self.trace_w = glimpses, glimpse_shift, trace_w
        # retrieval-triggered reconsolidation: a reminder of class c makes c's own memory labile,
        # even when the competing (wrongly predicted) memory is not (research/15)
        self.retrieval_reopen = retrieval_reopen
        # episodic recall at inference: the IT code cues the stored hippocampal traces (CA3 pattern
        # completion); the best-matching episode of each class gives a third vote (research/16)
        self.epi, self.epi_beta = epi, epi_beta
        self.epi_gate = epi_gate   # >0: recall only for classes with < epi_gate traces (not yet consolidated)
        # recall vs familiarity: the episodic vote counts only when the best recent-episode match comes
        # within epi_margin of the best match among consolidated memories (soft, temperature epi_temp)
        self.epi_margin, self.epi_temp = epi_margin, epi_temp
        self._trace = None
        self.n_lvq = 0
        self.D = None        # input geometry is taken from the first sample (28x28 grey or 32x32 colour)
        # IT prototype layer (adaptive resonance)
        self.n = np.zeros(self.N)            # usage counts (metaplasticity)
        # intrinsic excitability: newborn units start hyperexcitable; homeostasis pulls each unit's
        # recent win rate r_i toward the population target k/used (Turrigiano-style intrinsic plasticity)
        self.ie_gamma, self.ie_tau = ie_gamma, ie_tau
        # mushroom-body pathway: fixed random sparse wiring V1 -> Kenyon cells (innate), k-WTA,
        # fly-style readout (only the labelled class's synapses from active KCs change)
        self.kc_n, self.kc_k, self.kc_beta = kc_n, kc_k, kc_beta
        if kc_n:
            self.B = np.zeros((self.C, kc_n), np.float32)
        self.cls_gate = cls_gate   # CLS: slow readout trusted per class only as far as it is consolidated
        self.r = np.zeros(self.N)
        # ie_sleep: homeostatic excitability changes are applied only during sleep (synaptic homeostasis is
        # slow and largely sleep-dependent: Turrigiano; Tononi & Cirelli); newborn units are hyperexcitable at once
        self.ie_sleep = ie_sleep
        self.r_eff = np.zeros(self.N)
        self.ie_rec = ie_rec      # SHY sleep: fraction of the down-regulation kept per night (<1: slow recovery over nights)
        # ie_recall=False: intrinsic excitability biases memory *allocation* (which units win and change while
        # learning; Han et al. 2007, Yiu et al. 2014, Josselyn & Tonegawa 2020 [known]; research/24), while recall
        # is driven by the cue's match to stored synapses, so the bias is left out of encoding for prediction
        self.ie_recall = ie_recall
        # round-4 package (R4-11 / R4-12, adopted 2026-11-28): ie_sleep='down' + merge_protect='used' + ie_recall=False are the defaults;
        # pass ie_sleep=False merge_protect=None ie_recall=True for the round-3 model
        # mt_reset: a label that contradicts the prediction (or names a new class) is an outcome error, signalled by
        # noradrenaline as unexpected uncertainty -> network reset (Yu & Dayan 2005; Bouret & Sara 2005 [known];
        # research/01). It recruits even on the labelled fixated view, where glimpse continuity otherwise suppresses
        # (sensory) novelty; with eye movements on, match tracking could not recruit at all before this flag
        self.mt_reset = mt_reset
        self.blab = np.full(self.N, -1)      # birth label of each unit (engram tag; diagnostic unless engram_tag)
        # engram tag: consolidation merges units only within the memory they were formed for, so a fading
        # memory's units are never absorbed by a look-alike class (silent engram kept for reactivation)
        self.engram_tag = engram_tag
        # label-gated refinement: with a teaching signal, only winners of that class (or of no class yet)
        # move toward the input; look-alike units of other classes are not pulled (task-relevant gating
        # of IT plasticity, Sigala & Logothetis 2002). Unlabelled inputs refine all winners as before.
        self.refine_gate = refine_gate
        self.gate_glimpses = gate_glimpses   # also gate unlabelled glimpses + trace (R3-3b: hurt; off)
        self.used = 0                        # units recruited so far (budget = N)
        self.s_mu, self.s_var = 0.2, 0.01    # running surprise statistics (neuromodulator baseline)
        # fast readout: per-class running mean of sparse codes (only row c changes)
        self.A = np.zeros((self.C, self.N), np.float32)
        # per-synapse metaplasticity: each readout synapse counts the class-c examples seen since its
        # unit was born; young synapses learn fast, well-confirmed ones stay stable (research/15)
        self.syn_meta = syn_meta
        self.E = np.zeros((self.C, self.N), np.float32)
        self.nc = np.zeros(self.C)
        # hippocampus: sparse code store
        self.M, self.hip_gain = hip_M, hip_gain
        self.h_idx = np.zeros((max(hip_M, 1), k_it), np.int64)
        self.h_val = np.zeros((max(hip_M, 1), k_it), np.float32)
        self.h_lab = np.full(max(hip_M, 1), -1, np.int64)
        self.h_t = np.zeros(max(hip_M, 1), np.int64)        # write time (in writes) of each trace
        # outcome-error encoding (hippocampal-VTA loop, Lisman & Grace 2005): a wrong guess about a labelled
        # input also opens the write gate, not only sensory novelty; recency-first replay (research/03):
        # sleep replays traces written recently more often (weight exp(-age / rep_recent), age in writes)
        self.hip_err, self.rep_recent = hip_err, rep_recent
        # fresh memories are not compressed at the next sleep (they are stabilised first; gist forms over many
        # nights: Winocur & Moscovitch transformation hypothesis [known]). merge_protect='new': units recruited
        # since the last sleep; 'used': also units refined since then (reactivated, labile)
        self.merge_protect = merge_protect
        # memory integration (Schlichting & Preston 2015; Zeithamova et al. 2012 [known]; research/24): a new
        # labelled experience that partly matches a recent memory of the same object class is folded into it
        # (the young unit is refined toward it) instead of being stored as a separate copy; integrate = match
        # threshold (None = off), int_n = a unit counts as recent memory while it has fewer than int_n updates.
        # olab = class of the object a unit was recruited on (any glimpse). Dormant (R5-1): few-shot not improved
        # int_cls: integrate only while the class is still new (< int_cls labelled examples; concept forming)
        self.integrate, self.int_n, self.int_cls = integrate, int_n, int_cls
        self.olab = np.full(self.N, -1)
        self.n_integrate = 0
        # visual-cortex prototype route (Knowlton & Squire 1993; Reber, Stark & Squire 1998 [known]; research/24):
        # prototype category learning is supported by posterior visual cortex, separately from exemplar memory.
        # Each labelled view updates its class's running mean of the V1 code (the input to IT); at recall that
        # prototype vote (softmax, v1p_beta) joins with weight v1p x its confidence, only as far as its top guess
        # is a class not yet consolidated (CLS gate, hippocampal count / cls_gate). R5-diag3: 5-shot V1 class
        # means generalise better than the sparse IT code (MNIST 59 vs 47.5 FEW5). v1p=0: off
        # v1p_n: gate by experience instead (the vote fades as the class's labelled views reach v1p_n)
        self.v1p, self.v1p_beta, self.v1p_n = v1p, v1p_beta, v1p_n
        self.P, self.pn = None, np.zeros(self.C)
        self.fresh = np.zeros(self.N, bool)
        self.h_n = 0
        # slow cortical readout, trained only in sleep
        self.R = np.zeros((self.C, self.N), np.float32)
        # early vs late LTP (Frey & Morris 1997 synaptic tagging and capture; research/24): each fast-readout
        # change first sits in a decaying early component Ae (part of A); it becomes lasting only when captured,
        # by sleep (plasticity-related proteins) or by a strongly surprising labelled event (behavioural
        # tagging: novelty-triggered dopamine captures nearby tags)
        self.early_ltp, self.e_tau, self.tag_z = early_ltp, e_tau, tag_z
        self.Ae = np.zeros((self.C, self.N), np.float32) if early_ltp else None
        self.n_capture = 0
        self.sleep_epochs, self.sleep_eta, self.downscale = sleep_epochs, sleep_eta, downscale
        self.mix, self.beta = mix, beta
        self.slept = False
        self.match_track = match_track
        self.n_mt = 0
        # self-correction (P10)
        self.correct, self.err_theta, self.reopen, self.ltd = correct, err_theta, reopen, ltd
        self.sleep_clean, self.clean_theta = sleep_clean, clean_theta
        self.n_conf_err = self.n_cleaned = 0
        self.lab_tau = lab_tau                     # lability window of output neurons (samples)
        self.L = np.zeros(self.C)                  # lability trace: recent labelled experience per class
        self.arbitrate, self.unc_tau = arbitrate, unc_tau
        self.U = np.zeros(self.C)                  # unexpected uncertainty: recent confident errors per class
        # bookkeeping
        self.n_recruit = self.n_seen = self.n_merged = self.n_consol = self.n_sleep = self.n_writes = 0
        self.full_at = -1

    def _build(self, dim):
        """Sensory geometry from the input width: 784 = 28x28 grey, 3072 = 32x32x3 colour (HWC)."""
        side, ch = {784: (28, 1), 3072: (32, 3)}[dim]
        self._geom = (side, ch)
        c = self._v1cfg
        self.v1 = None if c['v1'] == 'none' else V1(self.rng, K=c['v1_K'], k=c['v1_k'], grid=c['v1_grid'],
                                                      mode=c['v1'], eta_min=c['v1_eta_min'], img_side=side, img_ch=ch)
        # second visual 'hemisphere': coarse, global (low spatial frequency) V1, joined at IT
        self.v1b = V1(self.rng, K=c['v1_K'], k=c['v1_k'], grid=c['hemi_grid'], mode=c['v1'],
                      eta_min=c['v1_eta_min'], lowsf=True, img_side=side, img_ch=ch) \
            if (c['hemi'] and self.v1 is not None) else None
        c2 = self._v2cfg
        self.v2 = V2(self.rng, self.v1, K=c2['K'], k=c2['k'], grid=c2['grid']) if (c2['v2'] and self.v1 is not None) else None
        if self.v2 is not None:
            self.D = self.v2.out_dim + (self.v1.out_dim if c2['concat'] else 0)
        else:
            self.D = dim if self.v1 is None else self.v1.out_dim + (self.v1b.out_dim if self.v1b else 0)
        self.W = np.zeros((self.N, self.D), np.float32)
        if self.kc_n:
            self.kc_in = self.rng.randint(0, self.D, size=(self.kc_n, self.kc_fan))

    # ---------- encoding ----------
    def _pre(self, X, pm=None):
        X = np.asarray(X, np.float32)
        if self.D is None:
            self._build(X.shape[1])
        if self.v2 is not None:
            Xr = X
            F2 = _unit(self.v2.encode(Xr))
            X = np.concatenate([_unit(self.v1.encode(Xr)), F2], 1) if self._v2cfg['concat'] else F2
        elif self.v1 is not None:
            Xr = X
            X = self.v1.encode(Xr, pm=pm)
            if self.v1b is not None:
                X = np.concatenate([_unit(X), self.hemi_w * _unit(self.v1b.encode(Xr))], 1)
        if self.center:  # subtractive + divisive normalisation
            X = X - X.mean(1, keepdims=True)
        return _unit(X)

    def _bias(self, u):
        if self.ie_gamma == 0 or u == 0:
            return 0.0
        tgt = self.k / u
        r = self.r_eff[:u] if self.ie_sleep else self.r[:u]
        return (self.ie_gamma * np.clip(1.0 - r / tgt, -1.0, 1.0)).astype(np.float32)

    def _code(self, a, top_down=None, recall=False):
        """k-WTA on activations a (n, used) -> sparse code (n, N); winners chosen on
        a + intrinsic excitability (+ optional top-down attentional gain). recall=True: encoding for prediction
        (no excitability bias when ie_recall is False)."""
        n, u = a.shape
        H = np.zeros((n, self.N), np.float32)
        if u == 0:
            return H
        k = min(self.k, u)
        sel = a if (recall and not self.ie_recall) else a + self._bias(u)
        if top_down is not None:
            sel = sel + top_down
        idx = np.argpartition(-sel, k - 1, axis=1)[:, :k]
        vals = np.take_along_axis(a, idx, 1)
        np.put_along_axis(H, idx, np.maximum(vals, 0), 1)
        return H

    def _kc(self, X):
        """V1 code -> Kenyon-cell code: each KC sums kc_fan random inputs; top kc_k fire (binary)."""
        F = np.asarray(X, np.float32)
        if self.v1 is not None:
            F = self.v1.encode(F)
        F = _unit(F)
        Z = F[:, self.kc_in].sum(-1)
        idx = np.argpartition(-Z, self.kc_k - 1, axis=1)[:, :self.kc_k]
        K = np.zeros((len(F), self.kc_n), np.float32)
        np.put_along_axis(K, idx, 1.0, 1)
        return K

    def encode(self, X):
        x = self._pre(X)
        a = x @ self.W[:self.used].T
        return self._code(a, recall=True), a

    # ---------- learning (awake) ----------
    def _shift(self, X):
        side, ch = self._geom
        I = np.asarray(X, np.float32).reshape(side, side, ch)
        dx, dy = self.rng.randint(-self.glimpse_shift, self.glimpse_shift + 1, size=2)
        J = np.zeros_like(I)
        ys, yd = (slice(max(0, -dy), side - max(0, dy)), slice(max(0, dy), side - max(0, -dy)))
        xs, xd = (slice(max(0, -dx), side - max(0, dx)), slice(max(0, dx), side - max(0, -dx)))
        J[yd, xd] = I[ys, xs]
        return J.reshape(1, -1)

    def learn(self, X, y=None):
        if self.D is None:
            self._build(np.asarray(X).shape[1])
        self._trace = None
        if self.glimpses <= 1:
            return self._learn_view(X, y, first=True)
        X = np.asarray(X, np.float32)
        views = [self._shift(X) for _ in range(self.glimpses - 1)] + [X]   # glimpses, then the fixated view
        for g, V in enumerate(views):
            last = g == len(views) - 1
            self._learn_view(V, y if last else None, first=(g == 0), gate_y=y)  # label binds once, to the fixated view
        self._trace = None

    def _learn_view(self, X, y=None, first=True, gate_y=None):
        pm = None
        if self.v1 is not None and self.v2 is None and self.v1b is None:
            pm = self.v1._patches(np.asarray(X, np.float32))   # patches don't depend on weights: compute once
        if self.v1 is not None and (self.v1_cp == 0 or self.n_seen < self.v1_cp):
            self.v1.learn(np.asarray(X, np.float32)[0], pm=pm)
            if self.v1b is not None:
                self.v1b.learn(np.asarray(X, np.float32)[0])
        if self.v2 is not None and (self.v2_cp == 0 or self.n_seen < self.v2_cp):
            self.v2.learn(np.asarray(X, np.float32)[0])
        x = self._pre(X, pm=pm)[0]
        if first:
            self.n_seen += 1
        u = self.used
        a = self.W[:u] @ x if u else np.zeros(0, np.float32)
        best = a.max() if u else -1.0
        s = 1.0 - best
        z = (s - self.s_mu) / np.sqrt(self.s_var)          # surprise relative to expectation
        novel = best < self.rho
        if self.adapt_z is not None and u:
            novel = novel and z > self.adapt_z
        r = 1.0 / self.adapt_tau
        d = s - self.s_mu
        self.s_mu += r * d
        self.s_var += r * (d * d - self.s_var)
        c = None if y is None else int(np.asarray(y).ravel()[0])
        mt_fired = False
        if not novel and self.match_track and c is not None and u:
            # match tracking: teaching signal contradicts the top-down prediction -> raise vigilance
            seen = np.where(self.nc > 0)[0]
            if self.nc[c] == 0:
                novel = True
            else:
                h0 = _unit(self._code(a[None]))[0]
                pred = seen[np.argmax(_unit(self.A[seen]) @ h0)]
                novel = pred != c
            self.n_mt += int(novel)
            mt_fired = novel
        lvq = None
        if self.it_lvq > 0 and c is not None and u and self.nc[c] > 0:
            seen = np.where(self.nc > 0)[0]
            pf = _softmax(self.beta * (_unit(self.A[seen]) @ _unit(self._code(a[None]))[0]))
            j = int(pf.argmax())
            if seen[j] != c:                               # mistake -> signed error modulator M = confidence
                k = min(self.k, u)
                win0 = np.argpartition(-a, k - 1)[:k]
                Aw = self.A[:, win0]
                lab = np.where(Aw.max(0) > 0, Aw.argmax(0), -1)
                bad = win0[(lab >= 0) & (lab != c)]
                lvq = (bad, float(pf[j]), a[bad].copy())
        if self._trace is not None and not (self.mt_reset and mt_fired):
            novel = False      # later glimpse of the same object: continuity suppresses novelty
        gl = c if c is not None else (None if gate_y is None else int(np.asarray(gate_y).ravel()[0]))
        integ = None
        if novel and self.integrate is not None and gl is not None and u and (self.int_cls is None or self.nc[gl] < self.int_cls):
            cand = np.where((self.olab[:u] == gl) & (self.n[:u] < self.int_n))[0]
            if len(cand):
                j = int(cand[np.argmax(a[cand])])
                if a[j] >= self.integrate:
                    integ, novel = j, False
        if integ is not None:
            # integration: the recent same-class memory absorbs this experience (running mean of its inputs)
            j = integ
            self.W[j] = _unit(self.W[j] + (x - self.W[j]) / (1.0 + self.n[j]))
            self.n[j] += 1
            self.fresh[j] = True
            self.n_integrate += 1
            a = self.W[:self.used] @ x
        elif novel and self.used < self.N:
            # mismatch -> recruit a fresh unit, one-shot imprint
            j = self.used
            self.W[j] = x
            self.n[j] = 1
            self.r[j] = 0.0
            self.r_eff[j] = 0.0
            self.blab[j] = -1 if c is None else c
            self.olab[j] = -1 if gl is None else gl
            self.fresh[j] = True
            self.used += 1
            self.n_recruit += 1
            a = self.W[:self.used] @ x
        elif self.refine and u:
            # resonance -> refine top-k winners, rate from own usage
            k = min(self.k, u)
            win = np.argpartition(-a, k - 1)[:k]
            cg = c if (c is not None or not self.gate_glimpses) else (None if gate_y is None else int(np.asarray(gate_y).ravel()[0]))
            if self.refine_gate and cg is not None:          # the object's identity is known for all its glimpses
                Aw = self.A[:, win]
                wl = np.where(Aw.max(0) > 0, Aw.argmax(0), -1)
                win = win[(wl == cg) | (wl < 0)]
            eta = 1.0 / (1.0 + self.n[win])
            g = (eta * np.maximum(a[win], 0))[:, None]
            self.W[win] = _unit(self.W[win] + g * (x[None] - self.W[win]))
            self.n[win] += 1
            if self.merge_protect == 'used':
                self.fresh[win] = True
            if self._trace is not None and self.trace_w > 0:
                T = self._trace[self._trace < self.used]
                if self.refine_gate and self.gate_glimpses and cg is not None:
                    At = self.A[:, T]
                    tl = np.where(At.max(0) > 0, At.argmax(0), -1)
                    T = T[(tl == cg) | (tl < 0)]
                gt = (self.trace_w / (1.0 + self.n[T]))[:, None]
                self.W[T] = _unit(self.W[T] + gt * (x[None] - self.W[T]))   # trace rule: bind views together
            a = self.W[:self.used] @ x
        if lvq is not None and len(lvq[0]):
            # LTD-like: active units voting for the wrong class move away from the input
            # (category learning reshapes IT tuning), scaled by M and by each unit's own evidence
            bad, M, ab = lvq
            gb = (self.it_lvq * M * np.maximum(ab, 0) / (1.0 + self.n[bad]))[:, None]
            self.W[bad] = _unit(self.W[bad] - gb * (x[None] - self.W[bad]))
            self.n_lvq += 1
            a = self.W[:self.used] @ x
        if self.ie_gamma > 0 and self.used:
            win = self._code(a[None])[0][:self.used] > 0
            self.r[:self.used] += (win - self.r[:self.used]) / self.ie_tau
        if c is not None and self.v1p > 0:
            if self.P is None:
                self.P = np.zeros((self.C, len(x)), np.float32)
            self.pn[c] += 1
            self.P[c] += (x - self.P[c]) / self.pn[c]
        if c is not None and self.kc_n:
            kc = self._kc(X)[0]
            self.B[c] += (kc - self.B[c]) / (self.nc[c] + 1)   # nc[c] incremented just below
        if c is not None:
            h = self._code(a[None])[0]
            if self.lab_tau > 0:
                self.L *= np.exp(-1.0 / self.lab_tau)
                self.L[c] = min(1.0, self.L[c] + 1.0 / 20.0)   # ~20 recent labels -> fully labile
            if self.arbitrate:
                self.U *= np.exp(-1.0 / self.unc_tau)
            if self.correct and self.nc[c] > 0:
                self._confident_error(h, c)
            self.nc[c] += 1
            if self.syn_meta:
                u = self.used
                self.E[c, :u] += 1.0
                self.A[c, :u] += (h[:u] - self.A[c, :u]) / self.E[c, :u]
            else:
                dA = (h - self.A[c]) / self.nc[c]
                if self.early_ltp:
                    f = np.float32(np.exp(-1.0 / self.e_tau))
                    self.A -= (1 - f) * self.Ae            # unconsolidated early LTP fades
                    self.Ae *= f
                    self.Ae[c] += dA
                    if self.tag_z is not None and z > self.tag_z:
                        self.Ae[:] = 0.0                   # surprising event: tags captured, change made lasting
                        self.n_capture += 1
                self.A[c] += dA
            if self.M > 0:
                p = 1.0 / (1.0 + np.exp(-self.hip_gain * z))   # novelty-gated memory write
                if self.hip_err and p < 1.0:
                    seen_ = np.where(self.nc > 0)[0]
                    if len(seen_) > 1 and seen_[np.argmax(_unit(self.A[seen_]) @ (h / (np.linalg.norm(h) + 1e-8)))] != c:
                        p = 1.0                                  # wrong guess: outcome error -> encode
                if self.rng.rand() < p:
                    self._hip_write(h, c)
        if self.glimpses > 1 and self.used:
            k = min(self.k, self.used)
            self._trace = np.argpartition(-a, k - 1)[:k]        # winners carry over to the next glimpse
        if self.used == self.N and self.merge_frac > 0:     # sleep pressure: budget full
            self.consolidate()
            self._trace = None

    def _confident_error(self, h, c):
        """Three-factor correction. A confident wrong prediction releases an error modulator M (NE/DA-like):
        (1) LTD at the active synapses onto the wrongly predicted output neuron, scaled by that neuron's
            own plasticity (evidence-weighted: a well-confirmed link only gets nudged);
        (2) reconsolidation: both output neurons involved lose part of their accumulated evidence count,
            so repeated errors re-open their plasticity while a single bad label barely matters."""
        seen = np.where(self.nc > 0)[0]
        if len(seen) < 2:
            return
        hn = h / (np.linalg.norm(h) + 1e-8)
        pf = _softmax(self.beta * (_unit(self.A[seen]) @ hn))
        j = int(pf.argmax())
        cp, q = int(seen[j]), float(pf[j])
        if cp == c or q < self.err_theta:
            return
        M = q
        if self.arbitrate:  # unexpected outcome for these classes -> trust the slow system less
            for cc in (c, cp):
                self.U[cc] = min(1.0, self.U[cc] + M / 10.0)
        lab = self.L[cp] if self.lab_tau > 0 else 1.0   # only a recently reactivated memory is labile
        if self.retrieval_reopen:
            self.nc[c] = max(1.0, self.nc[c] * (1.0 - self.reopen * M))   # the reminded memory reopens
            if self.syn_meta:
                a_ = h > 0
                self.E[c, a_] = np.maximum(1.0, self.E[c, a_] * (1.0 - self.reopen * M))
        if lab < 1e-3:
            return
        act = h > 0
        g = lab * min(1.0, self.ltd * M * 50.0 / (50.0 + self.nc[cp]))
        self.A[cp, act] *= (1.0 - g * hn[act] / (hn[act].max() + 1e-8))
        if not self.retrieval_reopen:
            self.nc[c] = max(1.0, self.nc[c] * (1.0 - self.reopen * M))
        self.nc[cp] = max(1.0, self.nc[cp] * (1.0 - self.reopen * M * lab))
        if self.syn_meta:   # reconsolidation at the active synapses only
            self.E[c, act] = np.maximum(1.0, self.E[c, act] * (1.0 - self.reopen * M))
            self.E[cp, act] = np.maximum(1.0, self.E[cp, act] * (1.0 - self.reopen * M * lab))
        self.n_conf_err += 1

    # ---------- hippocampus ----------
    def _hip_write(self, h, c):
        idx = np.argpartition(-h, self.k - 1)[:self.k]
        val = h[idx]
        idx = np.where(val > 0, idx, 0)      # empty slots point at unit 0 with value 0
        if self.h_n < self.M:
            j = self.h_n
            self.h_n += 1
        else:  # full: overwrite a random trace of the most-represented class (interference/decay)
            cnt = np.bincount(self.h_lab[:self.h_n], minlength=self.C)
            cand = np.where(self.h_lab[:self.h_n] == cnt.argmax())[0]
            j = int(self.rng.choice(cand))
        self.h_idx[j], self.h_val[j], self.h_lab[j] = idx, val, c
        self.h_t[j] = self.n_writes
        self.n_writes += 1

    # ---------- sleep ----------
    def end_task(self):
        if self.early_ltp:
            self.Ae[:] = 0.0                               # sleep: early LTP consolidated into late LTP
        if self.ie_sleep:
            if self.ie_sleep == 'down':                    # SHY: sleep only down-regulates overused units
                self.r_eff[:] = np.maximum(self.r + self.ie_rec * (self.r_eff - self.r), self.r)
            else:
                self.r_eff[:] = self.r                     # sleep: homeostatic excitability catches up
        if self.merge_frac > 0 and self.merge_at_task_end and self.used > (1 - self.merge_frac) * self.N:
            self.consolidate(protect=self.merge_protect is not None)
        self.fresh[:] = False
        if self.M > 0 and self.h_n > 0:
            self.sleep()

    def sleep(self):
        """Offline replay: class-balanced reactivation of hippocampal codes trains the slow readout
        with a single-layer delta rule (error lives at the output neuron), then synaptic downscaling."""
        self.n_sleep += 1
        if self.sleep_clean:
            self._sleep_clean()
        if self.h_n == 0:
            return
        lab = self.h_lab[:self.h_n]
        classes = np.unique(lab)
        by_c = {c: np.where(lab == c)[0] for c in classes}
        n_rep = self.sleep_epochs * self.h_n
        for _ in range(n_rep):
            c = classes[self.rng.randint(len(classes))]
            if self.rep_recent:
                cand = by_c[c]; w = np.exp(-(self.n_writes - self.h_t[cand]) / self.rep_recent)
                j = cand[self.rng.choice(len(cand), p=w / w.sum())]
            else:
                j = by_c[c][self.rng.randint(len(by_c[c]))]
            idx, val = self.h_idx[j], self.h_val[j]
            val = val / (np.linalg.norm(val) + 1e-8)
            logit = self.R[classes][:, idx] @ val
            p = _softmax(logit)
            err = (classes == c).astype(np.float32) - p
            np.add.at(self.R, (classes[:, None], idx[None, :]), self.sleep_eta * err[:, None] * val[None])  # duplicates accumulate
        if self.downscale > 0:
            self.R *= (1.0 - self.downscale)
        self.slept = True

    def _sleep_clean(self):
        """Replay each trace against current fast (recent) knowledge; traces whose label is confidently
        contradicted are dropped (newer confirmed evidence wins; active forgetting during sleep)."""
        seen = np.where(self.nc > 0)[0]
        n = self.h_n
        H = np.zeros((n, self.N), np.float32)
        np.add.at(H, (np.repeat(np.arange(n), self.k), self.h_idx[:n].ravel()), self.h_val[:n].ravel())
        pf = _softmax(self.beta * (_unit(H) @ _unit(self.A[seen]).T))
        pred, q = seen[pf.argmax(1)], pf.max(1)
        keep = ~((pred != self.h_lab[:n]) & (q > self.clean_theta))
        m = int(keep.sum())
        self.n_cleaned += n - m
        for arr in (self.h_idx, self.h_val, self.h_lab, self.h_t):
            arr[:m] = arr[:n][keep]
        self.h_n = m

    def consolidate(self, protect=False):
        """Structural consolidation: free merge_frac of the budget by merging the most similar
        prototype pairs within the classes holding more than a fair (water-filled) share.
        Merged unit = usage-weighted mean; readout synapses add; hippocampal indices follow the unit."""
        self.n_consol += 1
        if self.full_at < 0 and self.used == self.N:
            self.full_at = self.n_seen
        u = self.used
        target = int((1 - self.merge_frac) * self.N)
        if u <= target:
            return
        lab = np.where(self.A[:, :u].max(0) > 0, self.A[:, :u].argmax(0), -1)
        if self.engram_tag:
            lab = np.where(self.blab[:u] >= 0, self.blab[:u], lab)
        groups = {g: np.where(lab == g)[0] for g in np.unique(lab)}
        cnt = np.array([len(v) for v in groups.values()])
        lo, hi = 0, cnt.max()                      # water-filling cap
        while lo < hi:
            c = (lo + hi + 1) // 2
            if np.minimum(cnt, c).sum() <= target:
                lo = c
            else:
                hi = c - 1
        cap = max(lo, 1)
        into = np.arange(u)                        # merged-into pointer
        keep_all = []
        for g, idx in groups.items():
            if protect:                            # fresh units are kept as they are at this sleep
                keep_all += [i for i in idx if self.fresh[i]]
                idx = [i for i in idx if not self.fresh[i]]
            idx = list(idx)
            while len(idx) > cap:
                Wg = self.W[idx]
                S = Wg @ Wg.T
                np.fill_diagonal(S, -2)
                need = len(idx) - cap
                iu = np.triu_indices(len(idx), 1)
                sv = S[iu]
                taken = np.zeros(len(idx), bool)
                drop = set()
                for o in np.argsort(-sv):
                    if len(drop) >= need:
                        break
                    i, j = iu[0][o], iu[1][o]
                    if taken[i] or taken[j]:
                        continue
                    taken[i] = taken[j] = True
                    gi, gj = idx[i], idx[j]
                    ni, nj = self.n[gi], self.n[gj]
                    self.W[gi] = _unit(ni * self.W[gi] + nj * self.W[gj])
                    self.n[gi] = ni + nj
                    self.A[:, gi] += self.A[:, gj]
                    if self.early_ltp:
                        self.Ae[:, gi] += self.Ae[:, gj]
                    self.E[:, gi] = np.maximum(self.E[:, gi], self.E[:, gj])
                    self.R[:, gi] += self.R[:, gj]
                    into[into == gj] = gi
                    drop.add(j)
                    self.n_merged += 1
                idx = [v for t, v in enumerate(idx) if t not in drop]
            keep_all += idx
        keep = np.sort(np.array(keep_all, int))
        m = len(keep)
        newpos = np.full(u, -1)
        newpos[keep] = np.arange(m)
        remap = newpos[into]
        self.W[:m] = self.W[keep]; self.W[m:u] = 0
        self.n[:m] = self.n[keep]; self.n[m:u] = 0
        self.r[:m] = self.r[keep]; self.r[m:u] = 0
        self.r_eff[:m] = self.r_eff[keep]; self.r_eff[m:u] = 0
        self.blab[:m] = self.blab[keep]; self.blab[m:u] = -1
        self.olab[:m] = self.olab[keep]; self.olab[m:u] = -1
        self.fresh[:m] = self.fresh[keep]; self.fresh[m:u] = False
        for Mx in (self.A, self.R, self.E) + ((self.Ae,) if self.early_ltp else ()):
            Mx[:, :m] = Mx[:, keep]; Mx[:, m:u] = 0
        if self.h_n:
            hi = self.h_idx[:self.h_n]
            hi[hi >= u] = 0
            self.h_idx[:self.h_n] = np.maximum(remap[hi], 0)
        self.used = m

    # ---------- inference ----------
    def class_probs(self, X, allowed):
        H, a = self.encode(X)
        allowed = np.asarray(allowed)
        p = self._probs(H, X, allowed)
        if self.rethink > 0 and len(allowed) > 1 and self.used:
            # ACC: conflict = the runner-up is close to the winner
            o = np.argsort(-p, 1)
            c1, c2 = o[:, 0], o[:, 1]
            r = np.where(p[np.arange(len(p)), c2] > self.conflict * p[np.arange(len(p)), c1])[0]
            if len(r):
                self.n_rethink += len(r)
                # PFC holds the two candidates; top-down gain onto IT units whose (Hebbian) feedback
                # synapses differ most between them, i.e. the features that tell them apart
                An = _unit(self.A[allowed])[:, :self.used]
                d = np.abs(An[c1[r]] - An[c2[r]])
                d = d / (d.max(1, keepdims=True) + 1e-8)
                H2 = self._code(a[r], top_down=self.rethink * d, recall=True)        # second look
                p[r] = self._probs(H2, X[r], allowed)
        return p

    def _episodic(self, H, allowed, chunk=512):
        """Per class: cosine of the cue to its best-matching stored trace -> softmax (n, len(allowed))."""
        n = self.h_n
        Hs = np.zeros((self.N, n), np.float32)                     # stored codes, column per trace
        val = self.h_val[:n] / (np.linalg.norm(self.h_val[:n], axis=1, keepdims=True) + 1e-8)
        np.add.at(Hs, (self.h_idx[:n].ravel(), np.repeat(np.arange(n), self.k)), val.ravel())
        lab = self.h_lab[:n]
        Hn = _unit(H)
        out = np.full((len(H), len(allowed)), -1.0, np.float32)
        fam = np.full(len(H), -1.0, np.float32)                     # best match among consolidated memories
        for s0 in range(0, len(H), chunk):
            S = Hn[s0:s0 + chunk] @ Hs                              # (b, n) cue-trace similarity
            for j, c in enumerate(allowed):
                m = lab == c
                if self.epi_gate > 0 and m.sum() >= self.epi_gate:
                    if m.any():
                        fam[s0:s0 + chunk] = np.maximum(fam[s0:s0 + chunk], S[:, m].max(1))
                    continue                                        # consolidated: cortex answers
                if m.any():
                    out[s0:s0 + chunk, j] = S[:, m].max(1)
        pe = _softmax(self.epi_beta * out)
        if self.epi_margin is None:
            return pe, np.ones(len(H), np.float32)
        # recall wins only when it is about as strong as long-term familiarity
        g = 1.0 / (1.0 + np.exp(-(out.max(1) - fam + self.epi_margin) / self.epi_temp))
        return pe, g

    def _probs(self, H, X, allowed):
        p = self._probs_base(H, X, allowed)
        if self.v1p > 0 and self.P is not None:
            S = self._pre(X) @ _unit(self.P[allowed]).T
            S[:, self.pn[allowed] == 0] = -1.0
            pv = _softmax(self.v1p_beta * S)
            if self.v1p_n:
                g = 1.0 - np.minimum(1.0, self.pn[allowed] / self.v1p_n)
            else:
                cnt = np.bincount(self.h_lab[:self.h_n], minlength=self.C)[allowed]
                g = 1.0 - np.minimum(1.0, cnt / self.cls_gate) if self.cls_gate > 0 else np.ones(len(allowed))
            w = (self.v1p * pv.max(1) * g[pv.argmax(1)])[:, None]
            p = (p + w * pv) / (1.0 + w)
        if self.epi > 0 and self.h_n > 0:
            pe, g = self._episodic(H, allowed)
            we = self.epi * pe.max(1, keepdims=True) * g[:, None]
            p = (p + we * pe) / (1.0 + we)
        return p

    def _probs_base(self, H, X, allowed):
        Hn = _unit(H)
        pf = _softmax(self.beta * (Hn @ _unit(self.A[allowed]).T))
        pk = None
        if self.kc_n:
            pk = _softmax(self.kc_beta * (_unit(self._kc(X)) @ _unit(self.B[allowed]).T))
            if self.mix == 'kc':
                return pk
        if not self.slept or self.mix == 'fast':
            if pk is not None:
                wf, wk = pf.max(1, keepdims=True), pk.max(1, keepdims=True)
                return (wf * pf + wk * pk) / (wf + wk)
            return pf
        ps = _softmax(Hn @ self.R[allowed].T)
        if self.mix == 'slow':
            return ps
        if self.mix == 'conf':
            wf, ws = pf.max(1, keepdims=True), ps.max(1, keepdims=True)
            if self.cls_gate > 0:  # CLS: a not-yet-consolidated class is hippocampus-dependent
                cnt = np.bincount(self.h_lab[:self.h_n], minlength=self.C)[allowed]
                g = np.minimum(1.0, cnt / self.cls_gate)       # consolidation level per class
                ws = ws * g[pf.argmax(1)][:, None]             # fast guess unconsolidated -> cortex defers
            if self.arbitrate:  # arbitration by uncertainty (Daw et al. 2005)
                ws = ws * (1.0 - self.U[allowed][ps.argmax(1)])[:, None]
            if pk is not None:
                wk = pk.max(1, keepdims=True)
                return (wf * pf + ws * ps + wk * pk) / (wf + ws + wk)
            return (wf * pf + ws * ps) / (wf + ws)
        lam = float(self.mix)
        return (1 - lam) * pf + lam * ps

    def predict(self, X, allowed):
        allowed = np.asarray(allowed)
        return allowed[self.class_probs(X, allowed).argmax(1)]

    def surprise(self, X):
        _, a = self.encode(X)
        return 1.0 - a.max(1)

    def sparsity(self, X):
        H, _ = self.encode(X)
        out = {'IT': float((H != 0).mean())}
        if self.v1 is not None:
            out['V1'] = self.v1.encode(np.asarray(X, np.float32), return_code_density=True)[1]
        if getattr(self, 'v2', None) is not None:
            out['V2'] = self.v2.encode(np.asarray(X, np.float32), return_code_density=True)[1]
        return out

    def stats(self):
        p = self.W.size + self.A.size + self.R.size + (self.B.size + self.kc_in.size if self.kc_n else 0) + (self.v1.D.size if self.v1 is not None else 0) + (self.v2.D.size if getattr(self, 'v2', None) is not None else 0)
        hip = self.M * (2 * self.k + 1)
        return dict(params=int(p), stored_numbers=int(hip), raw_images_stored=0,
                    hippocampus_budget=f'{self.M} codes x (2*{self.k}+1) = {hip} numbers '
                                       f'(vs 500 raw images = {500 * 785})',
                    it_used=int(self.used), it_budget=int(self.N))

    def diagnostics(self):
        return dict(it_used=int(self.used), n_recruit=int(self.n_recruit), n_seen=int(self.n_seen),
                    n_merged=int(self.n_merged), n_capture=int(self.n_capture), n_consol=int(self.n_consol), full_at=int(self.full_at),
                    n_sleep=int(self.n_sleep), n_rethink=int(self.n_rethink), n_lvq=int(self.n_lvq), n_match_track=int(self.n_mt), n_integrate=int(self.n_integrate), n_conf_err=int(self.n_conf_err), n_cleaned=int(self.n_cleaned), hip_writes=int(self.n_writes), hip_size=int(self.h_n),
                    hip_per_class=[int(v) for v in np.bincount(self.h_lab[:self.h_n], minlength=self.C)],
                    units_per_class=[int(v) for v in np.bincount(self.A[:, :self.used].argmax(0), minlength=self.C)])
