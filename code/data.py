"""Build fit and evaluation contexts within intact revised DB5 repetitions."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, filtfilt

import model as core

SEEN_A = (1, 2, 3, 4, 5, 6, 7, 8, 11, 12)

SEEN_B = (5, 6)

UNSEEN_B = (1, 2, 3, 4, 7)

ALL_REPS = (1, 2, 3, 4, 5, 6)

SEEN_PAIRS = [('E1', i) for i in SEEN_A] + [('E2', i) for i in SEEN_B]

UNSEEN_PAIRS = [('E2', i) for i in UNSEEN_B]

USER_B = {1: 'FFFFF', 2: 'EEFFE', 3: 'EEFFF', 4: 'EEEEE',
          5: 'EEEEF', 6: 'FFFFE', 7: 'EFFFE'}

@dataclass
class Segment:
    subject: str
    exercise: str
    class_id: int
    repetition: int
    start: int
    stop: int
    fs: float
    emg: np.ndarray

    @property
    def key(self):
        return (self.subject, self.exercise, self.class_id, self.repetition,
                self.start, self.stop)

def segments_from_record(db, subject, exercise, classes, repetitions):
    """Select complete raw segments BEFORE fitting preprocessing or making windows."""
    labels = np.asarray(db['restimulus']).astype(int).ravel()
    reps = np.asarray(db['rerepetition']).astype(int).ravel()
    emg = core.fix_TxC(db['emg'], len(labels))
    if emg.shape != (len(labels), 16) or reps.shape != labels.shape:
        raise ValueError('Expected DB5 [time,16] EMG with aligned revised labels')
    valid = np.isin(labels, classes) & np.isin(reps, repetitions)
    # Preserve historical active-stimulus rule without joining across excluded rows.
    for key in ('stimulus', 'repetition'):
        if db.get(key) is not None:
            values = np.asarray(db[key]).ravel()
            if len(values) != len(labels):
                raise ValueError('Label length mismatch')
            valid &= values > 0
    idx = np.flatnonzero(valid)
    if not len(idx):
        raise ValueError('No eligible raw samples')
    cuts = np.flatnonzero((np.diff(idx) != 1) |
                         (labels[idx[1:]] != labels[idx[:-1]]) |
                         (reps[idx[1:]] != reps[idx[:-1]])) + 1
    result = []
    for group in np.split(idx, cuts):
        start, stop = int(group[0]), int(group[-1]+1)
        result.append(Segment(subject, exercise, int(labels[start]), int(reps[start]),
                              start, stop, float(db['frequency']),
                              np.array(emg[start:stop], dtype=np.float32, copy=True)))
    return result

def assert_disjoint(left, right):
    """A raw interval must never be shared across roles, even under a new label."""
    for a in left:
        for b in right:
            if (a.subject, a.exercise) == (b.subject, b.exercise):
                if max(a.start, b.start) < min(a.stop, b.stop):
                    raise ValueError('Raw train/validation intervals overlap')
    left_reps = {(s.subject, s.exercise, s.class_id, s.repetition) for s in left}
    right_reps = {(s.subject, s.exercise, s.class_id, s.repetition) for s in right}
    if left_reps & right_reps:
        raise ValueError('Same class repetition appears in both partitions')

def validate_test_segments(segments):
    observed = {(s.exercise, s.class_id, s.repetition) for s in segments}
    required = {(ex, c, rep) for ex, c in UNSEEN_PAIRS for rep in ALL_REPS}
    if observed != required:
        raise ValueError('Test has missing or unexpected class/repetition cells')
    return segments

def fit_offset(train):
    count = sum(len(s.emg) for s in train)
    if not count:
        raise ValueError('Empty fit partition')
    return sum((s.emg.astype(np.float64).sum(axis=0) for s in train),
               np.zeros(16))/count

def build_sequences(segments, pairs, offset):
    """Filter each isolated raw segment; windows/contexts never cross its boundary."""
    x, y, attrs, records = [], [], [], []
    pair_index = {pair: i for i, pair in enumerate(pairs)}
    for seg in segments:
        if (seg.exercise, seg.class_id) not in pair_index:
            raise ValueError('Unrequested class')
        if seg.fs <= 2*core.LPF_CUTOFF:
            raise ValueError('Invalid sampling frequency')
        b, a = butter(core.LPF_ORDER, core.LPF_CUTOFF/(seg.fs/2), btype='low')
        signal = np.abs(seg.emg.astype(np.float64)-offset[None, :])
        env = filtfilt(b, a, signal, axis=0).astype(np.float32)
        win = int(round(core.WIN_MS*seg.fs/1000))
        hop = int(round(core.HOP_MS*seg.fs/1000))
        starts = list(range(0, len(env)-win+1, hop))
        if len(starts) < core.SEQ_LEN:
            raise ValueError(f'Trial too short for the locked sequence context: {seg.key}')
        features = [np.concatenate([core.feature_vector_1d(env[t:t+win, ch], seg.fs)
                                    for ch in range(16)]) for t in starts]
        for i in range(0, len(features)-core.SEQ_LEN+1, core.SEQ_STRIDE):
            x.append(features[i:i+core.SEQ_LEN])
            y.append(pair_index[(seg.exercise, seg.class_id)])
            attrs.append(signature(seg.exercise, seg.class_id))
            records.append({'subject': seg.subject, 'exercise': seg.exercise,
                            'class_id': seg.class_id, 'repetition': seg.repetition,
                            'segment_start': seg.start, 'segment_stop': seg.stop,
                            'context_start': seg.start+starts[i],
                            'context_stop': seg.start+starts[i+core.SEQ_LEN-1]+win})
    if not x:
        raise ValueError('No sequences')
    arrays = np.asarray(x, dtype=np.float32), np.asarray(y, dtype=int), np.asarray(attrs, dtype=np.float32)
    if not all(np.isfinite(z).all() for z in arrays):
        raise ValueError('Non-finite sequence input')
    return (*arrays, records)

def signature(exercise, class_id):
    vector = np.zeros(10, dtype=np.float64)
    if exercise == "E1" and class_id in SEEN_A:
        vector[SEEN_A.index(class_id)] = 1
    elif exercise == "E2" and class_id in USER_B:
        for finger, state in enumerate(USER_B[class_id]):
            vector[2 * finger + (state == "E")] = 1
    else:
        raise ValueError(f"Unsupported class {exercise}/{class_id}")
    return vector


def semantic_matrices():
    seen = np.stack([signature(*pair) for pair in SEEN_PAIRS], axis=1)
    unseen = np.stack([signature(*pair) for pair in UNSEEN_PAIRS], axis=1)
    smoothed, _, _ = core.smooth_semantics_from_joint_graph(
        np.concatenate((seen, unseen), axis=1), 0.05, keep_self=False, positive_only=True
    )
    return seen, smoothed[:, :len(SEEN_PAIRS)], smoothed[:, len(SEEN_PAIRS):]


def load_segments(root, subject, role):
    if role == "seen":
        panels = (("E1", SEEN_A), ("E2", SEEN_B))
    elif role == "test":
        panels = (("E2", UNSEEN_B),)
    else:
        raise ValueError(f"Unsupported role {role}")
    result = []
    for exercise, classes in panels:
        path = root / subject / f"{subject.upper()}_{exercise}_A1.mat"
        record = core.load_db5_mat(path)
        result.extend(segments_from_record(record, subject, exercise, classes, ALL_REPS))
    return result
