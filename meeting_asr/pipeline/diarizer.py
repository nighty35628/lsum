from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = a / (np.linalg.norm(a) + 1e-12)
    nb = b / (np.linalg.norm(b) + 1e-12)
    return float(1.0 - np.dot(na, nb))


@dataclass
class _Centroid:
    id: str
    vec: np.ndarray
    members: list[str] = field(default_factory=list)
    count: int = 0


class OnlineDiarizer:
    def __init__(
        self,
        max_speakers: int = 8,
        delta_new: float = 0.4,
        merge_cos_sim: float = 0.8,
        min_members: int = 4,
        observation_sec: float = 60.0,
        recluster_every_sec: float = 30.0,
        ema: float = 0.2,
    ):
        self._max = max_speakers
        self._delta = delta_new
        self._merge_sim = merge_cos_sim
        self._min_members = min_members
        self._obs_sec = observation_sec
        self._recluster_every = recluster_every_sec
        self._ema = ema
        self._centroids: list[_Centroid] = []
        self._utt_to_id: dict[str, str] = {}
        self._next_prov = 1
        self._next_spk = 1
        self._observation_ended = observation_sec <= 0
        self._last_recluster_ts: float = 0.0
        self._all_embs: list[tuple[str, np.ndarray, float]] = []

    def assign(self, utt_id: str, emb: np.ndarray, ts: float) -> str:
        self._all_embs.append((utt_id, emb, ts))
        if not self._centroids:
            return self._spawn(utt_id, emb)

        dists = [_cos_dist(c.vec, emb) for c in self._centroids]
        i = int(np.argmin(dists))
        if dists[i] < self._delta:
            c = self._centroids[i]
            c.vec = (1 - self._ema) * c.vec + self._ema * emb
            c.members.append(utt_id)
            c.count += 1
            self._utt_to_id[utt_id] = c.id
            return c.id

        if len(self._centroids) < self._max:
            return self._spawn(utt_id, emb)

        # At max; force-assign to nearest even if over threshold.
        c = self._centroids[i]
        c.members.append(utt_id)
        c.count += 1
        self._utt_to_id[utt_id] = c.id
        return c.id

    def _spawn(self, utt_id: str, emb: np.ndarray) -> str:
        cid = f"prov_{self._next_prov}" if not self._observation_ended else f"spk_{self._next_spk}"
        if not self._observation_ended:
            self._next_prov += 1
        else:
            self._next_spk += 1
        c = _Centroid(id=cid, vec=emb.copy(), members=[utt_id], count=1)
        self._centroids.append(c)
        self._utt_to_id[utt_id] = cid
        return cid

    def end_observation(self, ts: float) -> list[dict]:
        """Promote all prov_* IDs to spk_*, return remap events."""
        if self._observation_ended:
            return []
        self._observation_ended = True
        remaps: list[dict] = []
        for c in self._centroids:
            if c.id.startswith("prov_"):
                new_id = f"spk_{self._next_spk}"
                self._next_spk += 1
                remaps.append({
                    "type": "speaker_remap",
                    "from": c.id,
                    "to": new_id,
                    "affected_utts": list(c.members),
                    "reason": "observation_end",
                    "ts": ts,
                })
                for u in c.members:
                    self._utt_to_id[u] = new_id
                c.id = new_id
        return remaps

    def maybe_recluster(self, ts: float) -> list[dict]:
        """Periodic re-cluster with Hungarian label matching. Returns any remaps."""
        if ts - self._last_recluster_ts < self._recluster_every:
            return []
        self._last_recluster_ts = ts
        if len(self._all_embs) < self._min_members:
            return []
        return self._recluster(ts)

    def _recluster(self, ts: float) -> list[dict]:
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        X = np.stack([e for _, e, _ in self._all_embs])
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        D = 1.0 - Xn @ Xn.T
        # Identical unit vectors can produce tiny negative values via FP error;
        # scipy's linkage rejects negative distances outright.
        np.maximum(D, 0.0, out=D)
        np.fill_diagonal(D, 0.0)
        Z = linkage(squareform(D, checks=False), method="average")
        labels = fcluster(Z, t=self._delta, criterion="distance")
        uniq = sorted(set(labels))
        new_centroids: list[_Centroid] = []
        for lab in uniq:
            idx = np.where(labels == lab)[0]
            if len(idx) < self._min_members:
                continue
            vec = X[idx].mean(axis=0)
            members = [self._all_embs[i][0] for i in idx]
            new_centroids.append(_Centroid(id=f"tmp_{lab}", vec=vec, members=members, count=len(idx)))

        if not new_centroids:
            return []

        remaps: list[dict] = []
        assigned: set[str] = set()
        for nc in new_centroids:
            best_id, best_sim = None, -1.0
            for c in self._centroids:
                if c.id in assigned:
                    continue
                sim = 1.0 - _cos_dist(nc.vec, c.vec)
                if sim > best_sim:
                    best_sim, best_id = sim, c.id
            if best_id is not None and best_sim > (1.0 - self._delta):
                nc.id = best_id
                assigned.add(best_id)
            else:
                nc.id = f"spk_{self._next_spk}"
                self._next_spk += 1
                assigned.add(nc.id)

            # Emit remap for members whose mapping changed.
            changed = [u for u in nc.members if self._utt_to_id.get(u) != nc.id]
            if changed:
                for u in changed:
                    self._utt_to_id[u] = nc.id
                remaps.append({
                    "type": "speaker_remap",
                    "from": "(multiple)",
                    "to": nc.id,
                    "affected_utts": changed,
                    "reason": "re_cluster",
                    "ts": ts,
                })
        self._centroids = new_centroids
        return remaps

    @property
    def utt_to_id(self) -> dict[str, str]:
        return dict(self._utt_to_id)

    def rename(self, fr: str, to: str) -> list[str]:
        """User-driven speaker rename. Returns the list of utt_ids that were
        previously labeled `fr` (so the caller can broadcast a precise remap
        event). Both the centroid id and every utt's stored mapping are
        rewritten so subsequent assignments to the same cluster pick up the
        new name automatically.
        """
        if not fr or not to or fr == to:
            return []
        affected = [u for u, sid in self._utt_to_id.items() if sid == fr]
        for u in affected:
            self._utt_to_id[u] = to
        for c in self._centroids:
            if c.id == fr:
                c.id = to
        return affected
