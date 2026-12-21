"""Passive CASPIAN influence for bounded event retrieval."""
from collections import defaultdict
from hashlib import blake2b
import re
import numpy as np
from upstream_caspian.events import CHANNELS, ChannelEvent, MASTopology
from upstream_caspian.tensor import CHANNEL_DIM, InfluenceTensorEstimator
from upstream_caspian.normalization import normalize

def features(event, channel):
    # Local adapter: fixed signed hashing of each endpoint's own observed text.
    # Upstream's four feature widths, not its framework-specific encoder.
    x = np.zeros(CHANNEL_DIM[channel])
    for token in re.findall(r"[a-z0-9]+", event["text"].lower()):
        h = blake2b(token.encode(), digest_size=8).digest()
        idx = int.from_bytes(h, "little") % len(x)
        x[idx] += 1 if h[-1] & 1 else -1
    return x / max(1., np.linalg.norm(x))

class Influence:
    def __init__(self, agents, edges, half_life=16):
        self.topology = MASTopology("passive-replay", list(agents), list(edges))
        self.estimator = InfluenceTensorEstimator(self.topology)
        self.half_life = half_life
        shape = (len(agents), len(agents), len(CHANNELS))
        self.raw = np.zeros(shape)
        self.last = np.full(shape, -1)
        self.clock = 0
        self.coverage = defaultdict(int)

    def fork(self):
        import copy
        return copy.deepcopy(self)

    def snapshot(self):
        # Upstream emits zero for unobserved edges in this turn. Treat absent
        # events as missing, and age earlier observations for our retrieval prior.
        age = self.clock - 1 - self.last
        raw = self.raw * np.exp2(-age / self.half_life)
        _, matrix, per_channel = normalize(raw)
        return raw, matrix, per_channel

    def step(self, record, records):
        refs = record.get("interaction_refs")
        if refs is None:
            refs = [(i, "mem") for i in record.get("refs", []) if record.get("read")]
        events = []
        seen = set()
        for index, channel in refs:
            if ((index, channel) in seen or channel not in CHANNELS
                    or not 0 <= index < record["i"]):
                continue
            seen.add((index, channel))
            source = records[index]
            a,b = source["actor"],record["actor"]
            if not self.topology.is_feasible(a,b,channel):
                continue
            u,v = features(source,channel),features(record,channel)
            events.append(ChannelEvent(self.clock,a,b,channel,{"u_vector":u,"v_vector":v},u))
        observed, _ = self.estimator.update(events)
        for event in events:
            i,j = map(self.topology.agent_index,(event.source,event.target))
            c = CHANNELS.index(event.channel)
            self.raw[i,j,c] = observed[i,j,c]
            self.last[i,j,c] = self.clock
            self.coverage[event.channel] += 1
        self.clock += 1

    def replay(self, records, learn_last=False):
        snapshots = {}
        for e in records:
            snapshots[e["i"]] = self.snapshot()
            if learn_last or e["i"] != len(records)-1:
                self.step(e, records)
        return snapshots

def make_reranker(model, snapshots, weight=.20, bleed=.25):
    def rank(anchor, candidate):
        a,b = candidate.get("actor"),anchor.get("actor")
        if a not in model.topology.agents or b not in model.topology.agents or a == b:
            return 0.
        i,j = map(model.topology.agent_index,(a,b))
        raw, matrix, per_channel = snapshots[anchor["i"]]
        c = CHANNELS.index("mem") if anchor.get("read") else None
        if c is None:
            s = matrix[i,j]
        else:
            s = (1-bleed)*per_channel[i,j,c]+bleed*matrix[i,j]
        # Degree normalization can make a single tiny edge look large;
        # temper by absolute and stale evidence before applying the bonus.
        r = raw[i,j].sum()
        return weight * float(s) * float(r/(r+.05))
    return rank
