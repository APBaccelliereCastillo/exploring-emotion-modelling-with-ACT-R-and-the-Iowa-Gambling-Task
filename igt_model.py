"""
igt_model.py
============
Iowa Gambling Task (IGT) agents built on the ACT-R declarative-memory
machinery provided in `model.py` and `dmchunk.py` (Niels Taatgen's teaching
files, used unmodified).

This module defines:
  - DECKS, STARTING_BANKROLL, the GOOD/BAD/frequency groupings
  - _WINS / _LOSSES / build_schedule() : the 60-card Bechara A'B'C'D' schedule
  - IGTTask           : serves cards from the schedule
  - IGT_model         : the abstract agent interface
  - Emotional_Agent   : the full agent (rational route + emotional modulator)
  - Baseline_Agent, and four emotional personalities (factory-built)

Design summary
--------------
RATIONAL ROUTE  (what the agent "knows")
  For each deck the agent does a *blended* retrieval over its past net
  outcomes for that deck.  Blended retrieval returns the activation-weighted
  average of the `net` slot across every matching memory, so recent and
  frequent outcomes count more.  This single number is the agent's estimate
  of the deck's value.  The agent picks the deck with the highest estimate.

  We use blended retrieval (not single-chunk retrieval) because it is ACT-R's
  standard mechanism for decisions from accumulated experience, and because it
  naturally weights by both frequency and recency through activation.

EMOTIONAL ROUTE  (what the agent "feels")
  Only losses create emotional memories.  Each loss encodes an `emotion`
  chunk whose value is below 1.0 (more below for bigger losses, on a
  logarithmic scale -> diminishing sensitivity to magnitude).  At decision
  time the agent does a blended retrieval over the emotion chunks for each
  deck, yielding a per-deck modulator centred on 1.0.  The rational estimate
  is multiplied by this modulator, so decks that have hurt become less
  attractive.  Emotion acts on the *action*, not on the stored knowledge.

  Personality is a single parameter, LOSS_SCALE, controlling how strongly
  losses translate into aversive feeling.

Memory representation
  collapse_chunks = True  : identical outcomes merge into one chunk with many
  encounters -> the agent represents "the deck" as a frequency-weighted
  prototype, not a list of individual cards.  This is the intended reading.
"""

import math
import numpy as np
from model   import Model
from dmchunk import Chunk

# ─────────────────────────────────────────────────────────────────────────────
# Task constants
# ─────────────────────────────────────────────────────────────────────────────

DECKS             = ["A", "B", "C", "D"]
STARTING_BANKROLL = 2000

GOOD      = {"C", "D"}          # positive net over the full deck
BAD       = {"A", "B"}          # negative net over the full deck
LOW_FREQ  = {"B", "D"}          # punish rarely (once per 10 cards)
HIGH_FREQ = {"A", "C"}          # punish often

# Canonical Bechara (1994) schedule, 6 sections of 10 cards per deck.
# Each section is (win_per_card, {position_in_section: loss}).  Positions are
# 1-indexed; positions with no entry have no loss on that card.
SECTIONS = {
    "A": [
        (100, {3: -150, 5: -300, 7: -200, 9: -250, 10: -350}),
        (110, {2: -350, 4: -250, 5: -200, 7: -300, 8: -150, 9: -250}),
        (120, {1: -250, 2: -300, 4: -350, 6: -200, 8: -150, 9: -250, 10: -250}),
        (130, {1: -350, 2: -200, 3: -250, 4: -250, 5: -150, 7: -150, 8: -300, 9: -350}),
        (140, {1: -350, 2: -200, 3: -250, 4: -250, 5: -150, 7: -150, 8: -300, 9: -350, 10: -250}),
        (150, {1: -350, 2: -200, 3: -250, 4: -250, 5: -150, 6: -250, 7: -150, 8: -300, 9: -350, 10: -250}),
    ],
    "B": [
        (100, {9: -1250}), (110, {4: -1500}), (120, {1: -1750}),
        (130, {2: -2000}), (140, {6: -2250}), (150, {8: -2500}),
    ],
    "C": [
        (50, {3: -50, 5: -50, 7: -50, 9: -50, 10: -50}),
        (55, {2: -25, 3: -75, 5: -25, 7: -25, 8: -75, 10: -50}),
        (60, {1: -25, 4: -50, 5: -25, 6: -50, 7: -25, 9: -75, 10: -50}),
        (65, {1: -25, 3: -25, 4: -25, 5: -25, 7: -75, 8: -25, 9: -50, 10: -75}),
        (70, {1: -25, 3: -25, 4: -25, 5: -25, 6: -25, 7: -75, 8: -25, 9: -50, 10: -75}),
        (75, {1: -25, 2: -25, 3: -25, 4: -25, 5: -25, 6: -25, 7: -75, 8: -25, 9: -50, 10: -75}),
    ],
    "D": [
        (50, {10: -250}), (55, {10: -275}), (60, {10: -300}),
        (65, {5: -325}),  (70, {5: -350}),  (75, {8: -375}),
    ],
}


def build_schedule():
    """Expand SECTIONS into deck -> list of 60 (win, loss, net) tuples."""
    schedule = {}
    for deck, sections in SECTIONS.items():
        cards = []
        for win, losses in sections:
            for pos in range(1, 11):
                loss = losses.get(pos, 0)
                cards.append((win, loss, win + loss))
        schedule[deck] = cards
    return schedule


# Build once and verify the published final outcomes (A,B = -3750; C,D = +1875)
SCHEDULE = build_schedule()
_totals  = {d: sum(net for _, _, net in SCHEDULE[d]) for d in DECKS}
assert _totals == {"A": -3750, "B": -3750, "C": 1875, "D": 1875}, _totals


class IGTTask:
    """
    Serves cards from the 60-card schedule, one position per deck.

    Cards do NOT run out: after the 60th card of a deck the schedule wraps
    around to its first card (the top card returns to the bottom of the deck).
    This matches Bechara's software, where a deck can be chosen for all 100
    trials.  It replaces an earlier version that treated a deck as "exhausted"
    after 60 draws and forced the agent onto another deck — an artefact that
    capped perseveration (e.g. deck B) at 60.
    """

    def __init__(self):
        self._pos = {d: 0 for d in DECKS}

    def pick(self, deck):
        """Draw the next card from `deck` -> (win, loss, net).  Wraps at 60."""
        pos = self._pos[deck]
        win, loss, net = SCHEDULE[deck][pos % 60]
        self._pos[deck] = pos + 1
        return win, loss, net

    def cards_remaining(self, deck):
        """Cards never run out (the deck recycles)."""
        return float("inf")


# ─────────────────────────────────────────────────────────────────────────────
# Agent interface
# ─────────────────────────────────────────────────────────────────────────────

class IGT_model:
    """Abstract interface, mirroring the public-goods `PG_model`."""
    def __init__(self, condition):                           pass
    def run_model_to_decision(self, available_decks=None):  pass
    def finish_trial(self, deck, win, loss, net, bankroll): pass


# ─────────────────────────────────────────────────────────────────────────────
# The agent
# ─────────────────────────────────────────────────────────────────────────────

class Emotional_Agent(Model, IGT_model):
    """
    Full IGT agent: rational blended route + optional emotional modulator.

    Parameters that define behaviour
    --------------------------------
    LOSS_SCALE : strength of emotional response to losses.
                 0.0  -> no emotion at all (pure rational baseline)
                 >0   -> losses create aversive feeling toward a deck
    s          : ACT-R activation noise (:ans).  Default 0.25 (ACT-R standard).
    collapse_chunks : True -> identical outcomes merge (prototype memory).

    Constants
    ---------
    MIN_SAMPLES : each deck is sampled this many times before the rational
                  cycle begins (a short, balanced exploration phase).
    MAX_LOSS    : the largest possible single loss in the schedule (2500),
                  used to normalise the emotion value onto [floor, 1].
    EMO_FLOOR   : emotion value can never go below this, so even the angriest
                  agent never fully zeroes a deck (keeps "raging" sane).
    """

    LOSS_SCALE  = 0.0
    MIN_SAMPLES = 2
    MAX_LOSS    = 2500
    EMO_FLOOR   = 0.15

    def __init__(self, condition="IGT", collapse=True):
        super().__init__()
        self.condition       = condition
        self.bankroll        = STARTING_BANKROLL
        self.s               = 0.25          # ACT-R default activation noise
        self.collapse_chunks = collapse
        self._plays          = {d: 0 for d in DECKS}
        self.last_choice     = None

        # diagnostics filled in each decision (used by the debug trace)
        self._last_info  = None     # per-deck retrieval values
        self._last_phase = None     # "EXPLORE" or "RATIONAL"
        self._pre_dm     = None     # memory snapshot *before* retrieval
        self._pre_t      = None

    # ── emotion value for a loss ───────────────────────────────────────────
    def _emotion_value(self, loss):
        """
        Map a loss to an emotion-chunk value in [EMO_FLOOR, 1.0].
        No loss (or no emotion) -> None (nothing encoded).
        Logarithmic: bigger losses feel worse, but with diminishing sensitivity.
        """
        if loss >= 0 or self.LOSS_SCALE == 0:
            return None
        base = math.log(1 + abs(loss)) / math.log(1 + self.MAX_LOSS)   # 0..1
        return max(self.EMO_FLOOR, 1.0 - self.LOSS_SCALE * base)

    # ── memory snapshot (for the debug trace) ──────────────────────────────
    def _dm_now(self):
        """Return ({deck: [outcome rows]}, {deck: [emotion rows]}) at this instant."""
        outcome_rows, emotion_rows = {}, {}
        for ch in self.dm:
            isa = ch.slots.get("isa")
            d   = ch.slots.get("deck")
            try:    act = self.get_activation_no_noise(ch)
            except: act = None
            above = act is not None and act > self.rt
            row = (ch.slots.get("net", ch.slots.get("value")),
                   len(ch.encounters),
                   ch.encounters[-1] if ch.encounters else None,
                   act, above)
            if   isa == "deck_outcome" and d: outcome_rows.setdefault(d, []).append(row)
            elif isa == "emotion"      and d: emotion_rows.setdefault(d, []).append(row)
        return outcome_rows, emotion_rows

    def _has_memory(self, deck):
        """True if any outcome chunk for this deck is currently retrievable."""
        ch, _ = self.retrieve(Chunk(name=self.new_name("probe"),
                                    slots={"isa": "deck_outcome", "deck": deck}))
        return ch is not None

    # ── decision ───────────────────────────────────────────────────────────
    def run_model_to_decision(self, available_decks=None):
        if available_decks is None:
            available_decks = DECKS

        # set a goal chunk and spend "thinking time" (advances the ACT-R clock,
        # so memories decay between decisions)
        self.imaginal = Chunk(name=self.new_name("goal"), slots={"isa": "igt_trial"})
        self.time += np.random.uniform(3, 8)

        # ── exploration phase: sample each deck MIN_SAMPLES times ───────────
        undersampled = [d for d in available_decks if self._plays[d] < self.MIN_SAMPLES]
        if undersampled:
            self._pre_dm, self._pre_t = self._dm_now(), self.time
            self._last_info, self._last_phase = None, "EXPLORE"
            choice = undersampled[np.random.randint(len(undersampled))]
            self.last_choice = choice
            return choice

        # safety net: if nothing is retrievable yet, choose at random
        if not any(self._has_memory(d) for d in available_decks):
            self._pre_dm, self._pre_t = self._dm_now(), self.time
            self._last_info, self._last_phase = None, "EXPLORE"
            choice = available_decks[np.random.randint(len(available_decks))]
            self.last_choice = choice
            return choice

        # ── rational cycle (+ emotional modulator) ─────────────────────────
        self._pre_dm, self._pre_t = self._dm_now(), self.time
        self._last_phase = "RATIONAL"
        best_deck, best_value, info = None, None, {}

        for d in available_decks:
            probe = Chunk(name=self.new_name("probe"),
                          slots={"isa": "deck_outcome", "deck": d})

            # rational estimate = blended average of past net outcomes
            self.time += 0.05
            blended, latency = self.retrieve_blended_trace(probe, "net")
            self.time += latency
            anchor = blended if blended is not None else 0.0

            # emotional modulator = blended average of emotion values (or 1.0)
            emo_probe = Chunk(name=self.new_name("emo"),
                              slots={"isa": "emotion", "deck": d})
            self.time += 0.05
            emo_val, latency = self.retrieve_blended_trace(emo_probe, "value")
            self.time += latency
            modulator = emo_val if emo_val is not None else 1.0

            effective = anchor * modulator

            info[d] = {"anchor": anchor, "modulator": modulator,
                       "effective": effective}

            self.time += 0.05
            if best_value is None or effective > best_value:
                best_value, best_deck = effective, d

        self._last_info  = info
        self.last_choice = best_deck
        return best_deck

    # ── learning ─────────────────────────────────────────────────────────────
    def finish_trial(self, deck, win, loss, net, bankroll):
        self.bankroll = bankroll
        self._plays[deck] += 1

        # encode the outcome (net) for the rational route
        self.add_encounter(Chunk(name=self.new_name("outcome"),
                                 slots={"isa": "deck_outcome", "deck": deck, "net": net}))
        self.time += 0.3

        # encode an emotion chunk only if there was a loss (and we have emotion)
        emo = self._emotion_value(loss)
        if emo is not None:
            self.add_encounter(Chunk(name=self.new_name("emotion"),
                                     slots={"isa": "emotion", "deck": deck, "value": emo}))
            self.time += 0.3


# ─────────────────────────────────────────────────────────────────────────────
# Personalities  (LOSS_SCALE is the only difference)
# ─────────────────────────────────────────────────────────────────────────────

def _make_agent(name, loss_scale):
    return type(name, (Emotional_Agent,), {"LOSS_SCALE": loss_scale})

Baseline_Agent = _make_agent("Baseline_Agent", 0.0)   # flat: no emotion
Emotion_03     = _make_agent("Emotion_03",      0.3)
Emotion_045    = _make_agent("Emotion_045",     0.45)
Emotion_06     = _make_agent("Emotion_06",      0.6)
Emotion_075    = _make_agent("Emotion_075",     0.75)
Emotion_09     = _make_agent("Emotion_09",      0.9)
Emotion_105    = _make_agent("Emotion_105",     1.05)
Emotion_12     = _make_agent("Emotion_12",      1.2)
Emotion_135    = _make_agent("Emotion_135",     1.35)
Emotion_15     = _make_agent("Emotion_15",      1.5)

EMOTION_LEVELS = [
    ("LS 0.3",         Emotion_03),
    ("LS 0.45",        Emotion_045),
    ("LS 0.6",         Emotion_06),
    ("LS 0.75",        Emotion_075),
    ("LS 0.9",         Emotion_09),
    ("LS 1.05",        Emotion_105),
    ("LS 1.2",         Emotion_12),
    ("LS 1.35",        Emotion_135),
    ("LS 1.5",         Emotion_15),
]
