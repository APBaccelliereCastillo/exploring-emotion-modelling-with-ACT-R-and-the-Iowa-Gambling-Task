"""
igt_analysis.py
===============
Running, scoring, debug tracing, summary tables and plots for the IGT model.
Imports the task and agents from igt_model.py.

Scoring (Stocco, Fum & Napoli 2009):
  P = (C + D) - (A + B)   per block of 20 trials   -> payoff sensitivity
  Q = (B + D) - (A + C)   per block of 20 trials   -> loss-frequency sensitivity
Both range -20..+20 per block.
"""

import numpy as np
import matplotlib.pyplot as plt

from igt_model import (DECKS, STARTING_BANKROLL, GOOD, BAD, LOW_FREQ, HIGH_FREQ,
                       IGTTask, Chunk)

DECK_COLORS = {"A": "#E76F51", "B": "#F4A261", "C": "#2A9D8F", "D": "#457B9D"}


# ─────────────────────────────────────────────────────────────────────────────
# Running games
# ─────────────────────────────────────────────────────────────────────────────

def play_game(agent_cls, n_trials=100, collapse=True):
    """Play one full game; return choices, bankroll curve, and the agent."""
    task     = IGTTask()
    agent    = agent_cls(collapse=collapse)
    choices  = []
    bankroll = STARTING_BANKROLL
    curve    = [bankroll]
    for _ in range(n_trials):
        # All four decks are always available: cards recycle, they never run out.
        deck            = agent.run_model_to_decision(DECKS)
        win, loss, net  = task.pick(deck)
        bankroll       += net
        agent.finish_trial(deck, win, loss, net, bankroll)
        choices.append(deck)
        curve.append(bankroll)
    return choices, curve, agent


def _block_P(choices, block=20):
    n = len(choices) // block
    out = np.zeros(n)
    for b in range(n):
        seg = choices[b*block:(b+1)*block]
        out[b] = sum(d in GOOD for d in seg) - sum(d in BAD for d in seg)
    return out


def _block_Q(choices, block=20):
    n = len(choices) // block
    out = np.zeros(n)
    for b in range(n):
        seg = choices[b*block:(b+1)*block]
        out[b] = sum(d in LOW_FREQ for d in seg) - sum(d in HIGH_FREQ for d in seg)
    return out


def run_many(agent_cls, n_agents=300, n_trials=100, collapse=True, block=20):
    """
    Run many independent agents. Returns a dict of averaged results plus the
    per-agent matrices needed for standard deviations.
    """
    n_blocks  = n_trials // block
    deck_mat  = np.zeros((n_agents, 4))     # raw counts per deck
    P_blocks  = np.zeros((n_agents, n_blocks))
    Q_blocks  = np.zeros((n_agents, n_blocks))
    P_total   = np.zeros(n_agents)
    Q_total   = np.zeros(n_agents)
    bankrolls = np.zeros(n_agents)
    idx = {d: i for i, d in enumerate(DECKS)}

    for a in range(n_agents):
        choices, curve, _ = play_game(agent_cls, n_trials=n_trials, collapse=collapse)
        for d in choices:
            deck_mat[a, idx[d]] += 1
        P_blocks[a]  = _block_P(choices, block)
        Q_blocks[a]  = _block_Q(choices, block)
        P_total[a]   = sum(d in GOOD for d in choices) - sum(d in BAD for d in choices)
        Q_total[a]   = sum(d in LOW_FREQ for d in choices) - sum(d in HIGH_FREQ for d in choices)
        bankrolls[a] = curve[-1]

    return {
        "deck_counts_mean": deck_mat.mean(axis=0),    # avg cards drawn per deck
        "deck_counts_sd":   deck_mat.std(axis=0),
        "P_blocks_mean":    P_blocks.mean(axis=0),
        "P_blocks_sd":      P_blocks.std(axis=0),
        "Q_blocks_mean":    Q_blocks.mean(axis=0),
        "Q_blocks_sd":      Q_blocks.std(axis=0),
        "P_total_mean":     P_total.mean(),
        "P_total_sd":       P_total.std(),
        "Q_total_mean":     Q_total.mean(),
        "Q_total_sd":       Q_total.std(),
        "bankroll_mean":    bankrolls.mean(),
        "bankroll_sd":      bankrolls.std(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Single-game debug trace  (two memory snapshots per trial)
# ─────────────────────────────────────────────────────────────────────────────

def debug_game(agent_cls, n_trials=100, collapse=True, seed=42):
    """
    Play one fully-traced game.  For every trial it prints:
      - the choice and the card drawn
      - DM BEFORE RETRIEVAL  (what the agent queries from)
      - the per-deck retrieval table (anchor, modulator, effective value)
      - DM AFTER ENCODING    (how the new memory + clock changed things)
    Then a per-game summary: raw deck counts and P/Q per block.
    Re-run with a different `seed` to see a different game.
    """
    np.random.seed(seed)
    task     = IGTTask()
    agent    = agent_cls(collapse=collapse)
    choices  = []
    bankroll = STARTING_BANKROLL
    SEP      = "─" * 78

    def show_dm(snap, label):
        outcome_rows, emotion_rows = snap
        print(f"  DM {label}")
        printed = False
        for d in DECKS:
            for net, enc, last, act, above in outcome_rows.get(d, []):
                printed = True
                a_s = f"{act:+.3f}" if act is not None else "  N/A"
                l_s = f"{last:.1f}s" if last is not None else "  N/A"
                print(f"    {d}  net={net:>+6}  enc={enc}  last={l_s:>7}  "
                      f"act={a_s}  {'ABOVE' if above else 'below'}")
        if any(emotion_rows.get(d) for d in DECKS):
            print("    · emotion memories:")
            for d in DECKS:
                for val, enc, last, act, above in emotion_rows.get(d, []):
                    a_s = f"{act:+.3f}" if act is not None else "  N/A"
                    l_s = f"{last:.1f}s" if last is not None else "  N/A"
                    print(f"    {d}  val={val:+.3f}  enc={enc}  last={l_s:>7}  "
                          f"act={a_s}  {'ABOVE' if above else 'below'}")
            printed = True
        if not printed:
            print("    (empty)")

    for t in range(1, n_trials + 1):
        # All four decks are always available: cards recycle, they never run out.
        deck            = agent.run_model_to_decision(DECKS)
        win, loss, net  = task.pick(deck)
        bankroll       += net
        agent.finish_trial(deck, win, loss, net, bankroll)
        choices.append(deck)

        loss_s = f"{loss:+d}" if loss != 0 else "—"
        emo    = agent._emotion_value(loss)
        emo_s  = f"  feeling={emo:.3f}" if emo is not None else ""
        print(SEP)
        print(f"TRIAL {t:>3}  [{agent._last_phase}]  chose {deck}   "
              f"win {win:+d}   loss {loss_s}   net {net:+d}   "
              f"bankroll {bankroll}   t={agent.time:.1f}s{emo_s}")

        show_dm(agent._pre_dm, f"BEFORE RETRIEVAL (t={agent._pre_t:.1f}s — what the agent sees):")

        if agent._last_info:
            print("  RETRIEVAL (rational anchor × emotional modulator = effective):")
            print(f"    {'deck':>4}  {'anchor':>9}  {'modulator':>10}  {'effective':>11}")
            for d in DECKS:
                # every deck is always evaluated now (decks recycle), but stay
                # robust in case _last_info is ever missing a deck
                if d not in agent._last_info:
                    print(f"    {d:>4}  {'(no value yet)':>34}")
                    continue
                i = agent._last_info[d]
                mark = "  ◄ chosen" if d == deck else ""
                print(f"    {d:>4}  {i['anchor']:>+9.1f}  {i['modulator']:>10.3f}  "
                      f"{i['effective']:>+11.1f}{mark}")
        else:
            print("  RETRIEVAL: (exploration phase — deck chosen at random)")

        show_dm(agent._dm_now(), f"AFTER ENCODING   (t={agent.time:.1f}s — memory just updated):")

    # ── per-game summary ───────────────────────────────────────────────────
    print(SEP)
    print(f"GAME SUMMARY  ({agent_cls.__name__}, collapse={collapse}, seed={seed})")
    print(SEP)
    counts = {d: choices.count(d) for d in DECKS}
    print("Cards drawn per deck:")
    for d in DECKS:
        print(f"    {d}: {counts[d]:>3}  times")
    print(f"  GOOD (C+D): {counts['C']+counts['D']:>3}     "
          f"BAD (A+B): {counts['A']+counts['B']:>3}")
    print()
    P = _block_P(choices); Q = _block_Q(choices)
    print(f"  {'block':<8}{'P (good−bad)':>14}{'Q (lowfreq−highfreq)':>24}")
    for b in range(len(P)):
        print(f"  {b+1:<8}{P[b]:>14.0f}{Q[b]:>24.0f}")
    print(f"\n  Final bankroll: {bankroll}   (started at {STARTING_BANKROLL})")
    print(SEP)


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def summary_table(levels, n_agents=300, collapse=True, title=""):
    """
    levels : list of (label, agent_cls).
    Prints averaged cards-per-deck (+sd), P_total (+sd), Q_total (+sd),
    bankroll (+sd) over n_agents games of 100 trials.
    Returns {label: results} for reuse by the plotting functions.
    """
    if title:
        print(title)
    print("─" * 100)
    print(f"{'Level':<16}{'A':>11}{'B':>11}{'C':>11}{'D':>11}"
          f"{'P_total':>12}{'Q_total':>12}{'bankroll':>14}")
    print(f"{'':<16}{'(mean±sd cards)':>44}")
    print("─" * 100)
    results = {}
    for label, cls in levels:
        r = run_many(cls, n_agents=n_agents, collapse=collapse)
        results[label] = r
        m, sd = r["deck_counts_mean"], r["deck_counts_sd"]
        print(f"{label:<16}"
              f"{m[0]:>5.0f}±{sd[0]:<4.0f}"
              f"{m[1]:>5.0f}±{sd[1]:<4.0f}"
              f"{m[2]:>5.0f}±{sd[2]:<4.0f}"
              f"{m[3]:>5.0f}±{sd[3]:<4.0f}"
              f"{r['P_total_mean']:>6.1f}±{r['P_total_sd']:<4.0f}"
              f"{r['Q_total_mean']:>6.1f}±{r['Q_total_sd']:<4.0f}"
              f"{r['bankroll_mean']:>8.0f}±{r['bankroll_sd']:<5.0f}")
    print("─" * 100)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Plots:  P and Q by block, noise vs emotion side by side
# ─────────────────────────────────────────────────────────────────────────────

def _plot_metric(ax, results, key_mean, key_sd, title, ylabel):
    blocks = np.arange(1, len(next(iter(results.values()))[key_mean]) + 1)
    cmap   = plt.cm.viridis(np.linspace(0, 0.85, len(results)))
    for (label, r), color in zip(results.items(), cmap):
        m  = r[key_mean]
        sd = r[key_sd]
        ax.plot(blocks, m, "o-", color=color, label=label, linewidth=1.8, markersize=5)
        ax.fill_between(blocks, m - sd, m + sd, color=color, alpha=0.12)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Block (20 trials each)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(blocks)
    ax.legend(fontsize=8)


def plot_P(noise_results, emotion_results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    _plot_metric(axes[0], noise_results,   "P_blocks_mean", "P_blocks_sd",
                 "P by block, noise sweep", "P  (good - bad)")
    _plot_metric(axes[1], emotion_results, "P_blocks_mean", "P_blocks_sd",
                 "P by block, emotion sweep", "P  (good - bad)")
    plt.tight_layout(); plt.show()


def plot_Q(noise_results, emotion_results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    _plot_metric(axes[0], noise_results,   "Q_blocks_mean", "Q_blocks_sd",
                 "Q by block, noise sweep", "Q  (low - high freq)")
    _plot_metric(axes[1], emotion_results, "Q_blocks_mean", "Q_blocks_sd",
                 "Q by block, emotion sweep", "Q  (low - high freq)")
    plt.tight_layout(); plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Deck-choice plots:  how deck preference shifts across sweep levels
# ─────────────────────────────────────────────────────────────────────────────

def _plot_decks_by_level(ax, results, title):
    """
    One line per deck. X-axis = the sweep levels (in dict order),
    Y-axis = mean cards drawn from that deck (averaged over all agents).
    This makes the inverted-U for emotion (and the monotonic shift for noise)
    visible directly in deck preferences.
    """
    labels = list(results.keys())
    x      = np.arange(len(labels))
    for d in DECKS:
        idx = DECKS.index(d)
        y   = [results[lbl]["deck_counts_mean"][idx] for lbl in labels]
        sd  = [results[lbl]["deck_counts_sd"][idx]   for lbl in labels]
        y   = np.array(y); sd = np.array(sd)
        ax.plot(x, y, "o-", color=DECK_COLORS[d], label=f"Deck {d}",
                linewidth=1.9, markersize=5)
        ax.fill_between(x, y - sd, y + sd, color=DECK_COLORS[d], alpha=0.10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_xlabel("Sweep level (low → high)", fontsize=13)
    ax.set_ylabel("Mean cards drawn (of 100)")
    ax.set_title(title)
    ax.legend(fontsize=8)


def plot_deck_choices(noise_results, emotion_results):
    """
    Side-by-side: how the four decks' average choice counts change as we
    increase noise (left) vs increase emotional intensity (right).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    _plot_decks_by_level(axes[0], noise_results,
                         "Deck choices, noise sweep")
    _plot_decks_by_level(axes[1], emotion_results,
                         "Deck choices, emotion sweep")
    plt.tight_layout(); plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Full noise-vs-emotion contrast set (for the annex)
# ─────────────────────────────────────────────────────────────────────────────

def _line_across_levels(ax, noise_results, emotion_results, key_mean, key_sd,
                        ylabel, title, ref_lines=None, show_legend=True):
    n_levels = max(len(noise_results), len(emotion_results))
    for results, color, label, marker in [
        (noise_results,   "#555555", "Noise sweep",   "s"),
        (emotion_results, "#C1121F", "Emotion sweep", "o"),
    ]:
        labels = list(results.keys())
        x  = np.arange(len(labels))
        y  = np.array([results[l][key_mean] for l in labels])
        sd = np.array([results[l][key_sd]   for l in labels])
        ax.plot(x, y, marker + "-", color=color, label=label,
                linewidth=2, markersize=6)
        ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.10)
    if ref_lines:
        for yval, c, lbl in ref_lines:
            ax.axhline(yval, color=c, linestyle=":", linewidth=1.2, label=lbl)
    ax.axhline(0, color="grey", linewidth=0.8)
    # explicit, identical x-ticks so all panels align
    ax.set_xticks(np.arange(n_levels))
    ax.set_xlim(-0.4, n_levels - 0.6)
    ax.set_xlabel("Sweep level (low → high)", fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.tick_params(axis="both", labelsize=11)
    if show_legend:
        ax.legend(fontsize=11)


def plot_contrast_full(noise_results, emotion_results):
    """
    Three panels for the annex:
      (1) bankroll across levels  — performance
      (2) P_total across levels   — payoff sensitivity
      (3) Q_total across levels   — frequency sensitivity
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    _line_across_levels(
        axes[0], noise_results, emotion_results,
        "bankroll_mean", "bankroll_sd",
        "Mean final bankroll",
        "(1) Performance (bankroll)",
        ref_lines=[(2000, "green", "starting 2000")],
        show_legend=False)

    _line_across_levels(
        axes[1], noise_results, emotion_results,
        "P_total_mean", "P_total_sd",
        "P total (good - bad)",
        "(2) Payoff sensitivity (P)",
        show_legend=False)

    _line_across_levels(
        axes[2], noise_results, emotion_results,
        "Q_total_mean", "Q_total_sd",
        "Q total (low - high freq)",
        "(3) Frequency sensitivity (Q)",
        show_legend=False)

    # one shared legend at the bottom (filter out the reference line)
    handles, labels = axes[0].get_legend_handles_labels()
    # Only "noise sweep" y "emotion sweep"
    filtered_handles_labels = [(h, l) for h, l in zip(handles, labels) if "starting" not in l]
    handles, labels = zip(*filtered_handles_labels) if filtered_handles_labels else ([], [])
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
            fontsize=12, bbox_to_anchor=(0.5, -0.02))


    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Lighter two-panel contrast (alt plot)
# ─────────────────────────────────────────────────────────────────────────────

def plot_contrast_summary(noise_results, emotion_results):
    """
    Two panels carrying the core message:
      (left)  bankroll across levels  — performance (noise rises, emotion U)
      (right) Q across levels         — strategy (the discriminator)
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    _line_across_levels(
        axes[0], noise_results, emotion_results,
        "bankroll_mean", "bankroll_sd",
        "Mean final bankroll ($)",
        "(1) Performance (bankroll)",
        ref_lines=[(2000, "green", "starting 2000")])
    _line_across_levels(
        axes[1], noise_results, emotion_results,
        "Q_total_mean", "Q_total_sd",
        "Q total (low - high freq)",
        "(2) Frequency sensitivity (Q)")
    plt.tight_layout(); plt.show()
