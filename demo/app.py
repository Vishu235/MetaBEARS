"""MetaBEARS live demo — run with:  python -m streamlit run demo/app.py"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402
from metacog.posthoc import _empirical_midrank_percentile, detector_scores_and_targets  # noqa: E402

st.set_page_config(page_title="MetaBEARS Live Demo", page_icon="🧠", layout="wide")

NAVY, TEAL, RED, GREEN = "#1F2A44", "#14A3B5", "#C2410C", "#15803D"
LIGHT = "#E5E7EB"
st.markdown(
    f"""
<style>
.block-container {{padding-top: 3.2rem;}}
button[data-baseweb="tab"] p {{font-size: 1.05rem;}}
.verdict {{border-radius: 14px; padding: 18px 22px; color: white; margin-bottom: 8px;}}
.verdict h1 {{color: white; margin: 0; font-size: 2.4rem;}}
.verdict p {{margin: 4px 0 0 0; font-size: 1.05rem;}}
.pill {{display:inline-block; padding:3px 10px; border-radius:999px; font-size:0.85rem;
        margin-right:6px; color:white;}}
.small {{color:#9CA3AF; font-size:0.85rem;}}
</style>""",
    unsafe_allow_html=True,
)

SIGNAL_LABELS = {
    "perturbation_js": "Concept change under intervention (perturbation JS)",
    "task_distribution_js": "Task-distribution change (task JS)",
    "concept_instability_without_perturbation": "Concept disagreement across members",
    "task_uncertainty": "Task uncertainty (1 − confidence)",
    "label_disagreement": "Label disagreement across members",
}
INTERVENTION_LABELS = {
    "patch_conflict": "Conflict — patch encodes a wrong sum",
    "patch_removed": "Removed — patch erased",
    "patch_neutral": "Neutral — patch greyed out",
    "patch_shuffled": "Shuffled — patch from another sample",
    "half_swap": "Half-swap — swap the two digits (harmless control)",
}
DEFAULT_CKPT = engine.REPO_ROOT.parent / "checkpoints" / "seed_0"
BATCH = 64  # evaluation batch size used by the frozen protocol


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner=False)
def get_state(seed: int):
    return engine.load_state(seed)


@st.cache_resource(show_spinner="Loading the 5 trained ensemble members…")
def get_ensemble(checkpoint_dir: str, seed: int):
    return engine.load_live_ensemble(Path(checkpoint_dir), seed=seed)


def to_display(image: np.ndarray, scale: int = 7) -> Image.Image:
    arr = np.asarray(image, dtype=np.float64)
    arr = arr[0] if arr.ndim == 3 else arr
    lo, hi = arr.min(), arr.max()
    arr = (arr - lo) / (hi - lo + 1e-12)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def _readings(pred: dict):
    concepts = pred["concept_member_probabilities"][:, 0]   # [M, 2, 5]
    labels = pred["label_member_probabilities"][:, 0]       # [M, 9]
    per_member = [
        (int(c[0].argmax()), int(c[1].argmax()), int(l.argmax()), float(l.max()))
        for c, l in zip(concepts, labels)
    ]
    mc, ml = concepts.mean(0), labels.mean(0)
    ensemble = (int(mc[0].argmax()), int(mc[1].argmax()), int(ml.argmax()), float(ml.max()))
    return per_member, ensemble


def member_table(before: dict, after: dict) -> pd.DataFrame:
    b_members, b_ens = _readings(before)
    a_members, a_ens = _readings(after)
    rows = []
    for name, b, a in [(f"Network {m + 1}", b, a) for m, (b, a) in
                       enumerate(zip(b_members, a_members))] + [("Ensemble", b_ens, a_ens)]:
        rows.append({
            "": name,
            "Original: digits read": f"{b[0]} + {b[1]}",
            "Original: sum": f"{b[2]}  ({b[3]:.0%})",
            "After change: digits read": f"{a[0]} + {a[1]}",
            "After change: sum": f"{a[2]}  ({a[3]:.0%})",
        })
    return pd.DataFrame(rows)


def digits_disagree(pred: dict) -> bool:
    members, _ = _readings(pred)
    return len({(l, r) for l, r, _, _ in members}) > 1 and len({s for _, _, s, _ in members}) == 1


# ------------------------------------------------------------------ sidebar
st.sidebar.title("MetaBEARS")
st.sidebar.caption("Meta-cognitive triage for a frozen neuro-symbolic ensemble")
seed = 0  # the demo shows the seed-0 frozen ensemble only
checkpoint_dir = str(DEFAULT_CKPT)
st.sidebar.markdown(
    "**Ensemble:** frozen BEARS ensemble, seed 0 (one of the three frozen seeds: 0, 10, 20)"
)

state = get_state(int(seed))
if state is None:
    st.sidebar.warning("No calibration cache yet.")
    st.title("MetaBEARS — one-time calibration needed")
    st.write(
        "The app first runs the trained ensemble over the HalfMNIST validation, test and OOD "
        "splits under every intervention and refits the v4/v5 detectors from validation data. "
        "This takes about 10 minutes on a CPU and only has to be done once before the review."
    )
    if st.button("Run calibration now", type="primary"):
        log = st.empty()
        built = engine.build_state(Path(checkpoint_dir), seed=int(seed), progress=lambda m: log.info(m))
        engine.save_state(built)
        get_state.clear()
        st.rerun()
    st.stop()

matches = sum(bool(r.get("matches")) for r in state.frozen_check)
st.sidebar.success(f"Calibrated · {len(state.checkpoints)} members · seed {state.seed}")
st.sidebar.markdown(
    f"**Frozen-result check:** {matches}/{len(state.frozen_check)} refitted detectors match "
    "the frozen v4/v5 weights and thresholds exactly."
)
st.sidebar.markdown(
    f"<span class='small'>Validation {state.validation.labels.size} · ID-test "
    f"{state.test.labels.size} · OOD-test {state.ood.labels.size} samples<br>"
    f"Checkpoints: {checkpoint_dir}</span>",
    unsafe_allow_html=True,
)

tab_live, tab_ood, tab_results, tab_about = st.tabs(
    ["🔍 Live triage", "🧭 Unfamiliar inputs (OOD)", "📊 Test-set results", "ℹ️ How it works"]
)

# ------------------------------------------------------------------ live triage
with tab_live:
    st.header("Live triage of a single prediction")
    st.caption(
        "Pick a test sample and a label-preserving change. The 5 trained networks run live on both "
        "inputs, and MetaBEARS decides whether to accept the prediction or send it for review."
    )

    n_test = state.test.labels.size
    if "idx" not in st.session_state:
        st.session_state.idx = 0

    c1, c2 = st.columns([1.1, 1])
    with c1:
        intervention = st.radio(
            "Label-preserving change applied to the input",
            list(INTERVENTION_LABELS),
            format_func=INTERVENTION_LABELS.get,
            index=0,
        )
    targets = state.test_targets[intervention]
    flags_all = state.test_fused[intervention] >= state.models[intervention].threshold
    with c2:
        failure = targets["controlled_failure_union"]
        quadrants = {
            "✅ Caught failure": failure & flags_all,
            "✅ Correct accept": ~failure & ~flags_all,
            "⚠️ False alarm": ~failure & flags_all,
            "❌ Missed failure": failure & ~flags_all,
        }
        st.write("Choose a sample (counts are over all test samples for this change)")
        rng = np.random.default_rng()

        def pick(mask):
            options = np.flatnonzero(mask)
            if options.size:
                st.session_state.idx = int(rng.choice(options))
            else:
                st.toast("No sample of that kind for this change.")

        cols = st.columns(5)
        if cols[0].button("🎲 Random"):
            st.session_state.idx = int(rng.integers(n_test))
        for col, (name, mask) in zip(cols[1:], quadrants.items()):
            if col.button(f"{name} ({int(mask.sum())})", disabled=not mask.any()):
                pick(mask)
        st.session_state.idx = int(
            st.number_input("Test sample #", 0, n_test - 1, st.session_state.idx)
        )
    idx = st.session_state.idx

    clean_img = state.test.images[idx: idx + 1]
    changed_img = state.test.intervened_images[intervention][idx: idx + 1]
    label = state.test.labels[idx: idx + 1]
    concept = state.test.concepts[idx: idx + 1]

    ensemble = get_ensemble(checkpoint_dir, int(seed))
    # Run the networks on the same 64-sample evaluation batch the frozen pipeline used, so the
    # floating-point arithmetic (and therefore tied-at-zero percentiles) matches it bit for bit.
    batch_start = (idx // BATCH) * BATCH
    rows = slice(batch_start, min(batch_start + BATCH, n_test))
    pos = idx - batch_start
    t0 = time.perf_counter()
    batch_clean = engine.live_predict(ensemble, state.test.images[rows],
                                      state.test.labels[rows], state.test.concepts[rows])
    batch_changed = engine.live_predict(ensemble, state.test.intervened_images[intervention][rows],
                                        state.test.labels[rows], state.test.concepts[rows])
    elapsed_ms = (time.perf_counter() - t0) * 1000

    def _row(pred):
        return {k: (v[:, pos:pos + 1] if k.endswith("probabilities") or k == "representations"
                    else v[pos:pos + 1]) for k, v in pred.items()}

    live_clean, live_changed = _row(batch_clean), _row(batch_changed)
    # Align concept positions exactly as the evaluation does (matters for half_swap).
    from metacog.interventions import get_intervention

    live_changed["concept_member_probabilities"] = get_intervention(
        intervention
    ).align_concept_probabilities(live_changed["concept_member_probabilities"])

    scores, outcome = detector_scores_and_targets(live_clean, live_changed)
    model = state.models[intervention]
    risk = float(model.score(scores)[0])
    shortcut_flag = risk >= model.threshold
    familiarity = float(state.familiarity["test"][idx])
    ood_flag = familiarity <= state.familiarity_threshold
    review = shortcut_flag or ood_flag

    st.divider()
    left, right = st.columns([1.25, 1])
    with left:
        true_l, true_r = int(concept[0, 0]), int(concept[0, 1])
        i1, i2 = st.columns(2)
        i1.image(to_display(clean_img[0]), caption="Original input", use_container_width=True)
        i2.image(to_display(changed_img[0]), caption=f"After: {intervention}", use_container_width=True)
        st.markdown(
            f"**Ground truth:** {true_l} + {true_r} = **{int(label[0])}**  "
            f"<span class='small'>(the change never alters the true answer)</span>",
            unsafe_allow_html=True,
        )
        st.markdown("**What each of the 5 networks reads, before and after the change**")
        st.dataframe(member_table(live_clean, live_changed), hide_index=True, use_container_width=True)
        if digits_disagree(live_clean):
            st.info(
                "The networks read **different digits** yet all give the **same sum**: a correct "
                "answer that rests on unstable concepts. This is a reasoning shortcut."
            )
        st.markdown(
            f"<span class='small'>⚡ 5 networks ran live on this sample's evaluation batch "
            f"({rows.stop - rows.start} samples, original + changed) in {elapsed_ms:.0f} ms</span>",
            unsafe_allow_html=True,
        )

    with right:
        color = RED if review else GREEN
        reasons = []
        if shortcut_flag:
            reasons.append("reasoning unstable under a change that should not matter")
        if ood_flag:
            reasons.append("input unfamiliar to the model")
        reason_text = "; ".join(reasons) if reasons else "stable reasoning and familiar input"
        st.markdown(
            f"<div class='verdict' style='background:{color}'>"
            f"<h1>{'REVIEW' if review else 'ACCEPT'}</h1>"
            f"<p>{reason_text}</p></div>",
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.metric("Shortcut-risk score", f"{risk:.3f}", help=(
            "Fused v4 score in [0, 1]: each signal's percentile against validation data, times its "
            "fitted weight, summed. REVIEW when it reaches the threshold. The threshold was set so "
            "that ≥95% of validation failures in every training intervention would be caught."))
        m1.caption(f"review if ≥ {model.threshold:.3f}")
        m2.metric("Familiarity", f"{familiarity:.2f}", help=(
            "How typical this input's learned representation is, from 0 to 1. Its distance to the "
            "nearest validation sample is ranked against validation's own nearest-neighbour "
            "distances. 1 = as close as the closest; 0 = farther than any validation sample. "
            "Flagged as unfamiliar at or below the 5th percentile of validation."))
        m2.caption(f"unfamiliar if ≤ {state.familiarity_threshold:.2f}")
        st.progress(min(risk, 1.0), text="risk vs. threshold")

        happened = []
        if outcome["task_invariance_failure"][0]:
            happened.append(("Answer flipped from right to wrong", RED))
        if outcome["semantic_instability"][0]:
            happened.append(("Answer kept, but the digits it 'saw' changed", RED))
        if not happened:
            happened.append(("No controlled failure occurred", GREEN))
        st.markdown("**What actually happened (ground truth, revealed after the decision):**")
        st.markdown(
            " ".join(f"<span class='pill' style='background:{c}'>{t}</span>" for t, c in happened),
            unsafe_allow_html=True,
        )

    st.subheader("Why — the evidence behind the decision")
    contrib_rows = []
    for name, weight in zip(model.signal_names, model.weights):
        raw = float(scores[name][0])
        pct = float(_empirical_midrank_percentile(model.references[name], np.array([raw]))[0])
        contrib_rows.append({
            "Signal": SIGNAL_LABELS.get(name, name),
            "Raw value": round(raw, 4),
            "Percentile vs validation": round(pct, 3),
            "Weight (fitted)": float(weight),
            "Contribution": round(pct * float(weight), 3),
        })
    contrib = pd.DataFrame(contrib_rows)
    st.dataframe(
        contrib,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Signal": st.column_config.TextColumn(width="large"),
            "Raw value": st.column_config.NumberColumn(
                help="The signal measured on this sample (0 = no change / no disagreement)."),
            "Percentile vs validation": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="%.2f",
                help="Midrank percentile of the raw value among validation samples. Ties share "
                     "the middle rank, so a raw 0 that many validation samples also had scores "
                     "about half the share of zeros, not 0."),
            "Weight (fitted)": st.column_config.NumberColumn(
                format="%.1f",
                help="Fitted on validation data from the other interventions only; weights sum to 1."),
            "Contribution": st.column_config.ProgressColumn(
                min_value=0.0, max_value=float(max(model.weights)), format="%.3f",
                help="Percentile × weight. The contributions add up to the risk score."),
        },
    )
    st.markdown(
        f"Risk = sum of contributions = **{risk:.3f}** vs threshold **{model.threshold:.3f}**"
    )
    held = "all four patch changes (v5 negative-control protocol)" if intervention == "half_swap" \
        else "the other three patch changes only — this one was never seen during fitting (v4)"
    st.caption(f"Weights and threshold were fitted on validation data from {held}.")

# ------------------------------------------------------------------ OOD
with tab_ood:
    st.header("Unfamiliar inputs — the separate OOD path")
    st.caption(
        "OOD samples are digit combinations never seen in training. Familiarity measures how close "
        "a sample's learned representation is to the validation data, independently of shortcut risk."
    )
    fam_id, fam_ood = state.familiarity["test"], state.familiarity["ood"]
    o1, o2 = st.columns([1, 1.3])
    with o1:
        source = st.radio("Sample from", ["ID-test (seen combinations)", "OOD-test (unseen combinations)"])
        is_ood = source.startswith("OOD")
        split = state.ood if is_ood else state.test
        fam = fam_ood if is_ood else fam_id
        if st.button("🎲 Random sample", key="ood_rand"):
            st.session_state.ood_idx = int(np.random.default_rng().integers(split.labels.size))
        j = int(st.number_input("Sample #", 0, split.labels.size - 1,
                                min(st.session_state.get("ood_idx", 0), split.labels.size - 1)))
        st.image(to_display(split.images[j]), use_container_width=True)
        pred = split.base["label_member_probabilities"][:, j].mean(0)
        st.markdown(
            f"Truth: {int(split.concepts[j, 0])} + {int(split.concepts[j, 1])} = **{int(split.labels[j])}** · "
            f"Model says **{int(pred.argmax())}** ({pred.max():.0%} confident)"
        )
        flagged = fam[j] <= state.familiarity_threshold
        st.markdown(
            f"<div class='verdict' style='background:{RED if flagged else GREEN}'>"
            f"<h1>{'UNFAMILIAR' if flagged else 'FAMILIAR'}</h1>"
            f"<p>familiarity {fam[j]:.2f} (flag at ≤ {state.familiarity_threshold:.2f})</p></div>",
            unsafe_allow_html=True,
        )
    with o2:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")
        bins = np.linspace(0, 1, 26)
        ax.hist(fam_id, bins=bins, alpha=0.85, label="ID-test", color=TEAL)
        ax.hist(fam_ood, bins=bins, alpha=0.75, label="OOD-test", color=RED)
        ax.axvline(state.familiarity_threshold, color=LIGHT, ls="--", label="threshold")
        ax.set_xlabel("familiarity", color=LIGHT)
        ax.set_ylabel("samples", color=LIGHT)
        ax.tick_params(colors=LIGHT)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(LIGHT)
        ax.spines[["top", "right"]].set_visible(False)
        legend = ax.legend(facecolor="none", edgecolor=LIGHT)
        for text in legend.get_texts():
            text.set_color(LIGHT)
        st.pyplot(fig)
        from metacog.experiment import _binary_auroc

        scores_all = 1 - np.concatenate([fam_id, fam_ood])
        truth = np.concatenate([np.zeros(fam_id.size, bool), np.ones(fam_ood.size, bool)])
        st.metric("OOD AUROC (this seed, live)", f"{_binary_auroc(scores_all, truth):.2%}")
        st.caption("Frozen 3-seed mean: 99.182%")
        acc_ood = np.mean(state.ood.base["label_member_probabilities"].mean(0).argmax(-1) == state.ood.labels)
        st.caption(f"Task accuracy on OOD combinations: {acc_ood:.1%} — the model fails, and familiarity sees it coming.")

# ------------------------------------------------------------------ results
with tab_results:
    st.header("Whole test set — computed live from this ensemble")
    summary = engine.summarize(state)
    st.metric("Clean ID-test accuracy (seed 0)", f"{summary['clean_test_accuracy']:.2%}")
    st.caption("Frozen 3-seed mean: 99.365%. The table is recomputed live from this ensemble.")
    rows = []
    for name, r in summary["interventions"].items():
        rows.append({
            "Change": name,
            "Accuracy after change": f"{r['accuracy']:.1%}",
            "Accuracy drop (pp)": round(r["accuracy_drop_pp"], 2),
            "Controlled failures": r["union_positives"],
            "Flagged for review": r["flagged"],
            "Recall": "undefined (0 failures)" if r["recall"] is None else f"{r['recall']:.1%}",
            "Review rate": f"{r['review_rate']:.1%}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader("Reproducibility check against the frozen archives")
    check = pd.DataFrame([
        {
            "Detector": f"{r['protocol']} · held out {r['intervention']}",
            "Live threshold": round(r["live_threshold"], 6),
            "Frozen threshold": round(r.get("frozen_threshold", float("nan")), 6),
            "Live weights": str(r["live_weights"]),
            "Frozen weights": str(r.get("frozen_weights", "")),
            "Match": "✅" if r.get("matches") else "❌",
        }
        for r in state.frozen_check
    ])
    st.dataframe(check, hide_index=True, use_container_width=True)
    st.caption(
        "Signal order: " + ", ".join(engine.SIGNALS)
        + f". Calibration pass took {state.timings.get('total', 0):.0f} s on this machine."
    )

# ------------------------------------------------------------------ about
with tab_about:
    st.header("How MetaBEARS decides")
    st.markdown(
        """
1. **Frozen predictor.** Five BEARS-trained DeepProbLog networks read two digits and add them.
   During training a small patch that encodes the answer was planted — a *known shortcut*.
2. **Label-preserving change.** We alter only the patch (or swap the digits). The true sum never changes,
   so a trustworthy model should not change its mind.
3. **Five evidence signals** compare the ensemble before and after the change: concept change,
   task-distribution change, member disagreement, task uncertainty, label disagreement.
4. **Leave-one-intervention-out fusion (v4).** Signals are converted to percentiles and combined with
   weights fitted on validation data from the *other* interventions. The threshold guarantees ≥95% recall
   on every training intervention.
5. **Separate OOD path.** Representation familiarity flags inputs unlike the validation data.
6. **Decision.** `REVIEW` if shortcut risk ≥ threshold **or** familiarity is too low; otherwise `ACCEPT`.

No test labels are used anywhere in fitting. Ground-truth outcomes are shown only *after* the decision.
"""
    )
