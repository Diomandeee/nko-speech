"""Rev5 presentation trims applied to the generated .tex.

Applied by build_verified_paper.py after generation, before the
citation-bijection assert, so generator and shipped .tex stay in sync.
Each edit removes repetition or tangential material only; no measured
value that remains in the paper is altered.
"""
import re


def _span(tex, start, end, new):
    i = tex.index(start)
    j = tex.index(end, i) + len(end)
    return tex[:i] + new + tex[j:]


def apply_patches(tex):
    # --- Introduction: contributions list (was a second abstract) ---
    tex = _span(tex, r"\item \textbf{Machine-checked structural invariants",
                r"Two controlled boundary runs establish that single-speaker fine-tuning cannot open a high-rank auxiliary tonal subspace ($\mathrm{erank}(z_{\text{tone}}) = 5.70/64$ vs.\ gate $\ge 16$) and that pure-KL random-init student distillation collapses to blank ($\mathrm{CER} \approx 1.0$).",
                r"""\item \textbf{Machine-checked structural invariants (Section 2.4):} 18 Lean 4.35.0 theorems verify tokenizer bijectivity, encoding injectivity, and unit-sphere bounds, with explicit scope limits.
\item \textbf{Bad-view collapse (Section 3):} cross-family profiling and a cipher-controlled 9B audit.
\item \textbf{Tonal speech benchmark (Section 4):} a weakly supervised frozen baseline and the isolated-word bottleneck.
\item \textbf{Text-view repair and SVD bridge (Sections 5--6):} atomic tokenizer + Script-JEPA; zero-training rotation to frozen speech.
\item \textbf{Acoustic model and boundaries (Sections 7--8):} two-seed PAWM-JEPA, unseen-speaker transfer, and the delimited scope of single-speaker training.""")
    # --- Section 2.4 scope paragraph: condense ---
    tex = _span(tex, "Two explicit scope boundaries keep these proofs honest.",
                r"cannot suffer unbounded norm explosion.",
                r"""Scope boundaries are explicit: \texttt{AtomicTbu} covers the 112-element core oral-vowel algebra, while the production tokenizer extends the same construction to all 160 legal clusters and audits 0 violations empirically; \texttt{CtcCollapse} concerns orthographic string ambiguity, not a neural CER bound; \texttt{UnitSphereJepa} bounds squared latent distance by $4S$ for equal-norm vectors, so normalized JEPA prediction cannot diverge in norm.""")
    tex = tex.replace("(Section~8.2)", "(Section~8)")
    # --- Section 3.1 results prose: table/figure already carry the numbers ---
    tex = _span(tex, r"Table~\ref{tab:exp_a} and Figure~\ref{fig:exp_a} show",
                "not a quirk of a single checkpoint.",
                r"""Table~\ref{tab:exp_a} and Figure~\ref{fig:exp_a} show the same directional failure in every family: higher, more diffuse activations and roughly $3\times$ lower L2 magnitude across layers (embedding-layer entropy is near parity; embedding L2 already diverges in the Qwen models). The failure is structural, not checkpoint-specific.""")
    # --- Section 3.3 results prose ---
    tex = _span(tex, "Three measurements establish bad-view collapse.",
                "Latin Bambara).",
                r"""Three measurements establish the collapse: (1) a severe token tax ($138.49$ vs.\ $25.69$ tokens/sentence); (2) chance raw retrieval ($0.0033$) and, after calibration-fitted PCA-256 alignment, only $0.0933$--$0.1467$ R@1 across L16--L32 vs.\ $0.3367$--$0.5233$ for the cipher and $0.7133$--$0.8167$ for French; (3) toned N'Ko retains $31$--$70\%$ higher effective rank than untoned N'Ko at every layer, so tone marks carry structure that byte fallback scrambles. A secondary FLORES-200 audit shows the same pattern (Appendix~A).""")
    # --- Section 4.1 pitch-evidence paragraph ---
    tex = _span(tex, "To verify that written slide tone marks correspond to acoustic pitch",
                r"overlays lexical tone.",
                r"""A pitch-evidence test on 198 unseen lessons confirms that written tone marks track acoustic pitch (pooled ROC-AUC $0.664$ vs.\ a $\sim$$0.505$ cross-word swap null; within-word contrast $66.0\%$). Labels are grounded but moderately noisy, as expected when intonation overlays lexical tone. Table~\ref{tab:datasets} lists all datasets and splits.""")
    # --- Section 4.2 scoring-definitions note ---
    tex = _span(tex, "Note on scoring definitions:",
                "dual-metric closure evaluation.",
                r"""The figures above are segment-matched minimal-pair accuracies; Table~\ref{tab:two_seed} instead reports end-to-end strict marked-TBU and clip-marked accuracies ($81.92\%$/$84.20\%$ extended, $87.70\%$/$89.71\%$ short, $56.84\%$/$70.24\%$ isolated words).""")
    # --- Section 4.3 ladder bullets: conclusions only (full table in Appendix B) ---
    tex = _span(tex, r"\item \textbf{Direct CTC collapses to the unmarked majority:}",
                "leaving Stage~8 as the frozen reference.",
                r"""\item \textbf{Direct CTC collapses to the unmarked majority} ($24.3\%$ marked-word tone vs.\ $43.0\%$ for a text tagger at Stage~2), because most TBUs are unmarked.
\item \textbf{Per-vowel decoupling plus phrasal context is the decisive lever:} decoupling reaches $68.3\%$ (Stage~3; encoder adaptation $+4.8$~pp, explicit $F_0$ features add nothing), more isolated words add nothing (Stage~4), and phrase context with a BiGRU jumps sentence tone to $85.2\%$ and halves CER (Stage~5). Stage~8 (5-word windows, $14.24$~h) is the frozen reference.
\item \textbf{Pseudo-label self-training does not transfer tone} across speakers (Stages~6b/7 below their bars); letters transfer in a zero-shot pilot, tone does not. Stage~9 was abandoned at its gate, leaving Stage~8 canonical.""")
    # --- Section 5.2 SIGReg implementation weights ---
    tex = _span(tex, r"For a batch $Z \in \mathbb{R}^{N \times d}$, \texttt{SIGReg} combines",
                r"weighted by $\exp(-t^2/2)$.",
                r"""\texttt{SIGReg} combines a per-dimension standard-deviation hinge, an off-diagonal correlation penalty, and an $N$-scaled Epps--Pulley characteristic-function test over $1{,}024$ random projections (exact weights and frequency grid in \texttt{eval/run\_p4\_script\_jepa.py}).""")
    # --- Section 5.3 closing prose ---
    tex = _span(tex, "Both steps matter.",
                r"with $183.49/256$ TBU-level effective rank.",
                r"""Both steps matter: v1 already breaks chance collapse ($0.3875$ raw R@1) but pinches effective rank to $8.09$; v2 (atomic tokenizer + $N$-scaled \texttt{SIGReg}) reaches $0.5475$ raw R@1, $0.8450$ Procrustes R@5, and erank $27.76$ ($0.9039$ English parity).""")
    # --- Section 6 closing prose ---
    tex = _span(tex, r"A single closed-form orthogonal matrix $R^\star_{\text{tone}} \in O(64)$ lifts",
                "across whole sentences.",
                r"""The closed-form rotation lifts held-out marked-tone accuracy by $+7.52$~pp (probe) and $+4.57$~pp (residual fusion), with no regression on all-TBU accuracy. Utterance-level retrieval is genuine but much weaker (best $0.0191$ R@1 at $O(256)$ vs.\ chance $0.0012$): alignment is strongest at TBU granularity, where tone lives.""")
    # --- Section 7.3 trajectory table: remove (prose carries the point) ---
    tex = re.sub(r"\\begin\{table\}\[t\]\n\\centering\n\\scriptsize\n\\caption\{Anchored \\texttt\{PAWM-JEPA v2\.2\} Seed~42 trajectory.*?\\end\{table\}\n", "", tex, flags=re.S)
    tex = _span(tex, r"Table~\ref{tab:traj} shows why checkpoint selection is critical",
                r"leaving $\mathrm{erank}(z_{\text{tone}}) \approx 2.1$--$2.2$.",
                r"""Checkpoint selection matters: strict tone accuracy peaks at step~500 and decays thereafter even as CER continues to improve, while the residual gate decays under weight decay. Checkpoints are therefore selected on extended-phrase strict accuracy.""")
    # --- Section 7.6 PGR: tangential analogy -> two-sentence diagnostic note ---
    tex = _span(tex, r"\subsection{Soft-probability diagnostic (PGR)}",
                "never overrides the discrete pass/fail gate.",
                r"""\subsection{Soft-probability diagnostic}
Discrete accuracy gives no credit when true-tone probability rises without crossing rank~1. Following Wang et al.\ (2026), the v2.3b run also logs mean ground-truth-tone probability and rank; this diagnostic is reported alongside, never instead of, the discrete gates.""")
    # --- Section 7.7 intro repairs list ---
    tex = _span(tex, "testing five targeted repairs:",
                r"with a hard stop at $\le 4$.",
                r"""testing five targeted repairs (frozen warmup; zero weight decay on $\gamma$ with $\gamma_0 = 0.15$; per-subspace \texttt{SIGReg}; Script-JEPA residual targets; checkpoint selection on extended-phrase accuracy). The mechanism gate required $\mathrm{erank}(z_{\text{tone}}) \ge 16/64$ after warmup, hard stop $\le 4$.""")
    # --- Section 7.7 outcome bullets ---
    tex = _span(tex, r"Figure~\ref{fig:v23b} and Appendix~C (Table~\ref{tab:v23b}) establish",
                "is cleanly closed.",
                r"""Figure~\ref{fig:v23b} summarizes the run. At the step-500 gate, $\mathrm{erank}(z_{\text{tone}})$ measures $5.70/64$ (full evaluation) against the $\ge 16$ requirement, and $\gamma$ has been driven from $0.15$ to $0.0400$ by task cross-entropy despite zero weight decay. Phrasal drift after step~500 is eliminated and isolated-word CER halves ($29.86\% \to 15.30\%$), while minority recall is unchanged. Seed~2 was skipped per pre-registered discipline, and the single-speaker line is closed.""")
    # --- Section 8.2 forward program: four speculative items -> one paragraph ---
    tex = _span(tex, r"\subsection{Verified forward research program}",
                """tests whether bad-view repair generalizes beyond Manding.
\\end{enumerate}""",
                r"""\subsection{Forward program}
The direct continuation is multi-speaker scaling across Maninka, Bambara, and Jula corpora (Paper~2), where the unit-sphere bound of Section~2.4 applies to JEPA pretraining, together with a jointly supervised on-device student. The same cipher-controlled audit and atomic-tokenizer recipe also transfers to other combining-diacritic scripts as a further test of bad-view repair.""")
    # --- Appendix C telemetry table: duplicates Figure 6; remove section ---
    tex = _span(tex, r"\section{Complete 15-Step Frozen-Warmup Telemetry}",
                r"\section{Cryptographic Artifact Provenance}",
                r"\section{Cryptographic Artifact Provenance}")
    return tex
