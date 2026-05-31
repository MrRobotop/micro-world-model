# Zenodo Upload Kit — H-JEPA Micro-World Models

Copy each field below into the matching box on the Zenodo "New upload" form.
Everything here is tuned for discoverability: clear title, keyword-rich
description, broad + specific tags, and the cross-promotion steps that
actually move views.

DOI: 10.5281/zenodo.20403374
ORCID: 0009-0007-0868-9673

---

## 1. Files to upload

Upload these together so the record is complete and reproducible:

- `HJEPA_Patil_Zenodo.pdf`  ← main file (set as the preview/primary)
- `HJEPA_Patil_Zenodo.tex`  ← LaTeX source
- `paper_figs/` contents (the 6 figure PDFs)  ← so the .tex recompiles
- (optional) a `code.zip` of the `src/` directory  ← big driver of reuse

Tip: records with runnable code and figures get cited and downloaded far
more than a lone PDF.

---

## 2. Resource type

Publication → **Preprint**
(If you prefer, "Journal article" also works, but Preprint signals it is
openly available and tends to surface in more aggregators.)

---

## 3. Title

```
Micro-World Models: Energy-Based Hierarchical Joint-Embedding Predictive Architectures for Continuous Kinematic Planning
```

---

## 4. Authors / Creators

```
Family name: Patil
Given names: Rishabh Ashok
Name (display): Patil, Rishabh Ashok
ORCID: 0009-0007-0868-9673
Affiliation: Independent Research
```

---

## 5. Description (paste as HTML — Zenodo accepts HTML in this field)

```html
<p><strong>H-JEPA</strong> is a hierarchical Joint-Embedding Predictive
Architecture that learns a world model and plans <em>entirely in
representation space</em>, without reconstructing the observation it
predicts. It departs from the I-JEPA and V-JEPA family in three ways:</p>

<ul>
  <li><strong>No EMA target.</strong> The frozen Exponential Moving Average
  target encoder is removed. Context and target encoders are trained jointly,
  and representation collapse is prevented by an explicit
  <strong>Variance-Invariance-Covariance Regularization (VICReg)</strong>
  objective rather than by architectural asymmetry.</li>
  <li><strong>Multi-scale temporal prediction.</strong> Two depths of a
  one-dimensional Vision Transformer feed two predictors: a shallow tap for
  short-horizon kinematics and a deeper tap that forecasts a single
  macro-event 25 frames ahead under temporal dilation.</li>
  <li><strong>Action-conditioned forward dynamics.</strong> Both predictors
  are conditioned on applied forces, so the model answers counterfactual
  questions and can be used for planning.</li>
</ul>

<p>After training, the high-level predictor is frozen and a
<strong>Cross-Entropy Method (CEM)</strong> planner searches action
sequences in the 256-dimensional latent space to reach a goal embedding —
with no reward and no decoding. The model is instantiated on a three-body
bounded kinematic simulator with mass-dependent elastic collisions and
trained for 300 epochs on roughly 49,000 sequences using the Apple Silicon
unified-memory (MPS) backend. The composite objective falls from about 121
to about 40; the variance and covariance diagnostics indicate a
non-degenerate, decorrelated representation; and a linear probe recovers
entity positions from the shallow latent.</p>

<p>This 13-page technical report gives the full architecture, the training
behaviour, the diagnostic protocol, and an appendix with the complete
reference implementation (simulator, encoders, predictors, VICReg loss, CEM
planner, and training loop). It is an open, self-contained study of how
causal physical structure and latent planning can be approached without
generative reconstruction and without a bootstrapped target.</p>

<p><strong>Topics:</strong> world models, JEPA, energy-based models, VICReg,
self-supervised representation learning, representation collapse,
model-based planning, cross-entropy method, Vision Transformer, latent
dynamics, physical reasoning.</p>

<p><strong>Cite as:</strong> R. A. Patil, "Micro-World Models: Energy-Based
Hierarchical Joint-Embedding Predictive Architectures for Continuous
Kinematic Planning," Zenodo, May 2026, doi: 10.5281/zenodo.20403374.</p>
```

Plain-text fallback (if you prefer no HTML): use the first three paragraphs
above with the bullet points written as sentences.

---

## 6. Keywords / Subjects (add each as a separate tag)

Mix of broad terms (for reach) and specific terms (for relevance). Broad
ones bring search traffic; specific ones bring the right readers.

Broad:
```
machine learning
deep learning
artificial intelligence
representation learning
self-supervised learning
neural networks
PyTorch
```

Specific / on-topic (these are what experts actually search):
```
world models
joint-embedding predictive architecture
JEPA
energy-based models
VICReg
variance-invariance-covariance regularization
representation collapse
model-based planning
cross-entropy method
Vision Transformer
latent dynamics
physical reasoning
action-conditioned prediction
self-supervised world model
```

---

## 7. Other metadata

```
License:            Creative Commons Attribution 4.0 International (CC BY 4.0)
                    (most permissive for citation + reuse; maximizes reach)
Language:           English
Version:            1.0.0
Publication date:   2026-05-31
Access right:       Open Access
```

Related identifiers (add if/when available — these create discoverable links):
```
- "is supplemented by"  → GitHub repo URL of the code (recommended)
- "is identical to"     → arXiv ID, if you also post there
- "cites"               → DOIs of VICReg, I-JEPA, V-JEPA (links your work into the graph)
```

Communities (request to add your record — this is a top reach lever):
```
- search Zenodo Communities for: "Machine Learning", "Artificial Intelligence",
  "Self-Supervised Learning", "Computer Vision". Joining relevant communities
  puts the record in front of subscribers.
```

---

## 8. Visibility playbook (do these in order)

1. **Mint and reuse one concept DOI.** Zenodo gives a versioned DOI and a
   concept DOI. Always share the concept DOI (10.5281/zenodo.20403374) so
   views accumulate across future versions instead of fragmenting.

2. **Post to arXiv as well (cs.LG / cs.AI).** arXiv is where this audience
   reads. Link the two with a Zenodo "is identical to" related identifier.
   This single step usually dwarfs every other channel for views.

3. **Publish the code on GitHub** and add it as "is supplemented by." Put the
   Zenodo DOI badge in the README. Code repos pull in practitioners who then
   download the paper.

4. **Write one strong social post** (X/Twitter and LinkedIn) with: a
   one-sentence hook ("A JEPA world model that drops the EMA target and plans
   in latent space"), one figure (the architecture diagram or the loss
   curve), and the DOI link. Tag the topic, not people.

5. **Add it to your ORCID record** and Google Scholar profile. Zenodo can push
   to ORCID automatically once linked; a populated Scholar profile is the
   main long-tail discovery path.

6. **Request inclusion in 2–3 Zenodo Communities** (above). Free reach to
   subscribed readers.

7. **Cross-list keywords consistently** across Zenodo, arXiv, GitHub, and your
   posts. Search engines reward the same terms appearing on linked pages.

8. **Use a clear social-preview image.** Export the architecture figure as a
   PNG and use it as the link preview on social posts; image posts get
   several times the engagement of text-only.

---

## 9. Ready-to-post social blurb (paste-and-go)

> New preprint: "Micro-World Models — H-JEPA." A hierarchical Joint-Embedding
> Predictive Architecture that learns physics and plans in latent space, with
> no generative reconstruction and no EMA target. Collapse is prevented by an
> explicit VICReg energy objective; planning is zero-shot via Cross-Entropy
> search in a 256-d latent. Full code + 13-page report.
> DOI: https://doi.org/10.5281/zenodo.20403374
> #MachineLearning #SelfSupervised #WorldModels #JEPA

---

## 10. One-line summary (for the Zenodo "Additional notes" or a tweet)

> H-JEPA: an EMA-free, VICReg-regularized hierarchical JEPA world model that
> plans in latent space via the Cross-Entropy Method.
