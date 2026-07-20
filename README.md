# How Kimi Scales Open Models — an ELI5

**Three axes to scale a model on, plus two new architectures — the playbook one open-model lab (Kimi / Moonshot AI) is using to close the gap with the closed frontier.**

The bet: an open model — one whose weights you can download, run anywhere, and inspect — can be *just as good* as a proprietary one. But "open" isn't enough; it also has to be **great**. Getting there is about **scaling** — and not just the obvious "train on more tokens" kind. This note is my ELI5 of the clever kinds.

> Prompted by a public talk from the **Kimi / Moonshot AI** team (via a shared transcript). Explanations and diagrams here are my own, grounded in their published work ([Moonshot AI on GitHub](https://github.com/MoonshotAI)): the Muon-at-scale (Moonlight) report, the Kimi K2 report (MuonClip), Kimi Linear, Kimi K2.5, and Attention Residual. Benchmark numbers are theirs, attributed; corrections welcome.
>
> **Related notes:** [How vLLM works & KTransformers →](https://github.com/wilsonwu-ai/inference-engineering) · [Agent Swarms →](https://github.com/wilsonwu-ai/agent-swarms)

---

## The frame: scale on three axes, not one

Everyone knows the first scaling law: more training tokens → lower loss → more intelligence. The interesting move is to scale on **three** axes at once:

```mermaid
flowchart TD
    G["Goal: an open model that is also state-of-the-art"] --> S["Scale on three axes"]
    S --> A1["1. Token efficiency — more intelligence per token"]
    S --> A2["2. Context length — longer memory per agent"]
    S --> A3["3. Agent swarms — more agents working in parallel"]
```

And a reframe worth pausing on: **token efficiency isn't just about saving compute — it raises the *ceiling* of intelligence.** Here's why. High-quality training data is *finite* — the world only has so much good text. If a new method squeezes 2× the learning out of each token, then a fixed pile of, say, 50T good tokens now teaches the model as much as 100T would have. When data is the bottleneck, efficiency *is* capability.

Let's take the three axes one at a time.

---

## Axis 1 — Token efficiency: Muon + QK-Clip

### Muon: don't take redundant steps

Every optimizer decides *how* to nudge the weights after seeing a batch. The default, **Adam**, nudges each weight somewhat independently. **Muon** does something different: it takes the accumulated **momentum** and **orthogonalizes** it (via a few cheap Newton–Schulz iterations), pushing the update toward a *semi-orthogonal* matrix — which equalizes its singular values so a few dominant directions can't swamp the step. Every direction gets a comparable-size nudge instead of the update piling onto the same few.

```mermaid
flowchart LR
    D["A fixed pile of high-quality data"] --> ADAM["Adam: standard updates"]
    ADAM --> I1["intelligence X"]
    D --> MUON["Muon: orthogonalized updates (each step learns something new)"]
    MUON --> I2["~2X the effective data (same loss from ~half the tokens) — their result"]
```

ELI5: imagine a study group where everyone reviews slightly different material instead of all cramming the same chapter — you cover more ground per hour. In the team's experiments, swapping Adam for a properly-tuned Muon roughly **doubled token efficiency**. Making it work at scale took two fixes: adding **weight decay**, and a scale factor so Muon's update magnitudes **match Adam's RMS** (otherwise layers train unevenly) — plus a distributed implementation that shards the optimizer across the GPU cluster so it fits in memory.

### QK-Clip: a governor so the engine doesn't blow up

Scale Muon up and a new problem appears: the **attention logits explode**. The max logit (the raw `query · key` score before softmax) blows up — the K2 report already sees it rocket past **~1,000 at mid-scale** (and it only worsens with size), so training destabilizes. (That **~100** isn't an observed "healthy range" — it's the ceiling **τ** that QK-Clip pins the max logit under.)

**QK-Clip** is the governor. Each step, for every attention head, it checks the max logit; if a head is running too hot, it **scales that head's query and key projections down** to cap the score in a safe range.

```mermaid
flowchart LR
    A["attention head computes Q and K"] --> L["max logit = Q dot K"]
    L --> C{"running too hot?"}
    C -->|"yes, over threshold"| CLIP["scale down this head's Q and K weights"]
    C -->|no| OK["leave as-is"]
    CLIP --> STABLE["logits stay bounded -> stable training"]
    OK --> STABLE
```

The elegant part: it clips the *cause* (the projection weights of the offending head), not the loss — so the training loss is **essentially unaffected** (no spikes, no degradation) while the max-logit metric gets pinned to a safe ceiling. **Muon + QK-Clip = "MuonClip,"** and it's what let them train a **1-trillion-parameter** model (Kimi K2) stably — the first *trillion-parameter*-scale Muon run, by their account (Moonlight had already scaled Muon to ~16B).

---

## Axis 2 — Context length: Kimi Linear

### Why long context matters, and why it's hard

Transformers beat old LSTMs at long context for a subtle reason. The talk framed the intuition this way: an LSTM's per-token loss tends to *saturate* with distance — it can't really use tokens far back — while a transformer's **keeps dropping** the deeper into the context you go. That's what makes "read this whole codebase" or "run an agent for hours" possible. But full attention is expensive: its cost grows with the square of the sequence length, so million-token contexts get brutal.

### Kimi Delta Attention: per-channel forget knobs

Linear attention is the cheap alternative — it keeps a **fixed-size memory** it updates as it reads, instead of re-attending to everything. The catch in KDA's direct predecessor, **Gated DeltaNet**: its "forget" gate is a **single per-head decay** — one rate for the whole head, so all feature channels forget together. Each step you either keep almost everything or forget almost everything — you can't hold *some* things long-term while refreshing *others*.

**Kimi Delta Attention (KDA)** replaces that one knob with a **per-channel** knob — a diagonal decay matrix, one rate per feature dimension:

```mermaid
flowchart TD
    subgraph OLD["Gated DeltaNet: ONE forget knob per head"]
        o1["every channel decays at the same rate — all-or-nothing"]
    end
    subgraph KDA["Kimi Delta Attention: a forget knob PER channel"]
        k1["channel A: decay slowly — hold long-range facts"]
        k2["channel B: decay fast — refresh with new info"]
        k3["channel C: somewhere in between"]
    end
```

Now the model can park a name or a variable in a slow-decaying channel for thousands of tokens while fast channels churn through local detail. More expressive, same cheap cost. And crucially it's implemented with a **chunkwise-parallel** formulation that's **exact** (not an approximation) and maps well onto GPUs.

They don't go pure-linear, though — they **interleave**: roughly **three KDA (linear) layers for every one full-attention layer**, to keep the best of both.

```mermaid
flowchart LR
    L1["KDA (linear)"] --> L2["KDA (linear)"] --> L3["KDA (linear)"] --> F1["Full attention"] --> L4["KDA (linear)"] --> more["... repeat the 3:1 pattern ..."]
```

The result they report: the **first architecture to beat full attention across the board** — short context, long input, *and* long output — while being far cheaper at 1M-token scale.

---

## Axis 3 — Agent swarms

The third axis isn't inside one model — it's how many models you run. Instead of one agent grinding a hard task serially, an **orchestrator** spawns a **swarm of sub-agents** that work in parallel, then aggregates their results — exactly like a company where a lead decomposes a project across specialists.

```mermaid
flowchart TD
    O["Orchestrator (main agent)"] -->|spawn| S1["Sub-agent: research"]
    O -->|spawn| S2["Sub-agent: write code"]
    O -->|spawn| S3["Sub-agent: fact-check"]
    S1 --> AGG["Aggregate + refine"]
    S2 --> AGG
    S3 --> AGG
    AGG --> O
```

The clever bit is *training* the orchestrator with RL to actually parallelize instead of quietly collapsing back to one agent. Three reward terms, whose weights **decay** over training:

| Reward | What it fixes |
|---|---|
| **Instantiation** | Rewards spawning sub-agents — prevents "serial collapse" (defaulting to a single agent). |
| **Finished** | Rewards sub-tasks that actually *complete* — stops the model from spawning a pile of pseudo-tasks it never finishes. |
| **Outcome** | The usual signal: did the whole task succeed? |

*(I wrote up the swarm pattern itself, with runnable code, in a [separate repo →](https://github.com/wilsonwu-ai/agent-swarms).)*

---

## Putting it together: Kimi K2.5

Stack all three axes and you get their release, **Kimi K2.5**. Two things stand out.

**Early fusion.** Most open models bolt vision onto a finished text model *after* the fact (late fusion). K2.5 mixes vision and text tokens **from token zero** into one shared representation space:

```mermaid
flowchart LR
    subgraph LATE["Late fusion (the old way)"]
        t1["train on text (~20T tokens)"] --> v1["then bolt on vision (~2T tokens)"]
    end
    subgraph EARLY["Early fusion (Kimi K2.5)"]
        e1["mix vision + text tokens from day 0"] --> e2["one shared space; the modalities enhance each other"]
    end
```

Because the modalities share a space, surprising things emerge: they report that **vision training improves text scores**, and that a **strong text base lifts vision** so well they used **no dedicated vision SFT data** — text SFT plus joint RL over both modalities reached *competitive* vision scores. That mutual lift is the payoff of fusing early, and it's what enables tricks like turning a video directly into a styled website.

**Stability at scale.** Thanks to MuonClip, they report a **~30-trillion-token** training run with **no loss spikes** — the boringly-smooth curve that lets you trust the base model underneath.

---

## The sneak peek: Attention Residual

Their next-gen idea attacks a primitive nobody questions: the **residual connection**. Since ResNet (2015), every deep net computes layer *L* as "the previous layer plus a tweak" — but it only ever looks at the layer *directly* before it.

There's a lovely framing (Ilya's): a residual connection is just an **LSTM rotated 90°** — a recurrent net running down the *depth* of the network instead of across time. So the natural question: if attention beat LSTM in the *time* dimension, what if we put **attention in the *depth* dimension too?**

**Attention Residual** does exactly that. To compute the current layer, instead of only adding the previous layer, the model **attends over *all* previous layers' hidden states** and picks which past layers matter:

```mermaid
flowchart TD
    subgraph STD["Standard residual"]
        s1[Layer 1] --> s2[Layer 2] --> s3[Layer 3] --> s4["Layer 4 sees only Layer 3"]
    end
    subgraph AR["Attention Residual"]
        a1[Layer 1] --> AT["Layer 4 attends over ALL earlier layers"]
        a2[Layer 2] --> AT
        a3[Layer 3] --> AT
    end
```

Doing this for *every* layer would be expensive, so **Block Attention Residual** groups layers into blocks: plain residuals *inside* a block, attention-residual *between* blocks. They report a **1.25× compute-equivalent advantage** (about **+25% token efficiency** — 50T good tokens doing the work of ~62.5T), validated on a Kimi Linear 48B MoE with under 4% training overhead and under 2% inference latency, plus lower validation loss and gains on GPQA / math / HumanEval. Single-lab and not independently reproduced — but now written up in a standalone report ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031), [MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals)).

---

## Why this matters if you build *with* AI

I don't train frontier models — I build products on top of them. Here's what this playbook changes for me:

- **Open frontier models are catching up for structural reasons, not hype.** Optimizer (MuonClip) × attention (Kimi Linear) × depth (Attention Residual) × agent swarms are **multiplicative** gains. When the pieces compound, "open is a generation behind" stops being safe to assume — which changes what I'm willing to *build on*.
- **Efficiency = capability, so watch efficiency claims like capability claims.** "2× token efficiency" or "+25%" aren't infra footnotes; against a finite-data ceiling they're raw intelligence. A model's *efficiency* story now tells me something about its *ceiling*.
- **Long context + agent swarms are the substrate for agentic apps.** The stuff I actually build — long-running agents, whole-codebase reasoning, parallel research — is precisely what Kimi Linear (cheap million-token context) and trained swarms (parallel sub-agents) exist to enable. This is the engine room under "agentic AI."
- **The meta-lesson is the best part: rigor beats cleverness now.** They went back and *beat* three "settled" primitives — Adam (2014), full attention, residuals (2015) — not with a flash of genius but because the modern **scaling ladder + benchmark suite** lets you test a bold idea at real scale and *know* if it worked. That's the mindset I want: don't trust a clever idea, run it at scale and measure. It's the same instinct behind the [adversarial accuracy reviews](https://github.com/wilsonwu-ai/inference-engineering) I run on my own notes before publishing.

Honest caveat: several headline numbers here (2× efficiency, +25%, "first to beat full attention") are the team's own reported results, not something I've independently reproduced — read them as strong claims from a strong lab, not settled fact.

---

## Credits & further reading

- **Prompt:** a public talk from the **Kimi / Moonshot AI** team (shared transcript).
- **Their work** ([github.com/MoonshotAI](https://github.com/MoonshotAI)): Muon-at-scale (Moonlight) · Kimi K2 report (MuonClip) · Kimi Linear · Kimi K2.5 · Attention Residual ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031)).
- **Foundations referenced:** Kaplan et al. (scaling laws) · Muon (Keller Jordan) · Gated DeltaNet · ResNet (He et al., 2015).

*ELI5 by [Wilson Wu](https://www.linkedin.com/in/wilson1wu/) — operator learning to build with AI. [github.com/wilsonwu-ai](https://github.com/wilsonwu-ai). Explanations are mine and grounded in the cited work; benchmark figures are the original authors'. Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*
