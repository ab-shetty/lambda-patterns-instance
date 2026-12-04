# Can Gemini replace our segmentation model? (2026-12-04)

**Short answer: no, not today.** On 10 HF14 questions, the best Gemini model, Gemini 4 Neon, scored **0.915 mean IoU**
against our product's **0.962**. On 9 of the 10 it is as accurate as the product (0.965 against 0.962) and beats it on
3. On the tenth it fails badly (0.47), and so does every Gemini model. It took a median **34 s per box** against **1.7 s**
for our warm Runpod endpoint (about 20× slower, with a tail to 279 s). It costs about **$0.08 per box** in tokens
against about **$0.0002** (roughly 400× more).

So the accuracy gap on typical boxes is nearly closed for the best model. What remains:
- shared catastrophic misses;
- latency that is fine for a batch job but slow and unpredictable for a tool where someone drags a box and waits;
- a cost per box two to three orders of magnitude higher;
- reliability.

Accuracy may close within a generation or two. Cost, latency and reliability are why we'd still not replace the model
for a while.

## The question

Given a sheet and a box on one pattern, can a frontier multimodal LLM return the polygons directly, replacing the
reference-conditioned segmentation model plus post-processing (`scripts/product.py`, v4)?

## How it was tested

- **Set:** HF14 with the v4 label fixes (`hf14fix4`), the same hand boxes and labels and the same scoring
  (`common.masked_iou`) as the product. The model comparison uses 10 questions spread across the set (every 5th);
  Gemini 3.1 Pro was also run on all 50.
- **Input:** the full sheet as JPEG with the box drawn on it in red, plus the box coordinates in Gemini's 0–1000
  convention.
- **Instructions:** our labelling rule (the contractor's takeoff from `synth_progress.md`):
  - leave out windows, doors and their trim, openings, trim bands, other materials and fixed cabinets;
  - keep in text, dimension lines, symbols, posts, railings, downspouts, shadows and loose furniture;
  - follow the drawn edges closely.
- **Output:** JSON polygons (outer ring plus holes) in 0–1000 coordinates, constrained by a response schema, at
  `MEDIA_RESOLUTION_HIGH`.
- **Code:** `scripts/pp_probe/llm_seg.py`. Re-run with
  `python3 scripts/pp_probe/llm_seg.py hf14fix4 <model> --every 5 --thinking medium`.

**Models.** Every Gemini 4 model reachable with our key: Carbon (Google's flagship), Argon, Hydrogen (the fastest)
and Neon, plus the previous generation's Gemini 3.1 Pro.
- **Neon and Carbon:** run at `medium` thinking. Carbon at `high` was still unfinished after 23 minutes on a single
  request.
- **Hydrogen and Argon:** run at the default thinking level.

Gemini's segmentation support was checked first:
- **Native output:** the docs describe a native segmentation output (a box plus a mask per object) and say nothing
  about holes.
- **Polygon output:** with explicit instructions, all models returned holes in polygon form, for example 4 holes on
  HF14 18 q6.

## Results

### Accuracy (10 HF14 questions)

| | Mean IoU, all 10 | Mean IoU, the 8 Carbon answered | Questions answered |
|---|---|---|---|
| **Product v4 (ours)** | **0.962** | **0.961** | 10/10 |
| Gemini 4 Neon, medium thinking | 0.915 | 0.901 | 10/10 (1 needed a re-ask after a 503 from Google) |
| Gemini 4 Carbon, medium thinking | 0.713 (failures scored 0) | 0.892 | 8/10 (2 timed out twice at 300 s) |
| Gemini 4 Hydrogen | 0.868 | 0.856 | 10/10 |
| Gemini 4 Argon | 0.865 | 0.844 | 10/10 |
| Gemini 3.1 Pro | 0.745 | 0.752 | 10/10 |

On all 50 questions, product v4 averages 0.953. An earlier full run of Gemini 3.1 Pro without the response schema
scored 0.446: 15 of 50 answers came back as JSON we couldn't parse, and the 35 that parsed averaged 0.637.

### Per question (IoU)

| Question | Product v4 | Neon | Carbon | Hydrogen | Argon | 3.1 Pro |
|---|---|---|---|---|---|---|
| 12 q0 (floor plan, thin soffit bands) | **0.939** | 0.935 | 0.887 | 0.799 | 0.820 | 0.489 |
| 16 q1 | **0.974** | 0.961 | timed out | 0.882 | 0.930 | 0.503 |
| 27 q4 | **0.979** | 0.969 | 0.970 | 0.834 | 0.702 | 0.957 |
| 25 q2 | 0.957 | **0.978** | timed out | 0.948 | 0.966 | 0.929 |
| 18 q1 | **0.947** | 0.941 | 0.936 | 0.941 | 0.934 | 0.892 |
| 18 q6 (with holes) | 0.968 | **0.969** | 0.959 | 0.957 | 0.957 | 0.923 |
| 2 q2 | **0.978** | 0.975 | 0.956 | 0.956 | 0.932 | 0.788 |
| 3 q2 | **0.990** | 0.987 | 0.975 | 0.969 | 0.975 | 0.954 |
| 14 q2 | **0.956** | 0.467 | 0.479 | 0.448 | 0.474 | 0.357 |
| 14 q8 | 0.930 | 0.964 | **0.973** | 0.944 | 0.958 | 0.659 |

Neon is within 0.01 of the product on 6 questions and ahead on 3 (25 q2, 14 q8, and 18 q6 by 0.001). Gemini
beats the product on 14 q8 with every Gemini 4 model. The other models trail by more, often by a wide margin. All Gemini
models misread 14 q2 the same way (about 0.45), and that one question accounts for most of Neon's gap: without it,
Neon averages 0.965 and the product 0.962.

Gemini 4 isn't losing for lack of vertices: its median is 17–19 per question against the product's 9. The
difference is where the vertices go.

### Latency (time per box)

Our endpoint was measured on the same 10 questions, run twice in a row (2026-12-04): 20 boxes, the first after the
worker had been idle. Its scores matched the evaluation exactly (0.962).

| | Median | Range | Notes |
|---|---|---|---|
| **Product v4, Runpod warm, round trip** | **1.7 s** | 1.2–8.5 s | Measured from our client: upload, queue (median 0.03 s), GPU, response |
| Product v4, Runpod warm, GPU time | 0.99 s | 0.48–7.2 s | 3-scale inference plus post-processing |
| Product v4, Runpod first box after idle | 18 s | – | 13 s waiting for the worker; a fully cold worker took ~36 s earlier |
| Gemini 4 Neon, medium thinking | 34 s | 18–279 s | 2 of 10 needed a second attempt; one failed on a 503 from Google and was re-asked |
| Gemini 4 Carbon, medium thinking | 191 s | 91–295 s | Successful attempts only; 2 of 10 never finished within two 300 s attempts |
| Gemini 4 Hydrogen | 35 s | 15–286 s | Default thinking |
| Gemini 4 Argon | 161 s | 52–287 s | Default thinking |
| Gemini 3.1 Pro | 50 s | 12–81 s | With schema |

The product's slow cases are the first box on a new large sheet. HF14 16 is 6,140 px wide, and its first box took
7.2 s of GPU time while the image features were computed. Later boxes on the same sheet reuse the cached features and
take about 0.5 s (18 q6 after 18 q1).

The latency is consistent with published measurements, which suggests it is not an artifact of our setup.
Artificial Analysis measures Carbon's time to first answer token at 88 s at high effort and 27 s at medium. With a
large drawing and a spatial task, Carbon thinks for minutes. Lower effort is faster but also less careful.

### Cost

Token prices, per million tokens (input / output, thinking billed as output). These come from third-party pricing
pages; we could not confirm any of them on Google's own pricing page.

| Model | Input | Output | Notes |
|---|---|---|---|
| Gemini 4 Neon | $3 | $15 | |
| Gemini 4 Carbon | $4 | $20 | Since 2026-12-01 ($2 / $10 introductory before) |
| Gemini 4 Argon | $4 | $20 | Same schedule as Carbon |
| Gemini 4 Hydrogen | $1.50 | $7.50 | One source says Google hasn't officially announced this price |
| Gemini 3.1 Pro | $2 | $12 | Prompts up to 200K tokens |

Every model saw the same prompt: about 1,840 input tokens per box (1,530 for 3.1 Pro), of which about 1,080 are the
image. What differs is how much each model thinks.

| | Per box (median) | Per box (mean) | Spread | 10-box pilot |
|---|---|---|---|---|
| Gemini 4 Neon, medium thinking | ~4,300 output tokens ≈ **$0.07** | $0.08 | $0.04–0.20 | $0.84 |
| Gemini 4 Carbon, medium thinking | ~4,700 output tokens ≈ **$0.10** | $0.15 | $0.05–0.35 | $1.20 for 8 answers |
| Gemini 4 Hydrogen | ~5,500 output tokens ≈ **$0.04** | $0.10 | $0.025–0.49 | $1.02 |
| Gemini 4 Argon | ≥ $0.012 | ≥ $0.014 | – | ≥ $0.14 |
| Gemini 3.1 Pro | ≥ $0.005 | ≥ $0.007 | – | ≥ $0.07 |

How to read the table:
- **Carbon:** the $1.20 excludes attempts that timed out, which are probably billed too. That was 6 attempts in this
  pilot, including the 2 questions that never finished.
- **Hydrogen:** its median is low, but one hard question (HF14 16 q1) used 65,000 output tokens, about $0.49 on its own.
- **Argon and 3.1 Pro: lower bounds.** Their responses report no thinking tokens. A single check call on HF14 18 q1
  returned `thoughtsTokenCount` empty for both, while Hydrogen reported 3,729. Yet Argon took a median of 161 s per
  answer, which suggests a lot of hidden thinking. If that thinking is billed, as it is for the other models, their
  real cost is higher than shown, possibly close to Carbon's.

At the mean rates, 1,000 boxes cost about $80 with Neon, $100 with Hydrogen and $150 with Carbon, before retries.

**Our Runpod endpoint.** The worker runs on a MIG 24 GB slice of an RTX PRO 6000. Runpod lists the 24 GB serverless
class ("L4, A5000, 3090, MIG 24GB") at $0.75 per hour, about $0.00021 per second (pricing page updated 2026-12-03).
Billing runs per second, from worker start until it stops:
- **Execution:** each box is billed for its execution time.
- **Cold start:** billed, including the model download at start-up.
- **Idle timeout:** the time a worker waits after its last job is billed. Runpod's default is 5 s; our README suggests
  ~120 s so boxes in one session reuse a warm worker.

| | Per box | Notes |
|---|---|---|
| **Product v4, warm box** | **≈ $0.0002** | 0.99 s median GPU time; $0.0001–0.0015 across the 20 boxes |
| Product v4, per cold start | ≈ $0.003–0.008 | 13–36 s of start-up, once per burst of use |
| Product v4, idle tail per session | ≈ $0.001 (5 s) to $0.025 (120 s) | Once per burst of use, not per box |
| Gemini 4 Neon, medium thinking | ≈ $0.07 median, $0.08 mean | Token cost only |
| Gemini 4 Carbon, medium thinking | ≈ $0.10 median, $0.15 mean | Token cost only; failed attempts extra |
| Gemini 4 Hydrogen | ≈ $0.04 median, $0.10 mean | Token cost only |
| Gemini 4 Argon / Gemini 3.1 Pro | ≥ $0.012 / ≥ $0.005 | Lower bounds: thinking tokens not reported |

For 1,000 boxes, that's about $0.21 of warm GPU time for the product (plus a few cents of start-ups and idle tails)
against about $80 in Neon tokens ($100–150 with Hydrogen or Carbon): roughly 400–700× cheaper. The product's cost
per box barely changes with sheet difficulty; Gemini's varies 6–7× because hard sheets make it think more.

## Why Gemini falls short

Neon shows the models now get typical boxes right. These are the reasons that still keep it from replacing the model,
roughly in order of weight.

1. **It doesn't see the drawing at full resolution.**
   - Measured: the image counted as about **1,080 tokens** whatever the sheet size. The total input was about 1,840
     tokens on every question, on sheets 1,146–6,140 px on the long side.
   - So a 6,000 px drawing reaches the model as a fixed, small budget of visual tokens, and fine detail (thin trim
     bands, 3–10 px soffit strips, where an edge sits on a drawn line) is not reliably visible to it.
   - Our model runs at three scales up to 5,120 px on the long side and refines edges at native resolution.
2. **It answers in a coarse grid.**
   - Coordinates come back as integers from 0 to 1,000. On HF14 sheets one unit is 1.1–6.1 px, so rounding alone
     moves an edge by up to 0.6–3.1 px.
   - At this accuracy level that matters: a 1 px shift of every edge costs about 0.04 IoU on small sheets
     (`synth_progress.md`), and our visible-error check only tolerates 2 px.
   - A mask head has no such floor.
3. **It's slow, and its speed is unpredictable.**
   - Reasoning models think before answering. Neon took a median of 34 s per box, with a 279 s tail; Carbon took
     minutes.
   - Carbon at high thinking didn't finish one question in 23 minutes, and two questions timed out twice at medium.
   - An interactive tool where a user drags a box and waits can absorb 1.7 s. It can't absorb half a minute to several
     minutes, or answers that sometimes never arrive.
4. **It isn't reliable enough.**
   - Without a schema, 30% of Gemini 3.1 Pro's answers failed to parse.
   - With one, Carbon still had 2 of 10 questions that never returned, and Neon got a 503 from Google on one.
   - All five models fail together on the same hard question (14 q2), so falling back to a second model doesn't help.
     A miss like that is what drags Neon's mean from parity to 0.915.
5. **Its cost is high and grows with difficulty.** Neon costs about $0.08 per box, about 400× our endpoint. Output
   tokens per box varied 6–7× across questions (2,100–13,100 for Neon, 2,300–17,100 for Carbon), because hard sheets
   make it think more. Our cost is about $0.0002 per warm box, whatever the sheet.
6. **There's nothing to train.** We can't fine-tune it on our labelling rule, and prompt instructions only partly
   carry the rule. Our model learned the rule from labelled data and can keep learning.

## What it does well

- **It understands the task.** With a written rule and no examples, it finds the right material across a sheet,
  including separate pieces, and leaves out openings.
- **The best model matches us on typical boxes:** Neon is within 0.01 of the product, or ahead, on 9 of 10 questions,
  including the thin soffit bands of sheet 12 (0.935 against 0.939) and a region with holes (18 q6).
- **It improves fast.** From Gemini 3.1 Pro to Gemini 4 Neon, mean IoU on the 10 questions went from 0.745 to 0.915,
  and parse failures dropped from 30% to near zero once a schema was added.

## Outlook

Neon changes the accuracy picture: on typical boxes the gap is already about closed, and from 3.1 Pro to Neon took one
generation. Accuracy alone could stop being the reason within a generation or two, once the shared misses like 14 q2
go away.

What would still hold us back for a while is **cost** (two to three orders of magnitude), **latency** (tens of
seconds to minutes, against under 2 s) and **reliability**. Remaining edge precision on hard sheets matters too. Each
is tied to how general multimodal models work today:
- a fixed visual-token budget per image;
- text coordinates on a 0–1,000 grid;
- minutes of reasoning per answer.

Closing it would take a model that looks at drawings at native resolution, returns pixel-accurate masks rather than
text coordinates, and does so in seconds, without giving up its general understanding.

Gemini's native box-plus-mask output is a step in that direction, but its docs give no accuracy figures, and the
models still see a downsampled image. Rapid improvement between generations (3.1 Pro → 4) makes a big jump plausible
within a few years. Matching a specialized model at 0.95+ IoU, at 1.7 s and $0.0002 per box, in an interactive tool, is a much higher
bar than "gets the idea right".

What would change this conclusion: a Gemini (or other) model that scores ≥ 0.95 on HF14 with no catastrophic misses,
at under ~5 s and a few cents or less per box. The re-test is one command (see "How it was tested"), and it is worth
re-running when a new generation ships. The next step short of that is to run Neon on all 50 HF14 questions and the
val sheets, to see how often misses like 14 q2 happen.

A narrower use is realistic sooner: an LLM as a reviewer, for example flagging boxes where our output looks wrong or
explaining a family to a user. That doesn't need pixel accuracy or interactive latency.

## Caveats

- **Small sample:** 10 questions per model is a pilot. One shared miss moves a model's mean by about 0.05, so Neon's
  true average on a larger set could land well above or below 0.915.
- **Not tuned per model:** one prompt was used for all models. Neon and Carbon ran only at medium thinking (Carbon at
  high did not finish); Hydrogen and Argon at their default.
- **Session network:** the network path in this cloud session closes connections that are silent for about 100 s.
  Latency figures count only the attempt that succeeded; failed attempts are excluded from latency and visible cost.
- **Unconfirmed prices:** the Gemini prices come from third-party pages, not from Google's pricing page. Runpod's
  $0.75/hr is its public list price for the 24 GB class; we didn't read the actual charge from the account, and the
  endpoint's configured idle timeout wasn't checked.

## Sources

- Gemini API docs: [image understanding and segmentation](https://ai.google.dev/gemini-api/docs/image-understanding),
  [background execution and the Interactions API](https://ai.google.dev/gemini-api/docs/interactions),
  [Batch API](https://ai.google.dev/gemini-api/docs/batch-mode)
- Gemini 4 model positioning:
  [Labellerr](https://www.labellerr.com/blog/gemini-4-models-argon-carbon-hydrogen-and-neon-compared/),
  [MindStudio](https://www.mindstudio.ai/blog/google-gemini-4-model-lineup)
- Carbon latency: [Artificial Analysis](https://artificialanalysis.ai/models/releases/gemini-4-carbon),
  [llm-stats](https://llm-stats.com/models/gemini-4-carbon),
  [Hacker News](https://news.ycombinator.com/item?id=50541790)
- Runpod: [serverless GPU pricing](https://www.runpod.io/serverless/gpu-pricing),
  [serverless billing](https://docs.runpod.io/serverless/pricing)
- Neon pricing: [Apidog](https://apidog.com/blog/gemini-4-neon-pricing/),
  [BrainDetox](https://braindetox.kr/en/posts/gemini_4_neon_release_pricing.html)
- Hydrogen, Argon and 3.1 Pro pricing: [Layer3 Labs (Hydrogen)](https://www.layer3labs.io/guides/gemini-4-hydrogen-pricing),
  [Apidog (Argon)](https://apidog.com/blog/gemini-4-argon-pricing/),
  [PricePerToken (3.1 Pro)](https://pricepertoken.com/pricing-page/model/google-gemini-3.1-pro-preview)
- Carbon pricing: [Apidog](https://apidog.com/blog/gemini-4-carbon-pricing/),
  [Vucense](https://vucense.com/models/gemini-4-carbon/),
  [LeanOpsTech](https://leanopstech.com/blog/gemini-4-carbon-argon-price-increase/)
