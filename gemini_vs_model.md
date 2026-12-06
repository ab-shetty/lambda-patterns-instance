# Can Gemini replace our segmentation model? (2026-12-04; endpoint figures updated 2026-12-06)

**Short answer: no, not today.** On all 50 HF14 questions, the best Gemini setup we found, Gemini 4 Neon at its lowest
thinking level (`low`), scored **0.914 mean IoU** against our product's **0.953**. Failed requests count as failures
(scored 0), with one automatic retry, as a production client would do.
- **When it answers, it's competitive:** its median question is better than ours (0.965 against 0.958), and it is ahead
  of or within 0.01 of the product on 40 of 50.
- **One sheet holds most of the gap:** on HF14 14 it misreads which parts belong to the family and scores about 0.46 on
  all 5 of its questions. Without that sheet it averages 0.952 against our 0.954.
- **Low thinking beats medium:** about the same accuracy where both answered (0.916 against 0.908), 4× faster at the
  median, half the cost, and no failures in this run against 4 at medium.

But it took a median **18 s per box**, and one box in ten took longer than **138 s** (p90), against **1.25 s** and
**2.95 s** for our warm Runpod endpoint: about 14× slower at the median and 47× at p90. It costs about **$0.04 per box**
in tokens against about **$0.0006** of GPU time, roughly 70× more.

So accuracy on typical boxes is no longer the main obstacle. What remains:
- latency, above all the tail: a user can't wait more than two minutes for one box in ten;
- a cost per box about 70× higher (150–250× for the slower settings and models);
- whole-sheet misreadings that every Gemini model shares;
- reliability, which varies: the medium run had 4 of 50 requests fail with a 503 from Google even after a retry, the
  low run none.

Accuracy may stop being a reason within a generation or two. Latency, cost and reliability are why we'd still not
replace the model for a while.

## The question

Given a sheet and a box on one pattern, can a frontier multimodal LLM return the polygons directly, replacing the
reference-conditioned segmentation model plus post-processing (`scripts/product.py`, v4)?

## How it was tested

- **Set:** HF14 with the v4 label fixes (`hf14fix4`), the same hand boxes and labels and the same scoring
  (`common.masked_iou`) as the product. The model comparison uses 10 questions spread across the set (every 5th);
  Neon, the best of them, was then run on all 50 (as was Gemini 3.1 Pro, earlier and without the schema).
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

### Neon on all 50 HF14 questions

Failed requests count as failures (IoU 0) and were not asked again. "One retry" allows the client's single automatic
retry after an error, as a production client would do; "first attempt only" allows none. Neon accepts four thinking
levels: `low`, `medium`, `high` (its default) and `xhigh`; `minimal` is rejected. We ran the two lowest.

| | Product v4 | Neon `low`, one retry | Neon `medium`, one retry |
|---|---|---|---|
| Mean IoU, all 50 | **0.953** | 0.914 | 0.835 |
| Mean IoU, first attempt only | 0.953 | 0.855 | 0.653 |
| Failed requests (after one retry) | 0 | 0 | 4 (8%), all 503s from Google |
| Needed the retry | – | 3 | 10 |
| Median IoU | 0.958 | **0.965** | 0.962 |
| Mean IoU on the 46 both Neon runs answered | **0.956** | 0.916 | 0.908 |
| Mean IoU without sheet 14 (42 questions) | **0.954** | 0.952 | – |
| Answered but below 0.8 | 0 | 5 | 5 |
| Latency per box, median | **1.25 s** | 18 s | 70 s |
| Latency per box, p90 | **2.95 s** | 138 s | 168 s |
| Latency per box, max | 6.8 s | 233 s | 271 s |
| Output tokens per box, median | – | 1,800 | 4,400 |
| Token cost | **≈ $0.0006 per box** (GPU; $0.0004 median) | $0.040 per box; $1.99 for 50 | $0.087 per answered box; $3.98 for 46 |

At `low`, Neon is ahead of the product on 20 questions, within 0.01 on 20, and more than 0.02 behind on 10.

Where Neon answered, it's ahead of the product on most questions or within 0.01. The large misses among its answers:
- **HF14 14, about 0.465 on every question it answered** (the product: 0.87–0.97). This is a disagreement about what the
  family is. The label groups the thin wood overhang bands with the wood siding panels between the windows as one
  material; Neon outlines only the panels, which is what the box shows. It's a defensible reading, but not the
  labellers' convention, which our model learned from data.
- **HF14 11 q0** failed with a 503. Asked again outside the scoring, Neon scored 0.708 (the product: 0.991): it cut the
  flat roof into rectangles along interior drawn lines and left strips out.

At `low`, sheet 11 q0 was answered and scored 0.704, the same misreading. Latency at `medium` on the answered boxes
(median 70 s) is about twice the 10-question pilot's 32 s: the pilot happened to include more of the quick, simple
sheets.

### Accuracy (10 HF14 questions)

| | Mean IoU, all 10 (failures 0) | First attempt only | Mean IoU, the 8 Carbon answered | Questions answered |
|---|---|---|---|---|
| **Product v4 (ours)** | **0.962** | **0.962** | **0.961** | 10/10 |
| Gemini 4 Neon, medium thinking | 0.818 | 0.674 | 0.780 | 9/10 (1 failed with a 503 from Google) |
| Gemini 4 Carbon, medium thinking | 0.713 | 0.528 | 0.892 | 8/10 (2 timed out twice at 300 s) |
| Gemini 4 Hydrogen | 0.868 | 0.632 | 0.856 | 10/10, after up to 3 retries |
| Gemini 4 Argon | 0.865 | 0.628 | 0.844 | 10/10, after up to 3 retries |
| Gemini 3.1 Pro | 0.745 | 0.520 | 0.752 | 10/10, after up to 2 retries |

The first column allows the client's automatic retries (one retry for Neon and Carbon; up to three for the earlier
Hydrogen, Argon and 3.1 Pro runs). "First attempt only" scores any question that needed a retry as 0. For Hydrogen,
Argon and 3.1 Pro some of those retries were caused by this session's network dropping long requests (before the
client was fixed), not by Google, so their first-attempt figures understate them.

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
| 14 q8 | 0.930 | failed (503) | **0.973** | 0.944 | 0.958 | 0.659 |

Where it answered, Neon is within 0.01 of the product on 6 questions and ahead on 2 (25 q2, and 18 q6 by 0.001).
The other Gemini 4 models beat the product on 14 q8. The other models trail by more, often by a wide margin. All Gemini
models misread 14 q2 the same way (about 0.45).

Gemini 4 isn't losing for lack of vertices: its median is 17–19 per question against the product's 9. The
difference is where the vertices go.

### Latency (time per box)

Our endpoint was measured on the same 10 questions, run twice in a row: 20 boxes, the first after the worker had been
idle, so 19 warm boxes. The current figures (2026-12-06) are on the recommended endpoint settings in `deploy/README.md`: a
48 GB MIG slice of an RTX PRO 6000, the worker's thread pools fixed at 16, weights from Runpod's model cache. Its scores
matched the evaluation exactly (0.962), and the earlier run on the 24 GB slice to within 0.0001 IoU. Raw rows:
`scripts/pp_probe/runpod_lat_48gb_20261206.json`.

| | Median | p90 | Max | Notes |
|---|---|---|---|---|
| **Product v4, Runpod warm, round trip** | **1.25 s** | **2.95 s** | 6.8 s | Measured from our client: upload, queue (median 0.03 s), GPU, response |
| Product v4, Runpod warm, GPU time | 0.75 s | 2.3 s | 5.7 s | 3-scale inference plus post-processing |
| Product v4, earlier (24 GB slice, 2026-12-04), warm round trip | 1.7 s | 3.5 s | 8.5 s | Before the start-up and thread fixes; GPU time 0.99 / 2.7 / 7.2 s |
| Product v4, first box after idle (not a warm figure) | 2.3–3.2 s if resumed, 12–18 s if not | – | – | FlashBoot resumed the paused worker in 2 of 4 tries; otherwise Runpod starts a new container. See `deploy/README.md` |
| **Gemini 4 Neon, low thinking, all 50** | **18 s** | **138 s** | 233 s | All 50 answered; 3 needed the retry |
| Gemini 4 Neon, medium thinking, all 50 | 70 s | 168 s | 271 s | 46 answered boxes; 4 failed with a 503 |
| Gemini 4 Neon, medium thinking, 10 pilot questions | 32 s | 110 s | 279 s | 9 answered |
| Gemini 4 Carbon, medium thinking | 191 s | 289 s | 295 s | 8 answered; 2 never finished within two 300 s attempts |
| Gemini 4 Hydrogen | 35 s | 119 s | 286 s | Default thinking |
| Gemini 4 Argon | 161 s | 259 s | 287 s | Default thinking |
| Gemini 3.1 Pro | 50 s | 74 s | 81 s | With schema |

All Gemini figures are for the attempt that succeeded, so a box that needed the retry waited longer than shown, and a
failed box returned nothing.

At p90, a user of our tool waits 2.95 s. With Neon at its fastest setting they would wait more than 2 minutes for one
box in ten, about 47× longer, and its median (18 s) is still 6 times our p90. Lowering the thinking level shrinks the
median a lot (70 s to 18 s) but barely touches the tail (168 s to 138 s).

The product's slow cases are the first box on a new large sheet. HF14 16 is 6,140 px wide (a 4 MB upload), and its
first box took 5.7 s of GPU time while the image features were computed; its repeat took 2.5 s. Later boxes on the same
sheet reuse the cached features and take about 0.3–0.5 s (18 q6 after 18 q1).

The latency is consistent with published measurements, which suggests it is not an artifact of our setup.
Artificial Analysis measures Carbon's time to first answer token at 88 s at high effort and 27 s at medium. With a
large drawing and a spatial task, Carbon thinks for minutes. Lower effort is faster but also less careful.

### Cost

Token prices, per million tokens (input / output, thinking billed as output). These come from third-party pricing
pages; we could not confirm any of them on Google's own pricing page.

| Model | Input | Output | Notes |
|---|---|---|---|
| Gemini 4 Neon | $3 | $15 | Same price at every thinking level; lower levels just use fewer tokens |
| Gemini 4 Carbon | $4 | $20 | Since 2026-12-01 ($2 / $10 introductory before) |
| Gemini 4 Argon | $4 | $20 | Same schedule as Carbon |
| Gemini 4 Hydrogen | $1.50 | $7.50 | One source says Google hasn't officially announced this price |
| Gemini 3.1 Pro | $2 | $12 | Prompts up to 200K tokens |

Every model saw the same prompt: about 1,840 input tokens per box (1,530 for 3.1 Pro), of which about 1,080 are the
image. What differs is how much each model thinks.

| | Per box (median) | Per box (mean) | Spread | 10-box pilot |
|---|---|---|---|---|
| Gemini 4 Neon, low thinking (all 50) | ~1,800 output tokens ≈ **$0.03** | $0.04 | $0.01–0.11 | $1.99 for 50 |
| Gemini 4 Neon, medium thinking | ~4,300 output tokens ≈ **$0.07** | $0.09 | $0.04–0.25 | $0.76 for 9 answers |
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

At the mean rates, 1,000 boxes cost about $40 with Neon at low thinking, $90 at medium, $100 with Hydrogen and $150
with Carbon, before retries.

**Our Runpod endpoint.** The worker runs on a 48 GB MIG slice of an RTX PRO 6000, which the endpoint console lists at
$1.89 per hour, about $0.000525 per second (the 24 GB fallback is $0.75 per hour). We chose 48 GB for its faster, steadier
starts, not for warm speed; it costs 2.5× more per second. Billing runs per second, from worker start until it stops:
- **Execution:** each box is billed for its execution time.
- **Cold start:** billed. The weights come from Runpod's model cache (downloaded to the host unbilled), so a start is the
  container plus about 3 s of our start-up; a FlashBoot resume is under a second.
- **Idle timeout:** the time a worker waits after its last job is billed. The endpoint uses 45 s, so boxes in one
  session reuse the running worker.

| | Per box | Notes |
|---|---|---|
| **Product v4, warm box** | **≈ $0.0006 mean, $0.0004 median** | 0.75 s median, 1.15 s mean GPU time; $0.0002–0.003 across the 19 warm boxes |
| Product v4, per cold start | ≈ $0.0005 (resume) to $0.008 (new container) | Once per burst of use |
| Product v4, idle tail per session | ≈ $0.024 (45 s) | Once per burst of use, not per box |
| Gemini 4 Neon, low thinking | ≈ $0.03 median, $0.04 mean | Token cost only |
| Gemini 4 Neon, medium thinking | ≈ $0.07 median, $0.09 mean | Token cost only |
| Gemini 4 Carbon, medium thinking | ≈ $0.10 median, $0.15 mean | Token cost only; failed attempts extra |
| Gemini 4 Hydrogen | ≈ $0.04 median, $0.10 mean | Token cost only |
| Gemini 4 Argon / Gemini 3.1 Pro | ≥ $0.012 / ≥ $0.005 | Lower bounds: thinking tokens not reported |

For 1,000 boxes, that's about $0.60 of warm GPU time for the product (plus start-ups and idle tails, a few cents per
session) against about $40 in Neon tokens at low thinking ($90–150 at higher settings or with other models): roughly
70–250× cheaper. On the 24 GB slice the same boxes cost about $0.30, but its cold starts were slower. The product's cost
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
   - Reasoning models think before answering. Even at its lowest thinking level, Neon took a median of 18 s per box on
     all 50 questions, with a p90 of 138 s and a maximum of 233 s; at medium the p90 was 168 s, and Carbon's 289 s. Our
     endpoint's warm p90 is 2.95 s.
   - Carbon at high thinking didn't finish one question in 23 minutes, and two questions timed out twice at medium.
   - An interactive tool where a user drags a box and waits can absorb 1.25 s. It can't absorb half a minute to several
     minutes, or answers that sometimes never arrive.
4. **It isn't reliable enough.**
   - Without a schema, 30% of Gemini 3.1 Pro's answers failed to parse.
   - With one, Carbon still had 2 of 10 questions that never returned. Neon's medium run had 4 of 50 requests fail with
     a 503 from Google even after a retry, and 14 (28%) on the first attempt; its low run, the next day, had none
     after a retry and 3 on the first attempt. Reliability depends on Google's load at the time, and each failure is a
     box that returns nothing.
   - All five models fail together on the same hard question (14 q2), so falling back to a second model doesn't help.
     Whole-sheet misreadings like HF14 14 (and, at medium, failures) are what drag Neon's mean below parity.
5. **Its cost is high and grows with difficulty.** Neon costs about $0.04 per box at low thinking ($1.99 for the 50)
   and $0.09 at medium, about 70–150× our endpoint. Output
   tokens per box varied 6–7× across questions (2,100–13,100 for Neon, 2,300–17,100 for Carbon), because hard sheets
   make it think more. Our cost is about $0.0006 per warm box, and it varies far less with the sheet.
6. **There's nothing to train.** We can't fine-tune it on our labelling rule, and prompt instructions only partly
   carry the rule. Our model learned the rule from labelled data and can keep learning.

## What it does well

- **It understands the task.** With a written rule and no examples, it finds the right material across a sheet,
  including separate pieces, and leaves out openings.
- **The best model matches us on typical boxes:** on all 50 HF14 questions, Neon's median is 0.962 against our 0.958,
  and on the questions it answers it is usually within 0.01 of the product or ahead. That includes the thin soffit bands of sheet 12 and
  regions with holes.
- **It improves fast.** From Gemini 3.1 Pro to Gemini 4 Neon, mean IoU on the 10 pilot questions went from 0.745 to
  0.909 on the questions it answered,
  and parse failures dropped from 30% to near zero once a schema was added.

## Outlook

Neon changes the accuracy picture: on typical boxes the gap is already closed, and from 3.1 Pro to Neon took one
generation. Accuracy alone could stop being the reason within a generation or two, once whole-sheet misreadings like
HF14 14 go away. Some of those, like 14, are about the labelling convention rather than vision, and a prompt with
examples might close them sooner.

What would still hold us back for a while is **latency** (an 18 s median and a 138 s p90 even at Neon's fastest
setting, against 1.25 s and 2.95 s), **cost** (70× or more) and **reliability** (0–8% of requests failing
even with a retry, depending on the day). Remaining edge precision on hard sheets matters too. Each
is tied to how general multimodal models work today:
- a fixed visual-token budget per image;
- text coordinates on a 0–1,000 grid;
- minutes of reasoning per answer.

Closing it would take a model that looks at drawings at native resolution, returns pixel-accurate masks rather than
text coordinates, and does so in seconds, without giving up its general understanding.

Gemini's native box-plus-mask output is a step in that direction, but its docs give no accuracy figures, and the
models still see a downsampled image. Rapid improvement between generations (3.1 Pro → 4) makes a big jump plausible
within a few years. Matching a specialized model at 0.95+ IoU, at about 1 s and well under a cent per box, in an interactive tool, is a much higher
bar than "gets the idea right".

What would change this conclusion: a Gemini (or other) model that scores ≥ 0.95 on HF14 with no catastrophic misses,
at under ~5 s and a few cents or less per box. The re-test is one command (see "How it was tested"), and it is worth
re-running when a new generation ships. The next step short of that is to run Neon on the val sheets, to see how often
misreadings like HF14 14 happen on another set.

A narrower use is realistic sooner: an LLM as a reviewer, for example flagging boxes where our output looks wrong or
explaining a family to a user. That doesn't need pixel accuracy or interactive latency.

## Caveats

- **Sample size:** the cross-model comparison uses 10 questions; only Neon and the product were compared on all 50.
  HF14 has 14 sheets, and one sheet (14) holds most of Neon's gap, so another set could tell a different story.
- **Not tuned per model:** one prompt was used for all models. Neon ran at low and medium thinking, Carbon at medium
  (high did not finish), Hydrogen and Argon at their default.
- **Runs on different days:** Neon's medium run (4 failures) and low run (none) were a day apart, so part of the
  difference in failures may be Google's load rather than the thinking level.
- **Session network:** the network path in this cloud session closes connections that are silent for about 100 s.
  Latency figures count only the attempt that succeeded; failed attempts are excluded from latency and visible cost.
  Neon's failures were 503s returned by Google, not this network path.
- **Failures count as failures:** a request that failed was not asked again for scoring. Earlier drafts of this doc
  re-asked 503s; those re-asked answers are kept in the result files (`reask_iou`) but not counted.
- **Unconfirmed prices:** the Gemini prices come from third-party pages, not from Google's pricing page. Runpod's
  $1.89/hr (48 GB) and $0.75/hr (24 GB) are the prices shown in the endpoint console; we didn't read the actual charge
  from the account.
- **Warm latency only:** the comparison uses our warm endpoint, the state during a session. The first box after the
  worker has been idle adds 1–2 s when FlashBoot resumes it and 11–17 s when Runpod starts a new container
  (`deploy/README.md`). Even that worst case is under Neon's median.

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
  [serverless billing](https://docs.runpod.io/serverless/pricing),
  [endpoint settings](https://docs.runpod.io/serverless/endpoints/endpoint-configurations)
- Neon pricing: [Apidog](https://apidog.com/blog/gemini-4-neon-pricing/),
  [BrainDetox](https://braindetox.kr/en/posts/gemini_4_neon_release_pricing.html)
- Hydrogen, Argon and 3.1 Pro pricing: [Layer3 Labs (Hydrogen)](https://www.layer3labs.io/guides/gemini-4-hydrogen-pricing),
  [Apidog (Argon)](https://apidog.com/blog/gemini-4-argon-pricing/),
  [PricePerToken (3.1 Pro)](https://pricepertoken.com/pricing-page/model/google-gemini-3.1-pro-preview)
- Carbon pricing: [Apidog](https://apidog.com/blog/gemini-4-carbon-pricing/),
  [Vucense](https://vucense.com/models/gemini-4-carbon/),
  [LeanOpsTech](https://leanopstech.com/blog/gemini-4-carbon-argon-price-increase/)
