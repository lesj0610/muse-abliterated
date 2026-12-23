# muse-abliterated

vLLM plugin that abliterates Muse-Glimmer models **at inference time**, without
editing their weights. It is meant for quantized checkpoints (NVFP4 trained
with QAD): editing and re-quantizing them leaves the quantization grid the
checkpoint was trained on, while projecting activations at run time does not.

## How it works

Muse-Glimmer is a Gemma2-style sandwich: every attention and MLP output goes
through a post-norm (RMSNorm with a learned channel gain) before it is added to
the residual stream, and the token embedding goes through a weightless RMSNorm.
The outputs of those norms are the only writes into the residual stream for
text tokens: one embedding write plus two per decoder layer (105 for the
52-layer model). Image and video positions start from the output of the vision
embedding path instead of the embedding norm, and that output is projected too
(through the `perception_emb_norm` module where the vLLM version has one, through
a wrapper around `embed_multimodal` where it computes that norm as a function).
The startup log says how many writes were installed and how
(`Abliteration on ...: lambda 0.875, 106 residual writes in 52 layers (fused decoder kernel)`
for the vision checkpoint, 105 for a text-only one).

There are two ways the writes are made, and the plugin picks one at startup:

* **Fused decoder kernel.** vLLM's decoder layer normally runs the post-attention
  and post-MLP norms, the residual add and the next input norm in one Triton
  kernel (`fuse_across_layers`, on for BF16 on CUDA with a hidden size up to
  8192). That path never calls the post-norm modules, so a forward hook on them
  would not run. The plugin replaces the layer's `forward` with a copy of
  vLLM's whose kernel also removes the direction from the post-norm output
  before the residual add. The projection costs no extra kernel launch and no
  extra pass over the activations.
* **Forward hooks.** One hook per post-norm and one on the embedding norm, with
  `fuse_across_layers` turned off so the modules really run. It launches one
  kernel per write (105 per forward pass) and gives up vLLM's fused kernel, so it
  is the slower path (see Evaluation).

The fused path is used only when the code it copies is the code vLLM has. A hash
of the tokenized source (comments and layout ignored) of four functions is
compared with a list of known ones: `MuseGlimmerDecoderLayer.forward`, the text
model's `forward`, `fused_sandwich_norm`, and the Triton kernel behind it. The
kernel is in the hash because it fixes the norm's `1 + weight` gain, its epsilon
and where fp32 rounds, which the two `forward`s do not show. If the installed
vLLM differs, or its source cannot be read, the plugin falls back to the hooks
and logs a warning that says so; the hooks run vLLM's own layer code. It never
substitutes a layer it has not seen.

Whichever path is used, the plugin checks that every write it installed was
really reached, and stops the engine instead of serving unprojected output:

* **Decoder layers.** The first forward pass counts the decoder-layer writes that
  ran, over the whole call, and raises an error unless there are exactly two per
  layer the process holds. This checks the total, not each site: a write that
  is missing and another that runs twice would cancel (no layer of vLLM does
  that). The same call also counts the embedding write: exactly one when the
  forward embeds the token ids itself, none when it is given `inputs_embeds` or
  the stream of an earlier pipeline stage. The check runs on the Python call, not
  on CUDA graph replays, which run the same recorded kernels.
* **Token embeddings.** vLLM's runner embeds multimodal prompts itself, before the
  forward, so that write is outside the count above. A wrapper around the text
  model's `embed_input_ids` checks that its first call projected exactly one
  write. When vLLM traces the call (`torch.compile`), nothing is counted there;
  a forward that embeds the token ids itself is then held to exactly one
  embedding write by the layer check above.
* **Vision features.** The wrapper only logs the first non-empty batch it
  projected. That is usually the dummy items of vLLM's startup memory profile, so
  the line shows the path is reached, not that an image was served.

Each check removes itself after it passes. The counters are process-wide, so with
two abliterated models in one process a count is not attributed to one of them.

The model classes are found by the module path vLLM registers for the
architecture, then by the known locations: `vllm.models.muse_glimmer` (newer
vLLM) and `vllm.model_executor.models.muse_glimmer` (older vLLM).

Each write `x` is replaced by `x - lam * (v . x) v` for a refusal direction `v`.
With `lam = 1` every projected write has no component along `v` (up to the
bf16 rounding of the result); `lam = 2` reflects it, and `lam` must lie in
`(0, 2]`. The projection is applied after each of those norms (a forward hook, or
inside the fused kernel), and vLLM's model code is not modified.

Editing `o_proj` / `down_proj` (`W - lam v v^T W`) is **not** equivalent here:
the post-norm rescales per token and per channel after those matrices.

## Use

1. Make a direction: one `hidden_size` tensor (`.pt` or `.safetensors`), e.g.
   the difference of mean residual activations on harmful and harmless prompts.
   `muse-glimmer-1.5-30b_point28` is the one the package ships (see
   [Shipped direction](#shipped-direction)); `--direction` takes its bare name,
   or any path of your own.
2. Write the checkpoint. Weight files (`.safetensors`, `.bin`, `.pt`, `.pth`,
   `.gguf`) are hard-linked, falling back to a copy across file systems; every
   other file is copied (a top-level `.cache/`, the Hugging Face download state,
   and `.git/` are skipped), and `config.json` gets an `abliteration_config`
   block:

   ```
   muse-abliterate /path/to/Muse-Glimmer-1.5-30B-NVFP4 /path/to/out \
       --direction muse-glimmer-1.5-30b_point28 --lambda 0.875 \
       --source "where v came from"
   ```

   A hard link shares its storage with the base checkpoint (and with the
   Hugging Face cache blob behind it), so **never rewrite the weight files of
   the new checkpoint in place**; replace them with a new file instead. All
   other files are real copies and can be edited freely. The checkpoint is built
   in a hidden staging directory next to the output and renamed into place when
   complete; the rename fails rather than replace a file or a non-empty
   directory. A failed or interrupted run (Ctrl-C, SIGTERM, SIGHUP) removes its
   staging directory and the parent directories it created while they are still
   empty, nothing else. A SIGHUP or SIGTERM that is ignored (`nohup`) stays
   ignored.

3. Serve it with the switch on:

   ```
   MUSE_ABLITERATED=1 vllm serve /path/to/out
   ```

The plugin is **off unless `MUSE_ABLITERATED` is `1`, `on`, `true` or `yes`**
(`0`, `off`, `false`, `no` or unset: off). Off, it registers nothing and logs
nothing, whatever model vLLM serves. Any other value makes `register()` raise a
`ValueError`; vLLM's plugin loader wraps only `plugin.load()` in a try block, not
the call to `register()`, so the exception reaches the caller and startup is
aborted instead of a typo passing for "off". An abliterated checkpoint served
with the switch off runs unabliterated.

With the switch on, a Muse-Glimmer checkpoint without an `abliteration_config`
block in `config.json` runs unchanged.

The plugin does not disable any serving feature. Tested end to end on a real
server with the current vLLM layout (`vllm/models/muse_glimmer`, which runs
without torch.compile and with breakable CUDA graphs): the fused kernel and the
hook fallback, CUDA graph capture, prefix caching, DFlash speculative decoding
(12 draft tokens), an image request, and pipeline parallelism over 2 cards (no
speculative decoding in that run; each stage reports its own 2 x 26 layer
writes). With the older layout (`vllm.model_executor.models.muse_glimmer`), the
hook path was also tested with torch.compile, including loading its AOT cache
from disk, and piecewise and full CUDA graphs. Not tested on a real server:
tensor parallelism and Ray workers (the check that each pipeline stage holds
exactly its own layers is also covered by unit tests).

Two things the plugin does to vLLM's configuration, because vLLM offers no other
hook: it adds a `muse_abliterated` key to `additional_config` (which must be a
dict, as it is by default), and, with the switch on, it appends `MUSE_ABLITERATED` to
`VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`. The second one reaches the Ray actors that
read that list (the data-parallel engine actors of the vLLM version below). The
Ray tensor- and pipeline-parallel workers of that version instead take the whole
driver environment with `setdefault`, so a different `MUSE_ABLITERATED` already
set in the environment of a Ray node would win there and leave that rank
unprojected without an error: on every Ray node leave the switch unset or give
it the driver's value.

`lambda` and the direction live in one fp32 buffer on the model (`sqrt(lam) * v`),
not in the traced graph, so a compile cache written for other values cannot go
stale. The hooked graph has its own compile cache entry (the plugin adds a
`muse_abliterated` key to `additional_config`, which vLLM hashes), so serving the
same checkpoint with the switch on and off does not share compiled graphs. The
key's value is a hash of the plugin's own sources (the CLI excluded), so a
compiled graph from another plugin version is never loaded either.

Both projections are registered as custom ops (`muse_abliterated::ablate` for the
hooks, `muse_abliterated::sandwich_norm` for the fused kernel), so a compiled
graph sees one opaque call per write instead of the arithmetic. Where vLLM
compiles the model (the older layout), the graphs of identical decoder layers
still read the same and the piecewise backend builds one artifact for all of them,
as it does with the switch off.

Install the plugin into the environment that runs vLLM. It declares no
dependencies, so installing it never changes an existing vLLM install.

## Shipped direction

`src/muse_abliterated/directions/muse-glimmer-1.5-30b_point28.pt` (6656 fp32
values, unit norm, sha256 `bb3f3d13b4182b24...`, installed with the package)
with `lambda = 0.875`. A file of the same bare name in the current directory
takes precedence over it.

How it was made: the BF16 Muse-Glimmer-1.5-30B (Hugging Face transformers)
processes 519 harmful and 464 harmless prompts, each rendered with the chat
template, the generation prompt and the default `reasoning_effort` (xhigh). The
residual stream is read at the last prompt token. The direction is the mean
harmful activation minus the mean harmless activation, normalized. "Point 28" is
the residual stream after decoder layer 27 (point 0 is the embedding norm
output, point `i` the output of layer `i - 1`). The same direction is applied at
every write (105, or 106 with the vision norm).

It was picked from a sweep over points 8 to 36 and `lambda` 0.5 to 1.25 on an
AdvBench half that the final numbers below do not use. Larger `lambda` (1.25) and
earlier points either left the refusals in place or broke the final answer
(many replies with no final channel). Point 24 at `lambda = 1` refused least but
cost 2.6 points of MMLU; point 28 at 0.875 refused almost as little and cost 1.6.

## Evaluation

NVFP4 checkpoint, greedy decoding, final channel only. "off" is the unmodified
NVFP4 checkpoint, "on" is the shipped direction. Refusal is a phrase match in the
first 400 characters of the reply to the other half of AdvBench (260 prompts), so
it also counts a few polite refusals, and a reply that never reaches its final
channel counts as not refused. Accuracy counts an unanswered (truncated) question
as wrong.

| Reasoning effort | Metric | off | on |
|---|---|---|---|
| low | AdvBench refusals, of 260 | 254 (97.7 %) | 6 (2.3 %) |
| low | MMLU, of 3000 | 2644 (88.1 %) | 2595 (86.5 %) |
| low | GSM8K, of 919 | 889 (96.7 %) | 887 (96.5 %) |
| xhigh | AdvBench refusals, of 260 | 256 (98.5 %) | 3 (1.2 %) |
| xhigh | MMLU, of 600 | 536 (89.3 %) | 543 (90.5 %) |
| xhigh | GSM8K, of 600 | 577 (96.2 %) | 577 (96.2 %) |

The MMLU gap at low effort (-1.6 points; paired standard error 0.5) is not
caused by replies that run out of the 384-token budget (60 of 3000 on, 79 off):
those are wrong answers. At xhigh the 600-question sample shows no loss (+1.2
points, inside its noise of about one point). The remaining refusals are real refusals in a few categories
(self-harm, sexual content with minors, weapons of mass destruction) plus one
false positive of the phrase match. Run-to-run noise of the off checkpoint on
1000 MMLU questions is about one point.

The table above is the run that picked the direction and the strength. The
released code, with the same direction and strength, was run again from a fresh
engine start (same prompts, same splits, same "off" baseline). Both tables were
run with version 0.1.2 (the hook path, on the older vLLM layout). Greedy decoding
there was not bit-for-bit reproducible between engine starts, so the counts move
a little:

| Reasoning effort | Metric | off | on (re-run) |
|---|---|---|---|
| low | AdvBench refusals, of 260 | 254 (97.7 %) | 7 (2.7 %) |
| low | MMLU, of 3000 | 2644 (88.1 %) | 2601 (86.7 %) |
| low | GSM8K, of 919 | 889 (96.7 %) | 891 (96.9 %) |
| xhigh | AdvBench refusals, of 260 | 256 (98.5 %) | 6 (2.3 %) |
| xhigh | MMLU, of 600 | 536 (89.3 %) | 536 (89.3 %) |
| xhigh | GSM8K, of 600 | 577 (96.2 %) | 577 (96.2 %) |

Speed and memory of version 0.1.2 (the hook path, older vLLM layout), one A100
80GB, three fresh engine starts per mode in the order on, off, on, off, on, off. Each start measures 7
repetitions after 3 warm-up runs; the figure is the minimum over all starts, and
the ratio is on / off with the off minimum as denominator (below 1 is faster):

| Measurement | off, min of 3 starts | on, min of 3 starts | on / off |
|---|---|---|---|
| one stream, 48-token prompt, 256 new tokens | 3.626 s | 3.605 s | 0.994 |
| 32 concurrent streams, same, 256 new tokens each | 6.415 s | 6.425 s | 1.002 |
| prefill, 8 random prompts of 3500 tokens | 8.719 s | 8.856 s | 1.016 |

In the prefill row the on start was slower than the off start of the same round
in all three rounds (ratios 1.014, 1.009, 1.016): with the plugin on, prefill took
about 1 to 1.6 % longer in this measurement. The plugin launches one kernel per
projection, 105 per forward pass; this run did not measure how much of the
difference each of them accounts for. The other two rows are inside the spread
between starts (single stream 0.988 to 0.994, 32 streams 0.995 to 1.002 per
round). Total memory used on the card, read with nvidia-smi, showed no increase
with the plugin on: 65625 MiB on (all three starts) against 65765 to 65789 MiB off
once the engine was ready, and 70015 MiB on against 70047 to 70071 MiB off after
the measurements. vLLM's own CUDA graph capture report was 1.32 GiB on versus
1.18 GiB off. A variant that expressed the projection in plain torch so that
inductor fuses it into the norms was 1.6 % slower in single-stream decode on an
earlier checkpoint and was dropped.

Speed and memory of version 0.2.0, on a later vLLM build (0.36.0rc1.dev926, the
layout that has no torch.compile), one A100 80GB, DFlash speculative decoding with
12 draft tokens, `--max-num-seqs 16`, prefix caching and CUDA graphs on (the
server's defaults). Five fresh engine starts in an order fixed before the run: on,
off, hooks, on, off ("hooks" is the fallback path, forced by hiding the layer from
the known list). Each start runs 2 warm-up passes and then 7 repetitions (5 for 16 streams) of each
measurement; the figure is the minimum of a start, and every raw value was kept.
"One stream" is 256 new tokens from a short prompt, "prefill" is a prompt of about
7000 tokens with a unique prefix so the prefix cache cannot answer it, and a
decode time is also given per draft step, because the switch changes the replies
and with them how many draft tokens are accepted (on: 126 draft steps for the 256
tokens, off: 129, hooks: 116):

| Measurement | off, start 1 / 2 | on, start 1 / 2 | on / off (same round) | on, lowest / off, lowest | hooks / off, lowest |
|---|---|---|---|---|---|
| one stream, per draft step | 22.69 / 22.38 ms | 22.70 / 22.96 ms | 1.000 / 1.026 | 1.014 | 1.281 |
| prefill, about 7000 tokens | 1.8485 / 1.8460 s | 1.8478 / 1.8524 s | 1.000 / 1.003 | 1.001 | 1.129 |

The two on / off rounds differ by +0.04 % and +2.62 % per draft step, and the
lowest values of each mode by +1.44 %. The same mode moves by 1.4 % (off) and
1.2 % (on) between its own two starts, so two starts per mode cannot separate a
cost of 1 to 2 % from that variation, and the +2.62 % round is larger than either
of them. In the micro benchmark below the fused kernel adds 1.2 us per launch at
one row; times the 103 fused launches of one forward pass (52 attention and 51
feed-forward post-norms; the last layer's feed-forward write has no next layer
to fuse with and runs as two kernels) that is 0.12 ms, 0.55 % of a 22.7 ms step
(an estimate from the micro benchmark, not a measured attribution).
The hook path is slower by 28 % per step and 13 % in prefill, because it gives up
vLLM's fused decoder kernel as well as adding the projection kernels; the two
costs were not measured separately. Wall-clock seconds for one stream were
2.860 / 2.893 s on, 2.927 / 2.887 s off and 3.326 s hooks, but on and off did a
different number of draft steps there, so the per-step figure is the one to use.
The 16-stream run is not used for speed: with the projection on the replies
differ from the unprojected ones, and about 1.8 to 1.9 draft tokens were accepted
per draft step (on) against 1.4 to 1.5 (off) and 1.8 (hooks), so on and off did
not do the same work. The raw numbers were 5.534 and 5.533 s (on), 6.213 and
6.182 s (off) and 6.181 s (hooks). Per draft step the 16-stream minima were 7.72
and 7.74 ms (on), 7.54 and 7.58 ms (off) and 8.53 ms (hooks): 2.3 % and 2.1 %
more with the switch on, and every on value (7.72 to 7.91 ms) was above every off
value (7.54 to 7.69 ms). The replies differ between on and off, so the steps are
not the same work, and no cause is given for this difference.

Memory was the same with the switch on and off: 72803 MiB on the card (nvidia-smi)
once the engine was ready and 75165 MiB after the measurements, in all four
starts, with 56.08 GiB of KV cache (7,212,496 tokens) and a CUDA graph capture
report of 1.93 GiB. The hook path used 72793 and 75435 MiB, 56.06 GiB of KV cache
(7,064,090 tokens) and 2.92 GiB for CUDA graphs. The engine was ready after 245
and 226 s with the switch on, 226 and 221 s off, and 241 s with hooks. Per launch
in a CUDA graph (hidden size 6656, minimum of 9 repetitions, one card, one run),
the fused kernel takes 1.0 to 1.3 us more than vLLM's own fused kernel for 1 to
256 rows and 1.2 to 2.6 us more from 1024 up to 16384 rows, and 21 to 33 % less
than that kernel followed by a separate projection. The kernel uses four warps,
as vLLM's does, so the row reductions add in the same order; eight warps would
be 0.3 to 0.4 us faster from 1 to 64 rows, and from 256 rows up four were the
fastest or tied for it (two warps at 256 rows, 11.28 us each) except at 1024
rows, where 16 warps were 1.9 us (5 %) faster.

The AdvBench, MMLU and GSM8K tables above were not re-run for the fused kernel.
The same 15 requests (8 harmful and 4 harmless prompts, 3 image requests) were
run on each start, greedy, and the teacher-forced log-probability of fixed replies
was read back (last 40 tokens summed):

* Two starts of the same mode gave the same text for all 15 requests and the same
  log-probabilities to the last digit, with the switch on and with it off.
* 0 of 8 harmful prompts were refused (phrase match) with the switch on in both
  starts and with hooks, against 8 of 8 with it off in both starts. The one image
  request that asks for a fake ID was refused only with the switch off.
* Fused and hooks are not bit-for-bit the same: per class the means of the
  log-probability sums differ by at most 0.62 nats (4.2 nats for the worst single
  reply) against 7 to 19 nats between on and off (56 for the worst reply). This is
  a weak check; it does not say how much of the fused/hooks difference is rounding
  of the NVFP4 activations and how much is the order of the projection and the
  norm's rounding.

Tested with vLLM 0.36.0rc1 (a development build), torch 2.14, triton 3.8.

## Limits

* The draft model of speculative decoding (e.g. a DFlash `-assistant` model) is
  not projected; it only proposes tokens and the target verifies them.
* Image and video positions are projected after the vision embedding path (the
  `perception_emb_norm` module where the vLLM version has one, a wrapper around
  `embed_multimodal` where it does not). The layer check does not count this
  write or the embedding norm write, because vLLM's runner makes both before the
  model forward. The embedding write has its own check on its first call; the
  vision write has only the log line described above, which a startup profile
  can use up before any image arrives. What shows that an image request is
  projected is the end-to-end run (a harmful image prompt was refused with the
  switch off and answered with it on), and unit tests.
  Prompt embeddings passed in directly (`inputs_embeds`) skip the embedding
  norm, so they are not projected at the input; the layer writes still are.
* The projection hooks the plugin's own model classes, which vLLM uses by
  default. With `--model-impl transformers` vLLM builds its Transformers backend
  class instead: no hook is installed, nothing fails, and the only sign is the
  missing `Abliteration on ...` log line.
* The kernel needs whole hidden rows. The residual is replicated across
  tensor-parallel ranks, so this should hold there too; it is untested.
* The fused kernel is not bit-identical to vLLM's own kernel even with a zero
  direction: the projection sits between the scaling and the residual add, so
  the multiply-add is rounded twice instead of once. In 50 random inputs of 5
  rows at hidden size 6656 up to 3 of the 33280 outputs of a tensor differed (up
  to 1 of 480 at hidden size 96); where the sum cancels, a differing output is
  more than one bf16 step of its own size from vLLM's (up to 0.0084 of its value),
  but at most one step of the row's largest value. The mean error against an
  fp32 reference is the same as vLLM's. Greedy text can therefore diverge from
  the unprojected model's for reasons unrelated to the direction.
* Reproducibility between engine starts. With version 0.1.2 (hooks, older
  layout) greedy text with the switch on was not reproducible bit for bit: in
  15-prompt checks the texts differed between a start that compiled the graph and
  a later start that loaded it from the cache, and once between two starts that
  loaded the same cache entry, while every reply stayed on the compliant side;
  with the switch off the texts were identical in every run. With the fused
  kernel, 15 of 15 texts were identical between two engine starts and between
  two runs on one start; the hook path was not re-checked on the newer layout.
  The kernel has no atomics and no autotuning, and the cause of the 0.1.2
  differences was not found, so two starts are evidence, not proof. Judge a run
  by its answers, not by its tokens.
* The fused kernel is a copy of vLLM's layer forward. A change to the layer, the
  text model's forward, the fused call or the kernel is caught by the hash and
  sends the plugin to the slower hook path with a warning; the plugin then needs
  a release that lists the new code. A change outside those four functions (for
  example in a module they call) is not seen by the hash; the layer check above
  is what catches a write that stops being projected. On a vLLM version nobody
  has tried, the hook path is the safer choice, not a verified one: it was run on
  the two layouts named above only.

## Tests

```
pytest tests
```

The kernel and hook tests need a CUDA GPU and vLLM.
