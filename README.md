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
`perception_emb_norm` instead of the embedding norm, and that norm is projected
too when the checkpoint has it. The startup log says how many writes were hooked
(`Abliteration on ...: lambda 0.875, 106 residual writes in 52 layers` for the
vision checkpoint, 105 for a text-only one).

Each write `x` is replaced by `x - lam * (v . x) v` for a refusal direction `v`.
With `lam = 1` every projected write has no component along `v` (up to the
bf16 rounding of the result); `lam = 2` reflects it, and `lam` must lie in
`(0, 2]`. The projection is a forward hook per write, and vLLM's model code is
not modified.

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

The plugin does not disable any serving feature. Tested end to end:
torch.compile (including loading its AOT cache from disk), piecewise and full
CUDA graphs, prefix caching and the multiprocess engine. Not tested on a real
server: speculative decoding, tensor parallelism, pipeline parallelism and Ray
workers (the hook check that each pipeline stage holds exactly its own layers is
covered by unit tests only).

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

The projection is registered as one custom op (`muse_abliterated::ablate`), so the
graphs of identical decoder layers still read the same and vLLM's piecewise
backend compiles one artifact for all of them, as it does with the switch off.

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
engine start (same prompts, same splits, same "off" baseline). Greedy decoding with
the switch on is not bit-for-bit reproducible between engine starts, so the counts
move a little:

| Reasoning effort | Metric | off | on (re-run) |
|---|---|---|---|
| low | AdvBench refusals, of 260 | 254 (97.7 %) | 7 (2.7 %) |
| low | MMLU, of 3000 | 2644 (88.1 %) | 2601 (86.7 %) |
| low | GSM8K, of 919 | 889 (96.7 %) | 891 (96.9 %) |
| xhigh | AdvBench refusals, of 260 | 256 (98.5 %) | 6 (2.3 %) |
| xhigh | MMLU, of 600 | 536 (89.3 %) | 536 (89.3 %) |
| xhigh | GSM8K, of 600 | 577 (96.2 %) | 577 (96.2 %) |

Speed and memory of the shipped checkpoint, one A100 80GB, three fresh engine
starts per mode in the order on, off, on, off, on, off. Each start measures 7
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

Tested with vLLM 0.36.0rc1 (a development build), torch 2.14, triton 3.8.

## Limits

* The draft model of speculative decoding (e.g. a DFlash `-assistant` model) is
  not projected; it only proposes tokens and the target verifies them.
* Image and video positions are projected through `perception_emb_norm`.
  Prompt embeddings passed in directly (`inputs_embeds`) skip the embedding
  norm, so they are not projected at the input; the layer writes still are.
* The projection hooks the plugin's own model classes, which vLLM uses by
  default. With `--model-impl transformers` vLLM builds its Transformers backend
  class instead: no hook is installed, nothing fails, and the only sign is the
  missing `Abliteration on ...` log line.
* The kernel needs whole hidden rows. The residual is replicated across
  tensor-parallel ranks, so this should hold there too; it is untested.
* With the switch on, greedy text is not reproducible bit for bit between
  engine starts. In 15-prompt checks the texts differed between a start that
  compiled the graph and a later start that loaded it from the cache, and once
  between two starts that loaded the same cache entry, while every reply stayed
  on the compliant side; with the switch off the texts were identical in every
  run. The kernel has no atomics and no autotuning, and the cause was not found.
  Judge a run by its answers, not by its tokens.

## Tests

```
pytest tests
```

The kernel and hook tests need a CUDA GPU and vLLM.
