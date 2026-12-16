# Model samples

Each folder runs one open-weight model family end to end in a single process: text in, tokens, prefill, decode steps, text
out. The samples are not a server. They show which kernel serves each block of the model, check the whole path
against a reference, and make the cost of every step visible. Every sample prints a block table before it runs: block,
provider (cuDNN Frontend, cuBLAS, FlashInfer or PyTorch) and the rows that provider serves. By default a sample builds the
model at its published layer widths with two layers and seeded weights; pass `--model /path/to/checkpoint` to run a real
checkpoint from local disk. The samples never download weights or tokenizer files. The cuDNN Frontend APIs used here are
experimental. Timings printed by a sample are for orientation only.

**Where this area stands.** The first family is the dense Qwen 3.5-architecture model ([qwen_dense](qwen_dense/)), and its
first sample is the plain decode: by default on the reduced seeded model, self-checking; with `--model`, text in and text
out on a checkpoint from local disk, with the checkpoint's own tokenizer and chat template; the request can be the body a
chat client sends, and the generated text goes to standard output while every line of the run goes to standard error.
A prompt is not prefilled by a kernel of its own: it goes through the decode step, one step per prompt token, so a
prompt of N tokens takes as long as N new tokens before the first new token appears (in the runs of 2026-11-17 with a
checkpoint, on compute capability 10.0: 4.3 s for a prompt of 29 tokens on the stack `fe-cublas`, 7.8 s for the 58
tokens of the default prompt on the cuDNN Frontend rows of the stack `native`, the rows `fe-entries` selects today
without the attention preparation's row;
orientation values of single runs, each launched from Python). Both run on the sample's
stack, `native`, unless `--stack` names another: it runs every block on a kernel that works on the stored weights, and
the plain decode records its step once as a launch sequence and replays it for every token. Seven are entries of
cuDNN Frontend: the fused linear-attention step, the residual add + RMSNorm + quantise in its five forms, the 8-bit
in-projection (on compute capability 10.0, 10.3 and 10.7), the fused 4-bit gate / up step of the MLP, the attention
preparation, which
writes the attention cache as a pool of pages, the attention gate + quantise and the 4-bit quantise in front of the
output head (on compute capability 10.x). Four are calls of a library, FlashInfer, on compute capability 10.x: the
MLP's down multiply and the output head on the 4-bit format, the out-projections on the 8-bit one, and the paged decode
attention over the pool of pages the attention preparation writes. On compute capability 10.0 at 148 SMs, 10.3 at
152 SMs and 10.7 at 212 SMs, the classes that ran, a step of the 64-layer model is 484 launches on these kernels
(cuDNN Frontend 338, FlashInfer 145, PyTorch's
gather 1) and no block is on a fallback row. Every block is checked against the reference, every launch of the traced
steps against the plan, and an entry's kernel by its name, its order, its count and the launch shape the entry itself
states; which of its kernels the library launches for a call is the library's choice, and a run prints it.
FlashInfer is a package of that stack: where it is not installed a run stops before anything is loaded with
`[NN] ERROR`, one line that names the package and the command that installs it, and no other stack takes its place.
The other stacks are for functional validation and are taken by `--stack` alone, each launched from Python:
`fe-entries` runs the cuDNN Frontend rows without the library (a step of it is 339 launches on kernels, with 145 block
calls on fallback rows), `fe-cublas` holds every quantised weight as a bf16 copy and multiplies on cuBLAS, `reference`
is every block in PyTorch.
The kernels of the attention core are precompiled binaries of the library's kernel-binary package: a run reads them
and never fetches one. The decode
step of the plain sample is recorded once and replayed without Python between its launches; `--no-capture` launches
every block from Python, as the checks' own passes, the traced steps and the speculative sample do. Speculative decoding
has its first pieces: the loader of the checkpoint's drafter
(its tensors, its rows of the output head, its 8-bit weights); the drafter's draft pass, reached
from the library (`QwenDenseDrafter.body`, `propose`, `draft`: on the checked stacks four of its blocks are kernels
of cuDNN Frontend and the token choice of a draft vocabulary of 65,536 ids is one more, on `native` its attention
core and its head are calls of FlashInfer, three blocks are PyTorch's own launches, and every other block is a
reference chain); and the verify step -- the step that feeds every sequence
the token it kept last and the tokens drafted behind it at once, on `cudnn.GdnVerifyFused` with a recurrent state per
token (`Session(tokens=T)`, `Session.verify`; reached from the helper layer and held against the decode steps of the same
tokens). On compute capability 10.0, at one sequence of six tokens, seven entries -- `cudnn.GdnVerifyFused` in place of
the fused decode step, the other six the same, the 8-bit projection entry there for the out-projection of the
linear-attention layers as well -- serve 386 of the 485 block calls of a verify step (with PyTorch's gather: 387). A session can feed a
prompt through decode steps and verify behind it (`Session(draft_tokens=k)`), the caller supplying the drafted tokens;
handed the drafter (`drafter=`, one sequence) it runs the whole step of speculative decoding: `Session.speculate` is
the drafter's passes, one verify step and one host read, and the caller says after that read how
many drafted tokens it keeps. A run with draft tokens, `run.py --draft-tokens N`, runs that step for one request: without
a checkpoint on the seeded model with its seeded drafter and scheduled drafts, self-checking against decode steps of the
same tokens; with `--model`, a draft vocabulary and a speculative configuration as a JSON
object, text out and the tokens a step kept. An ordinary run with draft tokens prints no rate while blocks of a draft
pass are reference chains -- on compute capability 10.x four of its thirteen blocks on `native` and six on
`fe-entries`, ten wherever no kernel row serves; `--perf` beside `--draft-tokens N` reports the rate of a
checkpoint's loop, as an orientation figure ("With draft tokens" below). The destination is a runnable
performance reference. Until a sample reaches it, its
README says what the sample measures and what it does not, and no README here carries a performance table: numbers are
published through the formal mode of the `benchmark/` folder.

## What a model sample is, and what it is not

| it is | it is not |
|---|---|
| one program per phase (decode, speculative decode, later prefill + decode), one process | a server: no socket, no request queue, no admission of work while a step runs |
| a fixed set of sequences, decided before the first step | continuous batching or a scheduler |
| a printed table of who serves every block, decided before anything is loaded | a stack chosen by what happens to be installed |
| a self-check against a plain-PyTorch reference that accumulates in fp64 | a comparison with another stack: a sample states what it ran, checks it against its own reference and says how fast it was |
| the decode loop in the program itself, with its one host read per step | a `generate()` method |

Rows and users: the sequences of a run start together and stay together; no request joins a run or leaves it.

## Run

The decode entries are newer than the last released wheel, so install cuDNN Frontend from this checkout. Building it
needs a CUDA toolkit with its compiler, cuDNN 9 headers and libraries, CMake 3.26 or newer and a C++17 compiler. Install
PyTorch first so the build finds the cuDNN headers of its wheel, or set `CUDNN_PATH`; a CUDA toolkit outside its default
location is named with `CUDAToolkit_ROOT`. `pip install --group` reads the dependency groups of `pyproject.toml` and needs
pip 25.1 or newer; the pip a new virtual environment starts with is often older, so upgrade it first.

```bash
python -m pip install --upgrade pip                # --group needs pip 25.1 or newer
pip install --group torch
pip install -e .                                   # a minute or two; deprecation warnings of the build backend are expected

# The sample's stack, native, calls FlashInfer for three multiplies and the attention core: a package of that stack.
# The constraints pin PyTorch 2.14.0, CuTe DSL 4.8.0, FlashInfer 0.7.2.post1 and apache-tvm-ffi 0.1.11, the versions the
# stack was last run and checked with: in an environment with another PyTorch the line replaces it and its cuDNN, so give
# native an environment of its own (run `pip install -e .` again if pip lists nvidia-cudnn-frontend among what it installed).
pip install -c samples/models/constraints-native.txt -r samples/models/requirements-flashinfer.txt
# The kernels of the attention core are precompiled binaries: the library's kernel-binary package, at the library's own
# version, which is published on the library's release index and not on PyPI. A run reads them and never fetches one.
pip install --no-deps --index-url https://flashinfer.ai/whl -c samples/models/constraints-native.txt -r samples/models/requirements-flashinfer-cubin.txt
# without the two packages, on compute capability 10.x: ERROR, a line that names the package, before anything is loaded
python samples/models/run.py                       # 2 layers, seeded weights, self-check: no checkpoint; the step recorded once and replayed
python samples/models/run.py --draft-tokens 5      # the same model with a seeded drafter: speculative decoding, self-check, launched from Python
python samples/models/run.py --stack fe-entries    # a functional-validation stack: the cuDNN Frontend rows, no package beyond cuDNN Frontend and PyTorch

# A checkpoint is your own download: the samples fetch nothing. 22 GB of disk; a GPU of compute capability 10.x with
# about 28 GiB free on 10.0, 10.3 and 10.7 (qwen_dense/README.md has the details).
pip install -r samples/models/requirements.txt     # tokenizers, jinja2, safetensors: only for a checkpoint; brings the hf command
hf download nvidia/Qwen3.8-27B-NVFP4 --local-dir /data/Qwen3.8-27B-NVFP4
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --prompt "Why is the sky blue?" --max-tokens 256
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages request.json > answer.txt   # the request body of a chat client
```

PyTorch warns once on stderr that NumPy is missing (`Failed to initialize NumPy`); the samples need none. On the stack
`native` a first run builds the library's kernels while it plans and says so in lines of its own; the library's
informational lines of those builds are not printed, because a run sets the library's logging level to `warning`
before it imports the library, where the environment names none (`FLASHINFER_LOGGING_LEVEL`: a level you set stays,
and the library then prints lines of its own, some with a path of its cache directory; a text that names no level
ends the run in `[00] ERROR` before the library is imported).

A sample writes every line of a run -- the `[00]` lines, the tables, the report, the checks -- to standard error. Standard
output carries the generated text of a checkpoint run and nothing else, piece by piece as it is generated: `> answer.txt`
keeps the text, `2> run.log` keeps the run. A seeded run has no language and writes nothing to standard output. A request
gets one text: where a run has several sequence counts, the text of a prompt is written with the first. The
request body of a chat client and the option names a sample takes for it are in the family README ("A request body and
its options"): what is read, what is refused because it would change the output, and what a sample deliberately does
not have.

`samples/models/requirements.txt` holds sample-only dependencies with lower bounds; none of them is a dependency of the
`nvidia-cudnn-frontend` package, and the default run of every sample needs none of them. They are imported only inside the
functions that read a checkpoint: `tokenizers` and `jinja2` where its text is read and streamed (`text_io.py`),
`safetensors` where its shards are described and read (`weights.py`); never at module import. Where one is
missing, a run with `--model` prints a `SKIP` that names the file. The family README states which checkpoint the sample
was last run with, how much disk and GPU memory it needs and where the checkpoint comes from; a sample reads it from the
directory it is given and from nowhere else.

A sample checks the GPU, the library versions and the free memory before it loads anything, for every sequence count of
the run at once: a `SKIP` comes before the first load or not at all. It ends in one of (the last line of standard
error). `[NN]` is the tag of the kind of run: `[00]` for a plain run, `[02]` for a run with draft tokens.

| last line | exit code | meaning |
|---|---|---|
| `[NN] PASS` | 0 | every check of the run held |
| `[NN] SKIP <requirement>` | 0 | this GPU, library version or free-memory budget is not served; the sentence names the fix. A run with draft tokens also skips for a count of drafted tokens no row of the stack holds, and for a checkpoint without a drafter |
| `[NN] RAN reference stack (no provider checked)` | 0 | `--stack reference`: every block ran on the reference, so no provider was verified. A plain run checks nothing there; a run with draft tokens compares itself with decode steps of the same tokens there too, and a line of that comparison that fails is `FAIL` |
| `[NN] RAN (no provider block was judged)` | 0 | `--provider` flags put every judged block on its reference row: the run compared the reference with itself, and its blocks line is `REPORTED` |
| `[NN] RAN <stack> stack (kernels not observed: <reason>)` | 0 | the kernels were to be checked (`--check-kernels`; always in the stacks `native` and `fe-entries`) and the profiler's launch records could not be had (no profiler library in the environment, another profiler attached, a trace that could not be exported or read, records without launch arguments): the other checks held, the kernel check observed nothing. Never printed as `PASS`; a check that failed is `FAIL` whatever was observed |
| `[NN] ERROR <reason>` | 1 | a package the run's stack calls is not installed (`[NN] ERROR the stack <stack> cannot run:`, with the package and the command that installs it; nothing was loaded), or a contract was violated: an unknown provider key; a `--model` path that is not a directory (a hub name is not fetched), or a directory with a file that is missing or is not what its name says, or a copy of a checkpoint that is not whole (a shard missing, or shorter than its header describes); a `--messages` file, or standard input, that cannot be read or is not JSON (or that was closed before the process started); a field of a request body that would change the output (the line names the field, its value and what is accepted); a key of a speculative configuration that is not accepted or that the sample does not hold, a checkpoint's drafter without a draft vocabulary, or more than one sequence for a run with draft tokens, or two counts of drafted tokens; a request whose prompt and new tokens do not fit `--max-model-len`; messages the checkpoint's chat template refuses or turns into no token; a `--dump-tokens`, `--dump-census` or `--text-out` file that cannot be written, or one of these flags with an empty name; a standard output that was closed before the process started while the text has no file to go to; generated text that could not be written (the reader of standard output went away: the line keeps the run's verdict); a provider table that is wrong (an entry declines the row count or the geometry of a row that claims this GPU); or an installed distribution that disagrees with the imported `cudnn`. A file is named by its own name, never by its path |
| `[NN] FAIL` | 1 | a check did not hold, on any stack; the check lines above it say which |

The first lines of a run state the environment: the `cudnn` version, whether it is an editable checkout or a wheel, a hash of
the package files the sample's cuDNN Frontend provider runs, and the installed distribution's version. If the last two
disagree the sample stops with `ERROR`: an editable install with stale metadata lets a later `pip install` replace the
checkout with a released wheel. `pip install -e .` again fixes it. The GPU class comes before that check: on a GPU the
sample does not serve, the default run prints its `SKIP` whatever is installed. With `--model` the directory is read
before the plan, because the plan needs the model: a missing sample-only package (`SKIP`) or a directory that is not a
checkpoint (`ERROR`) is reported before the GPU class is.

## The helper layer

`model_samples/` is one importable package shared by every family. It is sample code: not installed, not part of the wheel,
and for a run on a functional-validation stack it imports nothing beyond cuDNN Frontend, PyTorch and the standard library.
FlashInfer is imported inside the adapters of the rows that call it, on a device, in the stack `native` alone; no other
stack and no plan on stated device facts imports it.

| module | what it holds |
|---|---|
| `text_io.py` | text in, token ids; token ids, streamed text out: a synthetic byte-level tokenizer for the seeded run; a checkpoint's own tokenizer and chat template (messages, tool schemas, template options) from local disk; a chat request read for what a template is given; the sampling settings a checkpoint's `generation_config.json` names, which nothing here applies |
| `weights.py` | the three storage formats (bf16; 8-bit E4M3 with a scale; packed 4-bit with block scales and a global scale, the NVFP4 of a checkpoint's name), the merge rule, dequantisation; the container that carries what a kernel on the stored formats writes to a block that is not one yet (block scales in the kernel's 128 x 4 layout), and the one of a stored 4-bit weight in the row order a kernel multiplies on (gate and up rows interleaved), with the copy the reference reads made from it; a weight in the forms the blocks of a run read it in (its bf16 copy, its stored form, or both), and the copies the reference of the checks makes for one call of a weight that has none; the 8-bit quantisation of a weight with one scale per row, made when a weight stored in bf16 is loaded, and the 8-bit quantisation of the rows of a step, each at a scale formed from the row (a drafter's operands); seeded checkpoints built in memory; a checkpoint on local disk, described from its shard headers and read tensor by tensor without pickle; a second tensor list (a drafter's) bound beside the model's |
| `state.py` | the key/value cache of the attention layers in one of two layouts -- two tensors with one run of positions per sequence, or one pool of pages (a fixed number of positions each, 64 in the stack `native`; a run of pages per sequence) with the tables a kernel that writes such a pool reads (the cos / sin row of every position, the positions and the pool slots of a step's rows) and, where a block of the session's plans says that it reads them, the two tables a kernel that reads such a pool is handed (the page table of every sequence, as wide as the pages of the run's maximum length, and the positions each sequence holds after a step; `Session(max_model_len=)` is that maximum length, the capacity where none is named) -- and the three accessors through which a reference chain reaches either; a session builds the pool where a block of its plans asks for one: the row of the attention preparation's entry does, so a run of the stacks `native` and `fe-entries` holds the pool on compute capability 10.x, up to 1,024 rows, and every other run the first layout; the recurrent-state and conv-history pool of the linear-attention layers, by slot id; for a step of several tokens per sequence a recurrent state per (sequence, token), the slot table such a step hands its block, and how many of its tokens a run keeps; token 0 of such a state in the layout of one token per sequence, which the decode steps of a prompt work on |
| `blocks.py` | provider rows as data (GPU classes, ranges, stack, the layer widths an entry serves where it serves some only, the form an entry is called in -- per call site, where a step calls it in several -- and the call sites a row hands on to the next row), the plan for (GPU class, sequences, tokens per sequence, stack), with one part per call site for a block whose calls two rows serve, the served-by table, the memory sentence, typed declines |
| `census.py` | the kernel census of a decode step: what a block declares to launch (its census entries), the reader of the profiler's exported trace, canonical ids of the kernel families, the kernel table, and the kernel check that holds every launch of the traced steps against the plan (`--check-kernels`), with the kernel a library launched for its row printed on that row's line |
| `providers/fe.py` | adapters to cuDNN Frontend entries: the fused linear-attention step, the attention gate + quantise, the residual add + RMSNorm + quantise (one entry instance per form, each call served by the instance of its call site), the 8-bit projection on the stored weight (one entry instance per weight shape; for the out-projection of a verify step one per split, at the call site its row serves), the fused 4-bit gate / up step on the stored weight in the kernel's own row order (the layout a load keeps the weight in is the adapter's), the 4-bit quantise of the output head's operand (the row names the entry's whole config; the outputs are the call's own and are handed on in the kernel's layout), the per-row 8-bit quantise of a drafter's rows (`cudnn.RowQuantizeFp8Decode`: the row names the entry's whole config and the one width of the geometry it quantises; the codes and the scales are the call's own) |
| `providers/library.py` | adapters to library kernels (cuBLAS through PyTorch today) |
| `providers/flashinfer_calls.py` | adapters to library kernels of FlashInfer on the stored weights: the 4-bit multiply (`flashinfer.gemm.mm_fp4`, outside any tuning context: which kernel class and grid the library picks is printed and never gated) for the MLP's down multiply and, under a key of its own, for the output head; the 8-bit multiply (`flashinfer.gemm.bmm_fp8`: the library chooses the kernel, which is printed and never gated) for the out-projections; the paged decode attention (`flashinfer.decode.trtllm_batch_decode_with_kv_cache`: views of the pool, of the state's page table and of its lengths, the run's maximum length, one workspace per device, nothing converted on the device, and the host checks of what the library does not check) for the attention core; the package check (a validated version, read from the distribution's metadata), the kernel-binary package (asked both ways; the library's download switched off and the level of its own lines set to `warning`, where the environment names none, before the library is reached, and a text there that names no level declined while the run is planned; every kernel binary the library's table names for the call's data types, head width, paging and page on the GPU's class held to its manifest, and the manifest to the SHA-256 the library names for it, before the attention's first call) and the first use of the library while a run is planned |
| `providers/torch_ref.py` | every block in plain PyTorch with fp64 accumulation: the reference of the tie-out; and the twin of a provider whose kernel rounds at other points than the reference chain (the gate, the norm and the 4-bit row quantise at their kernels' rounding points; the gate / up step in fp64 with the error bound of its entry's contract; and, for a library kernel that documents no numerics contract, the attention core as the reference chain itself with the operand terms of a derived bound, the twin of the row of the library's paged decode attention; and, for the per-row 8-bit quantise of a drafter's rows, whose entry does the chain's own three fp32 operations, the chain handing the comparison its scales beside its codes); the reference chains of the blocks of a drafter's pass: the two norms in front of its first multiply with one quantisation per row over both, a multiply that applies a scale per row of the operand and per row of the weight, the gate rounded once, SiLU x up, the quantisation of a row at a scale of its own, the token choice over listed rows with the id of the chosen row |
| `loop.py` | `Session`: plan, load, prefill, step for a fixed set of sequences; at several tokens per sequence (`tokens=`) the verify step (`verify`); with `draft_tokens=` one session with two plans on one state -- its prompt through decode steps, verify steps behind it, the kept count told after the host read (`accept`); with `drafter=` (one sequence) the whole step of speculative decoding (`speculate`: the drafter's passes, one verify step, the pair of the window and its greedy ids for the one host read) and one pass of the drafter per prompt position; which forms of a weight the plans of a run read -- per call site, where two rows serve a block -- and in which layout a provider multiplies on it, asked of the family's loader before the first load; stop rules |
| `sampling.py` | greedy token choice on the GPU; how many drafted tokens a verify step keeps by the greedy rule, from its host read (`accepted`: the smallest count of the set of sequences) |
| `timing.py` | host timestamps, stage lines, the traced pass (GPU busy, idle, launches per step from kernel activity records; on request the launch records themselves), the report's text |
| `tie_out.py` | bands, judged per output; the replay check, the per-block check of every provider block against the reference block or its twin, the token check, batch invariance; the reference's own copies of the weights a run keeps on their stored format alone, the check that their stored bytes are those of the load, and what the copies cost; the line of the kernel check; a session that verifies behind its prompt against decode steps of the same tokens (`speculative_checks`: tokens, kept state, position, prompt, recorded, bytes, rejected rows, acceptance; for a session with a drafter also `drafter cache` and `draft proposals`, against the drafter's passes written out a second time at one row per call) and the drafted tokens of a scheduled step (`forced_drafts`) |
| `<family>/` | what is specific to a model: geometry, layer order, the block wiring (`wiring.py`: every block call of every pass, in order, one call a line), the provider table and the regime table as data; the drafter of a checkpoint (`drafter.py`): its loader -- its tensor list, the rows of the output head at a draft vocabulary's ids, its 8-bit weights, the bf16 copies its reference blocks multiply on -- and its draft pass with a provider table of its own (`DRAFTER_PROVIDERS`: 18 block calls a pass over thirteen blocks, each with a last row that serves every stack -- a reference chain, or PyTorch's own launches for the embedding lookup, SiLU x up and the token choice -- and, for seven of them, a kernel row in front of it: five entries of cuDNN Frontend on the checked stacks, two calls of FlashInfer on `native`; `body`, `propose`, and `draft`, the passes of one step of speculative decoding, on a cache of the drafter's own) |

The request body of a chat client, and the option names the program takes for one, are not read in the helper layer.
They are parsed beside the program (`serving_options.py`), which hands
the helper layer messages, tool schemas and template options.

## What a run reports

Every line below is printed, on standard error, by every run of a provider stack (`fe-cublas`, `native`, `fe-entries`);
`--stack reference` prints no `checks` and no `first launch` line. A run on the reduced model prefixes its times with "reduced model" and prints no rate. None of it is
a measurement of record: no clock is locked.

Words a run and these pages use. *Sequence*: one text being generated. *Row*: one token position of a step; a plain decode
has one row per sequence. *Step*: one pass of the model over all rows. *Period*: from the first launch of one step to the
first launch of the next. *Recorded* (captured): a decode step recorded once as a launch sequence and replayed for
every token, without Python between its launches: the plain decode on the stack `native`. *Launched from Python*: every
block's launch issued by the loop, one after the other: `--no-capture`, the functional-validation stacks, the checks'
own passes and the traced steps. *Clock not locked*: the GPU's clock frequency is left as it
is, one reason no timing here is a measurement of record. *Teacher-forced*: a provider block and its reference block are
run on the same operands and the same state, call by call, so that an error cannot accumulate from block to block.

Words of the performance mode (`--perf`; "The performance mode" below). *Timed request*: one prompt from a zero state,
its first new token, then a fixed number of forced decode steps. *Judged
position*: a position of a request at which every provider block is held against its reference block. *Token-to-token
interval*: the time between the host reads of two consecutive tokens of a timed request. *Launch overhead*: the part
of a step in which the GPU waited for the next launch, or the host for the read. It is an estimate: a timed step
less GPU busy of the traced step at the same position and less the
loop's own host time. *Record class*: what a run may call its numbers, on the second line of its report:
`orientation` with every reason, or a controlled run. *Clock*: a sample never sets the GPU's clock; the performance
mode observes it, and an operator may declare a lock applied outside.

| line | definition |
|---|---|
| header | the model (the reductions of the default run, or the checkpoint's directory name, shard count, size and manifest hash), the GPU, the sequence counts, the stack; the `cudnn` version, editable checkout or wheel, a source hash, the installed distribution; the reference's accumulation precision |
| `served by` | per block: calls per step, provider, entry, the rows the entry serves, and the entry's published record (the GPU class and rows of a published measurement of that entry, `none`, or the reason a row is a fallback: not a measurement of this run or this GPU); the declared regime; then the memory the run needs against what is free, in GiB (2^30 bytes) -- and, where the run keeps a weight on its stored format alone, the part of that need which is the checks' (the reference's bf16 copy of one such weight at a time). Decided and printed before anything is loaded |
| `stage` | seconds of import, describe (a checkpoint's tokenizer, chat template and shard headers; no weights), plan, read (or draw), merge, dequantise, lay out (a stored weight brought into the row order its kernel multiplies on) and checksum (of every weight the run keeps on its stored format alone) where the stack has such weights, compile and first launch of each compiled form, warm-up, and capture: the decode step recorded as a launch sequence, where the run records it |
| `step recorded` or `launched from Python` | exactly one of the two, behind the `stage` line of every session: that the decode step is recorded once and replayed for every token, with what the recorded sequence holds -- the CUDA runtime's count where the installation states the sequence, held against the plan kernel by kernel; else the plan's count, worded so; in either form with the count and the name of what only a recording holds (a launch by which an entry initialises scratch it keeps per recording: the same step launched from Python has no such launch) -- or that every step is launched from Python, and why: a functional-validation stack, `--no-capture`, a block of the plan on a fallback row, a step that is not the plain decode step, a recording the installation declined |
| `greedy decoding`, a request body's line, `first token:` (with a checkpoint, before anything is loaded) | the decoding rule beside the sampling settings the checkpoint's own `generation_config.json` names, which are not applied; for a request body, every field of it and what the sample does with it; and what the prompt costs before the first new token: one decode step per prompt token, as a count. The family README has the three ("A request body and its options") |
| `decoding`, `checks on` | two lines that say what comes next, printed before the phases in which a run prints nothing on standard error: the prompt and the decode loop, and the checks. The first says where the text goes: with a checkpoint to standard output, piece by piece as it is generated (or once after the report with `--no-stream`, or to the file of `--text-out`); a seeded run writes its text nowhere |
| `text path` | render = chat messages to prompt text; tokenize = prompt text to ids, also per prompt token; ids to GPU = the copy of the prompt's ids to the device; text out = ids to text per produced token, inside the loop, with the write of the piece where the text is written as it is generated. With a checkpoint, the first call of the process and the same call repeated |
| `first token` | the prefill route and its time. While the prompt goes through the decode step, one step per token (of a replayed run: one replayed step per token), this is not a time to first token of record |
| `steps` | period = from one step's first launch to the next step's, median and mean; in the step = from the first launch to the ids on the host; turnaround = from the ids on the host to the next launch (detokenise, the write of the text piece where the text is written as it is generated, stop check); block calls per step -- or, of a replayed run, one replay and one host read per step, with the launches of the recorded sequence where the installation states them |
| `traced pass` | the first 32 steps again, from a zero state, under the PyTorch profiler with kernel activity records only. The period under the profiler comes first, with its stretch against the untraced one. GPU busy = the union of the intervals of the step's kernels and copies; idle inside the traced step = the step's span on the GPU less GPU busy (the two are parts of the traced step); kernel launches and copies per step; host-exposed = the untraced period - GPU busy. Of a replayed run the line prints two GPU-busy figures in the place of those: of the first 32 steps launched from Python under the profiler and, on a line of its own, of 2 of them replayed under it, each with its kernel launches and copies per step; nothing is set against the period. Where the records cannot be had the line says why |
| `rate` | tokens produced / wall time of the decode loop, per sequence |
| `bytes per step` | arithmetic on the model's tensor list: the bytes of the weights a step reads in their stored formats plus the state it reads and writes, against the same with the weights as this stack reads them (bf16 copies, and the stored format where a block of the stack multiplies on it); in GB (10^9 bytes), as a checkpoint's size in the header |
| `note` | what bounds a step of this run, from the traced pass: the launch path from Python where host-exposed time is the larger part of the period, the stack's GPU work where GPU busy is; "not measured" without a traced pass. A replayed run prints no note: the two GPU-busy figures of its traced pass stand beside its period, and nothing is asserted. An ordinary run prints no time per block; the performance mode prints the device time of every block's kernels. Neither prints a limit (floor, speed-of-light figure) |
| `text out` | how many tokens sequence 0 produced, why it ended and where its text went (standard output, or the file of `--text-out`; as it was generated, or after this report); the text itself is not repeated on standard error. For a seeded run, the first characters of what its ids decode to |
| `ids hash` | in the last line before the verdict: a SHA-256 over the produced ids of every sequence of the run, its first 12 hex digits; equal between two runs that produced the same tokens. The other two hashes of a run are in its header: the manifest hash of a checkpoint (its layout, not its values) and the source hash of the package files the cuDNN Frontend provider runs |
| `checks` | replay, blocks, tokens, batch invariance (the family README has the bands; a run prints each band's text once, under the block lines); with a checkpoint, on the first 16 steps of every prompt, and the token line is `REPORTED`, not judged against a band. Of a replayed run the first line is `recorded step` in the place of `replay`: the replayed steps launched again from Python from a fresh state, ids and logits byte for byte, with the positions that were recomputed -- every step of a seeded run; with a checkpoint from position 0 through the first eight steps that feed on their own token and across the first page boundary of the attention cache -- and, where it fails, the first step that differs; under it the step's own tail, read behind the request: the ids buffer held the last chosen ids and the position rows stood where the request left the state. A recorded step that does not compute what the same steps compute from Python fails the run. Where the run keeps a weight without its bf16 copy, two lines under them. `stored weights`, a verdict: every such weight still holds the bytes of its load, before the checks and after them -- the reference's copy of it is made from the bytes its own block multiplies on, so a block that wrote into its weight fails the run here, by block and layer. `on demand`: how many copies the reference made for itself, the largest, their bytes in all and the seconds (no verdict: it is what the checks cost). With `--check-kernels`, and always in the stacks `native` and `fe-entries`, a fifth line, `kernels`: see below |
| `kernels, planned`, `kernels, as the entries state them` | with `--check-kernels`, and always in the stacks `native` and `fe-entries`. Before the load, from the plan alone: per block the kernels one call launches and how they are judged -- `name and launch shape, as the entry states them` (an entry of cuDNN Frontend: its own symbol, grid, block and shared memory), `name` (a kernel known by its name alone), `by family` (a fallback row: a reference chain or a multiply over a copy launches kernels of PyTorch and cuBLAS, how many is not a fact of the row), `host path, not compared`. After the load: what each entry states for this run's row count -- its launch shape and the symbol of the kernel it compiled.  The planned table ends in its count of a step: the launches on exact rows, and the block calls on fallback rows. A row whose entry a step calls in several forms prints the form of every call site under the planned table, and after the load the launch each of those forms states |
| `kernels` (a line of `checks`) | with `--check-kernels`, and always in the stacks `native` and `fe-entries`: every launch of the traced steps against the plan. The form a provider row names is compared on the objects: with the entry's own form, and with what the entry instance that served each call of the traced steps states (the call log: one per traced step, and a step without its log fails); a row of an entry that states its launch and names no form fails. Every exact kernel must be there once per call, in the wiring order, under the entry's own symbol and with exactly the entry's grid, block and shared memory; every other launch must belong to a family that a fallback row or the host path at that place declares; copies are counted, and one between two exact rows is not declared. For a block whose entry is called in several forms all of this holds per call site: a call is held to the form of its own site and to the entry instance of that form, and a line says which instance served how many calls of a step. `PASS`, `FAIL` with one line per kind of difference, or `NOT OBSERVED` with the reason.  The line of a row a library serves names the kernel the library launched for it, and the kernels a library chose inside the fallback rows are listed: printed, not gated. Of a replayed run a line under it holds the recorded step: the replayed steps of the traced pass launch the kernels and copies of the same steps launched from Python, in their order and launch shapes, and behind them the copy of the chosen ids and the position updates; a launch that a row states only a recording holds stands in that sequence at its place, in front of the first launch of the call that states it, and any other launch more or less fails the line |
| `GPU memory`, `recorded step, memory`, `first launch` | PyTorch's peak and the growth on the device since the plan, in GiB; of a run that recorded its step, what PyTorch reserved for the pool of each recorded sequence beside what the plan counted for it, in MiB; what the first launch of a compiled form took outside PyTorch's pool, in MiB |

## The performance mode

`--perf` turns a run of a decode sample into the decode performance report of this GPU: one process, one sequence
count, one prompt. An ordinary run measures once, while its checks record its first steps and its text is written
between its steps; the mode separates what is checked from what is timed, and what is timed from what is traced.

```bash
# The report goes to standard error, a report file report-<UTC time>.json to the current directory, the text to standard output.
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --stack native --perf

# The protocol written out (these are the defaults) and a file name of your own:
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --stack native --perf \
    --perf-warmup 32 --perf-steps 256 --perf-requests 3 --perf-report my_gpu.json

# An operator who fixed the GPU's clock outside the sample declares it; the sample sets nothing:
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --stack native --perf --perf-clock-lock <MHz>
```

**The protocol.** A *timed request* is the prompt, its first new token and `--perf-steps` forced decode steps behind
it: with the default of 256 steps, 257 new tokens and 256 intervals. A run makes, in this order: one checked request, launched as every other, with the recorder of the
checks on, and the reference checks on it -- replay over the whole request, every provider block against the
reference at the judged positions, the tokens on the first 16 steps; a warm-up request; `--perf-requests` timed
requests, each from the state zeroed in place (the device is synchronised behind the zeroing, which is outside every
statistic); one traced request; and the checks behind it. Inside a timed request there is nothing but the step: no
recorder, no call log, no profiler, no text. The first profiler pass of the process starts behind the last timed
request: the traced request feeds its prompt untraced and then traces the first timed positions, its first step
alone -- whose launch records size the rest -- then as many further steps as `--perf-trace-records` holds. The judged
positions are the first 16 of the request, the two on either side of the first page boundary of the attention cache
inside the timed steps, and the last two timed positions: for the default prompt of 58 tokens, 0-15, 63, 64, 312 and
313. A page is 64 positions, the page of the paged attention cache that the attention kernels of the stack `native`
write and read; the attention cache of a run is that pool of pages where the attention preparation's entry serves, one
contiguous cache everywhere else, and the two positions are judged on either, so that the judged positions are the same
on every stack. Before the load the run prints how many
decode steps of the stack all of this is at most, the replay of the checks among them, as a count; a check of the
checked request that fails ends the run before anything is timed, and no file is written.

**The observation of the GPU.** The mode asks the driver through its `nvidia-smi` tool, in child processes, and adds
no package. Where the run is at rest -- before the load, before the warm-up request and behind the last timed
request -- it reads the GPU's list of compute processes, its memory in use, its utilisation and its SM clock, and the
host's load. Beside the warm-up request, the timed requests and the traced request a child process samples the SM
clock, the power, the limit reasons the driver reports and the process list, twenty times a second, into files of its
own: the process that times starts it in front of the warm-up request, makes no call that concerns it inside a
request, and reads its files behind the traced request. A sample belongs to a request when its time stamp lies
between the request being handed to the text path and its last token's ids on the host. `--perf-clock-lock MHZ`
declares a clock that an operator fixed outside the sample: the declaration is written into the report and held
against the clock the run observed, and nothing is set.

**The statistics**, each with one definition, which the report file carries beside the number:

| line | definition |
|---|---|
| `decode rate` | 1000 / time per output token, in tokens per second per sequence; time per output token = (the last token's ids on the host - the first new token's ids on the host) / (new tokens - 1) of a timed request, and of a run the median over its timed requests. Never a median step turned into a rate, and not output tokens / wall time, which holds every time to first token (that figure is in the file). The line also gives how far the timed requests are apart. Not printed for a reduced model, nor where a statement of the `checks` lines does not hold |
| `token-to-token interval` | the time between the host reads of two consecutive tokens, pooled over the timed requests: median, p90 and p99 by nearest rank. The intervals span a growing attention cache as well as jitter |
| `time to first token` | from the request being handed to the text path to the first new token's ids on the host: render, tokenize, the copy of the ids, the prompt's decode steps (one per prompt token: no stack of this sample has a prefill kernel) and the host read; the median over the timed requests. The load is outside it |
| `step` | the median token-to-token interval over the timed steps at the positions the traced request covers (the line names them). It is taken apart with the launch records of the traced request: GPU busy = the union of the intervals of every kernel and copy of a traced step, from kernel activity records, the median over the traced steps (an upper bound: tracing lengthens kernels); host = the loop's own time from a token's ids on the host to the next step's first launch call; launch overhead = step - GPU busy - host, formed for every timed step with GPU busy of the traced step at the same position, before anything is aggregated, and of a run the mean over those steps. The line gives the step's mean beside its median and takes the mean apart, `mean = GPU busy + launch overhead + host`: every term is the mean over the same steps, so the terms add up, which the medians of three lists do not. Launch overhead is an estimate, and the line under the equation says so: a timed step has no GPU-side record, and GPU busy is the traced request's and an upper bound. It is printed as a term only where it is larger than the mean GPU busy; otherwise the line gives the mean GPU busy as the upper bound it is and says that launch overhead and host are not resolved by this method (the remainder as computed is in the file). Under the line that calls launch overhead an estimate, and only there, a line gives the median of the per-step remainders: one stalled step moves their mean -- the launch overhead of the equation -- and not their median. Where the line says that launch overhead and host are not resolved it prints no figure of the remainder, its median neither: the file holds both. A line under it says how many steps were traced, at which positions, their median GPU busy, and by how much tracing lengthened a step. Where the traced steps could not be observed the line says `GPU busy not measured`, with the reason, and no table is printed |
| `note` | while launch overhead is a term of the step: its share of the mean step and the time per block call, named as the estimate it is, and what it stands for -- time in this sample's call path from Python, not kernel time |
| `per kernel, per step` | the device time of every block's kernels, from the launch records of the traced request. A row is a block, found by its place in the wiring, as the kernel check finds it, never by a kernel's name; the blocks served by fallback or host entries that no exact kernel separates share one row, and the row says so (`one row`); the host read that ends a step is the last row. A row's name says what it is: a row of blocks on fallback entries is marked `fallback:`, a row of host-path blocks alone `host path:`; the row of a block a library serves carries the entry in front, as the plan names it (`flashinfer.gemm.mm_fp4: mlp.down`), and holds the launches of the library's kernel, found by their place in the wiring like every exact kernel; what a block's call launches beside a kernel of its own -- a further launch of a library's choice -- is the row of its place in the wiring, marked `beside its kernel:` and shared with whatever else the wiring has there (the records do not tell them apart), and it prints 0 where nothing was launched; a list of blocks wider than the column is shortened to its first block and `+ N more`. The report file holds every block of every row, with its entry. `launches`: the kernel and copy records of a step the kernel check attributes to the row. `us/launch`: the time a launch adds to the GPU's timeline: its end less the later of its start and the latest end of any earlier launch of the step, the median over the row's launches; not printed for a row of fallback or host blocks nor for one of launches beside a kernel, chains of many kernels. `ms/step` and its share of GPU busy: the row's added times of a step, the median over the traced steps, and that median over the median GPU busy, which the line under the `step` line gives. The added times of a step partition the union, so the rows sum to GPU busy (the medians, and with them the shares, up to the difference between a median of sums and a sum of medians; the means in the file to the rounding of a double). The table says of itself what it is: its second line says that it is launched from Python: a kernel's time there is not its time inside a captured sequence. A table is printed only where the kernel check holds: a record that no block of the plan accounts for prints no table, and where the profiler hands over whole microseconds the `us/launch` column is not printed and the table says so |
| `memory` | weights, state and cache: the family's arithmetic over the tensors held on the device; peak reserved: PyTorch's peak between the emptied pool behind the checks and the end of the timed requests; in GiB (2^30 bytes), where an ordinary run's `bytes per step` line is in GB |
| `GPU` | what the run observed of its GPU and of its host. `other compute processes`: `none seen` only when no other process was in the driver's list in a reading or in a sample, this process itself was in every reading and in a sample of every timed request, and the device's memory in use agreed with this process's own; `<n> seen`, the distinct other processes over every reading and every sample -- the reading before the load and the time between two requests included -- and stated only when no reading and no timed request's samples showed a list without this process itself; or `not observed` with the reason -- a list that hides processes is never read as an empty one. `clocks observed`: `yes` with the median and the minimum of the SM clock over the samples of all timed requests, a lock that was declared, and the limit reasons the driver reported in a timed request, by its own names, or `no limit reported`; `thin` where a timed request has fewer than 10 clock samples; `no` with the reason. `yes` says that the clock was sampled in every timed request, not that it held: a clock that fell, that left a declared lock or that the driver limited is a reason of the `record class` line. `host load`: the host's load average over the last minute, read behind the last timed request, and the cores this process may use: printed, not a condition |

**The labels.** Line 2, `record class`, says what the numbers of a run are. A run is a controlled run only when it
observed every condition itself: a checkpoint, no block on a fallback row, a captured launch sequence,
the three statements of the `checks` lines, no other process on the GPU, the clocks. Otherwise it is `orientation`
and the line lists every reason, in that order, and the rate line reads `decode rate (orientation)`. What a run
could not observe of the GPU's other processes or of its clock is `not observed`, never assumed, and the launch
sequence is captured where the run replays its recorded step -- the stack `native`, by default: a run with
`--no-capture`, on a functional-validation stack or with a block of its plan on a fallback row is `orientation` with
the reason `launched from Python`. The `scope` line behind it is always there: the decode loop of
one process, with no request queue, no scheduler and no network. The `kernels` lines give the launches of a step on
exact rows, by provider, the block calls on fallback rows and what else a step launches. The `checks` lines are
three statements, each with its own verdict: the blocks against the reference at the judged positions; the timed
requests and the traced request gave the checked request's token ids, step for step, every timed request left the
state in the same bytes and the stored weights still hold the bytes of their load; the kernels of the traced steps
are the plan's. A statement that does not hold prints its `FAIL`, the rate line says why no rate is printed, and the
run ends in `[00] FAIL`; kernels that could not be observed are `NOT OBSERVED` with the reason, the run keeps its
rate as `orientation` with the reason `kernels not observed`, and it ends in
`[00] RAN <stack> stack (kernels not observed: <reason>)`. The line `with draft tokens` says that a plain run does
not time it: `--perf` with `--draft-tokens N` reports that rate, in a run of its own ("With draft tokens" below). A
report holds no speed-up, no baseline and no figure of another GPU class.

**The `GPU` lines and the record class.** Another process on the GPU is the reason `shared GPU`. A process list the
run could not read, or in which it did not find itself, or beside a device memory in use that its own does not
explain, is `other processes not observed`: a list is never assumed to be empty. The clocks give
`clocks not observed`; `too few clock samples`; `SM clock fell to <n> MHz`, a sample below 97 % of the median where
no lock was declared; `below the declared lock` and `above the declared lock`, a sample below 97 % or above 103 % of
a lock that was declared; and `limit reported: <names>`, the driver's own names. That the driver saw the GPU idle in
a sample is counted in the file and is no limit. A `not observed` names its reason, one of a closed list, and never
a path; the report never prints the word 'locked'. None of this makes a run a controlled run while its launch
sequence is not captured.

**A run whose steps are replays.** On the stack `native` the mode times what a default run runs: the checked request,
the warm-up request and the timed requests are replays of the recorded step, one launch and one host read per token;
`protocol` reads `launch sequence captured`. The checked request is replayed with the recorder on, and the checks
launch every step of it again from Python: a `checks` line says that the replayed steps are the same steps launched
from Python, ids and logits, all of them, and leave the same state. The traced request is launched from Python, as in
every run of the mode -- the kernel check and the per-kernel table need it, and the table says so in its own line,
and under it, where a row states launches that only a recording holds, what a replayed step holds that no row of
the table has: those launches by name, the copy of the chosen ids and the position updates -- and behind it a second traced request replays its first 16 steps under the profiler: their launch records are held to
the traced steps launched from Python under the kernel check, and their GPU busy is the one the `step` line prints:
`one replay of <n> launches and one host read`, then `GPU busy ... ms in 16 traced replayed steps, positions ... to
... (an upper bound: tracing lengthens kernels)`. A replayed step has no launch path from Python between its blocks, so such a run forms no
launch overhead, prints no note about it and no stretch of tracing. The report file states the launch path with the
reason of a run launched from Python, what the recorded sequence holds, and the facts of the replayed traced steps.

**The report file** (`--perf-report FILE`; default `report-<UTC time>.json` in the current directory, so one command
can be run twice; a file that exists, or that another output flag of the run names, is an `ERROR` before the load:
a report file is never written over) is strict JSON with units in its field names and no local path: `record` (the class and its reasons), `model`, `environment`,
`observation` (every reading, the samples of every request behind the checked one as counts and extremes, the two
verdicts of the `GPU` lines and the rules behind them), `kernels`, `protocol` (the counts, the prompt's hash, where
the profiler first started, what a timed request ran with and what the sampler is beside it: a child process that
the timing process neither reads nor polls between its start and its stop, or none, with the reason), `checks` (every
judged position with its reason, the lines of the checks, the three verdicts, the run's last line),
`statistics` (per statistic its definition, its value and, where there
are samples, their count, median, mean, extremes and percentiles), `raw` (every stamp of every request, relative to
its start, and the hashes of its ids and of its end state), `traced` (the steps the traced request covered and their
positions; GPU busy, idle time, kernels and copies of every traced step; the resolution of the profiler's time
stamps as found), `per_kernel` (every row of the table: its blocks, its launches against the planned ones, the added
and the recorded time of a launch, its time per step as median and as mean, its share, the launch shapes of an exact
row and of a library's row, there with the name of the kernel the library launched), `memory`, `startup` (the seconds
of every stage) and `text_path`. The file's first field names its schema,
`model-sample-performance/6`. The screen is rendered from the data of a file of this schema (`screen` in
`model_samples/perf.py`); handed a file of another schema, written by another version of the mode, it renders nothing
and says so in one sentence that names both schemas.

The report, with dots where a run prints a value (of a run launched from Python: a checkpoint on the stack `native`
with `--no-capture`, on a GPU the run had to itself; a run that replays its step prints what the paragraph "A run
whose steps are replays" says in the place of the end of its `protocol` line, of its `step` lines and of its `note`,
one more line of `checks`, and no reason `launched from Python` in its `record class`; the checks' own lines come
before it, the `text out` line and the last lines of a run after it):

```text
cuDNN Frontend model sample: decode performance report
record class          orientation, not a number of record: launched from Python
scope       the decode loop of one process: no request queue, no scheduler, no network
model       <checkpoint>, ... layers | ... sequence | greedy
GPU         <name>, compute capability ..., ... SMs | other compute processes: none seen
            clocks observed: yes (SM ... MHz median, ... min; no limit reported) | host load ... on ... cores
kernels     ... launches per step on exact rows: cuDNN Frontend ..., FlashInfer ..., PyTorch ...
            no block calls on fallback rows; a step also launches ... kernels and ... copies
protocol    warm-up ... steps | timed ... steps x ..., end token ignored | launched from Python, not captured
checks      blocks against the reference at positions ...: PASS
            timed requests give the checked request's tokens and state: PASS | kernels, traced steps: PASS

decode rate (orientation)   ...  tokens/s per sequence   (... ms per token; ... requests within ... %)
                      token-to-token interval: median ..., p90 ..., p99 ... ms
time to first token   ...  ms for a ...-token prompt (... decode steps: this sample has no prefill kernel)
step                  ...  ms; mean ... = GPU busy ... + launch overhead ... + host ...
                      launch overhead: an estimate (GPU busy is the traced request's and an upper bound)
                      median of the per-step remainders: ... ms (launch overhead is their mean)
                      (GPU busy from ... traced steps, positions ... to ...; median ... ms;
                      tracing lengthens a step by ... %)
with draft tokens     not timed by a plain run: --perf with --draft-tokens N times it, in a run of its own
memory                weights ... GiB | state and cache ... GiB | peak reserved ... GiB  (GiB = 2^30 bytes)
note                  launch overhead (an estimate) ... % of the mean step = ... us per block call: time in
                      this sample's call path from Python, not kernel time

per kernel, per step (traced request)                        launches  us/launch  ms/step  share of GPU busy
  launched from Python: not the time of a kernel inside a captured sequence
  us/launch = the time a launch adds to the GPU's timeline
  embedding                                                       ...        ...      ...    ... %
  add_norm_quantize                                               ...        ...      ...    ... %
  projection.fp8.in                                               ...        ...      ...    ... %
  linear_attention.step                                           ...        ...      ...    ... %
  flashinfer.gemm.bmm_fp8: projection.fp8.out                     ...        ...      ...    ... %
  mlp.gate_up                                                     ...        ...      ...    ... %
  flashinfer.gemm.mm_fp4: mlp.down                                ...        ...      ...    ... %
  attention.prepare                                               ...        ...      ...    ... %
  flashinfer.decode.trtllm_batch_decode_with_kv_cache: atten      ...        ...      ...    ... %
  attention.gate_quantize                                         ...        ...      ...    ... %
  output_head.quantize                                              ...       ...    ...    ... %
  flashinfer.gemm.mm_fp4: output_head                               ...       ...    ...    ... %
  beside its kernel: projection.fp8.out                           ...         --      ...    ... %
  host path: token_choice                                           ...         --    ...    ... %
  host read                                                       ...        ...      ...    ... %

report file           report-<UTC time>.json (every number, its definition, the protocol, the environment)
```

Without `--model` the same protocol runs on the reduced seeded model: every time then carries `reduced model:`, no
rate is printed, and the text is written nowhere. The GPU test of this area runs that form.

### With draft tokens

`--perf` beside `--draft-tokens N` (or `--speculative-config JSON`) is the mode for the loop of speculative decoding
at that count of draft tokens: one request, one prompt, greedy verification. One run reports one count; the report of
decode without a drafter is a plain run's, and a run prints neither a speed-up nor the other run's figure.

```bash
# The decode rate with 1, 3 and 5 draft tokens: three runs, three report files. The plain rate is the command above.
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --draft-tokens 1 --draft-vocab draft_vocab.json --perf
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --draft-tokens 3 --draft-vocab draft_vocab.json --perf
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --draft-tokens 5 --draft-vocab draft_vocab.json --perf
```

**What it runs, in this order.** The checked request: the request of an ordinary run with draft tokens and every
check of such a run but the kernel check, with no profiler pass. A warm-up request and the timed requests, each from
the state zeroed in place, with nothing but the loop inside -- per step the drafter's passes, one verify step, ONE
host read, the host's count of the kept tokens -- and no recorder, no call log, no profiler, no text. Then the traced
request: the request once more with the recorder on, its first steps under the profiler -- the first profiler pass
of the process, behind the last timed request -- and the kernel check on them. Then the checks after: every timed
request and the traced request produced the checked request's token ids and kept the same count at every step, and
the stored weights still hold the bytes of their load. Then the report, and behind it the text of the checked
request.

**The protocol.** A request is the prompt, its first new token and `--perf-steps` new tokens behind it, the end
token ignored (default 256: 257 new tokens); `--perf-warmup` bounds the warm-up request the same way,
`--perf-requests` is the number of timed requests, `--perf-report` and `--perf-clock-lock` are those of the plain
mode. `--perf-trace-records`, `--stack reference`, `--force-tokens`, a limit flag and a second prompt do not apply
and are usage errors by their own sentences; a flag of the mode without `--perf` is one too.

**The rate.** The decode rate of a request is its new tokens behind the first divided by the time from the host
read of the first new token to the host read of its last step; the run's rate is formed from the median of that time
per token over the timed requests. It is never formed from a step: a step yields between one new token and one more
than the count of draft tokens, and the screen prints the step-to-step interval and the new tokens per step beside
the rate. A request ends at its count of new tokens: what its last step yields behind that count is not emitted and
not counted, so the new tokens per step of a short request are fewer than the kept tokens and one. The time to first
token is from the request handed to the session to the first new token on the host --
the prompt's decode steps, each but the first behind one pass of the drafter.

**What a run calls itself.** Every step of a run with draft tokens is launched from Python: the drafter's passes and
the verify step are not one recorded launch sequence, so the time between two host reads holds the interpreter's
path between the launches. The run says so three times -- in the line it prints before the load, on the screen's
`launch path` line, and as the reason `launched from Python` of its record class -- and its record class is
`orientation` until such a step is recorded and replayed; the file holds `"performance_claim_eligible": false`. The
other reasons are the plain mode's (a fallback row in a plan of the run, a check that did not hold, kernels that
were not observed, another process on the GPU, the clocks). A check that does not hold prints no rate and ends the
run in `[02] FAIL`; kernels that could not be observed end it in
`[02] RAN <stack> stack (kernels not observed: <reason>)`.

```text
cuDNN Frontend model sample: decode performance report with 5 draft tokens
record class          orientation, not a number of record: launched from Python; ...
launch path           every step is launched from Python -- the drafter's passes and the verify step are not
                      one recorded launch sequence -- so the time between two host reads holds the
                      interpreter's path between the launches: no figure of this report is a controlled figure
scope       the loop of speculative decoding of one process: no request queue, no scheduler, no network
model       ..., 64 layers | 1 sequence | greedy verification of the drafted tokens
drafter     qwen_dense drafter, 18 block calls a pass; draft vocabulary ...
GPU         ..., compute capability ..., ... SMs | other compute processes: ...
            clocks observed: ... | host load ... on ... cores
protocol    warm-up ... new tokens | timed 257 new tokens x 3 requests, end token ignored
            launched from Python, not captured
checks      the checked request, against decode steps of the same tokens and against the reference: PASS
            timed requests give the checked request's tokens and kept counts: PASS
            kernels, traced steps: PASS

decode rate (orientation)   ...  tokens/s with 5 draft tokens   (... ms per token; 3 requests within ... %)
                      step-to-step interval: median ..., p90 ..., p99 ... ms
                      new tokens per step: ... (... of 5 drafted tokens kept, measured)
time to first token   ...  ms for a ...-token prompt (... decode steps, each but the first behind one pass of
                      the drafter)
plain decode          not run by this mode: --perf without draft tokens reports it, in a run of its own, and
                      the tokens of the two runs are not compared: on a checkpoint they may differ

report file           report-<UTC time>.json (every number, its definition, the protocol, the environment)
text out              the 257 new tokens of the checked request: goes to stdout after this report
```

The text of the checked request is written once, behind the report: nothing reaches standard output (or
`--text-out`) before the checks and the report. The `plain decode` line says what the report does not hold: the
verify step and the decode step may launch other kernels for a block, so on a checkpoint a run with draft tokens
and a plain run can choose another token at a near tie and part from there; the rate is the rate of this run's
tokens. On the seeded model the ids of a run with draft tokens are held to the plain run's of the same process.

The file has a schema of its own, `model-sample-performance-draft/1`: the record class and its reasons, the model
and which row served each block of the drafter, the environment, the protocol, the three statements of the checks,
every statistic with its definition and unit, the observation of the GPU, and per request its stamps relative to its
start, the count every step kept and a hash of its ids. Without `--model` the run is the seeded one: its acceptance
is scheduled, not measured, so it prints no rate, and every time carries `reduced model:`.

## What is verified where

| what | by | where |
|---|---|---|
| the helper layer without a GPU: tables, plan, declines, memory sentence, environment check, token choice, stop rules, a decode of a tiny geometry on the CPU, also through the sample's own loop function; the sample's flags and its last line; the tie-out itself on stated tensors and through stand-in providers with deliberate defects (a NaN, one wrong value head, a row that reads its neighbour); the drafter as a model of a plan: its table in every stack on stated facts, every row at any row count, its call sites, the five provider keys of its pass in the closed list, and its two tables of the family README against the data | `test/python/misc/test_model_samples_plan.py` | any host, level L0 |
| the weight formats: the bf16 copies both stacks read against a decode written from the format definitions, the quantisers, both merge rules, the reference multiply, also where the operand brings a scale per row beside the weight's (against a loop over the code values), and the slice of such an operand by rows; the container a kernel's bytes travel in to a consumer on a fallback row, with the index of the 128 x 4 block-scale layout against the layout rule; a checkpoint directory generated in the test: described from its headers, bound through the family's name map, read back bit for bit, decoded on the CPU to the bytes the same tensors give from memory; the declines of a checkpoint the family does not read; the errors of a copy that is not whole and of what else a user can get wrong, each as the one line the sample prints; the memory sentence of `--model` before a tensor is read | `test/python/misc/test_model_samples_weights.py` | any host, level L0; the checkpoint tests skip visibly without `safetensors` |
| the text side: the synthetic tokenizer and its stream; chat requests from JSON files; a chat template with the constructs of a checkpoint's own (tool schemas, a reasoning block, tool calls and results, several turns, an option, a refusal) against stored strings; a tokenizer trained in the test, encoded, decoded and streamed, also when it was saved with truncation and padding; the requirement file. And the request body of a chat client: answered field by field, with one case for every field that would change the output (accepted at its neutral values, refused by name elsewhere) and one for every other refusal; the limit of new tokens of a request against `--max-model-len`; the two lines a run prints before the load; the sink of the generated text (pieces flushed, a file, a reader that went away); the sample's loop writing the text between its steps; and the sample's `main()` on the CPU to its last line, on a checkpoint directory generated in the test, with a request body from a file and from standard input -- standard output the text alone, standard error every line of the run | `test/python/misc/test_model_samples_text.py` | any host, level L0; the checkpoint tests skip visibly without `jinja2`, `tokenizers` or `safetensors` |
| the kernel check without a GPU: the canonical ids of the kernel families, the reader of an exported trace, the wiring order of a step and its call log, the form check on the objects, and the comparison on constructed launch records -- an extra launch, a missing one, a swapped pair, a kernel of a fallback family where none is declared, the expected name with another grid, block or shared memory, another symbol, an undeclared copy: each fails with its own sentence; through a session, stand-in providers whose launches a stand-in profiler records, among them one that declares one kernel and launches another and one whose calls another entry instance served; a traced pass without the call log of every step; the sample's `main()` run to its last line on the CPU: `PASS`, `FAIL`, and `RAN` without a profiler; the file `--dump-census` writes | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the stack `native` without a GPU: the plan of a step, stack by stack -- no block call on a fallback row on compute capability 10.0 at 148 SMs, the rows in which `fe-entries` differs, the kernel of every block, the kernel table row by row, and the launches of a step with the blocks left on fallback rows; the gate entry's adapter over a stand-in entry, its twin and its band on stated tensors (a byte outside the two codes, a byte off the nearest code beyond the margin, a NaN byte: each fails); the norm entry, which a step calls in several forms: the call sites of the wiring and the form the row names for each, its adapter over a stand-in entry (one instance per form, the residual stream in place, buffers of its own, what it hands a fallback consumer), its twin and every rule of its band on stated tensors, and through a session a call served in the form of another site, a chain under the row's name, a launch more, a launch less, a launch under the symbol of another form, a traced pass without its call log and four kinds of wrong byte: each fails with its own sentence -- and a launch more behind the kernel, in front of a fallback row, which the check does not see, pinned as that; a row that names the layer widths its entry serves: a model of the family with another hidden width plans on the reference chain, with the real entries; the fused gate / up entry: its adapter over a stand-in entry (the config stated whole, the weight in the kernel's row order, the two scalars, buffers of its own, a row-major operand brought into the layout by the adapter), its twin and both rules of its band on stated tensors, its four rows by row count, with the fallback row from 65 rows, on compute capability 12.x and at another MLP width, and through a session a call served in another form, a chain under the row's name, a launch more in front of its kernel, a launch less, a launch in another shape than the entry states, a wrong code and a wrong block scale: each fails with its own sentence -- and a launch more behind the kernel, which the check does not see, pinned as that; the sample's `main()` with `--stack native` to its last line | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the rows a library serves, without the library: the real adapters over a stand-in of FlashInfer through a session -- the clean run, and each control: the same call inside a tuning context of the library and after one, a launch more, the kernels of a multiply over a copy under the row's name (each fails the kernel check with its sentence), a wrong element (fails the block in its band); the library's own choice of kernel -- the other kernel class or another grid of the 4-bit multiply, a cuBLASLt kernel, a split pick and the library's own kernel for the 8-bit multiply -- (each passes, named on its row's line), a kernel of neither family (fails); the first use while the run is planned and its two declines; a missing and an unvalidated package through the sample's last line; the stored 4-bit weight in the layout the library reads; the same rows in a step of speculative decoding, behind the drafter's passes: the kernel the library launched named at the model's call sites; the requirement files against the adapter; the library's download switched off and the level of its own lines set before the adapters' one import, and through the sample's last line a level that is named, none, and a text that names no level; the ignore list of the Dependabot entry against the packages the constraints pin, and the form of its items (a name and the three update types of a version update, nothing else); the policy sentences | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| what a run holds of a weight, without a GPU: per multiply block the stored tensor the loader keeps when asked (8-bit codes with their scale; packed 4-bit codes with their block scales and global scale), bit for bit what the bf16 copy is made from, and the bytes the family states for each form against what a load holds; which forms the plans of a run ask for (a follower on a fallback row keeps the copy); a weight kept in the row order its provider multiplies on: the layout asked of the provider, the same bytes in that order and in no other stored form, the checksum taken of them, the copy made from them bit for bit the copy of the checkpoint's order, a layout without its stored weight named; a session on weights that were loaded for another plan, in both directions, and on a stored weight in another row order than its block multiplies on: an error that names the block before its first step; the reference's copies made for one call -- every check line equal to the same run with its copies kept, the copies counted, the run's weights untouched, a wrong element still failing its band; each such copy gone when its call returns (weak references to the tensors, through the checked pass and through the reference's own passes); a block that writes into its stored weight -- every block line holds, because its reference moved with it, and the run fails on the weight by block and layer, before the checks or during them, where the same block in a run with its copies fails its band; the checksum behind that on stated tensors (one byte, two rows exchanged, two bytes exchanged along a row, a scale); the maker of such copies refused for every session but the reference of the checks, which is not traced; and, with a test's own blocks on the stored format on every multiply (two provider rows multiply on a stored weight today, the in-projection's and the gate / up step's), a run without a copy of any multiplied weight through all its checks, with its memory sentence and its bytes of a step | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the loader of a checkpoint's drafter without a GPU: the 8-bit quantisation with one scale per row against a quantiser written from the format's definition, bytes and scales -- a row of zeros, a row at the smallest scale, quotients exactly between two codes, and two elements that a multiplication by the reciprocal of the scale would code differently; the draft vocabulary (each id once, in ascending order, inside the model's vocabulary, with what was dropped counted) and every file its reader refuses; the family README's call of the loader and its recipe for a draft vocabulary, run as they are written; a checkpoint directory with a drafter, generated in the test: the manifest from the headers alone, the rows of the head against the bytes of the shard file read by the header's offsets, the 8-bit weights and the order of the parts of the merged ones, what a load reads; every drafter the loader declines, by name; two tensor lists bound to one checkpoint. And the functions and reference chains of the drafter's draft pass, each held to its definition, since a block on its chain is judged by nothing else: the quantiser of a row of a step against a quantiser written from the format's definition (a row of zeros at the smallest scale, a product that saturates, two rows of two magnitudes, and the two elements that a division by the scale would code differently); the joint quantiser of the two normed halves, their order and their one scale; the gate with one rounding and SiLU x up with two against their formulas, element by element, with the model's own chains byte for byte what they were; the token choice over equal columns; a pass over 2 and over 6 rows of a sequence against that many passes of one row, rows and cache byte for byte, at one sequence and at two; through a recording stand-in for the blocks, what every pass of a step is handed for every kept count; every block of the drafter's plan, as the plan builds it, against the function it stands for, and one pass through the plan's blocks against the same pass written out from the functions; every block of a pass over two sequences through the tap of the tie-out, each sequence alone; the family README's draft step, run as it is written; the model's stored forms and the drafter with its copies loaded together from a checkpoint generated in the test, with `memory_bytes()` against what is held | `test/python/misc/test_model_samples_drafter.py` | any host, level L0; the checkpoint tests skip visibly without `safetensors` |
| a session with a drafter without a GPU, the seeded drafter of a tiny model on the CPU: the step through `speculate` with scheduled drafted tokens (the ids of the plain session, every count kept, the drafter's own proposals recorded) and on the drafter's own proposals; every line of the comparison with the two of the drafter; replay with the proposals; eight wrong passes, each failing the line that sees it; a second prompt set and a restored snapshot; the refusals; the kernel check of such a step on constructed records (the gathers, a copy between two exact rows, two host reads, a launch in another shape than the entry states at the model's site); the report's acceptance lines and bytes; the memory sentence with the drafter at the published widths | `test/python/misc/test_model_samples_verify.py` | any host, level L0 |
| the kernels under a drafter's pass, without a GPU: the adapter of the per-row 8-bit row quantise entry over a stand-in of it -- the row's form as the entry's whole config, the width as the one field of the geometry its row names, buffers of the call's own, the reference's bytes for the codes and the scales, every wrong table by name; a session whose drafter has an entry's row -- the table resolved at one row per sequence and at the rows of a verify step and the two held to one another, the first launches at both row counts before the first step, a call served by the plan of its rows; the checks' line of the drafter's passes, and a stand-in that writes one code or one scale wrong failing it; the kernel check holding the first pass to the entry's facts at the rows of the call; the two sentences a run says of its drafter; the adapter of the row argmax entry over a stand-in of it -- the width as the size of the drafter's list, the logits and the id table handed over as they are, a vector of the call's own in the table's dtype, the reference's bytes with the largest value twice in a row, every wrong table by name, a list of a size the entry declines -- and a stand-in that returns one wrong id failing the token choice's line of the checks | `test/python/misc/test_model_samples_drafter_kernels.py` | any host, level L0 |
| the performance mode with draft tokens, without a GPU: a request of the loop on a clock that counts -- the prompt, the first new token, then per step one `speculate`, one host read, the host's count and `accept`, with every stamp where its definition says and the tokens behind the request's count not emitted; the statistics on requests written out (the rate from the time per new token, never from a step); through a session with a seeded drafter on the CPU: no profiler pass before the last timed request, the screen at no more than 110 characters with its `launch path` line and the record class `orientation`, no rate for a reduced model and a rate under `(orientation)` otherwise, the file as strict JSON of its own schema with a definition beside every statistic and no path; a timed request, and the traced request, that keeps one drafted token too many: no rate, and the run does not pass; the text of a checkpoint's checked request, written once and behind the report, and the report's sentence that no token of such a run is compared with a plain run's; the flags of the mode beside draft tokens and every refusal by its sentence | `test/python/misc/test_model_samples_perf_draft.py` | any host, level L0 |
| the program in the performance mode with draft tokens, without a GPU: `main()` on stand-in providers and a stand-in profiler to `[02] PASS` -- the mode's line before the load, the checked request without a traced pass, the kernel check once and behind the traced request, the report and its file; a launch more in the traced steps (`[02] FAIL`, no rate); no profiler (`RAN`, never `PASS`); a report file that exists (one `ERROR` before the load); a count below what the seeded schedule needs (one `ERROR` that names `--perf-steps` and the count to type); and that an ordinary run with draft tokens does not import the mode's module | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the performance mode without a GPU: every statistic on constructed time stamps (the time per output token, the rate, the nearest-rank percentiles, the run's value as the median over its timed requests, the time to first token, the step and the loop's host time at the traced positions); the GPU side on constructed launch records (GPU busy as the union of a step's intervals with an overlapped stretch counted once, the step taken apart and the rule for printing launch overhead as a term, tracing's stretch, the rows of the per-kernel table by the place in the wiring on stated sites and on the family's own plans of `native` and `fe-entries`, the rows of the blocks a library serves and of what a block launches beside its kernel, blocks on fallback or host entries that share a row, the rows against GPU busy, a record without a row, whole-microsecond stamps, the launch records of `--dump-census` with their start and end); the judged positions from the request and the family's page; the record class from its conditions; through a session on the CPU with stand-in providers and a stand-in profiler: no profiler pass before the last timed request, nothing but the step inside a timed request, the reference checks at the judged positions, the three statements of the `checks` lines, a timed request that computes other tokens, traced steps that launch another kernel, kernels that cannot be observed, a check that fails before anything is timed; the screen in every form at no more than 110 characters a line; the report file (strict JSON, a definition beside every statistic, no path, never written over, its schema, and a file of another schema refused in one sentence that names both); the `kernels` lines on the family's own tables; every refusal of the flags before the load; `main()` with `--perf` to its last line, also where a statement of the checks does not hold; an ordinary run that prints what it printed and does not import the mode's module; every stamp of a timed request at its event, with the device synchronised between the zeroing of the state and the request; each number of the screen against the field of the file its label names; and the public text of the mode -- the sentences of this page's section, of the family's flag table, of the guide's rule and of the program's own text, each asserted beside the behaviour it states, with this page's words, its `stage` row and its example of the report against the code | `test/python/misc/test_model_samples_perf.py` | any host, level L0 |
| the observation of the GPU by the performance mode, without a GPU: on constructed samples the cut by the bounds of a request with every figure of a request, the own-process test behind `none seen`, the memory rule, every form of the clock line with a declared lock above and below the observed clock, and what each observation does to the record class; through a stand-in for the driver's tool, written by the test: a reading, a tool that is missing, fails, hangs or answers something else (`not observed` with a reason of the closed list, no path), the sampler's child process with its two loops, which end with their pipe, also where the tool does not end when it is asked to or, on Linux, the child that keeps them is killed; through a session on the CPU: every call of the observer against the stamps of the requests, the reading before the load in `main()`, the declared lock in the header, on the screen and in the file, every form of the `GPU` lines at no more than 110 characters, and an ordinary run that asks no driver | `test/python/misc/test_model_samples_perf.py` | any host, level L0 |
| a run with draft tokens without a GPU: the speculative configuration key by key -- one case per key of its three tables: a key that is read held to what is accepted and required, a neutral key at its value and at `null`, a refused key by name with its reason, and a key no table holds; the flags of such a run and every refusal by its sentence, a plain run's flags among them; which flags make a run one with draft tokens; the line it prints before the load; its `main()` on the CPU to its last line on a checkpoint directory with a drafter that is generated in the test, a request body from a file and from standard input -- standard output the text alone, the tokens and the kept counts those of the library's loop; three wrong loops through `main()`, each failing its line; on stated facts the four plans and the one memory sentence before the load, and a count of drafted tokens no row holds as a `SKIP`; the last line of both kinds of run over every input against the table of last lines; the memory figures of its help text; on stand-in providers the stack `native` to its last line: `PASS`, `FAIL`, and `RAN` without a profiler; the two refusals of a drafter that is not the session's own; a snapshot behind a step that kept drafted tokens; the README's recipe on the files of both kinds of run; what loading the program and reading its flags imports | `test_model_samples_text.py`, `test_model_samples_plan.py`, `test_model_samples_census.py`, `test_model_samples_verify.py`, `test_model_samples_drafter.py` under `test/python/misc/` | any host, level L0; the checkpoint tests skip visibly without `jinja2`, `tokenizers` or `safetensors` |
| the attention preparation on its entry, without a GPU: the row and what falls to the reference chain -- another GPU class, another head width, another rotary section; the adapter as it is over a stand-in entry that records what it is handed: four views of the in-projection's row, the table rows of the cache, the two halves of the pool, outputs of its own per call, every field of the form as an argument, a row without one refused, a pool of another page size refused, of smaller pages and of larger ones, and the three outcomes of its first use while the run is planned; a decline of the entry at load, of its build and of its launch, as an error that says whose it is; the same operands through the entry's own host check; the twin against a version written from the entry's page and the band's terms against the entry's suite; the judge on a kernel-like fp32 chain, and on each defect alone (an element two units off, a gate bit, a value bit, a key row at the neighbouring slot, a written row no position names, a NaN); the kernel check on constructed records; the counts of both stacks and both kinds of step; and through `main()`, each failing its run: a slot table and a position table one row late, the twin's rotary halves exchanged, an accessor that exchanges two pages | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the memory sentence at many sequences, without a GPU: what the checks of a run hold for every sequence beyond the first, term by term against tensors built in the test (a record, a state on plain caches, the pool of a linear-attention layer, what the judge forms over it) and at the widths of the two-layer model to the byte; the same count against the objects that are alive at the judge of the fused step inside the checks of a run on stand-in providers (three records and the clones of a fourth, two states, three saves of the pool); the sentence on stated facts at 1, 85 and 1,024 sequences and for the default run of the four stacks; of a run of several counts the largest part and the other sessions' records, a session behind its prompt, nothing at one sequence, on the reference stack and for a family that counts nothing; what the plan hands the count for a run with a checkpoint -- the steps the session records and a second reference, at four sequences of the published widths -- through to the sentence; the reference session of a count, its state and its record released when the checks of that count return, on two counts with Python's collection of reference cycles switched off; the clause in the three forms of the sentence; a run of 1,024 sequences declined before an entry builds anything; the list of hashed files against the fixed point of its rule, formed from the files; and an override by key, which takes the row of the run's stack where that row names the same call and the first declared row elsewhere | `test/python/misc/test_model_samples_plan.py`, `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the paged attention cache of a state, which the row of the attention preparation's entry asks for, without a GPU: the pool a state builds and the pages a sequence owns; a write at the page and row of its position and nowhere else, and the reads of the first positions against the plain cache, by index arithmetic written in the test; the position and slot tables value by value, the cos / sin rows against the reference chain's own function, the views a kernel is handed, and a cache that refuses tables built for another pool; a session on a paged cache against the same session on the plain one, byte for byte, with a prompt longer than a page, across positions 63 and 64 and to the last row of the last page; the checks of a run on it (the block that asked for the pool judged, every sequence alone on its window of the pool); two layouts in one session, and a page that is no whole number of positions, as a wrong table; the memory sentence with the pool and the tables; verify steps that reject rows on both sides of a page boundary, the rejected rows filled with NaN and never read; a snapshot and its restore; the three wrong loops of a session behind its prompt, each failing its line | `test_model_samples_plan.py`, `test_model_samples_verify.py` under `test/python/misc/` | any host, level L0 |
| the band of a library attention kernel that documents no numerics contract, without a GPU: the twin -- the reference chain itself, which also keeps the two operand terms of the bound in fp64 -- against the chain's bytes on a plain and on a paged cache, at one token per sequence and at several, in both reference precisions, and its terms against the definition written out row by row and head by head; the three constants and the text a run prints; the judge on the model's own cases (the chain itself; chains whose softmax weights are each rounded to bf16, with the divisor exact and with the divisor rounded apart from them; the model's extreme at 0.9 of its largest rounding error and at all of it) and on each defect alone (the extreme at 1.5 of that error, the bf16 value next above a bound whose chain is zero, one element one spacing beyond its bound, a NaN, an infinite value, a byte of the cache the call changed); the control arms, each failing: on built operands the band at half its coefficient and with the weight term of weights held at fp32, on drawn ones a length one too long and one too short, a page-table entry exchanged, the scores at a library's default scale, a value row off by one slot, every row of a step attending to all rows after the step; what the band cannot see, pinned as that: a value row off by one slot among 2,051 attended rows; and the one exception of rule 8 of the guide, word for word | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the attention core on a library's paged decode attention, without the library: the real adapter over a stand-in of FlashInfer that keeps the library's own defaults and records what it is handed -- the query as it was handed, the two halves of the pool and the rows of the state's page table and lengths as the state's own memory, the run's maximum length and the scales as numbers of the host, one workspace per device, a zero counter buffer of the library's size, an output buffer per call, the backend named in every call; each operand the library would misread declined by name, tables of 64-bit words at two sequences of two pages and pinned as unseen at one sequence of one page; the first use, one scratch call per step shape at the run's maximum length; the kernel binaries held to their manifest before the first call -- a binary missing or changed, a manifest line missing, a header that is not the manifest's file, no manifest, a manifest that is not the library's -- each a `SKIP` with the library not called, the set per GPU class, and the sentence by what the installation holds; the states of the kernel-binary package that are declined while the run is planned; a file the library itself did not find, as a `SKIP` without the library's text, and the interpreter's report of it kept off the streams during the first use alone; the kernel check on constructed launch records -- another variant and another grid pass, at either maximum length and on another 10.x class, and the line of the row names what was launched; a kernel of another head width, a launch in front and one behind each fail, and a pool byte the call changed fails the block; and through `main()` the control arms of a run of more than one page per sequence, each failing: the lengths one too long and one too short, two page-table columns exchanged, the scores at the library's default scale | `test/python/misc/test_model_samples_census.py` | any host, level L0 |
| the output head's quantise on its entry, without a GPU: the block between the final norm and the head in the wiring of every stack, its row and what falls to the reference chain -- another GPU class, 1,025 rows, another hidden width; the adapter as it is over a stand-in entry that records what it is handed: the rows as they were handed, one scale element per value, outputs of its own per call in whole bands of 128 rows, the three fields of the form as arguments, a row without one refused, the outcomes of its first use while the run is planned; the hand-over through the session's tap -- the final norm handed no quantisation, the quantise handed that norm's rows and the head's own quantisation by identity, the head what the quantise returned -- in a plain step, a verify step and the prompt's decode step, and once on a generated checkpoint whose head scale is no layer's; the twin against the kernel's rule written out, the judge on a kernel-like chain, on rows that hold every rounding tie of the code grid, and on each defect by its own count; the kernel check on constructed records -- the entry's kernel in another grid, an entry in another launch arm, a launch or a fill between the final norm, the quantise and the head; the bytes of the reference stack against the wiring as it was; through `main()` a wrong code and an un-inverted scale, each failing the block's line | `test/python/misc/test_model_samples_census.py`, `test/python/misc/test_model_samples_verify.py`, `test/python/misc/test_model_samples_weights.py` | any host, level L0 |
| the wiring file of a family, without a GPU: its functions on recording stand-ins for the blocks -- the calls of a step and of the drafter's passes (block, layer or pass, call site, order) against the file's lists and against what the model and the drafter hand a plan and the kernel check, for layer orders from one layer to the published 64; what every call is handed, by identity, and a view held to stand in the memory of the tensor it is taken from; tensors that raise for anything but a row count, a view and the one stack of a step's proposals; and what stays in the classes: the views of the state a step is handed, the refusals in front of the first call, the state's books | `test/python/misc/test_model_samples_wiring.py` | any host, level L0 |
| the seeded run of each kind on the functional-validation stack `fe-cublas`, by its name: `[NN] PASS` with its own checks, both streams held, and the one line that says the stack is launched from Python; what a default run does where a package of its stack is not installed, on every GPU of compute capability 10.x and without uninstalling anything: one `[NN] ERROR` line that names the package, exit code 1, nothing loaded; the same run on the stack `fe-entries`, in a fresh interpreter: the cuDNN Frontend rows of `native` with their tie-out and the kernel check on real launches -- for a run with draft tokens whole steps: the drafter's passes, the verify step, the one host read; the performance mode of the seeded model (`--perf`) on both stacks, in a fresh interpreter: `[NN] PASS`, the report in its reduced-model form, the report file (and on the sample's own stack, where its library is installed: the requests replayed, `launch sequence captured`), and in it the per-kernel table of real launches -- the rows hold every record of a step, an exact row its planned launches, and the rows' mean time per step sums to the mean GPU busy; the performance mode with draft tokens (`--draft-tokens 5 --perf`) on the sample's stack, in a fresh interpreter, at level L1 (uncovered at L0: it has run on compute capability 10.0 alone): `[02] PASS`, the mode's report in its reduced-model form with its three checks, and the file of its own schema, whose timed and traced requests gave the checked request's ids; the two reference chains of an attention layer on a paged cache against the plain one at the published widths, with the kernels they launch on the pool held to their families (none with the id of a step's embedding lookup); the attention preparation's entry over 80 plain steps across the first page boundary of the cache: the pool it wrote against a plain cache its twin fills from the same rows, by index arithmetic written in the test -- value rows bitwise, key rows inside the entry's band, every other row still zero -- and the accessors against that arithmetic; verify steps of several tokens on the pool, one of them across that boundary with rejected rows on either side, and 80 rows of a step in one launch; on compute capability 10.x the output head's quantise on its entry, called on drawn operands under two scales: every block scale the byte of the kernel's rule and every code inside its bracket, and the launch in the shape and under the symbol the entry states, at 1 row (L0) and at 6 and 1,024 rows (L1), and in the cell of 1 row the exact cells -- four rows that hold every rounding tie of the code grid at both signs under power-of-two scales, whose codes are those of the exact quotient with ties to the even code; a run of 85 sequences on `fe-entries`, which takes about 8 GiB of device memory and is level L1 (uncovered at L0): PyTorch's peak of allocated memory below the memory sentence and within 5 % of the weights held, the state and what the sentence counts for the checks; and on compute capability 10.x a run with draft tokens of 80 new tokens on `fe-entries`, level L1 (uncovered at L0): the drafter's cache past its first page of 64 positions under the attention preparation's kernel, with the drafter's cache and its proposals judged at every step | `test/python/linear_attention/frost/test_model_sample_qwen_dense.py` | one GPU the family serves; L0 runs two layers, L1 four; the cell of the paged cache runs there and on compute capability 8.0, and is skipped by name on any other class |
| the kernel check on the stack `fe-cublas` (`--check-kernels`), and the stack `native` itself | by hand; the family README states the GPU class of the last run | no requirement file of this repository's tests names the package `native` needs (FlashInfer), which is why `fe-entries` exists. The GPU test has an L0 cell for `native` that runs where the package is installed at a validated version and is skipped elsewhere: skipped is uncovered, not passing. That cell is the default run of the sample: the step recorded and replayed, the replayed steps launched again from Python, the tail, the replayed steps of the traced pass against the traced steps. Its other cells of `native`: a recorded request against the same request launched from Python at 1 and at 4 sequences -- ids, logits byte for byte, the end-state digest, a planted difference at its step, a replay past the capacity, the stream behind a declined recording --; the seeded run with draft tokens that names no stack, launched from Python by rule; the performance mode on the recorded step; a run with an empty kernel-binary directory, which ends in the sample's own `SKIP` wherever the library is installed; and the attention core on drawn operands -- five cases inside the band and the control arms at L0, a step shape for each kernel form of the library at L1 --, which needs the library's kernel binaries as well; and the hand-over behind the output head's quantise, block by block at 1 row and at 129 rows: the head's logits are the same bytes with the padded rows of the scale buffer as the quantise returned them, set to zero, and set to a pattern that is no finite value. Where the kernel binaries are not installed, the cell of the attention core, the cell of the hand-over -- it plans a session of `native` -- and the cell of the default run are skipped by the sample's own line |
| a real checkpoint: text out, and the sample's checks on the first 16 steps of every prompt | by hand, with a run record; the family README states the checkpoint, the versions and the GPU class of the last run | a GPU with room for the stack; never in CI |

`[00] PASS` on a checkpoint says that the provider blocks agree with the reference blocks on the weights both were given.
It cannot see an error in how the checkpoint was read: the two stacks read the same weights through the same name map,
scales, merges and dequantisation, so a wrong reading passes replay, blocks and tokens alike. The reading of a real checkpoint is verified
by the text the run produces, read by a person, and by comparing the ids of `--dump-tokens` with another implementation;
the host tests verify the reader on a checkpoint they generate.

No tokenizer, template or weight file of a real checkpoint is committed. A default run that skips on a GPU class is
uncovered there, not passing. No CI lane of this repository runs a recorded step: the default run is the stack
`native`, whose library the runners do not have, so the cells of the GPU test that hold a recorded step, and the cell
of the default run itself, run where that library is installed and are skipped -- uncovered -- elsewhere. What a
default run does without the library is held on every runner of compute capability 10.x: the one `ERROR` line that
names the package. The family README lists, per GPU class, whether the default run has been verified.

Version updates for `samples/models/requirements.txt` come from the `pip` entry for `/samples/models` in
`.github/dependabot.yml`, as pull requests, and are handled by the maintainers of this repository, as for its other
requirement files. The packages `constraints-native.txt` pins are on the ignore list of that entry, each by its name
with the three update types of a version update and nothing else: the entry proposes no version update for them -- not
for a pin, and not for the lower bound of `flashinfer-python` in `requirements-flashinfer.txt` either, which is covered
through the exact pin of the same package --, and a security update is not ignored. The pins are the versions
the stack `native` was last run and checked with, and a pin changes only together with a run of the stack on the new
version; a security update of one fails the host tests until that run is made. One of the pins is the library's
kernel-binary package, `flashinfer-cubin`, which the library reads at its own version alone: it is on the ignore list
like the other pins, and it is installed from the library's release index (`requirements-flashinfer-cubin.txt` names
the command).
