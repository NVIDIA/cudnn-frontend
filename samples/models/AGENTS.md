# samples/models — Agent Guide

End-to-end model samples: one process, text or token ids in, text or token ids out, a printed table of who serves each block,
and a self-check against a plain-PyTorch reference. Start with [README.md](README.md) and the family README
([qwen_dense/README.md](qwen_dense/README.md)); repository rules are in [../AGENTS.md](../AGENTS.md) and
[../../AGENTS.md](../../AGENTS.md). Host tests in `test/python/misc/test_model_samples_*.py` hold sentences of this file
verbatim: run them after editing it.

The program is three files by role -- `run.py`, the entry point and the phases of a run; `run_options.py`, its flags, help
text and refusals between flags; `run_report.py`, what a run prints and writes beside its phases -- and at module level each
imports the standard library and the modules beside it, never `cudnn`, PyTorch or the helper layer (a host test loads the
program in a fresh interpreter and holds it). Two modules beside it read what a user hands a run as data, each with the
standard library alone: `serving_options.py`, a request body and its options (rule 18), and `benchmark_card.py`, a
benchmark card ("What the benchmark card taught").

## The tripwire

A model sample has no socket, no request queue and no admission of work while a step runs. The set of sequences is fixed
before the first step. A model sample keeps no state between two prompt sets, has no cache keyed by content, and chooses
nothing at run time: every provider and route is a row of the printed table. The list of provider keys is closed; it changes
only together with a kernel, with the reference chain of a block that a kernel is to serve, or with a declared library
entry. A library's own tuner may choose among that library's kernels for a call a row names; the choice is printed with
the kernel check and is never a row. A change that needs any of these does not belong in a model sample.

Also out: a `generate()` method on the helper layer (the loop is in the program), stop strings, constrained output, logit
processors, tool-call parsing of the output, automatic choice of a stack or a route. A field of a request body that asks
for one of them is a row of the table of rule 18 and is refused there by name, never served in part. A field that table
does not hold is printed as not known and ignored, so a new name for one of them goes into the table.

A forced count is a stop rule, not a filter on the output. While a count of new tokens is forced (`--force-tokens N`, the
seeded run, the performance mode) the end tokens are kept out of the token choice -- the model's choice, and the same
way in the reference stack of the checks -- so the forced tokens hold no end token and nothing is decoded past one. It
has no flag and no field of a request body, it keeps no other id out, and where no count is forced the choice is among
every id. A drafter's proposals are not touched: one may be an end token, which the model never chooses, so no step
keeps it. Host tests: `test/python/misc/test_model_samples_stop.py`, and in `test_model_samples_text.py` the program on
a checkpoint, open-ended to its end token and forced past none.

## Rules

1. **Run or skip cleanly.** Before any load, check the GPU, the library versions and the free memory for every sequence
   count of the run (`Session.plan_table(later)`: one memory sentence for the whole run). Print `[NN] SKIP <requirement>`
   naming the fix and exit 0. After the plan nothing skips, and no `SKIP` follows a check that ran; a test that honours a
   `SKIP` looks for a failed check in the output first.
   - A package the run's stack calls that is not installed is not a `SKIP`: the run stops while it is planned, before
     anything is loaded, with one `[NN] ERROR the stack <stack> cannot run:` line that names the package and the command
     that installs it, exit code 1 (`blocks.MissingPackage`). No other stack takes the stack's place.
   - A provider that declines the operands an adapter built is an `ERROR`, never a `SKIP`. So is an entry that declines
     the geometry or row count of a row that claims the device (a wrong table).
   - An adapter asks its entry at plan time, on the real device, for the launch at the run's row count, and builds the
     entry's kernel for that row count on scratch operands. A toolchain requirement the entry names there is a `SKIP` in
     the entry's own words, before the load; a decline no nameable requirement explains is an `ERROR`.
   - An entry built from the row count alone, after stating a launch for it, is handed nothing a decline could be about:
     every typed decline of that build is the `SKIP`.
2. **State the environment before the first load.** `check_environment()` compares the installed cuDNN Frontend
   distribution with `cudnn.__version__`, says whether `cudnn` is an editable checkout and prints a source hash (never a
   path). A mismatch is an error naming both. It runs after the plan, so an unserved GPU still skips.
3. **`import cudnn` before `import torch`.** The helper layer never sets the process-wide switch for the opt-in FROST graph
   engines; a sample that needs one pins it for its own graph. A version-gated sample checks both the compile-time headers
   and the loaded cuDNN library.
4. **Public API only.** The one host read of a decode step (the chosen ids) is in the sample's loop, outside every block.
   A block's `__call__` launches on the current stream and neither reads the device nor synchronises.
5. **No downloads.** Weights and tokenizer files come from a local path, read without pickle. Print every reduction
   (depth, vocabulary, seeded weights); a seeded run prints a hash of the produced ids and "the output is not language".
   - Describe a checkpoint from `config.json` and shard headers first (`Checkpoint.describe`, the family's and its
     drafter's `describe`): the plan, the memory sentence and every decline come before a tensor is read.
   - No output names a local path; print a file or directory by its own name. Commit no tokenizer, template or weight
     file of a real checkpoint; tests generate what they read.
   - A third-party provider may build its own kernels at its first use; a sample makes that first use while the run is
     planned, before anything is loaded, and says so in one line.
     A provider's precompiled kernel binaries are not built: they come from a package of that provider at a pinned
     version (`constraints-native.txt`) or from a directory the user filled beforehand, never from a fetch inside a run
     -- a sample switches the provider's own download off before its first use, and a binary that is not on the machine
     is named with the fix: a `SKIP` where a package or a directory is there and does not hold it, the stop of rule 1
     where no package of the binaries is installed.
6. **The sample's stack is `native`.** It is the default of every run, plain or with draft tokens, with a checkpoint and without one, and its
   plain decode step is recorded once and replayed (rule 20); never chosen by what is installed, and never replaced:
   a missing package of it stops the run (rule 1). `native` is every block on a kernel that works on the stored
   weights. Every other stack is for functional validation, runs only where `--stack` names it, is launched from
   Python and says so in one line of its run; no text states a speed of one. `fe-entries` is the cuDNN Frontend rows
   of `native` with every other block on a fallback row, so it runs without further packages; `fe-cublas` is the
   fused step on its entry and every multiply on cuBLAS over a copy. A test of a validation stack names its stack;
   a test of the default run is a test of `native`, and a required cell that needs the library and is skipped where
   it is not installed is uncovered. `--stack reference` reports `[NN] RAN reference stack (no provider
   checked)`, never `PASS`; so does a run whose `--provider` flags leave no provider block to judge (`[NN] RAN (no
   provider block was judged)`, blocks line `REPORTED`). `PASS` means provider blocks were compared and held.
7. **Provider selection is data.** A family's `configs.py` holds ordered `ProviderRow`s per block; the first row whose GPU
   classes, sequence range, tokens-per-sequence range and stack contain the run serves the block. An entry that serves
   some layer widths only names them in its row (`widths`); a model with another width falls to the next row, never
   `ERROR`. An entry that multiplies on a merged weight with one scale names the call site in its row (`one_scale`); a
   load whose merge rule keeps one scale per weight row falls to the next row as well, and the table says why in the
   row that serves.
   - To add a provider: add its key to `providers.KEYS` with its factory; place its row above the rows it should win
     against and below any row of the same key that an existing `--provider` command selects; name its tie-out band;
     regenerate the family README tables (`configs.readme_table`). A host test keeps them in agreement.
   - A third-party provider is imported inside its adapter, on a device; its version is read from the distribution's
     metadata there and held to the validated list: a missing package stops the run (rule 1), an unvalidated version
     is a `SKIP`, and either sentence names the version, the requirement file and the nearest command that runs
     without it. A plan on stated device facts imports no third-party
     package.
8. **Bands are never widened in place.** The band of a block against the reference is named in its provider row
   (`tie_out.BANDS`).
   - A provider that rounds at other points than the reference chain is compared with its twin (`Block.twin`): a reference
     written at the kernel's rounding points, in the reference's accumulation precision. The band is the kernel's
     documented contract, never a width covering the distance between two chains.
     The one exception is a library kernel that documents no numerics contract and whose rounding points are not
     established: its twin is the reference chain itself, which also keeps the operand terms of a bound, and its band is
     that bound -- derived from a stated model of the kernel's arithmetic, declared with that model before any run of
     the row, held by control arms that must fail, and never taken from a measured distance; an element outside it is a
     finding, and the family README says beside the row that the row is not within one bf16 unit of the chain.
     A second exception is an entry that serves a whole layer in one call and whose own suite holds its element bar
     against a twin the sample does not have: its twin here is the layer's reference chain kept stage by stage. Its
     band gates the cosine bar of the entry's page -- on its outputs and, row by row, on the cache rows it wrote
     against the chain's -- and, bitwise, what the entry wrote against what it read; it prints
     the element bar and gates nothing with it; no number of it comes from a run; and the family README says beside
     the row that the element bar is not held against this chain (`attention_block_extend`).
   - A band names the outputs it applies to; an unnamed output is judged by its dtype, and updated state byte for byte.
   - Every band asks for finite values and is judged element by element (`(distance <= limit).all()`; a running `max`
     passes NaN). A share over a run is also held per unit of failure of the kernel (fused step: one value head of one
     sequence), padding (the null slot) excluded from the denominator.
   - The named exception to both points above is a public operation of cuDNN Frontend whose own tests hold it to an
     averaged ratio (the rms of the difference over the rms of the reference, over a call): its row is held to that
     ratio per call under the tests' own number (`gdn_prompt_op`, `tie_out.GDN_OP_BAND`). Its line holds byte for
     byte everything the ratio says nothing about, prints the largest ratio of one unit of failure beside it, not
     gated, and the family README says beside the row that the ratio is an average.
   - Declare a band before the run, never from the run's own measurement; the family declares its logits band
     (`logits_band_units` in `configs.py`). Where no band passes two correct stacks and fails a wrong one, declare `None`:
     the line prints `REPORTED`, gated on finite values only. A line that cannot fail on a finite value never prints `PASS`.
   - A logits band is a gate as deep as the family validated it: the layer count stands beside the band, with what was
     measured (`logits_band_layers`). For a deeper model the line prints the distance beside the band as `REPORTED` and
     keeps its gate on the greedy tokens. A band is not widened for depth, and none that scales with the depth is added.
   - A byte-for-byte line asks for finite values too, in front of its `PASS`: the same NaN on both sides is equal bytes. A
     tensor one side does not hold fails the line that compares it; it does not stop the comparison.
   - An adapter launches its entry and nothing else. Conversions a fallback consumer needs (a gather out of the kernel's
     scale layout, a quantisation) are launched by that consumer when it reads the operand (`weights.dequantize`). An
     operand that reaches a kernel in a layout it does not read is converted by that kernel's adapter, with its own launch.
     A static scale an entry binds as a tensor is an element made before the block's first call (`scale_elements`).
   - Weight forms: an adapter that multiplies on the stored format says so (`stored_weights`); one that reads its own row
     order names it (`stored_layout`, built by the entry's helper). The load keeps one stored form per weight (never a
     second stored tensor, never a layout made inside a call) and a bf16 copy only where some plan of the run reads one,
     decided from the plans of every sequence count before the first load. A block whose form is missing is an error
     naming it.
   - Row order: a block of a whole layer names the stored weights it is handed, by call site, each with its layout
     (`stored_operands`). The other blocks of that weight then multiply on the row order the load kept, which a block
     whose kernel names no weight row can (`any_row_order`); the rows it writes carry the order to their reader
     (`weights.BandOrderRows`, `providers.attention_rows`). Two blocks that need two row orders of one weight are a
     wrong table, named before the load.
   - Reference copies: where the load kept none, the checks make one per call (`weights.OnDemand`) from the stored form
     into the checkpoint's row order; the memory sentence states it and the checks print the cost. Only the reference
     session of the checks may make copies per call; any other session is refused the maker. The loader checksums every
     weight kept only in stored form, and the checks compare it before their first pass and after their last (`stored
     weights`: fails by block and layer). An adapter never writes into its weight.
   - A row that is a reference chain or a multiply over a dequantised copy carries a `fallback` reason. A row no test of
     this repository runs prints `unverified in CI`.
9. **A default run is a test.** A GPU test loads the program by path, makes the plain default run and the seeded run with
   draft tokens, and records each verdict in the job log;
   a required run that skips is uncovered, not passing. Host-only behaviour is tested under `test/python/misc/`.
10. **The reference accumulates in fp64** and keeps every intermediate cast of the chain it models
    ([../../test/AGENTS.md](../../test/AGENTS.md): "fp32 operands and TF32 references"). The report prints its precision.
11. **No performance table in a sample README.** Printed timings are orientation only; publish numbers through the
    `benchmark/` folder's formal mode. Licence header on every file; repository formatter settings; no absolute local
    path in any output.
12. **Sample-only packages stay at the edge.** `samples/models/requirements.txt` holds them with lower bounds (never pins)
    and a "Validated with" line; none is a package dependency. Import each inside the functions that need it
    (`TextIO.from_checkpoint` and the stream decoder: `tokenizers`, `jinja2`; `Checkpoint.describe` and the tensor read:
    `safetensors`), never at module import; a missing one is a `SKIP` naming the requirement file. A lower bound is a
    version the host tests of the readers ran against; raise it with evidence, in the change that needs it (`jinja2`:
    with a sandbox fix). The family README states the checkpoint (repository, size, licence field as on its card, date
    read, manifest hash), package versions and GPU class of the last checkpoint run. Version updates come through the
    `pip` entry for `/samples/models` in `.github/dependabot.yml` and are handled by the repository's maintainers. A library whose
    kernels a stack calls has a requirement file of its own, a lower bound with its "Validated with" line
    (`requirements-flashinfer.txt`), and `constraints-native.txt` holds the validated versions as exact pins: the
    versions the stack `native` was last run and checked with. The maintainers of this area own that list; a
    version joins it with a run of the stack on it, never with an update of the pin alone.
    The library's kernel-binary package (`requirements-flashinfer-cubin.txt`) is one of the pins, at the library's own
    version: the one version at which the library reads it.
13. **The report's GPU side comes from kernel activity records, never from a pair of CUDA events** (a pair spans every
    host wait). The traced pass (`Session.trace`, `timing.trace_steps`) replays recorded steps under the profiler; a step
    ends at its one host read, and a block that reads the device shows as an extra step, which the pass reports. Only the
    profiler's own start and stop (and, where launch records are asked for, the export and read of its trace) are
    reported as a missing trace, in a sentence naming no path; an error of a step under it propagates.
    The token-to-token interval and the rate come from the host clock of requests that are not traced; GPU busy and
    the device time of a kernel come from kernel activity records of a traced request at the same positions, behind
    the last timed request. The two are never taken from one pass, and a report says which is which. A figure that
    sets one against the other -- launch overhead, a step less its GPU busy and its host time -- is formed step by
    step, at the same position, before anything is aggregated: the medians of three lists need not be one step's, and
    their difference can be a time no step has. Where its terms are printed as a sum they are the means over the same
    steps, so that a reader can add them up, and it is called an estimate: the two sides are two requests. The median
    of the per-step values is printed beside it: one stalled step moves a mean and not a median. A row of the
    per-kernel table is found by its place in the wiring, never by a kernel's name, and a traced pass whose kernel
    check does not hold prints no table. The row of a block a library serves names the library's entry, as the plan
    does, never the block alone and never a fallback; what a block launches beside a kernel of its own is the row of
    its place in the wiring and says so.
14. **A user error ends in one `[NN] ERROR` line, never a traceback.** Raise a `ValueError` whose text names the file by
    its own name, printed before the plan, for: a path that is not a directory; a missing file or one that is not what its
    name says; an incomplete checkpoint copy (missing shard, or a shard whose size differs from its header); a side-file
    entry of the wrong kind; a request file that is not JSON; a body field that would change the output; prompt plus new
    tokens over the context length; messages a template cannot render or renders to no token; an unwritable output file
    or an empty file-flag value (test flags with `is not None`, never truth); a standard stream closed before start (it is
    `None`). A reader of standard output that goes away (`sample | head`): stop writing, run on, last line an `ERROR`
    keeping the verdict. Whatever a checkpoint's chat template raises is its refusal; the template is untrusted, compiled
    in `jinja2`'s immutable sandbox, and a host test holds templates that try to leave it.
15. **A kernel is declared, then observed; a name proves no form.** Host tests: `test/python/misc/test_model_samples_census.py`;
    each constructed defect fails with its own sentence, and the last line of a run is held by running `main()` to its end.
    - Every adapter declares its census entries (`kernels`, `model_samples/census.py`): the kernels one call launches, as
      `exact` (name, order, count, launch shape where the entry states one) or as families of a `fallback` row or the
      `host` path. A new adapter comes with its entries; an operator whose kernel no pattern of `census.FAMILIES` names
      adds the pattern in the same change (an unnamed kernel fails the check by name). An operation whose engine plans
      its own launches for the shape of a call is declared `engine`: its call is held to at least one kernel of the
      engine's family and to no kernel of another block, and what it launched is printed with its counts, never gated
      -- a count or a name pinned per shape would fail the next default of that operation.
    - A provider row names its entry's form (`form`); the adapter passes exactly those fields; `--check-kernels` compares
      them with the entry's answer on the objects. An entry row that states its launch must name at least one field.
    - The call log is an observation: after each call the adapter reports which instance it called and what that instance
      states for the row's fields (`serving()`), never a copy of the row. One log per traced step; a step without its log
      fails. The check then holds the profiler's record of every launch of the traced steps against the plan. Without those
      records the run ends `RAN <stack> stack (kernels not observed: <reason>)`, never `PASS`; a failed check stays `FAIL`.
    - Several forms per step: the row lists them by call site (`sites`); the wiring names every call's site (`sites()`) and
      the step hands it to the block; the adapter holds one instance per form and serves each call with its site's instance.
      Every check item holds per call site, found by its place in the wiring (a block can be called twice in a layer). A
      site name belongs to one block; sites of a row may differ in operand shape as well as form. A row may serve only some
      sites, naming the others without fields to hand them to the next row. The plan then holds one part per site
      (`blocks.BySite`; `Plan.at`, `Plan.parts`), and everything read per call (census entries, form, band,
      batch invariance statement, stored weight form) reads that site's part. A site no row names is a wrong table.
16. **A sample states what it ran, never how it stands to another stack.** A run prints which kernel serves each
    block, each block inside its band against the reference, the launches of a step against the plan and, in the
    performance mode, its rate. No line of a run, no test and no text of this area compares a sample with another stack
    or states what is held of one. Detector: `git grep -niE 'target[ _](kernel|census|stack)|kernel[ ]identity|claim[e]d|byte-equal[ ]results|declared[ ]stand-in|census[ ]records|served[ ]rate|serving[ ](engine|benchmark)' -- samples/models
    'test/python/misc/test_model_samples_*.py' 'test/python/linear_attention/frost/test_model_sample_*.py'` finds
    nothing (a blank of the pattern is in brackets, so the pattern is no line it finds).
    - What is gated is the sample's own: every block against the reference, the plan, the launches of the traced steps
      against the plan, an entry's kernel by name, order, count and the launch shape the entry itself states, the form a
      row passes, the row limits.
    - A kernel of a library has no entry that states its launch. Its row is held by the kernel's name, its count and its
      place; which kernel the library launched is printed on the row's own line and never gated.
17. **Standard output is the generated text; every line of a run is standard error.** All `[NN]` lines, tables, report and
    checks go through one function to standard error. The text of sequence 0 of a checkpoint goes to standard output (or
    `--text-out`) and nothing else does: written piece by piece in the loop, flushed, between the host read of a step and
    the next launch (counted in that step's turnaround, never inside a block) -- or once, after the report, with `--no-stream` and always in the performance mode. Seeded weights write no text. A request gets
    one text: with several sequence counts the first count writes it and later counts report whether their sequence 0
    matched. No run line goes to standard output even when standard error is closed (`print` with no stream writes to
    standard output). The GPU test of a default run holds both streams, in this process and in a fresh interpreter.
18. **A request body is answered field by field, beside the program.** A sample that takes the request body of a chat
    client parses it in one module beside the program (`serving_options.py`), as data: fields read, fields stated or
    unused, and for every output-changing field the values at which it changes nothing.
    - Such a field at another value is an `ERROR` naming the field, value, reason and what is accepted. An unknown field is
      printed and ignored; nothing is dropped silently or decoded otherwise than the table says.
    - The table holds every client name for a feature the tripwire leaves out; the host test names them by feature.
    - The printed line holds field names and values the table knows; it never echoes what others wrote: of `model` the last
      part, of an unused field its name, a name that is not a plain word as a JSON string.
    - The helper layer gets messages, tool schemas and template options, never a body. An option that carries the name of a
      client's field keeps that field's meaning (`--max-tokens`, `--max-model-len`). A new table field comes with its case in
      `test/python/misc/test_model_samples_text.py`.
    - Pre-load lines about a request (decoding rule beside the checkpoint's generation settings, decode steps
      before the first new token) state a rule and a count, never a time.
    - A configuration object that selects what is launched (`--speculative-config`) is answered key by key in the same
      module; a key it does not hold is an `ERROR` that names it. Each key is read, accepted at its neutral value, or
      refused with its reason, with its case in the same test module.
19. **The performance mode states what it observed, never what it assumes.** One definition per statistic, written in the
    report file, with a host test of its arithmetic on constructed time stamps. Nothing but the step runs inside a timed
    request: no recorder, no call log, no profiler, no text; and no profiler pass runs in the process before its last
    timed request. The report says at which positions the blocks were held against the reference, that every timed
    request gave the checked request's tokens and state, and that the kernels of the traced steps are the plan's; a run
    in which one of the three does not hold prints no rate, and kernels that could not be observed are reported as not
    observed, the rate staying `orientation` with that reason. Another process, the clock and a limit reason are observed
    or printed as not observed; `none seen` is printed only when the run's own process is in the driver's list; the
    report never prints the word 'locked'. The rate of a run that is not a controlled run says so in its own line, and
    line 2 says it of every other number. A report holds no speed-up, no baseline and no figure of a second GPU class.
    The screen is rendered from the data the report file holds and from nothing else, at no more than 110 characters a
    line; a line of it that would be longer breaks at a separator or between two words. An ordinary run prints nothing
    of the mode and does not import the mode's module: the mode is a branch of its own in the
    program, and a pull request that touches the loop, the census, the checks or the timing shows the area's plain runs
    line by line against the tree it started from (`test/python/misc/test_model_samples_perf.py`).
    The GPU is observed through the driver's `nvidia-smi` tool in child processes, with no package added, and never by
    a call of the timing process inside a request: the sampler is started in front of the warm-up request and its
    files are read behind the traced request, and its loops end with the pipe the run holds: at the stop, or when the
    run is gone. The report file says what the sampler was to the timed requests of its run, or that none ran, with
    the reason (`protocol`).
    A list of processes counts as empty only beside the run's own entry and a device memory in use that the run's own
    explains. A count of other processes is stated only of a list that shows the run's own entry too. A `not observed`
    carries a reason from a closed list, never the tool's path or its own words; no process name is asked for, and
    the report keeps no id of another process. A lock is the operator's declaration: it is printed as declared, held
    against the observed clock in both directions, and never set.
20. **A replayed step is the step, and it is held to the step launched from Python.** Whether a step is recorded is the
    plan's data (`Block.captures`, `Plan.recordable`), decided before the load. Two steps are: the plain decode step,
    and the verify step of a session with a drafter, with the decode step of its prompt. Every
    session prints exactly one line behind its load: that its step is recorded, or that it is launched from Python,
    with the reason; a part of a step that stays launched from Python is named in that line with its count. A recording the installation declines is a net under that data: the session is left as it was,
    PyTorch's current stream put back, the reason printed.
    - Nothing a recorded step reads is selected by a host integer: the ids and the position rows stand at fixed
      addresses (`state.Cursor`) and the step's own last launches write them. What a step launched from Python has
      for free is code in front of every replay, each with a host test: the capacity test, the ids the caller handed
      over, the host integer of the cursor against the state's position, the state the sequence was recorded on.
    - A count a step keeps is device memory before the step is recorded: the recorded verify step forms it by the
      rule the host applies to its one read, writes the rows the next step reads, and moves on by it. The host
      records the same count; any other is an error, never a correction.
    - What a recorded step reads at a fixed address has ONE writer outside a recording, in front of the replay, from
      the host's account of the run; a reset in place and a restored snapshot write none of it. The writes are
      counted and the count is a check: a writer that writes every time repairs a wrong tail and hides it.
    - The step launched from Python reads none of those buffers and runs none of those launches. It is the reference:
      a tail run by both arms is wrong in both and passes.
    - The drafter's passes of a step are recorded as sequences of their own beside the verify step, where the
      drafter's plans say so too: one for a step behind a verify step, one for the first step behind a prompt. They
      read the tensors of the recorded verify step and write its window, so they hold that step, are replayed beside
      it alone (a host test in front of the launch) and are released with it. The row a pass goes on from is a
      gather by the rows the verify step wrote; the passes stand on cursors of the drafter's cache, which the same
      one writer hands over, counted. Forced tokens are copied over the window the passes wrote: one request of
      every gate verifies the drafter's own proposals. A check reads the rows of a replayed pass from the tensors
      the recorded pass returned; a tap of the drafter's blocks launches the passes from Python.
    - A replayed step returns the ids buffer its next lookup reads, and the session copies into that buffer any
      other tensor it is handed. What a caller hands back is then fed by construction, however it was changed.
      Never skip that copy on the word that a tensor is unchanged -- that it is the one a step returned, or that
      its version counter has not moved: a write through another library or a kernel moves neither. No step reads
      ids on the host to compare them. A host test and a GPU test hold a returned tensor that was changed in place
      to the step launched from Python on the changed ids.
    - The record of a replayed step holds the ids the loop HANDED to it, copied from the tensor that was handed over
      in front of the replay, and the ids the step chose as the token choice left them, never as the buffer holds
      them. The checks launch the recorded steps again from Python and hold ids AND logits byte for byte (a wrong
      length moved the logits of a step and no token), each step behind the prompt on the ids the step in front of
      it chose: a step that was fed anything else differs there. The step's own tail is read behind the request; the replayed
      steps of the traced pass are held to the traced steps launched from Python, launch by launch.
    - In the performance mode the requests of a run that records its step are replays; its traced request stays
      launched from Python (the kernel check and the per-kernel table need the call log) and a second traced request
      replays the first steps, whose GPU busy the `step` line prints. No launch overhead is formed for a replayed step.
      With draft tokens the mode states what the steps of its timed requests launched from Python by a count the
      session keeps, and calls its launch path captured only where that count is 0.
    - A recorded step that does not compute what the steps launched from Python compute is a failed check, never a
      fall-back. A count of what a recorded sequence holds is printed as observed only where the installation
      states the sequence, and is then held against the plan; a report sets no GPU-busy figure against a period and
      asserts nothing about what bounds a step.
    - A sampling rule with state on the host is not recorded until that state is device memory. The compile, the first
      launches and the warm-up step come before the recording: a buffer the sample first makes inside the recorded
      pass is never initialised. Scratch an entry keeps per recording is the entry's own: a launch the recording
      holds initialises it, and the entry's adapter states that launch (`recording_only`).
    - A test that keeps a session with a recorded step releases it (`Session.close`): a sequence the collector
      destroys inside a later recording invalidates that recording.
21. **The wiring file calls blocks and takes views.** A family's `wiring.py` is how its layers are called: every block
    call of every pass, in order, one call a line with the dtype and shape of what it hands back at the published
    widths -- a step of the model (`layer`, `head`, `step`) and the drafter's passes (`draft_pass`, `draft_head`,
    `draft`) -- and the same order as data (`STEP_LAYER`, `DRAFT_BODY`, `DRAFT_HEAD`, `step_calls`): the lists
    `wiring()` and `sites()` are made from, for a plan and the kernel check. A new block call, call site or pass goes
    into that file and its lists, not into a class or the program; the model's `sites()` and `calls()` name a step's
    call sites and count its calls per block with code of their own, and follow in the same change.
    - In the file: `call(block, layer, *operands)` and the unpacking of what it hands back; a view by host integers
      (a slice, `unflatten`, a row select, a cache as the view a pass works on); a row count read from a shape;
      arithmetic on host integers (a position, the rows per sequence); the loop over layers or passes; a branch on a
      layer's kind or on whether a residual stream exists yet; and the one `torch.stack` that puts the proposals of a
      step's passes side by side.
    - Not in the file: a value read back from the device, a branch on a tensor value, arithmetic on a tensor or a
      copy of one; a refusal or a check of an argument; the state's books; geometry, the tensor list, the load; a
      kernel, library or stack name (which kernel serves a block is a row of `configs.py`); the loop over steps, the
      recorded step, the checks, the report.
    - What a pass refuses and what it leaves on the state belong to the class that calls the wiring
      (`QwenDense.step`; `QwenDenseDrafter.body`, `propose`, `draft`). Every refusal stands in front of the first
      call, so a refused pass ran no block; an operand that is not a tensor of the pass (the attention operands of
      the drafter's layer) is built there once and handed in.
    - Detector: `test/python/misc/test_model_samples_wiring.py` runs the functions on recording stand-ins for the
      blocks and holds the calls -- block, layer, call site, order -- to the lists and to `wiring()`, `sites()` and
      `calls()`, the operand flow call by call, and what is applied to a tensor: every tensor of a run raises for any
      torch function but a row count, a view -- held to stand in the memory of its source -- and that `stack`. A new
      function of the file gets its run there. A refusal, a kernel name and geometry in the file raise nothing
      there: a review holds them.

22. **A prompt pass leaves what its tokens leave as decode steps.** `Session(prefill="prompt-pass")` feeds a prompt in
    passes -- a chunk of every sequence at once (`QwenDense.prompt_pass`, the calls `wiring.prompt_layer` and
    `wiring.prompt_pass`, the order as data `PROMPT_LAYER`, `pass_calls`) -- and the decode steps behind it are the session's own,
    unchanged. A pass is a pass of rule 21: its calls go into the wiring file, its refusals and the state's books
    into the class.
    - A pass has a provider table of its own (`PROMPT_PROVIDERS`) and a plan per chunk size; the full chunk's is
      resolved with the session's, printed under the step's table and counted in the memory sentence. A block of a
      pass that no kernel serves is a reference chain and its row says `fallback: reference chain`: a kernel row
      comes with its band, its twin and its line in the checks, never as a silent replacement.
    - A kernel row of a pass stands above the block's chain, which stays the block's last row. Claim what its calls
      have been held at -- the stacks, the GPU classes, the head counts, the sequence counts and the tokens per
      sequence -- no more: a shape or a class it has not run on stays on the chain. Call a public entry of cuDNN
      Frontend in its default form and import no engine, planner or kernel module; a row names a field of the entry
      only for another form (`PLAN` -> the operation's `plan_name`). An override that names a block only a pass has
      selects its row in the passes.
      A plan takes the first row that serves: a kernel row moves above another -- and so becomes the default of a
      pass -- in a commit of its own, once the GPU cells of the route, the seeded pass at the largest and at a
      smaller size and a checkpoint have passed through it; the cells of the row it moves above then select their
      row by an override, or they skip and cover nothing.
    - A row may run a graph the sample builds itself with the public graph API (`providers/fe_graph.py`). The graph
      asks for a numerical note and nothing else: no engine id, no knob, nothing of the process's environment. The
      adapter reads the engine's name back from the planned graph and holds it to the one the row has run on; the
      census entry is `engine`, of a family of its own. A graph is one row count: the plan of a pass builds it
      (`first_use`), a call never does, and a call at another row count than its plan's declines by both counts.
      Such a row starts at the row count where it was timed faster than what served that row count before it, and
      the rows of a block leave no row count of a pass out and share none.
    - Check a pass with a kernel row twice (`tie_out.PassTap`): held, the chain's result going on behind every call
      of the row, for the byte lines and the row's band; and as the run feeds it (`hand-over`). Trace one pass call
      by call (`pass_kernel_check`): a row lists every family its adapter launches, and the exact kernels of a call
      stand in the row's order with nothing between them. The band is the one the entry's own tests hold it to, by
      name (rule 8), never a distance this sample measured; what the block makes of the entry's result is held byte
      for byte.
    - A row whose band is one of `tie_out.EXACT_IDS_BANDS` (the gated attention block) also holds the ids of the
      pass as the run feeds it to the other side's, byte for byte (`next token`), and its held feed holds, on the
      line `attention cache`, the cache rows a judged call wrote as the pass went on with them and every row behind
      the prompt as the zeros of the reset state. The checks of a run hold the same rows with the block's own
      results going on, in the passes they feed again (`cache rows`: kept at the call, read behind the prompt); the
      feed of `hand-over` has no hook and reads no row at its call. A GPU cell of such a row therefore makes both
      -- the comparison, then a run of the route and its checks -- and asserts the line `cache rows` by name: a
      run without the line fails the cell. Hold what no band holds -- the operands the adapter hands the entry,
      layer by layer -- byte for byte on an entry that records its calls. Detector:
      `test/python/misc/test_model_samples_prompt_block.py`; `_block_cache_rows` of the GPU module, with a host
      case on a stand-in of the block; the GPU cells skip, by a gate read from the table, where no row of the
      block serves the device.
    - The parts of a prompt are a rule (`loop.prompt_chunks`): whole pages of the attention cache, at most 8,192 rows
      a pass (`configs.PASS_ROWS`, the one number; fewer for a session built with `pass_rows`), a part of one token a
      decode step. What the rule does not serve is refused by name where the session is built, never fed by another
      route without a line.
    - A pass writes what its decode steps write -- states and histories in the slots of the sequences, the cache
      rows of its positions, the position, the final-norm row of the last token and the chosen ids -- and leaves the
      cursor of a recorded step alone (rule 20).
    - The session keeps its prompt, its parts and one row per part (`prompt_record`); its `record` holds the steps
      behind the prompt. Everything that feeds a run again feeds the prompt by the route, in the recorded parts, and
      a reader of `record` that assumes it starts at position 0 either refuses such a session by name
      (`tie_out.Stream.of`) or counts from behind the prompt (`perf.run`: its judged positions are timed positions).
      The run's own checks feed both sides by the route, so they hold no pass against decode steps and say so under
      `tokens`. The pass check does (`tie_out.pass_checks`: a session of decode steps of the reference stack on the
      run's load, held by `tie_out.prompt_checks`), and every run of the program on the route counts it into its
      last line, on the reference stack too. What that comparison gates byte for byte is read from the plans the
      two sessions resolved (`Session.step_kernels`: a row whose band is not `same`), never from the name of a
      stack. A check of a route whose other side takes the same route holds nothing
      of it: a route gets a check whose other side does not, in the run's own verdict, before it gets a flag.
    - A pass is held to the decode steps of its tokens up to 1,024 rows, and a larger pass to passes of that size
      (`tie_out.pass_size_checks`), byte for byte where both sides ran reference chains alone. A change that raises
      the rows of a pass, or adds a buffer or an index sized by them, keeps both forms at level L0: on the host the
      one direct cell of the largest pass against its decode steps -- the only cell that sees an error both sizes
      share above 1,024 rows -- and the comparison of two sizes at four sequences; on a GPU the comparison of two
      sizes at one sequence. A block of a pass on a kernel row with a band of its own is fed under the hook in both
      forms (`tie_out.PassTap`, the chain's result going on): the row is judged in its band on a line of its own
      at every call, the byte lines stay gated, and the pass as the run makes it is held on the line `hand-over`
      -- the row behind the prompt by the rule of a run's token line, the cache rows behind the prompt byte for
      byte -- and, with a row of the gated attention block, by its ids on the line `next token`, gated apart from
      their logits. A block of a pass on a kernel whose row claims the chain's bytes turns the byte lines of the
      comparison of two sizes to `REPORTED` -- never a wider tolerance.
    - The route of a run is its flag's (`--prompt-route`, default `decode-step`): a run never picks one by the
      length of its prompt or by what is installed, and the default changes only with a timed comparison of
      record. What a run says of a prefill kernel -- before the load, on the first-token line of the performance
      mode (which also counts the passes that fed the prompt), in its report file -- is read from the plan of the
      pass (`Session.pass_blocks`,
      `loop.pass_blocks_text`), never written as a constant: a kernel row of a pass changes those sentences with
      the table. Before the load that plan is the full chunk's, as the printed table of a pass is; what a run says
      of a prompt it fed and timed is read from the plan of every part (`Session.fed_blocks`), never from the full
      chunk's: a block with a row for a range of row counts is named on the row its pass ran, and where the passes
      of one prompt differ, with the passes it is said of. While a block of a pass is on a fallback row -- a
      reference chain, a library call over a copy -- a time on the route is no figure of record, and the run says
      so (`perf.PASS_FALLBACK_ROWS`): the first kernel row of a pass does not end that, the last fallback row does.
      Nor is such a time a figure of record while a kernel row of a pass is an interim row: the row says so by its
      attribute (`ProviderRow.interim`), never by its words, and the run by a reason of its own
      (`perf.PASS_INTERIM_ROWS`). That reason is of a pass that ran on the row: a prompt of one token is a decode
      step, and the lists of a request that ran no pass name no interim row (`Session.fed_blocks`). The rule is the
      interim row's alone: the three other lists of such a request are the full chunk's, kept for display, so the
      reason of the fallback rows still follows the full chunk's plan there.
    - A session with a drafter feeds its prompt on the route part by part: in front of every part the drafter's
      pass over the position in front of it (`Session._fill`) -- in front of the prompt pass, which writes its own
      last row into the buffer that row stands in --, behind a pass ONE call of the drafter over the positions of
      the part but the last (`QwenDenseDrafter.write`: the calls of a draft pass up to its cache write,
      `wiring.draft_write`, `DRAFT_WRITE`) on the final-norm rows the pass hands back
      (`prompt_pass(every_row=True)`), and a part of one token as the decode step of the prompt on the prompt's
      decode plan. Its passes, that decode step and the drafter's passes run on the rows of their own tables -- a
      pass on token 0 of a state of several tokens per sequence (`DecodeState.prompt_layers`), whose blocks are
      handed what a pass of a session of decode steps is handed; the drafter's rows at the two row counts of a step
      and at no other. The call behind a pass alone is held to reference chains, read from its plan: no band is
      declared for the cache it writes, so a row off its chain there is `RouteRefused` by name, in words that say
      what lifts it. That one refusal is `Session._route_held`; a kernel row of the call arrives with a band for
      the cache, never by loosening the function. The drafter's cache is taken in either layout: the call asks the
      cache how a call takes it that writes through the accessors (`cache.for_write`), and a pool of pages, whose
      tables hold the rows of the two row counts of a step, takes the rows of a part without them -- held to one
      buffer per sequence at calls of 1, 2, 62, 63, 64, 65, 8,190 and 8,191 rows (a size around a page and the
      largest, read as the rows of a call and as the tokens of its part). The call has a provider table of its own
      (`DRAFT_WRITE_PROVIDERS`: every block its reference chain, at 1 to 8,191 rows; the drafter's own rows serve a
      pass at the row counts of a step) and a plan per size of the call (`Session.write_plan`): the full chunk's
      is resolved with the session's, printed under the drafter's table and first launched with the load, another
      size in front of the first launch of the `prefill` call that meets it. The call NAMES ITS PLAN where it is
      made (`Session._write`): at one row and at the rows of a verify step it has the row count of a pass of the
      drafter, so `Session._draft_call` cannot tell it by its rows. The memory sentence counts the final-norm
      rows the largest pass hands over to the call (`Session._pass_rows_bytes`, the family's `pass_rows_bytes`:
      80 MiB at 8,192 rows), which the session holds to the end of the call; the working memory of the call is
      no term of it, and no run on a GPU has read it. Its check is
      `tie_out.drafted_prompt_checks`, whose other side feeds through decode steps: there every prompt position is
      written by `wiring.draft_pass`, on the route the positions of a part but the last by `wiring.draft_write`,
      which is written out beside `draft_pass` and not factored out of it (a shared prefix would be wrong alike on
      both routes); the pass in front of a part and the passes of a step are `draft_pass` on both. A pass with a
      drafter above 1,024 rows is held to passes of that size by the same check with a second session on the route
      on its other side (`Session(pass_rows=)`): on the host beside the one direct cell, on a GPU at one sequence.
      The program takes the flag beside draft tokens because a run holds that comparison in its own verdict: the
      draft check (`tie_out.draft_pass_checks`, beside the pass check) feeds the same prompt to a session with the
      same drafter on route `decode-step` of the run's own stack. Its integer lines -- the parts, the position --
      are gated on every stack; every other line is gated where both sides ran reference chains alone and
      `REPORTED` where a block of either side ran a kernel, read from the plans, with no band set for the
      drafter's cache; a row written behind the prompt fails on every stack. The checks of a run feed the prompt by
      the run's route on both of their sides (`speculative_checks`, `run_checks`): a replay that fed it through
      decode steps would hold a route the run did not take, and fails by name (the line `recorded` of the first,
      `replay` of the second). A new route of a
      session with a drafter gets its check in the verdict first, then its flag. What no host test holds: a pass
      on kernel rows fed by such a session on a GPU -- the cells of the routed run with draft tokens do, the bytes
      a pass leaves on a state of several tokens per sequence against a state of one among them.
      Detector: `test/python/misc/test_model_samples_prompt_drafts.py` for the session;
      `test/python/misc/test_model_samples_prompt_draft_checks.py` for the checks, the program and what a block of
      a pass is handed; for the plan that serves the call,
      `test_the_drafters_call_behind_a_pass_is_served_by_its_own_plan_at_the_row_counts_of_a_pass`, which reads
      the call log.
    - Detector: `test/python/misc/test_model_samples_prompt.py` holds a pass against decode steps byte for byte on
      the reference stack -- around a page border, at a pass of 1,024 rows, in several parts and in two calls, on both
      cache layouts -- and one wrong loop per line of `tie_out.prompt_checks`; the GPU test holds the same lines on
      the device, a pass of the sample's stack against decode steps of the reference stack byte for byte, and the
      checks of a run on the sample's stack. `test/python/misc/test_model_samples_prompt_route.py` holds the flag,
      the pass check and the verdict: one planted defect of a pass per line, each ending `main()` in `FAIL` on
      the line of its item, and the wrong routes, each failing by name; the GPU test runs the program on the
      route. `test/python/misc/test_model_samples_prompt_rows.py` holds the largest pass -- against its decode
      steps, against eight passes of 1,024 rows, a defect above a size per line, and every refusal beyond 8,192
      rows --, and its GPU test (`test_model_sample_qwen_dense_prompt_rows.py`) the same pass on the device.
      The kernel rows. That of the recurrence alone (the third row of its block; its cells select it by an
      override of the block): `test/python/misc/test_model_samples_prompt_op.py` runs
      the adapter over a stand-in for the operation -- the reference recurrence on the operands it is handed, so the
      pass must leave the chain's bytes -- with one defect per gated thing of the band and per sentence of the
      kernel check; `test/python/linear_attention/frost/test_model_sample_prompt_op.py` runs the operation itself.
      The rows that also run the conv and the gated norm on their entries (the first of them, with the gate values
      on the bf16 multiply of a graph, is the default of a pass where it serves): `test_model_samples_prompt_layer.py`
      (stand-ins at each entry's rounding points; every part judged on the operands its entry was handed; on the
      first row every operand where it stands and the history as one slice of the session's pool, held to the bytes
      of the call that gathers and scatters) and its GPU cells `test_model_sample_prompt_layer.py` (accept, and one
      planted defect per entry).
      A reference function that such a row calls at another row count than the chain does is held to the chain's
      values byte for byte in every checked pass, on a line of its own that one planted value fails (`gate values`).
      Where a KERNEL makes those values the same line holds them in that kernel's band, named by the row's adapter
      (`gate_values_band`); the reference keeps its own values, and the band is seen biting: one unit passes, two fail.
      A part that reads the kernel's values is judged on them: the reference's recurrence is fed the block's values there.
      `test/python/misc/test_model_samples_prompt_block.py` holds the kernel row of the attention layer: its rows,
      its twin, one planted defect per gated item of its band and per rule of the kernel check; the
      attention-block cells of the GPU test hold the block itself, on the device.
      The rows of the two projections: `test/python/misc/test_model_samples_prompt_projections.py` holds the rows
      against the step's, their ranges by rows, the cosine bar of a row-wise block and a distance on either side of
      the band; `test/python/linear_attention/frost/test_model_sample_prompt_projections.py` runs the kernels.
      The graph behind them: `test/python/misc/test_model_samples_prompt_graph_block.py` runs the adapter over a
      stand-in for the package -- every row count of a pass on exactly one row or on the chain, the graph as it is
      declared, every decline, a fault per multiply and per sentence of the kernel check --;
      `test/python/linear_attention/frost/test_model_sample_prompt_graph_block.py` runs the engine.
      The norm's row: `test/python/misc/test_model_samples_prompt_norm.py` runs the adapter over a stand-in for the
      entry -- the kernel's own chain in fp32 -- and holds that a held pass goes on with the chain's result, with one
      defect per gated thing of the band and the two bars of a row-wise block of a pass;
      `test/python/linear_attention/frost/test_model_sample_prompt_norm.py` runs the entry itself, at its six forms.

## Checks, tests and kernels: lessons

Each item below once let a wrong provider or a wrong text pass every test; the host tests now hold the defect.

**Verification**
- Verify a provider per block, teacher-forced on the same operands. With 8-/4-bit quantiser chains and 4-bit activations
  an end-to-end logit or token comparison is only as sharp as the model's margins; print a second reference's distance
  beside the provider's instead of implying the token check gates more.
- A bf16 multiply through PyTorch may reduce in bf16 (`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`,
  by shape, row count and GPU). A provider that claims fp32 accumulation switches it off for its own call.
- A band in units of the run's largest value changes width with that value's binade. A gate that can fail a correct stack
  and cannot fail a wrong token is printed `REPORTED`.
- The batch check rotates which row runs alone. Count distinct inputs, not runs (a fixed template preamble makes prompts
  share steps); say which steps a check covers.
- Both stacks read the same weight copies, quantisers and loader, so the tie-out cannot see an error there. Pin each
  against the format definition in its own test (loader output against shard bytes read by header offsets, not through the
  reader under test). Say what does verify a checkpoint read (the text, dumped ids); the verdict line implies no more.
- A check with nothing to judge cannot fail: count what was judged; a zero count prints `REPORTED` and the run `RAN`.
- A count of what one side handed reads an empty tensor as nothing to judge. Where the other side holds values, count
  those as well and fail the line by them: a line skipped at a zero count passed a call that handed none. Detector:
  `test_gate_values_of_another_count_than_the_chains_fail_their_line` (`test_model_samples_prompt_layer.py`).
- A kernel breaks exact rounding ties its own way (its reciprocal); the twin of such a kernel keeps a bracket. An fp32 sum
  over thousands of products has no bracket: its contract is an interval (fp64 chain with a propagated error bound, terms
  taken from the entry's own suite and held to it by a host test).
- A twin that returns ONE code of a bracket fails a correct kernel on its ties: a cosine of dequantised rows against
  that code falls with every tie the kernel rounded the other way, and a row with enough of them is under the bar. Read
  the bar through the twin's own bracket -- the second code under the twin's block scale, formed without the kernel's
  output -- and print how many codes were read so; never lower the bar. Detector:
  `test_the_cosine_of_the_gate_up_reads_the_twins_bracket_at_a_tie` (`test_model_samples_prompt_mlp_head.py`).
- Fix a rule for codes down to its operation (divide by a scale vs multiply by its reciprocal), name it in the docstring,
  and test it with an element that tells the two apart.

**Writing tests**
- A setting no test fails without is one a refactor drops. Inject one-line defects into every layer a call passes through
  (functions, block classes, tables, adapters, session methods); if tests stay green, write the test.
- Ask of every rule which wrong output it alone catches and write that output: test both ends of an interval, each field
  of a multi-field comparison separately, buffers of zeros.
- A stand-in that fails forever cannot show a second attempt: fail once. Hand a stream loop a stream that owes a remainder
  at close.
- The last line of a run is code: run `main()` to its end in a host test with stand-in providers and a stand-in profiler.
- Test a third-party adapter as it is, over a stand-in of the library (replace the one method the adapter reaches it
  through); the stand-in keeps the library's defaults and records what it is handed.
- A number pinned in a test moves with the table: derive it from the plan where possible, else list it among what a new
  row changes.
- A README call is run as written by a host test. A command block of a page and the flags a section names are held by
  the page's reviewer: each command is given to the program's own parser, and a section names only flags the program
  has. A README block showing a run's output is rendered from the printing code; say under a shown call what it reads
  beyond what it prints.

**Kernel check and census**
- A generated symbol is the kernel name plus truncated compile-time arguments; two forms can share symbol and launch
  shape. Compare the form on the objects; use name and launch shape only for whose kernel and which shape.
- Reference chains change kernel names from step to step; only entry kernels are judged one by one, chains by family. No
  test assumes one name sequence per step for a plan with chains.
- Read the profiler's exported trace event by event (it grows with launches). A copy inside a launch graph captured
  before the first profiler pass may appear as a kernel record: count a copy by either spelling.
- Ask the id of a kernel name once (`census.canonical` keeps one answer per name): a traced pass repeats a few dozen
  names over hundreds of thousands of launch records, and its check asks the id of a record up to four times. Hold
  the cost of a check by a count of its work, never by a time. Detector:
  `test_the_kernel_check_of_a_traced_pass_searches_the_patterns_once_a_kernel_name` (`test_model_samples_prompt_op.py`).
- Write the call log after the call, from the object called. Fail an entry row that names no form field.
- A new adapter adds its kernel's pattern in front of the generic cuDNN Frontend pattern; a host test holds every exactly
  judged kernel id to a pattern of its own. A pattern names every kernel its operator launches over the row counts a stack
  serves (PyTorch's index-select changes kernel above 16 rows).
- Run a row at the first and last row count it claims, and in every form its entry takes inside that range (ask the
  entry's launch facts per step shape, group by form, run one of each).
- A process that unloads a kernel module can record later kernels under a stale name. A sample never unloads an entry;
  a test that checks kernels runs the sample in a fresh interpreter. A check failing by one name that is another form of
  the same entry: look for an unload first, then for the wrong launch.
- An entry that returns a view of its own buffer is passed an output buffer per call by its adapter. An operand a kernel
  updates in place is declared state of the block (`state_args`): saved, restored, compared.
- Compare versions of what the stack imports, not of what is installed.
- A decision taken in two places is taken in neither: whether a stack always checks its kernels is the session's, and
  helpers read it there.
- An entry gates the installed toolchain where it builds its kernel; its first use belongs to the plan.
- A row claims the GPU classes it was decided for, which may be fewer than the entry serves. A row states the form whole (every
  field the entry would otherwise pick); the adapter refuses a row missing one. A row names the widths it serves.
- Each row of a chain of dependent launches says in a comment what the launch before it must not write and what the
  launch after it must wait for.
- Family attribution cannot see a stray launch next to a fallback row; while such rows remain, "the adapter launches nothing but its
  entry" is held on the adapter itself (a host test finds the entry's written tensors in what the adapter returns).
- A recording can hold a launch the step launched from Python does not: an entry that keeps scratch per recording
  initialises it inside the capture (the fused step's reader tickets: one fill). The entry's adapter states it
  (`recording_only`: the kernel's name, the count, what is initialised) and the census holds it by name, count and
  place. Never widen the token choice's remainder or the step's tail to take such a launch in. Detector: the host
  tests `test_what_only_a_recording_holds_*` fail a recording with such a launch missing, twice or at another place.
- Headings of a per-class table name that class.
- What a report says follows the session's own plan (bytes per step count stored-format reads). Test an adapter's
  decline through the session that hands the option over.

**Loads and memory**
- A weight has the forms its readers read, readers being every plan of the run plus the reference: keep the stored form if
  some plan multiplies on it; make no copy if every plan does. Decided before the first load.
- Copies for the reference are made by the reference session and the checked pass's tap, never inside a block, and
  equal bit for bit the copy a load keeps; a host test loads one plan both ways and compares every check line.
- When a change removes an independent operand from a check, give the check a way to see the shared one has not moved
  (the stored-weight checksum), and test the defect in both forms of the run.
- Hold "one copy at a time" with weak references in a host test; the GPU cell holds PyTorch's peak below the memory
  sentence. Measure the memory sentence against a run whenever what a stack holds changes; on reduced models it is an
  estimate in both directions; do not fit a term to one run. Say GiB where the divisor is 2^30.
- The memory sentence reads what is free once, when the run is planned. Runs planned side by side on one GPU -- the
  workers of one test run -- read the same free memory and are all let through; the one that allocates last runs out
  of memory behind its plan, where nothing skips. Seen on a GPU of 16 GiB shared by four workers: three cells let
  through within seconds asked for 9.3, 11.1 and 5.0 GiB. A GPU test whose sentence leaves no room for a second cell
  on the smallest GPU of the tests takes the GPU alone (`gpu_exclusive`, the cells of the largest prompt pass).
- A test that runs the program in its own process frees the run before it goes on (`_in_this_process` of the GPU
  test, with a host case). The sessions of a run sit in reference cycles: behind `main()` their weights and states
  stay allocated until the collector next runs -- 1.7 GiB behind a plain run and 3.0 GiB behind one with draft tokens
  on the stack `reference` at two layers -- and a teardown that releases PyTorch's cache does not reach them. A run
  that raised is held a second time, in the frames of the traceback pytest keeps. Later cells are planned against
  what is left.
- An option for one caller is refused for every other (the copy maker on a checked session).
- A missing form fails where the plan is: the session's load names block and form before compile or step.
- State a byte formula for both stored and copy forms (stored formats are not one byte per element). The text of the cost
  line is a function, tested on the figures of a run at the published widths.
- One row order per weight, whoever asks: two plans with two orders, or a provider layout beside the checkpoint order,
  are a wrong table named before the load. A layout is applied once at load, the merged tensor dropped;
  `weights.dequantize` reads the layout a band of rows at a time into the checkpoint's order.
- The layout between two kernels is theirs, handed over as is; between a kernel and anything else, the kernel's adapter
  converts. A form that follows the row count (a token tile floor) is one row per value.

**Host behaviour and text**
- Time a tokenizer's or compiled template's first call apart from repeated calls (library caches).
- Set the profiler tracing library's log level before importing PyTorch unless set in the environment.
- Catch around a tool's own start and stop, never around the loop that runs the workload.
- Check every shard's size against its header and the directory against its index file before the plan.
- Word sentences about what bounds a step from the run's own figures, not constants. Announce a silent phase, flushed,
  outside timed intervals.
- Switch off truncation and padding of a loaded `tokenizer.json`.
- Name a file by its own name; build an `OSError` reason from the system's words for the error number, never its text.
- Compare a boolean only with a boolean (`true == 1`).
- A closed pipe fails again at interpreter exit (exit code 120): point the descriptor at the null device; a host test runs
  a child with a closed standard output.
- A README command block is typed as written: put every step in it, in order, with what it costs. "Installed by the
  README" means its lines and no others.
- Request bodies: list the refused names by feature; refuse `extra_body` whole (its fields would be dropped); a closed
  standard stream is `None`; an empty string is not "no flag"; one request writes one text; a claim about a stream is held
  only by a device test that reads that stream.

## What the verify step taught

The verify step feeds several tokens per sequence in one launch sequence (`Session(tokens=T)`, `Session.verify`, the key
`fe.gdn_verify_fused`).

- A step shape is a field of the form: the row names `TOKENS`, one row per count. The adapter holds the slot table of every
  call; the call log states the form for the step shape it was handed (`_served_stated`), read from the operands, never
  echoed from the row. `EntryBlock._step_of` answers the plan's question (which shape a row count stands for).
- Apply a one-token band token by token: the reference starts every token from the state the kernel wrote for the token
  before (`gdn_verify_step(anchor=)`), and a cell is one value head of one sequence over its tokens. Never loosen the band.
- One token per sequence is the layout of several at `T = 1`; a host test checks the shapes.
- In a step launched from Python keeping tokens launches nothing: the kept count is a host number, the kernel reads a
  row of a constant table. A recorded verify step forms the count on the device and writes that row itself (rule 20).
- Kernel operands start 16-byte aligned: a sequence run alone gets its own slot tensors; kept-count rows pad to four.
- A decline names the row for the step asked (the block's row for that tokens count, else its last such row).
- Compare two runs on a block's state only where both fed the same rows; elsewhere print, and a line that gated nothing
  is `REPORTED`.
- A session of another kind of step does not inherit the first kind's report lines; until taught, a line says it is not
  stated. Two sessions on one load share weights, never a state: say so beside the snippet.

## What the out-projection of a verify step taught

In a verify step the out-projection (`projection.fp8.out`) is `fe.fp8_projection_decode` in linear-attention layers and a
library multiply in attention layers.

- Express a per-site difference through call sites, not by splitting the block; a decode plan prints the text it did
  before (hold with a line-by-line run of both trees).
- What a row hands on is data: the plan resolves the next row; the adapter is never built or called at a handed-on site.
- A split-K choice by rows is a row range with its own entry instance (`rows`). Gate batch invariance inside a range only.
- A field that follows the call (the token tile) is named in the row, or the call log cannot show it.
- A load is asked per call site (`<block> at <call site>`); test the loader with each plan alone and both together.
  Weights given a scale per row are named per site (`scale_per_row`).
- Two sessions serving a block with two kernels are not byte-equal behind it: run both sides of the row-count boundary,
  say which comparison lines are reported there, and state memory and comparison sentences for the step shapes they
  hold for.

## What one session for a prompt and its verify steps taught

A session built with `draft_tokens=` feeds its prompt through decode steps and runs verify steps behind it on one state
(`Session.prefill`, `Session.verify`, `Session.accept`, `tie_out.speculative_checks`).

- Tokens are blind where a model's token does not follow its state (the seeded output head permutes the embedding): three wrong loops -- the position moved by the kept count alone, the prompt's attention cache not the one the verify steps read, a row that attends over the whole window -- kept every greedy token and stayed inside the logits band at the published widths. Hold each by what it is: the position as an integer, the prompt byte for byte, rejected rows by a second replay with other tokens. Run wrong loops where the gate runs.
- Gate on every stack a line that cannot fail by rounding (`position`, `prompt`, `rejected rows`); `bytes` is gated on the
  reference stack, `REPORTED` on a provider stack, with no band of its own.
- A line of two halves passes only where both were checked: with a near-tie in the first step `acceptance` held no step
  to its schedule and prints `REPORTED`, and `FAIL` on a count never kept. Detector:
  `test_a_schedule_that_no_step_was_held_to_is_reported_and_never_passes` (`test_model_samples_verify.py`).
- The token line also holds the greedy rule: every window starts with the greedy token kept last; every kept drafted
  token is the greedy token in front of it.
- A kernel on a view is another compiled form, under the same name. The adapter builds it with the plan.
- Hand a block the tensor its band was written for (token 0 of the pool as null slot plus plain slots).
- The method called selects the step's plan; a decode step on a state behind a verify step is a `ValueError`.
- A replay starts from zero, so the record holds the prompt; the traced window holds verify steps alone and the report says so.
- One count for several sequences is exactly greedy only as the smallest of the set.
- A comparison that replays a run judges the replay. Tie it to the run: recorded ids and logits byte for byte
  (`recorded`) and the end position as integers (`position`). Put control defects in the session's methods.
- Hold as an integer what is one. The kept token is compared with the step's count, beside the position, on every stack.
- A line that names a token keeps the token's number and its sequence.
- What a first launch reserves outside the pool is reserved once in a process. It is held by a host test on stated facts.
- A check says what it looked at. Prompt decode steps are outside the traced window; say so, and name a kind of step of
  which none was judged.

## What building the drafter's pass taught

The checkpoint's drafter got its draft pass on reference blocks first (`QwenDenseDrafter.body`, `propose`, `draft`; the table
`configs.DRAFTER_PROVIDERS`; the keys `torch_ref.pre_fc_norm_quantize`, `torch_ref.gate_row_quantize`,
`torch_ref.silu_mul`, `torch_ref.quantize`, `torch.argmax+lookup`).

- Three quantiser rules, each pinned to its operation and held on one row: the activations' static scale multiplies by a reciprocal that is one number per operand, a constant of the checkpoint; the loader's weights divide by a scale per row; a drafter row multiplies by the reciprocal of a scale formed from the row.
- PyTorch divides a CUDA tensor by a Python number as a multiply by its reciprocal. A rule that says "a division in fp32"
  forms its constants as tensors on the operand's device; only a device run comparing codes and scales with the CPU's
  shows it (seven rows passed by chance; with 2,048 rows the same quantiser failed on 954 scales). Run a check against
  the defect it is for.
- A block that is the reference chain is judged by nothing, and seeded proposals mean nothing that a comparison of tokens could hold. Four things hold such a pass, and each sees what the others do not: every function against a version written from its definition (an error inside a function); every block of the plan against its function, and one pass through the plan's blocks against the pass written from the functions (an error inside a block's class: operands exchanged, another function called, an epsilon of its own); a pass over several rows against that many one-row passes, byte for byte; and a recording stand-in for the blocks (an error between the blocks).
- Put a defect into every layer a call goes through: the first defects were in functions, table and pass; eight made inside the classes of the new blocks passed every test. Run a block no check taps yet through the tap in a test.
- A row of one element states its bf16 value exactly through its scale.
- An fp32 transcendental differs from the double's by an ulp: judge elements clear of a midpoint and assert their count (on bf16 inputs values repeat, so "one in two thousand" was one in a hundred and sixty.)
- A count of a pass is a count of block calls, and it is the wiring's: 18, of which the body is 15 and the head 3. State no count of launches of a draft pass.
- A call says which pass it belongs to: `call(block, pass, *operands)`.
- A reference row names no form; the drafter's sites are data beside the table until a kernel's row takes them.
- An arm that takes an input away has to take it away. On the checkpoint the pass's first proposal was the model's token at 167 of 207 positions. With the two halves in front of the first multiply exchanged it was 0, with the hidden row replaced by zeros 8 -- and with the hidden row of the position before, 108: a one-position shift is a cost measurement, not a collapse. Run the arm before holding a figure against it.
- Where a load is shown, say what it keeps for today's blocks (bf16 copies) and name the argument that leaves them out.

## What moving the drafter's first blocks onto kernels taught

The first four blocks of a draft pass on kernels are entries of the package on the checked stacks
(`configs.DRAFTER_PROVIDERS`: the attention preparation, the per-row 8-bit quantise, the final norm, the head's 4-bit
quantise; the key `fe.row_quantize_fp8_decode` is new). The detectors are host tests of
`test/python/misc/test_model_samples_drafter_kernels.py` unless another file is named.

- A pass has two row counts, so the drafter has two plans: one row per sequence, and the rows of a verify step for the
  body of the first pass behind one. One table, resolved twice and held to itself; each entry makes its first launch at
  both row counts before the first step; a call is served by the plan of its rows (`Session._draft_call`). A new row
  count of a pass is a new plan. Two plans that share an entry launch the same kernel at the same rows: hold which
  plan served a call on the block object, never on the launch. Detector:
  `test_a_drafter_is_planned_at_both_row_counts_and_a_call_is_served_by_the_plan_of_its_rows`.
- The rows of a call select a plan only among the calls of ONE kind. A call of another kind that can have the same
  row count -- the drafter's call behind a prompt pass, at one row and at the rows of a verify step -- gets a table
  and plans of its own and says which it is where it is made; on reference chains the wrong plan gives the same
  bytes, so only the call log shows it. Detector (`test/python/misc/test_model_samples_prompt_drafts.py`):
  `test_the_drafters_call_behind_a_pass_is_served_by_its_own_plan_at_the_row_counts_of_a_pass`.
- The kernel check holds an entry to the rows of the call, not of the step (`census.passes(first=)`, `Site.at_rows`).
  Detector: `test_the_kernel_check_holds_the_first_pass_to_the_entrys_facts_at_the_rows_of_the_call`.
- The drafter's provider blocks are judged against the drafter's own plan on the reference stack
  (`Session.draft_reference_plan`), on a line of their own. A quantised operand whose scales the kernel forms is
  compared through a twin that hands over codes and scales (`torch_ref.QuantizePerRow`), and a band of bytes counts
  bytes. Detector: `test_the_checks_judge_the_drafters_provider_blocks_on_a_line_of_their_own` (a wrong code, a
  wrong scale).
- A row of the drafter's that reuses a model row's form, field for field, reuses its kernel. A row states no gate
  that no run evaluates: a session with a drafter serves one sequence, so no row of the drafter's table names a class
  under `batch_invariant`. Detector: `test_the_drafters_plan_its_table_and_its_keys` (`test_model_samples_plan.py`).
- What a run says of its drafter is read from its plan: the header names the table; the last line counts every block
  once and says of a chain that the table names no kernel for it in this run, never that none exists. When a row
  moves a block onto a kernel, read the parser's help, its usage errors and the tests that hold them: a sentence a
  test holds word for word stays green when it has become false. Detector:
  `test_a_run_says_which_blocks_of_its_drafter_a_provider_served`; for the sentences,
  `git grep -n "in every stack" -- samples docs test/python/misc`.
- The drafter's cache has the layout the blocks of the DRAFTER's plans ask for (`Session.cache_page(drafter=True)`),
  with tables for the two row counts of a pass. The wiring asks the cache how a pass takes it (`cache.for_pass`), and
  whatever reads the cache outside a block goes through the accessors (`keys`, `values`, `tensors`; `cache_bytes` for
  the memory sentence). Detector: `test_the_drafters_cache_is_a_pool_of_pages_where_a_block_of_its_plans_asks_for_one`.
  A call whose blocks write through the accessors and read no table -- the drafter's call behind a prompt pass --
  asks `cache.for_write`: a pool then stands at any row count, and refuses, by the count, a block that asks it for
  the rows of its tables (`at`, `attended`). Detector:
  `test_the_drafters_call_behind_a_prompt_pass_writes_a_pool_of_pages_as_it_writes_the_plain_cache`.
- The lines that write the passes out at one row hold bytes only over blocks that give the same bytes at any row
  count. The preparation's kernel and the chain do; a kernel that states no such equality between its row counts
  needs those lines run at the session's launch shape first.
- A run that stays inside the first page of a pool holds nothing of the second: the default run with draft tokens
  ends at position 57 of pages of 64. Detector: the GPU cell
  `test_a_speculative_run_of_80_new_tokens_moves_the_drafters_cache_past_its_first_page`.
- On a GPU class no entry row of the drafter's table claims, a pass is chains alone, and a reference multiply launches
  what cuBLAS chooses there by shape and row count. At the six rows of a verify step on compute capability 12.1 one
  launched `dgemm_largek`, whose name holds nothing of the library's: the check failed it by name, on the first class
  where a default-level cell took that route. The family's pattern names it (`census.FAMILIES`), so the launch belongs
  to the chains' rows and is printed like every kernel a library chose; between two exact rows it still fails. A cell
  that moves to the default level runs on every GPU class the tests run on: build its route on a stated device of a
  class its table has no kernel row for, on constructed records. A device of another class remains the only proof of
  what a library launches there. Detector:
  `test_a_drafter_on_chains_alone_owns_what_cublas_launches_for_a_reference_multiply` (`test_model_samples_verify.py`).
  Chains there are the rows that name no kernel: ten reference chains, and SiLU x up and the token choice over the
  listed rows, which are PyTorch's own launches; the check holds all twelve by family.

## What moving the drafter's attention core, head and token choice onto kernels taught

On `native` the attention core of a draft pass is the library's paged decode attention over the drafter's own pool and
its head the library's 4-bit multiply on the listed rows; on both checked stacks the token choice of a list of 65,536
ids is `cudnn.RowArgmaxDecode` (`configs.DRAFTER_PROVIDERS`; the key `fe.row_argmax_decode` is new). The detectors are
host tests of `test/python/misc/test_model_samples_drafter_kernels.py` unless another file is named.

- A width can be the model's own and no layer's -- the size of a drafter's list. A row names it like a field of the
  geometry (`widths=(("listed_ids", 65536),)`) and `blocks.width_of` reads either. An entry that serves one width gets
  a row that claims that width alone; never widen a row past what its entry was validated at to make a default run
  reach it. Detector: `test_the_row_argmax_entrys_adapter_over_a_stand_in_entry`,
  `test_the_drafters_plan_its_table_and_its_keys` (`test_model_samples_plan.py`).
- A row no seeded run can reach -- the reduced list is smaller than its width -- is held on the host over a stand-in
  of its entry and is printed `unverified in CI` (`ci=False`); the record says which run launched its kernel.
  Detector: the same two tests.
- A block that is PyTorch's own launches is not a reference chain. Its row names no `fallback`, its block says
  `captures = True`, and the run's last line counts it apart. The kernel check holds its launches by family, under
  the relation it calls `fallback`: that word is the check's for the relation, never the row's. Detector:
  `test_a_run_says_which_blocks_of_its_drafter_a_provider_served`, `test_a_plan_says_whether_its_step_can_be_recorded`
  (`test_model_samples_plan.py`).
- A weight a kernel reads in another layout is a second stored layout of the load, and the family declares it
  (`QwenDenseDrafter.laid_out`). The session asks the plan whether a block reads one (`Session._draft_layouts`), the
  memory sentence counts it (`layout_bytes`), and a load without copies refuses it; the session names no block and no
  weight of a family. Detector: `test_the_drafters_pass_its_counts_its_rows_and_its_memory`
  (`test_model_samples_drafter.py`), `test_the_memory_sentence_with_the_drafter` (`test_model_samples_verify.py`).
- An entry that returns a vector of its own, written again by its next call, is handed a vector of the call's: the
  checks keep the results of several calls. Detector: `test_the_row_argmax_entrys_adapter_over_a_stand_in_entry`.
- An entry that compiles one kernel per kind of operand is built whole while the run is planned (`first_use` calls
  its `compile()`), so no step compiles. A new kernel family gets its pattern in `census.FAMILIES` ahead of the
  catch-all of the package. Detector: `test_canonical_ids_of_the_kernel_families_a_sample_launches`
  (`test_model_samples_census.py`).
- The lines that write the passes out a second time run at the session's launch shape (`tie_out._Shadow`): a
  library's kernel states no equality between its row counts. Detector:
  `test_the_passes_are_written_out_a_second_time_at_the_sessions_row_counts` (`test_model_samples_verify.py`).
- A library row of the drafter reuses the adapter of the model's row and nothing else of the model. Read every
  `self.model.geometry.vocab` of an adapter before a second model uses it (`MmFp4HeadBlock._shape`). Detector: the
  GPU cell `test_the_librarys_attention_reads_the_drafters_cache_past_its_first_page`.
- A row that moves from a chain to an exact kernel takes away the declaration of everything the loop launched under
  its family. List those launches before the move and declare them as the host path at the site they stand at
  (`census.WINDOW`, `census.passes`: the last call of the last pass, of no earlier one). Detector:
  `test_the_kernel_check_lists_the_window_behind_a_token_choice_on_an_entry`; on a device, a checkpoint run with
  draft tokens.

## What the drafter's row-scaled kernel rows taught

Four more blocks of a draft pass are entries of the package on the GPU classes their rows name
(`configs.DRAFT_ROW_SCALED_CLASSES`), the ones that take or form one scale per row: the norm pair, the five multiplies in front of the head, the norm + quantise, the gate (the keys `fe.norm_pair_quant_decode`,
`fe.fp8_projection_decode` in its form `per_channel_row`, `fe.add_norm_quant_decode` in its form `e4m3_row`,
`fe.attention_gate_row_quant_decode`; `configs.DRAFTER_PROVIDERS`, the bands `norm_row_fp8`, `gate_row_fp8` and
`bf16_rounding_row`).

- A code is only comparable under its scale. An entry that forms a scale per row and stores codes cannot be judged code by code against a twin's codes: one row maximum that rounds the other way gives another scale and every code of the row moves. Judge the scale against the rule on the row maxima the bracket admits, and the codes under the scale the kernel stored.
- A kernel that is compiled per row count has another symbol per count, a row-wise kernel another grid: the sites of the first pass carry the facts of both, and the kernel check picks by the rows of the logged call.
- One row per block, whatever the pass: where the wide pass exceeds a kernel row, put the block on its chain in every pass (`Session._one_row`: the plan of one row per sequence is resolved again with the row of the wide plan). A block that changes its provider between two passes of one step has two bands and two entries in every report.
- A kernel row names the class it has been run on, not the class its entry would accept.
- The sentence that names a format in a decline changes when the entry gains a format: search the tests for the old sentence before the run does.
- A line that says nothing was compared belongs to a check that could compare something. A tap on a plan of reference chains alone is not built, and prints nothing.
- Two calls of a pass that fail the same way are one sentence of the kernel check: count failures in `Comparison.failures`, sentences in `sentences()`.
- A stand-in entry for a host test computes the entry's function, with the entry's own argument names: a stand-in that read the geometry by other names than the entry's passed until the adapter was run through it.
- When a block gains its first kernel row, search every text for the sentence that said it had none: the header of a run, `--help`, the reason a step is not recorded, the rate line, the folder tables (the module table and "What is verified where" among them), the module docstrings, the dated runs of the READMEs, and the two pages outside this folder that describe the sample, `docs/model-samples.mdx` and `samples/README.md`. Detector: `git grep -il <the block's word> -- docs samples llms.txt` lists every file to read. A sentence printed before a plan exists makes no claim about the plan.
- "Ran" is read from the calls a run's passes made, not from the plan. The session keeps the blocks of the drafter's plan its passes called behind the load (`Session.draft_called`; the warm-up step is not a request's), the last line of a run says "ran" of those alone, and where no pass ran it says what the plan selected. Detector: the host test of the two sentences feeds a prompt of one token and a prompt alone.
- "Judged" is read from what the checks judged, not from the plan. The tap hands back the blocks it judged (`Checks.drafter_judged`), the last line of a run says "judged" of those alone, and a block the plan serves on a provider with no judged call fails the run where a pass ran it in front of a step the checks held: the body of a pass in front of a prompt step, the whole pass in front of a verify step. A rule that asks for a judged call asks only about what was called. Detector: the host test of a request that ends at its first new token, with the head's quantise on an entry's row.
- A band's floor follows the scale of what it judges. Rows that each carry a scale are judged row by row (`bf16_rounding_row`): one floor per call judges a small row by its largest neighbour, and a row of zeros passed there.
- A block on its chain is there for one of two reasons, and the line that reports it says which: the run selected the chain where the table has a kernel row, or the rows of the table that serve the run name no kernel for it.
- A refusal of a block name lists every table the name could be in: a session with a drafter answers a misspelt name with the blocks of both.
- The last row count a row claims is run too: one cell of a pass at 1,024 rows, the blocks with a narrower row on their chains.

## What the speculative step taught

A session that is handed the drafter runs the whole step of speculative decoding (`Session(drafter=)`,
`Session.speculate`: the drafter's passes, one verify step, one host read; `tie_out.speculative_checks` with
`drafter cache` and `draft proposals`).

- The cut of a step follows the one host read. A step is passes, verify step, read; acceptance follows the read. The
  first step has no verify step in front and its first pass runs at one row per sequence; say which step a text means.
- What the drafter reads of the step before (final-norm rows, greedy ids, kept count, drafter cache) is state: reset,
  snapshotted and restored with the model's; a cache kept beside the state would have carried the first prompt set into the second, and a stale position reads without error.
- `verify` on a session with a drafter is refused; the caller-drafted step is `speculate(force=)`.
- A check that calls the function it checks holds nothing. The second run of the passes never calls `draft`: it writes
  the passes out from its own books, at the row counts the session launches them at (a kernel may be another at
  another row count: bytes are compared at one launch shape); its lines hold what a step hands its passes, not arithmetic.
- `drafter cache` and `draft proposals` each catch defects the other misses. Eight wrong passes, each in a loop that still emits the plain session's ids, hold that split in a host test.
- The window of a step is the session's. An emitted drafted token reaches no comparison line; the run's ids against the
  plain run's do.
- A traced step is the step the loop runs, launched from Python: `speculate`'s own code fed the recorded drafted
  tokens. Where the run's verify steps were replays the traced steps are not, and the report says so.
- The comparison counts launches of one kernel id without placing them (embedding lookups share an id).
- An arm that shifts an input is not one that takes it away. On the checkpoint, on the cuDNN Frontend rows, the loop kept 3.22 tokens a step; with zeros in the place of the hidden row 1.04, with the rows of another text 1.05, with the two halves in front of the first multiply exchanged 1.00; with a later pass one position off, 3.25. `draft proposals` is the line that holds later passes' positions.
- State working memory as arithmetic, then measure: the allowance of a pass is twice the largest such chunk, 1.33 GiB at the published widths (a reference multiply's fp64 chunk). On the checkpoint, on the cuDNN Frontend rows, the run asked for about 43.3 GiB, reserved 40.0 GiB and grew the device by 40.2 GiB, the GPU otherwise empty.
- The kept counts are part of the record, so the acceptance lines of a report printed behind the comparison are still the run's. Its bytes of a step are not: the comparison leaves the session at position 0, so a run prints its report first. Every step counts in full.
- No count of the launches of a pass is stated; a count of block calls -- 18 a pass -- is the wiring's.
- What a step hands on by reference is held by identity, where it is handed on. A host test holds through the session's tap that `state.hidden` is the tensor the final norm's call returned, the one whose quantised rows the head read, and `state.greedy` the one the token choice returned.
- A traced step is held to the recorded step, not to its shape alone. A host test with the profiler stand-in holds the
  window and the proposals against the record.
- A refusal stands in front of everything the refused call would leave. A refusal behind a launch mark broke the
  first-token line. A refusal names the session's step: on a session with a drafter that is `speculate`, also where the session refuses a decode step or a count.
- The names beside a snippet are run as the text says they may be. In the README loop a session that was not handed the checkpoint drew seeded weights, and the drafter's with them, without a word (it now refuses the drafter of a checkpoint by name). The README loop runs as written in a test.
- Shared weights are described at the session that loaded them: the load now follows `share=` to its end (`Session._weights_owner`) and draws a seeded drafter from the seed its checkpoint records.

## What building the run with draft tokens taught

A run with draft tokens (`run.py --draft-tokens N`; a script of its own when it was built) runs the speculative step
for one request: its own loop, the speculative
configuration key by key, the comparison with decode steps and the checks of every run.

- A configuration that selects what is launched has no class "printed and ignored". Unknown keys are `ERROR`; keys that
  are read must be named (a key left to a default selects another launch set); a refused key's value is not printed.
- A run that compares where another checks nothing needs the verdict's order. A failed line is `FAIL` on every stack,
  in both kinds of run; one host test holds the one `_verdict` function over every input, and the README table of the
  verdicts is held against it by the page's reviewer.
- What the library's comparison cannot see, the run holds itself. It compares the ids of both arms, with three wrong
  loops run through `main()` on host and device.
- A default follows what it is the default of. A scheduled run needs enough new tokens to keep every count once: 17 at five drafted tokens, 38 at eight. The default follows the schedule; a typed count is still held.
- A flag that one kind of run refuses is still a flag of the program. Tests ask the program whether it takes the flag
  alone and beside `--draft-tokens`.
- A refusal belongs where the object is built. `Session` refuses a checkpoint's drafter without a checkpoint and a
  drafter of other widths, before a plan.
- A stand-in that rounds otherwise is not given the product's band. The test says which line fails at the default.

## What the performance mode with draft tokens taught

`run.py --perf --draft-tokens N` reports the decode rate of the loop of speculative decoding at one count of draft
tokens (`model_samples/perf_draft.py`; schema `model-sample-performance-draft/2`). The detectors are host tests of
`test/python/misc/test_model_samples_perf_draft.py` unless another file is named.

- A second mode is a second module with a schema of its own. It reads the plain mode's public helpers
  (`perf.Protocol`, `record_class`, `summary`, `write_report`, `wrapped`, `packed`, `id_bytes`) and `observe`; the
  plain mode's file, statistics and schema stay as they are, and an ordinary run imports neither module. Detector:
  `test_the_speculative_sample_on_native_to_its_last_line` (`test_model_samples_census.py`).
- No profiler pass stands in front of a timed request. The checked request runs without its traced pass
  (`_speculate(traced=False)`), its checks leave the kernels to the mode (`run_checks(kernels=tie_out.DEFERRED)`),
  and the mode traces a request of its own behind the last timed one. Detector:
  `test_no_profiler_before_the_last_timed_request_and_the_run_says_its_steps_are_launched_from_python`.
- A rate is formed from the time per new token, never from a step: a step yields one new token to one more than
  the count of draft tokens. The screen prints both, each under its name. Detector:
  `test_the_rate_is_formed_from_the_time_per_new_token_and_never_from_a_step`.
- A run that is launched from Python says so and never calls itself controlled: before the load, on the screen, and
  as a reason of the record class (`performance_claim_eligible: false`). A reduced model prints no rate, because its
  acceptance is scheduled. Detector: the test of the profiler pass above, and
  `test_a_model_that_is_not_reduced_prints_its_rate_and_still_calls_itself_orientation`.
- A count the mode fixes is not raised by a default of the ordinary run. With `--perf` the seeded count is the one
  that was typed; a count below the schedule's is an `ERROR` that names `--perf-steps` and the count to type.
  Detector: `test_the_performance_mode_with_draft_tokens_to_its_last_line` (`test_model_samples_census.py`).
- The mode's own check is of what a timed request computed: its token ids and the count every step kept, against the
  checked request's. A difference fails the run and prints no rate. Detector:
  `test_a_timed_request_that_does_not_give_the_checked_requests_tokens_prints_no_rate`.
- The text of the checked request is written once, behind the report: the loop hands it back
  (`_speculate(later=)`) and the mode writes it (`run(sink=, text=)`). Detector:
  `test_a_model_that_is_not_reduced_prints_its_rate_and_still_calls_itself_orientation`, and
  `test_the_speculative_loop_writes_the_tokens_a_step_kept_and_ends_inside_a_step_at_an_end_token`
  (`test_model_samples_text.py`).
- Render the screen in a test with the longest prefix a line can carry (`reduced model:`). A test of `main()` in
  the mode asks nothing of the machine it runs on: the observation's tool is replaced by a name no machine has.
  Detector: `test_the_performance_mode_with_draft_tokens_to_its_last_line` (`test_model_samples_census.py`).

## What the rows a library serves taught

Three blocks of `native` are library multiplies; the stack calls FlashInfer for them on the stored weights
(`providers/flashinfer_calls.py`).

- A library's kernel pick is a function of the call only until something tunes the operation. The row names the
  condition (`TUNED False`); the adapter reads the tuner after each call into the call log. Which kernel the library
  launches for the call is printed on the row's line, never gated. `TUNED` covers this process's tuner only, not a caller-attached tuning store.
- A library that builds kernels at first use makes that use while the run is planned, after the memory sentence and
  before any load, announced in one line: scratch operands at every row count the run calls (including one-sequence rows
  of the batch check). A decline there: adapter operands an `ERROR`; installation a `SKIP` with the exception type, never
  its text. Catch around the library call alone.
- A mangled library kernel name: the family pattern names what the declared call launches (mainloop, operand type); a
  printed name comes with its length and a digest.
- A library can name a kernel module by a GPU class and launch, on a newer class, the first class's module at some row
  counts and its own at others (the 4-bit multiply on compute capability 10.7: its own module from 33 rows). The
  pattern names the first module; the id says where the class stands in a name (`census.CLASS_MODULES`), the sites
  carry the plan's class, and a record is read on it -- the class's module by its derived name, never a list of
  classes; another class's module fails by name. Run a library row at the row counts on both sides of the library's
  own thresholds on every class the row claims.
- A library's kernel build can print to standard output. A first use routes what Python writes there to standard
  error (`_first_use_reports`); the tests keep holding standard output empty, so a line from anywhere else still fails
  them. A cell that passes on a warm cache says nothing of the first run of a machine: run it on an empty cache of
  the library too.
- A layout a provider builds at load is held to the bytes it was made from, at load (its reference copy goes back through
  the same layout).
- A library tuner's worker processes re-import the main module: a script calling a sample in a tuning context needs its
  `if __name__ == "__main__":` guard.
- When a stack gains rows, every dated README run of it is of another row set: name the rows it selected.
- A figure of a greedy run on a checkpoint is a figure of a row set as well. A library multiply is inside the reference band but not the replaced multiply's bytes: with the three library rows the plain run of the default prompt was another text, and the speculative loop kept 3.27 tokens a step where it had kept 3.22 on the cuDNN Frontend rows. Such a figure is stated per row set that ran, each with its versions; it is never carried over.
- A row a stack gains is a row of every kind of run that plans the stack. The run with draft tokens arrived while `native` had no library row. When the rows of a stack change, every kind of run of the family is made on that stack again, and what it says of the stack is read.

## What the attention preparation's row taught

The attention preparation is the first block on an entry that writes a cache: `cudnn.AttentionPrepareDecode` writes the
key and the value row of every row of a step into a pool of pages.

- A kernel that writes a cache decides the cache's layout, and the layout belongs to the state, not to the block: the
  adapter names its page (`cache_page`), the session builds one state in that layout, and every other block reads it
  through accessors that launch nothing (views and host integers).
- The judge forms the rows of the pool from host integers and the twin its cosines from the position it is handed: a
  judge that read the state's own tables agrees with a table one row late.
- A run's own checks hold what the kernel wrote, not what the next block reads: a read accessor is held by tests that
  index the pool by arithmetic of their own, and a run checks what the next block reads only with the row of that
  block's own kernel. Say that a defect failed a run only of a run that was made.
- The twin of an entry is the twin of the entry's own suite, statement by statement, and the band is the contract on
  the entry's page: where the page states the kernel against fp64, the twin evaluates in fp64 whatever the reference
  accumulates in.
- A stand-in entry that computes the twin's own arithmetic shows nothing about a band: run a kernel-like fp32 chain
  (some elements another byte, every one inside) and place each defect alone.
- A width the kernel bakes into its name is a width of the row.
- The first use builds the entry before it allocates anything, and its scratch pool is one page.
- A pool is whole pages: a row that changes the layout of a state moves the memory sentence, and a row a stack gains
  moves every table that follows the plan (the per-kernel table of the performance mode).

## What counting the checks into the memory sentence taught

The memory sentence counts what the checks of a run hold for every sequence beyond the first (`check_row_bytes` of the
family's model, `Session.plan_table`, the pool's share `loop.CHECK_POOL`); the list of hashed files is closed under one
rule (`fe.SOURCE_FILES`); an override by key takes the row of the run's stack where that row names the same call.

- Count what is alive at the largest moment of the checks, term by term, and name the moment. Say of every term what
  holds it: a host test finds the records, the states and the saves among the live objects at the judge; what is alive
  inside one call is held on a GPU alone, by PyTorch's peak against the count.
- An allowance taken from runs holds what those runs held: the working memory was measured at one sequence, checks
  included, so the count is added for the sequences beyond the first and no sentence of one sequence moves.
- Arithmetic on tensors says nothing about an allocator's pool. Find the pool's share by capping the pool at two
  sequence counts where the cap binds: the smallest share with which both pass, as one named constant with its runs in
  the family README, never a factor read off one run. The share is in the need, not in the part the sentence names.
- A count has a reach: its docstring and the family README say where it ends and name what is not counted. Name a
  part of the sentence whenever it is not zero bytes, also where it prints as 0.00 GiB.
- A key is by stack only between rows that name the same call: the selection compares every field but the stacks and
  the reason.
- A hash names what ran only if an edit of what ran moves it: the list is closed to its fixed point, the `__init__.py`
  of every package on the way included, and a host test forms the fixed point again from the files. A module imported
  inside a function is outside the rule. The module a hashed file launches its kernel through is inside it by name
  (`cpp_launcher.py`), as the stream's is, and so are the module it imports (`_tupledict.py`) and the one beside an
  entry that makes an operand of its launch (`gdn_tickets.py`): a launch that moves out of a hashed file leaves the
  hash until the rule follows it. A rule by names is closed over those names alone: when a file joins the list, walk
  its module-level imports without the names, and say of the hash which modules it covers. A module on that walk
  joins the list when an edit of it changes what a run launches, and is named beside the rule when it does not: the
  one kernel module a listed file imports at module level from outside the list hands it the layout of an epilogue
  that no block of the sample compiles (`quantize_mxfp8.py`). Say of such a module, too, which other listed files
  import it inside a function and what calls those functions: here two files, for the block-scaled forms of the
  attention block alone, which the sample does not declare.
- "Dropped when the checks return" is a sentence about references: hold it with weak references while Python's
  collection of reference cycles is off, break a cycle where it is made (the stage clock is handed the device, not the
  session), and never hide one behind a collection. A census of live objects must not keep them alive: a list of the
  process's objects that a nested scope of the same function reads as a free variable (a generator expression, and
  before Python 3.12 a comprehension) is held by a cell which the list itself holds; a canary object shows whether a
  census holds what it lists.
- What a twin keeps of a call for its band has the rows of the call, and a twin lives as long as the plan of its
  step or of its pass size: the hook that judged the call drops it (`release` of the twin, `tie_out._release`), or
  it stays allocated once for every pass size a prompt was fed in. Detector:
  `test_a_judged_call_leaves_no_bracket_of_the_norm_allocated` (`test_model_samples_prompt_norm.py`), on weak
  references to the tensors the twin formed. What a twin keeps for a bar of a pass is no other case: the second
  codes of the gate / up's bracket, a byte an element, stayed with the twin behind the comparison, and the cells of
  the bracket read them there, so none could fail on it. Read such a tensor where the comparison is handed it.
  Detector: `test_a_judged_call_leaves_no_second_code_of_the_gate_up_allocated`
  (`test_model_samples_prompt_mlp_head.py`).
- When a figure moves, read every passage that states it, in every text, and reword the dated ones as sentences of
  their day.

## What the attention core's library row taught

The attention core of `native` is a library's paged decode attention, a kernel that comes as precompiled binaries
(`providers/flashinfer_calls.py`: `DecodeAttentionBlock`).

- Switch a provider's own download off in the process before the provider is imported, also where the variable is
  set and empty. Hold it with a package of the provider's name that notes what it finds at its import.
- A provider's own logger is part of what a run prints: its informational lines can hold a path of its cache. Set
  its level before the provider is imported, where the environment names none; a level that is set there stays, and
  the README says what the provider then prints. A text there that names no level is declined while the run is
  planned, in a sentence that names the variable: the provider's import raises on it, and a first use would report
  that as a refusal of the adapter's operands.
- Decide at plan time, with nothing imported, the states of an installation in which the provider's import prints a
  path: ask the distribution's metadata and the module both, and decline where they disagree.
- A refusal that holds a local path is told by its first words and never printed. The `SKIP` names what is missing and
  the fix still to be made: no install command where the package is installed.
- A provider that lacks a file may refuse nothing: this one prints a path from its own code and launches another kernel
  where the missing binary is not the first it reads. Do not rely on the refusal. Before the first call, hold every
  binary the provider's own table names for the call's data types, head width, paging and page on the GPU's class to
  its manifest, and the manifest to the checksum the provider names for it: the set read from the provider's own files,
  never a list of the sample and never a model of the provider's selection; a missing or changed file is the `SKIP`.
- A provider's identifier stands where its interface is called and nowhere else: one constant for a value the call
  passes, and prose that says what it is.
- The class a row names is where the table selects it. Say in the texts which class ran.
- The interpreter's report of an exception inside a provider's callback is dropped for that one exception, during the
  first use alone; every other report goes to the hook that was there.
- A kernel whose launch follows a fact of the run is held by its family's name, and the run prints the kernel that was
  launched.
- A library that checks nothing of a table it reads has its checks in the adapter, each naming the operand. Hold a
  defect at the smallest shape that shows it, and pin the shape that hides it.
- A control arm through a run needs a run that can fail it: two table columns that name one page are no arm.
- The first use makes one scratch call per step shape of the run: its sequences and one sequence alone, at the tokens
  per sequence of each plan.

## What the output head's quantise row taught

The 4-bit operand of the output head is a block of the wiring, `output_head.quantize`, served on `native` and `fe-entries` by
`cudnn.RowQuantizeFp4Decode` (`providers/fe.py`: `RowQuantizeFp4DecodeBlock`).

- An operation that takes a launch of its own is a block like any other: a block of the wiring in every stack, the entry's
  row on `native` and `fe-entries`, the reference chain everywhere else.
- A block whose reference chain cannot be its twin is told by the chain's own bytes against the entry's contract:
  judge them on the host first. Here the chain drops the sign of a zero that the kernel keeps.
- An operand handed on whose value equals another's on the seeded model is held by identity through the tap, and once
  on a model where the two differ: no byte of a seeded run tells them apart.
- An exact cell is stated against the exact quotient with ties to the even code, written out in the test, never against
  a twin's low code: at a tie a bracket holds two codes.
- A block more in the wiring moves every stack's tables and its count of block calls.

## What the prompt pass taught

A prompt pass feeds a chunk of every sequence at once and is held to the decode steps of its tokens (rule 22).

- Before a pass called a reference chain at more rows than a step does, a probe held that the chain gives a row the
  bytes it has in a call of its own -- with a control chain that reads the rows beside a row and must come out as
  differing. A probe without such a control proves nothing when it passes.
- On the reference stack every partition of a prompt leaves the same bytes, so no byte line can see a chunk border that
  is off by one: the parts are held against the rule written out a second time, from host integers, on a line of
  their own.
- A record that starts behind the prompt changes what every reader of it may assume. Each reader was named and either
  taught the route or made to refuse it: the checks, the traced pass, the replayed steps of the traced pass -- which
  ran from position 0 on a zero state until they were fed the prompt too -- and the token stream of the verify check.
- An allowance for working memory is arithmetic on the terms that were measured, block by block, not a guess, and a
  multiply has two moments: in its loop a chunk of its weight in fp64 and that chunk's product, at its last line the
  sums, their scaled copy and the result. The larger one is counted, and which one that is depends on the rows: for
  a pass on reference chains the MLP down's weight chunk up to about 1,700 rows, the last line of the gate / up
  above. The GPU test holds the measured peak of the largest pass against it.
- A pass on reference chains makes the load keep a bf16 copy of every weight it multiplies on. That is the price of
  the route on a provider stack until its kernel rows land, and the memory sentence counts it.
- A kernel under a pass ends the byte gate at the state. Judge the call itself against its twin, and gate the ids
  the run goes on with.
- A decode kernel that stands in for a chain at the rows of a pass, before the block has a prefill kernel of its
  own, is an INTERIM row: named (`configs.GATE_UP_INTERIM_ROW`), in the form of the decode row it comes from with
  nothing of it changed, on a range that overlaps no other row, and called an interim in the table's comment and in
  the family README, with the kernel that replaces it -- which takes its one place in the table. It is checked as
  every kernel row of a pass, at its first and its last row count, with a fault planted in rows the decode step
  never reaches, and the launch behind it is held where the kernel signals early. A run counts it as the kernel row
  it is, and the row carries the attribute `interim`: whether a time of a pass on it is a figure of record is read
  from that attribute (`loop.pass_interim`), never from the tail of what the row says it serves. No text states a
  time of it. Detector, in `test/python/misc/test_model_samples_prompt_mlp_head.py`:
  `test_every_row_count_of_a_pass_is_on_exactly_one_row_of_the_gate_up` and
  `test_what_served_the_mlp_and_the_head_in_the_passes_of_a_prompt_is_read_from_the_parts_it_was_fed_in`.
- A kernel under one block of a pass turned every byte line to `REPORTED`, and with them the hand-over of the layers
  no kernel had reached: a pass that handed over no state passed. Keep the byte gate on what stands in front of the
  first kernel of a pass, and say what stays printed behind it.
- Hold a block that writes the cache it reads to what its own attention read, bitwise, and the rest of the pool to
  untouched; print the distance to the chain's rows.
- A kernel check that finds exact launches by family holds a pass only where no chain launches that family. Say
  what stays uncovered (a pass of several sequences).
- Declare a block of a fixed call shape with the plan, in the layout of the session's state (its capacity, the
  run's maximum length), and launch it there only where the chunk fits that state; any other chunk size compiles
  at its first pass.
- The checks of a run fed both of their sides by the route, so a pass that handed over nothing passed every line of
  them. The flag for the route came only behind a check whose other side feeds decode steps, counted into the run's
  own last line and seen failing on a planted defect per line -- on the reference stack as well, where a plain run
  checks nothing else.
- A bound on what a check holds is part of its first line and of a test that pins what the bounded check does not see:
  the pass check of a checkpoint run holds the first 64 prompt tokens and says `the first 64 of N`. A bound that is
  a cost bound gets a flag that lifts it (`--pass-check-tokens`), so that a run of record can be held whole.
- "This sample has no prefill kernel" was a constant in three files. A sentence about what the code does not have is
  formed from the plan, so that the first kernel row of a pass changes it without an edit.
- Keep a plan behind its checks, never in front of them. A session that recorded the plan of the drafter's call, or
  of a pass, and then asked the route handed the refused plan back at the next lookup: a hit on the record skips the
  check and the first use alike. Record the plans of a full chunk once the route holds (`Session.resolve`; their
  first use comes with the table or the load) and the plan of a part once the route holds and it has made its
  first use (`Session.write_plan`, `Session.pass_plan`). Detector, in
  `test/python/misc/test_model_samples_prompt_drafts.py`:
  `test_a_session_whose_route_is_refused_holds_no_plan_of_the_drafters_call_behind_a_pass`,
  `test_a_plan_of_the_drafters_call_behind_a_pass_is_kept_once_it_made_its_first_use`,
  `test_a_session_whose_route_is_refused_holds_no_plan_of_a_prompt_pass` and
  `test_a_plan_of_a_prompt_pass_is_kept_once_it_made_its_first_use`.
- In a lookup that has the plans resolved on a miss, read the record again behind `Session.resolve`. A lookup of
  the full chunk's plan of a pass on a session not yet planned built a second plan of that size and made its first
  use there, in front of the memory sentence; where that first use raised, the next lookup handed back the plan
  `resolve` had kept, which had made none. Detector, in the same module:
  `test_a_lookup_of_the_full_chunks_plan_on_a_session_not_yet_planned_hands_back_the_plan_the_session_kept` and
  `test_a_declined_first_use_of_the_full_chunks_plan_is_raised_by_the_table_or_the_load_and_by_no_lookup`.

## What the operation's row of a prompt pass taught

The recurrence of a linear-attention layer of a pass runs on cuDNN Frontend's public operation (rule 22).

- Look a public operation up where its page says it lives: `cudnn.<subpackage>` is no attribute of `cudnn` until the
  subpackage is imported. Name the classes of its typed declines -- the graph's own "not supported" is none of
  `NotImplementedError` -- and raise each of them in a host test.
- Test a row that calls an operation on the host over a stand-in that computes the reference's arithmetic on the
  operands the adapter hands over: the pass must then leave the chain's bytes, and a list of defects, one each,
  shows that every gated thing can fail. The operation's own arithmetic is the GPU cells' part.
- A band on what a kernel returns does not hold what its block returns. Where the block runs a chain behind the
  kernel, hold the block's output byte for byte to that chain on the kernel's own result, and plant a defect behind
  the kernel as well as in it.
- An averaged ratio hides one unit of failure: print the largest ratio of one unit beside it, with its place, and say
  that it gates nothing.
- One pass cannot be both the run's pass and a pass that keeps its byte gates: feed it held, and as the run feeds it.
- A pass has no host read, so the kernel check ends every block call with a read of its own, of a size no block
  reads. Trace a pass at one sequence and at several before a count of its records is believed: what a pass
  launches behind its last block call is part of the trace.
- Hand a table function the tokens it is asked about: "the row of a decode step" by a token count of one hides a row
  that serves two tokens or more.
- What a passing GPU cell must show in a job log goes to the routing record (`frost_routing.measured`), not to its
  captured output.
- A fact the host made goes down beside the tensor that holds it. The slots of a state's sequences are a range, and
  the state says so where it makes the slot ids (`state.SequenceSlots`); a block that takes them as one slice of a
  pool finds the range by the identity of the tensor it is handed. A read of a value of that tensor is a read of the
  device in every call. Detector: `test_a_call_of_the_row_of_the_multiply_reads_nothing_of_the_slot_ids`, on a
  tensor that keeps the name of every function it is handed to.
- The identity of a tensor says nothing of its values. A host fact that stands for them is made WITH the tensor,
  from the same numbers (`SequenceSlots.made`), and carries the tensor's count of in-place writes; it holds only
  while that count stands (`RecurrentSlots.slot_range`), and a pair without one is never taken. Detector:
  `test_slot_ids_written_in_place_are_read_by_their_values_again`. The count is PyTorch's: a write through
  `.data`, through a NumPy or DLPack alias, or by a kernel handed the tensor as an output moves no count, so
  nothing writes that tensor at all -- other slot ids are a new pair or a tensor of the caller's own.
- Two ways through a block that leave the same bytes are told apart by the block's own word, never by its results:
  `history_by` says how the last call took the history. A plan's first use on a GPU is a call too, on scratch
  operands, so the word is already set behind planning. A run that times or counts a call of such a row asserts that
  word BEHIND each call it times or counts, before it reads a figure; a silent way back otherwise reads as "no gain".
- A count of launches in a text is held by a cell, or the text says whose count it is. The row's own statements are
  counted on the host as the operations that write values
  (`test_a_call_of_the_row_of_the_multiply_writes_values_in_two_statements_of_its_own`); what an operation
  launches inside itself is its source's, and a traced call's on a GPU.
- A slice that replaces a gather and a scatter is held to their bytes in every slot and column, the null slot
  included, on a state of one token per sequence AND on one of several, whose pool has more columns a slot than a
  pass moves on. Keep the indexed statements for what the slice cannot serve (other slot ids, a package without the
  keyword) and test each of those ways in.
- Where a launch of PyTorch's between two kernels goes, the order it gave is the kernels' own waits from then on:
  write down, launch by launch, what each waits for and when each releases its dependents (`providers/fe.py`,
  "Launch order of a call of that row") before the statement is taken out. For a launch that becomes the direct
  dependent of a kernel that releases at its entry, also write down what it holds while it waits: tensor memory
  taken in front of its wait can keep the kernel in front, which allocates behind its release, from ever ending.
- A probe that builds a second block of a row checks it for the plan's pass as the plan checked the first
  (`check_support`): what a block of no plan refuses is otherwise read as the probe's answer. Detector:
  `test_a_row_of_the_multiply_whose_form_the_operation_declines_is_a_skip_at_its_first_use`.

## What the graph of a prompt pass taught

The two projections of a linear-attention layer of a pass run on a graph the sample builds (rule 22).

- A cache of built graphs outlives the block that built them. A block that no plan had checked found a graph of its
  call's shape in the process and was served by it. A call is held to the rows of ITS plan, and a host test calls a
  block of another plan, and one of no plan, where the graph exists.
- A part a block owns holds no reference back to the block. The bf16 multiply kept its adapter and the adapter kept
  the multiply: a plan that was dropped left the block, and the rows its recurrence last returned, alive until a
  cyclic collection ran. Hand the owner to the part's planning calls (`MatmulBf16Graph.first_use`); a call needs
  nothing of it. Detector: a host test drops the plan with the cyclic collector off and reads weak references to
  the block, its multiply and the rows it keeps.
- An allowance of the kernel check that names every engine's family lets one engine's kernel pass in another
  engine's call. A call is held to the `engine` ids of its own row; what any engine may launch around its own is
  one id, and a test plants each engine's kernel in the other's call.
- Hand a stored weight over as a view and let the graph's strides state its layout: `[K, N]` at the strides of the
  stored `[N, K]` rows. A host test holds the pointer of the handed tensor to the stored one's, and a stand-in that
  computes on what it is handed shows that the weight is the right way round.
- A stand-in package and a cache per process: clear the adapter's cache where a test makes a second package, or
  the second test executes the first one's graph and its planted fault never arrives.
- Where a row starts is a measured fact with two clocks: the kernel's own time and the time of the call from
  Python. At few rows two kernels can be level while their calls differ. Time both and say which one decided.
- A row that is read back, not named: the graph names no engine, so the adapter holds the name the planned graph
  states. An installation that plans the graph elsewhere is a decline with both names, before the load.
- A cache keyed by a device is keyed by the name the device's tensors state. A session may be handed `cuda` with no
  ordinal; a tensor made there says `cuda:0`, so a graph kept under the handed name is not found by its first call.
  Key by type and ordinal (`fe._ordinal`); a host test states the current device and hands the plan both names.
- A scale that an entry binds as a tensor exists before the block's first call. Built from the Python value inside a
  call it is a blocking upload: it is filled on the host and the copy waits for the stream. Filled on the device
  inside a call (`torch.full`) it is a launch of PyTorch's that the row does not declare: the kernel check of a pass
  fails on it. Make the elements where the session loads or resolves the plan, from the scales the family states
  for the block's call sites (`Plan.make_scale_elements`, `weights.ScaleElements`); a call looks them up and raises,
  by the block and the site, on a scale nobody stated. Detectors: the first call of a plan's blocks under
  `torch.cuda.set_sync_debug_mode("error")`, and the kernel check of the FIRST pass of a plan. A pass traced behind
  another pass of its size finds every cache filled and shows nothing.
- An element need not be the scale itself. The fused gate / up entry reads the fp32 product of two static scales and
  the fp32 reciprocal of a third, the scale of the codes it writes, which the family states for that block as a third
  number. Its adapter forms both values where it is handed the scales (`make_scale_elements`, its own) and again in a
  call, as Python numbers with no tensor, and looks the element up under the value. Detector: a host test that holds
  what the entry is handed to the objects made before the call, unwritten since, and records every tensor operation
  of the call. A list of refused constructors does not see `Tensor.fill_` or `Tensor.new_tensor`.

## What recording the verify step taught

The verify step of a session with a drafter and the decode step of its prompt are recorded launch sequences
(`loop.py`: `Session.record_step`, `_keep`, `_hand_over`); the drafter's passes stay launched from Python.

Each lesson with the test that fails where it is not kept (`test/python/misc/test_model_samples_plan.py` unless said;
the device cell is `test_the_recorded_verify_step_is_the_step_launched_from_python_at_every_kept_count` of the GPU
test, by its line).

- What a recorded step writes for its host is written in front of everything that writes its source: the pair is
  copied before the keep overwrites the window's token 0. The order is the pass's Python, so a host test holds it.
  Detector: `test_a_planted_fault_of_the_recorded_verify_step_fails_its_own_line` (the pair written behind the keep
  fails the pair alone); the device cell's line `fault: pair written behind the keep`.
- A planted fault needs stand-ins that compute with what they read. A stand-in that asserts the rows it is handed
  turns every fault into the same error and shows nothing about which line fails. Detector: the same test, whose
  four faults fail four different sets of lines.
- Under forced drafts no line of the verify step depends on the drafter. What holds the passes behind a replayed
  step is their own bytes, pass by pass, through the drafter's tap -- which does not stop the replay. Detector: the
  device cell's line `mixed`.
- A walk that holds a recorded verify step makes the orders of kept counts by name -- none behind none, all behind
  all, none behind all, all behind none -- before it draws (`tie_out.kept_schedule`): a schedule that cycles through
  the counts, as the forced run of the program does, makes one of them. Detector:
  `test_a_recorded_speculative_request_is_the_request_launched_from_python` (its first assertion holds the four
  orders in the schedule).
- A second request on the same state, steps launched from Python between replays and a restored snapshot are each a
  cell: a hand-over that serves the first request alone passes every test of one request. Detector:
  `test_a_replay_that_does_not_follow_a_replay_is_handed_the_run_by_the_hosts_account` (its three cases, each with
  the hand-over skipped); the device cell's lines `reset`, `from python`, `restored` and the two `fault: hand-over
  skipped ...`.
- A hand-over that writes in front of every replay repairs a wrong tail and hides it: its writes are counted, and
  the count is the check. Detector: `test_a_hand_over_that_writes_every_time_hides_a_wrong_keep_and_fails_its_count`;
  the run's own third `recorded step` line.
- The entry of the verify step sizes its reader tickets by its sequences, not by its rows: state what a recording
  holds from the entry's own arithmetic. Detector:
  `test_model_samples_census.py::test_the_fused_verify_steps_adapter_states_the_fill_of_its_reader_tickets`.
- A fault planted in a recorded step keeps the launches the step states. One that drops so many of PyTorch's own
  that none is left for the token choice never reaches the line it is planted for: the sequence is refused where it
  is recorded, on a GPU alone -- a host stand-in counts nothing, so the same plant passes there and fails the device
  cell. Detector: the device cell's line `dropped`.
- A launch MORE in a recorded sequence, or ONE fewer of PyTorch's own, is not refused where the step is recorded:
  PyTorch's own launches are counted together, and a surplus one counts as a larger token choice, a missing one as a
  smaller. Detector: the device cell's line `census`, which holds the token choice of both recorded sequences to its
  two launches; on the host `test_the_page_says_what_is_refused_where_a_step_is_recorded`.
- The tail a recorded step leaves is read behind a replay. Behind a last step launched from Python the buffers hold
  what the last replay left, not the request's end: the parts are then not judged, and the line says so. Detector:
  `test_the_tail_of_a_recorded_verify_step_is_judged_behind_a_replay_alone`.
- The window's token 0 is held at every step, not behind the last one alone: the pair the host read of a step starts
  with the greedy id of the row the step in front kept. Detector:
  `test_a_run_whose_verify_steps_were_replays_says_what_it_recorded_and_what_it_did_not` (the fourth `recorded step`
  line fails at the step whose window was changed).

## What the benchmark card taught

A benchmark card (`benchmark_card.py`; `--benchmark-card FILE --benchmark-cell ID`; the README's section "The benchmark
card") is one file that defines a benchmark for this program and for any other reader. Host tests:
`test/python/misc/test_model_samples_benchmark_card.py` unless another file is named.

- What a cell names has ONE source. The prompts, the count of new tokens, the sampling, the draft tokens and their list
  are the cell's, and a flag that would name one of them beside the card is a usage error by name, never an override and
  never a silent tie. A new flag that changes what a request is joins `benchmark_card.OWNED` with its case. Detector:
  `test_a_flag_whose_value_the_cell_names_is_a_usage_error_beside_the_card`.
- One resolver for both kinds of run and the performance mode of each: the cell is read where the flags are
  (`run_options._card_arguments`) and what it names stands where those flags stand, so no run has a second path for a
  card; the prompts come from one function (`run._requests`). Detector:
  `test_what_the_cell_names_stands_where_the_flags_that_would_name_it_stand`.
- Nothing in a card is ignored: a missing field and a field the format does not have are both refused by name, in every
  object of the file. A reader that skips a field it does not know runs another benchmark under the same digest. The
  same holds for what two JSON readers take differently: a name written twice in one object, `NaN`, `Infinity`, a
  number written with a fraction or an exponent that is beyond a 64-bit float, text without UTF-8 bytes. Refuse each
  where the card is read, never where a run first forms a digest. Detector:
  `test_what_two_json_readers_take_differently_is_refused_by_name`.
- Equal digests do not show that two readers derived one benchmark: compare what each DERIVED. The second reader of the
  host test is written from the README's description and from no name of the module -- the wording of its lines is
  read from the README's "Two readers", so a line the README does not hold cannot be compared -- and the comparison is
  shown to see a reader that takes the count from elsewhere, another canonical form, another order of the prompts.
  Detector: `test_two_readers_of_one_card_print_the_same_protocol_for_every_cell`.
- A result names its benchmark or says it has none: every result file carries `benchmark_card`, `null` for a run of
  what was typed, and a reader of results labels such a run and refuses results of two cards in one table. A new result
  file gets the field; a schema that gains it is a schema step, with the file of the version before refused by name.
  A reader of results never prints a figure for a run that states no rate: it prints the run's reason in its place.
  Detector: `test_the_reader_of_results_gives_a_run_without_a_rate_its_reason_and_every_row_the_stop`. It holds what it
  computes with before it computes with it -- the prompts and their stop, the rounds, the two figures, the sequences:
  a file in which one of these is not what a run writes ends in a sentence, never in a traceback (the statistic and
  the reason are only printed, as the file has them), and a result that carries no stop is not said to hold no end
  id. Detector: `test_the_reader_of_results_refuses_what_no_run_writes_and_says_where_the_stop_is_not_stated`.
- The stop of a request is read from its new ids -- is an end id among them, and where -- never from what the loop
  meant to do; the ids digest of every prompt is of the ids as run, and a digest the card pins is held before the load.
  The end ids of that read are the checkpoint's, on every path of the program. Detector:
  `test_model_samples_text.py::test_a_run_of_a_benchmark_card_reads_the_stop_with_the_end_ids_of_its_checkpoint`.
- An error of a card run names the cell, never a flag the card refuses: a count beyond the context length is the
  cell's, and the remedy the sentence offers is one the run takes (`--max-model-len`, `--perf-warmup`). Detector:
  `test_model_samples_text.py::test_a_count_of_a_cell_beyond_the_context_names_the_cell_and_no_flag_the_card_refuses`.
  The same holds for a sentence that lists a family of flags: beside a card it lists the ones the run takes. Detector:
  `test_a_count_of_the_mode_that_is_refused_beside_a_card_names_no_flag_the_card_refuses`.
- The helper layer never imports the program's modules: the performance mode is handed the other prompts of the cell
  and a function that makes the section from the span, the steps and the new ids of every timed request, and the
  section carries its own lines, so the screen is still rendered from the file's data alone (rule 19).
- Both statistics of a cell are formed from the same spans, each with its definition in the result; a rate is 1000 over
  a time per token, never a mean of rates. The definitions are text of the format: the README holds them word for word.
- A keyword of a mode's `run` that carries the name of something the function already holds is that thing from then
  on: a loop variable named like the dictionary of the text path's seconds replaced it, and the report failed where
  it was read, behind every timed request. A host run of the mode on a cell of several prompts found it; one prompt
  never enters the loop. Detector: `test_model_samples_perf.py::test_a_run_of_a_benchmark_card_times_every_prompt_of_the_cell_once_a_round`.
- What the host cannot show of a card run of the performance mode is on a stack that replays a recorded step: prompts
  behind the first, and the replayed traced request -- no host run makes one, so no host test fails where its prompt
  ids are no longer held. Read both in a device run of a card with `--perf` on that stack: the second statement
  holds, and the file's `raw.requests` end in a request of kind `traced replay`. The mode's own functions are held on
  the host for it; the program's path with draft tokens is held on the host, on stand-ins, to its last line:
  `test_model_samples_census.py::test_the_performance_mode_with_draft_tokens_on_a_benchmark_card_to_its_last_line`.
- A digest that was held before the load says nothing of a request that renders behind it. The plain performance mode
  renders and tokenizes in every request (the text path is inside its time to first token), and a chat template may
  print the time: the ids a request ran are held against the ids the run recorded for its prompt, request by request,
  and a run in which one differs states no rate. The rate is withheld and nothing is corrected: a result that moved
  its digest to what ran would name another prompt under the card's pin. Rounds that agree with each other show
  nothing here -- a template that moves once during the load makes every round the same other prompt. The mode with
  draft tokens is handed the recorded ids and renders nothing. Detectors:
  `test_model_samples_perf.py::test_perf_main_on_a_benchmark_card_holds_the_ids_every_request_ran_against_the_ids_it_recorded`,
  `test_model_samples_census.py::test_the_performance_mode_with_draft_tokens_on_a_benchmark_card_renders_no_prompt_behind_the_load`.
- A statement about every request is formed over every request. `every_request_made_the_cells_new_tokens` was read
  from the stop of each prompt, which is the first round's: a later round of another count left it true. A test of
  such a flag changes a round behind the first, and holds both sides -- false for another count, true for other ids
  of the same count. Detector: `test_the_count_of_new_tokens_is_held_on_every_request_of_every_round`.
