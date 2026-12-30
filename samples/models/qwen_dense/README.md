# Dense Qwen 3.5-architecture model

Samples for the dense model of the Qwen 3.5 architecture at its published 27B-class layer widths: hidden 5,120; 64 layers,
three linear-attention (gated delta-rule, GDN) layers to one attention layer; linear attention with 16 key heads and 48
value heads of 128; attention with 24 query heads and 4 key/value heads of 256; MLP width 17,408; 8-bit projections, a
4-bit MLP and a 4-bit output head. `nvidia/Qwen3.8-27B-NVFP4` is a checkpoint of this architecture, and the one this
sample was last run with; the NVFP4 of its name is its 4-bit storage format (packed 4-bit codes with block scales and a
global scale). Area rules, the helper layer and the words a run uses: [../README.md](../README.md).

| command | what it runs | status |
|---|---|---|
| `samples/models/run.py` | plain greedy decode in one process: on the reduced seeded model, token ids in and out, self-checking; with `--model`, text in and text out on a checkpoint from local disk, from a prompt, chat messages or the request body a chat client sends, with the generated text on standard output | this page |
| `samples/models/run.py --draft-tokens N` | speculative decoding with the checkpoint's drafter, one request in one process: the prompt through decode steps, then per step the drafter's passes (on the checked stacks four of their blocks on kernels of cuDNN Frontend, eight on the GPU classes the rows of the other four name, and the token choice of a draft vocabulary of 65,536 ids; on `native` their attention core and head on calls of FlashInfer; the embedding lookup, SiLU x up and the token choice of a list of another size PyTorch's own launches; every other block a reference chain), one verify step and one host read; on the reduced seeded model self-checking against decode steps of the same tokens, with `--model` text out and the tokens a step kept | the section "Speculative decoding" |

```bash
python samples/models/run.py                                           # the stack native: 2 layers, 1 and 4 sequences, 32 tokens each, the step recorded and replayed
python samples/models/run.py --sequences 4 --layers 4
python samples/models/run.py --no-capture                              # the same stack, every block launched from Python
python samples/models/run.py --stack fe-entries                        # a functional-validation stack: no package beyond cuDNN Frontend and PyTorch
python samples/models/run.py --stack reference                         # every block on the reference: RAN, never PASS
python samples/models/run.py --prompt-route prompt-pass                 # the prompt in prompt passes (reference chains and a few kernel rows today), held against decode steps
python samples/models/run.py --prompt-route prompt-pass --draft-tokens 5   # the same route with draft tokens: the drafter called once behind every pass, held against decode steps

# A checkpoint is your own download: the sample fetches nothing. 22 GB of disk; a GPU of compute capability 10.x with
# about 28 GiB free on 10.0, 10.3 and 10.7 ("A checkpoint from local disk" has the details).
pip install -r samples/models/requirements.txt                         # tokenizers, jinja2, safetensors; brings the hf command
hf download nvidia/Qwen3.8-27B-NVFP4 --local-dir /data/Qwen3.8-27B-NVFP4
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --prompt "Why is the sky blue?" --max-tokens 256
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages chat.json --dump-tokens ids.json
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages request.json > answer.txt   # a client's request body
```

Where the output goes: the generated text of sequence 0 goes to standard output, as it is generated, and nothing else goes
there; every other line of a run -- the `[00]` lines, the tables, the report, the checks -- goes to standard error. So
`> answer.txt` keeps the text and `2> run.log` keeps the run. The seeded default run has no language and writes nothing to
standard output. A request gets one text: with a list of sequence counts (`--sequences 1,4`) every prompt is decoded once
per count, its text is written with the first count, and the `text out` line of a later count says whether sequence 0
produced the same text there.

`python samples/models/run.py --help` prints every flag of both kinds of run, the three flags of a run with draft tokens
under a heading of their own, and the memory a checkpoint run asks for per stack.

| flag | default | meaning |
|---|---|---|
| `--model DIR` | -- | a checkpoint directory on local disk; never a hub name; nothing is downloaded |
| `--prompt TEXT` | `Why is the sky blue?` with `--model` | one user message, rendered by the checkpoint's chat template; repeat the flag for several prompts, run one after the other in one process |
| `--messages FILE` | -- | a chat request as JSON, from a file or, with `-`, from standard input (once per run): a list of messages; an object with `messages` and optionally `tools` (JSON tool schemas) and `chat_template_kwargs` (options the checkpoint's template understands); or the whole request body a chat client sends, every field of which is answered ("A request body and its options" below). Repeatable |
| `--benchmark-card FILE` | -- | with `--model` and `--benchmark-cell`: a benchmark card, a JSON file of prompts and cells. The run is the cell's benchmark: its prompts, its count of new tokens, greedy sampling, its draft tokens and their list are read from the card and from nowhere else; `--prompt`, `--messages`, `--max-tokens`, `--force-tokens`, `--perf-steps`, `--temperature`, `--draft-tokens`, `--speculative-config` and `--draft-vocab` beside it are usage errors that name the flag; every result of the run names the card and the cell by a digest ([../README.md](../README.md#the-benchmark-card) has the format, the digests and the statistics) |
| `--benchmark-cell ID` | -- | with `--benchmark-card`: the cell of the card that this run is |
| `--max-tokens N` | `256` | with `--model`: the limit of new tokens of a request that names none of its own: stop after N new tokens unless an end token comes first. `--max-new-tokens N` is the same flag. The limit a request body names rules over it, and a run says so. Without `--model` the flag is an error: the seeded run decodes `--force-tokens` |
| `--max-model-len N` | `2051` | the positions a prompt and its new tokens share. A limit of new tokens somebody asked for that does not fit beside the prompt, or a prompt that leaves no room, is an `ERROR` before anything is planned or loaded; the default limit of 256 is cut to the room that is left, and the run says so. The default is the context length the runs of this area were made at. A prompt of 8,192 tokens -- as many as one prompt pass has rows ("The parts of a prompt"; the program feeds them through decode steps by default and in prompt passes with `--prompt-route prompt-pass`) -- runs from `--max-model-len 8193` on, one position for every new token behind the prompt: `8195` (8,192 + 3) leaves three, so the default limit is cut to 3 and `--perf` fits with `--perf-steps 2` and a warm-up no longer; `8449` holds the 256 timed steps `--perf` decodes by default behind the first new token. The flag bounds a request; the state of a run is sized for the run itself |
| `--temperature 0` | -- | accepted at 0 and nothing else: token choice is greedy |
| `--force-tokens N` | `32` without `--model`, off with it | decode exactly N tokens per sequence, none of them an end token: the end tokens are kept out of the token choice while a count is forced -- the model's choice, and the reference stack of the checks chooses the same way; a drafter's proposals are not touched --; not together with `--max-tokens`; it rules over the limit a request body names, and a run says so |
| `--text-out FILE` | -- | with `--model`: the generated text of sequence 0 goes to FILE instead of standard output; the file then holds what standard output would have held: one text per prompt, in order, each ending in a line break. An empty name (`--text-out "$OUT"` with the variable unset) is an `ERROR` before anything is planned, as it is for `--dump-tokens` and `--dump-census` |
| `--no-stream` | off | with `--model`: the text is written once, after the report of its prompt, instead of piece by piece as it is generated |
| `--sequences N[,N...]` | `1,4` without `--model`, `1` with it | sequences per run, fixed before the first step; a list repeats the run per count; with `--model` every sequence of a run gets the same prompt, and the text of a prompt is written once, with the first count of the list (a later count reports whether its sequence 0 produced the same text; `--dump-tokens` has the ids of every count) |
| `--layers N` | `2` | layers of the reduced model: the last N of the published order, so the model ends in an attention layer; not with `--model`. The logits band of the seeded model (4 bf16 units of the largest reference logit) is a gate up to 8 layers, the depth it is validated at. With more layers every line that holds it -- `tokens` of a run's checks and of the verify and the speculative comparison, `hand-over` of the pass check -- prints the distance as `REPORTED` beside the band and keeps its gate on the greedy tokens ("The checks of a run" and "The prompt pass" below) |
| `--stack native\|fe-entries\|fe-cublas\|reference` | `native` | `fe-cublas`: cuDNN Frontend + cuBLAS + PyTorch, checked against the reference. `native`: every block on a kernel that works on the stored weights ("The stack `native`" below); the kernel check is always on. `fe-entries`: the cuDNN Frontend rows of `native`, everything else on fallback rows. `reference`: every block in PyTorch, nothing checked. Explicit, never chosen by what is installed |
| `--provider BLOCK=KEY` | -- | selects one declared provider row of a block; the key list is closed. Block names are in the table a run prints, keys in the table below; an unknown block or key is an `ERROR` that lists the declared ones |
| `--reference-precision fp64\|ieee-fp32` | `fp64` | accumulation of the reference blocks; printed in the header. `ieee-fp32` sets `torch.backends.cuda.matmul.fp32_precision` for the rest of the process, which ends with the run |
| `--dump-tokens FILE` | -- | per prompt, the prompt ids and the produced ids of every sequence as JSON, for use outside the run; and `benchmark_card`: `null` for a run of what was typed, the card and the cell by their digests with every prompt as run where the run is the cell of a benchmark card |
| `--check-kernels` | off; always on with `--stack native` and `--stack fe-entries` | adds the kernel check: prints the kernel table, keeps the profiler's record of every launch of the traced steps and holds them against the plan ("The kernel check" below). Not with `--stack reference`, which checks nothing |
| `--dump-census FILE` | -- | the launch records of the traced steps as JSON (per launch its kernel id, name, grid, block, shared memory, registers per thread, and its start and end in milliseconds on the profiler's clock), with the block calls of a step, what the entries state, and per call site the entry instance that served it and the form that instance states (`served`, beside the row's `form`), for use outside the run; implies `--check-kernels` |

A `--messages` file (the `chat.json` of the last command above), here with a system turn and the reasoning switched off:

```json
{"messages": [{"role": "system", "content": "Answer in one short sentence."},
              {"role": "user", "content": "What is 17 times 23?"}],
 "chat_template_kwargs": {"enable_thinking": false}}
```

A list of messages alone is also a valid file, and `tools` takes JSON tool schemas. The options are those of the
checkpoint's chat template: for `nvidia/Qwen3.8-27B-NVFP4`, `enable_thinking: false` leaves out the reasoning the model
otherwise writes before its answer.

## The performance mode

`--perf` runs the timed-request protocol on a plain run and prints the decode performance report of this GPU; the
protocol, every statistic with its definition, the labels and the report file are in
[../README.md](../README.md#the-performance-mode). Its flags:

| flag | default | meaning |
|---|---|---|
| `--perf` | off | run the protocol and print the report: one checked request with the reference checks on it (also at four positions of the timed steps), a warm-up request, the timed requests with nothing but the step inside, then one traced request and the kernel check on it. Implies one sequence count and one prompt, the kernel check (as `--check-kernels`), forced steps (the end tokens are kept out of the token choice: none of the tokens is one), and the text written once, after the report (as `--no-stream`). Not with `--stack reference`, `--max-tokens`, `--force-tokens`, a list of sequence counts or several prompts: each is refused before the load |
| `--perf-warmup N` | `32` | forced decode steps of the warm-up request |
| `--perf-steps N` | `256` | timed decode steps of a request, behind its first new token: 257 new tokens and 256 intervals at the default. At least 2 |
| `--perf-requests N` | `3` | timed requests; the time per output token and the time to first token of a run are the median over them, the token-to-token intervals are pooled |
| `--perf-report FILE` | `report-<UTC time>.json` in the current directory | the report file: every number, its definition, the protocol, the environment. The default name carries a time stamp, so the same command can be run twice. A file that exists, a file that `--dump-tokens`, `--dump-census` or `--text-out` names too, an empty name or a folder that cannot be written is an `ERROR` before the load: a report file is never written over |
| `--perf-clock-lock MHZ` | none | the SM clock in MHz that an operator fixed outside the sample: a declaration. The report prints it beside the clock it observed and names it as a reason where a sample lies more than 3 % below or above it; the sample never sets a clock |
| `--perf-trace-records N` | `160000` | the most launch records the traced request may hold. Its first step is traced alone and sizes the rest (it is always traced, also where its records alone pass N); where the timed steps do not all fit, it traces the first steps that do, and the report says how many and at which positions |

One session serves every request of a run and is built for the longest of them: the checked request and the timed
requests run `--perf-steps` forced steps behind the first new token, the traced request at most as many, and the
warm-up request `--perf-warmup`, which may be the larger count. A prompt whose tokens, its first new token and the
forced steps of that longest request do not fit `--max-model-len` is an `ERROR` before the load, like every request
beyond the context: it says which request is the longest and names every count to take lower (`--perf-steps`,
`--perf-warmup`). No count is changed to make a run fit. On the stack `native` the requests of the mode are
replays of the recorded step, as a default run's are. A run of the mode that is `orientation`
says why on the second line of its report: its blocks are launched from Python (`--no-capture`, a
functional-validation stack), a block on a fallback row is a
reason of its own, and whatever the run saw of the GPU's other processes and of its clock that a controlled run may
not have is a reason too.

## A request body and its options

This sample is one process with greedy token choice: no socket, no queue, no sampling. It takes the inputs of a
request as they are.

| what you have | what the sample takes | note |
|---|---|---|
| the model | `--model DIR`, a directory on local disk | a hub name is not fetched |
| the request body your chat client sends | `--messages request.json`, or `--messages -` to read it from standard input | every field of the body is answered: the table below |
| `max_tokens` or `max_completion_tokens` in the request | read from the body; `--max-tokens N` is the limit of a request that names none | default 256: a request that names no limit stops at 256 new tokens |
| the context length (`--max-model-len`) | `--max-model-len N`, default 2051 | a prompt and its new tokens share it; a request beyond it is an `ERROR` before anything is loaded |
| `temperature`, `top_p`, the checkpoint's generation settings | nothing: token choice is always greedy. `"temperature": 0` and `--temperature 0` are accepted | the checkpoint's own generation settings are never applied, also to a request that names no temperature, and every run with a checkpoint says so in one line (below) |
| `"stream": true` | the text of sequence 0 goes to standard output as it is generated; `--no-stream` writes it once; `--text-out FILE` writes it to a file | every other line of the run goes to standard error |
| concurrent requests | `--sequences N` | a fixed set of sequences that start together, each with the same prompt; nothing is admitted while a step runs |
| which kernels serve the model | `--stack`, and `--provider BLOCK=KEY` for one block | a kernel choice is a row of the table a run prints before it loads anything |
| a speculative configuration: the JSON object that says how tokens are drafted | `--speculative-config JSON`; `--draft-tokens N` stands for the object with N drafted tokens | every key of it is answered: read, accepted at the value that changes nothing, or refused by name (the section "Speculative decoding"). Either flag makes the run one with draft tokens |
| a draft vocabulary for the checkpoint's drafter | `--draft-vocab FILE`, beside one of those two flags | a JSON list of token ids; the section "The checkpoint's drafter" has a recipe. Without draft tokens the flag is a usage error |
| a host, a port, an API key, a served model name, several GPUs, a memory budget | not here | one process on one GPU; the plan prints the memory a run needs before it loads anything |

A request body, with a system turn, the reasoning switched off and what a client adds on its own:

```json
{"model": "nvidia/Qwen3.8-27B-NVFP4",
 "messages": [{"role": "system", "content": "Answer in two short sentences."},
              {"role": "user", "content": "Why is the sky blue?"}],
 "stream": true, "max_completion_tokens": 96, "seed": 7, "n": 1, "top_p": 1,
 "chat_template_kwargs": {"enable_thinking": false}}
```

```bash
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages request.json > answer.txt
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages - < request.json 2> run.log
```

A run prints one line for the body, which answers every field of it:

```text
[00] --messages -: a chat request body. Read: messages (2), chat_template_kwargs (enable_thinking), max_completion_tokens 96. model ".../Qwen3.8-27B-NVFP4": names the checkpoint directory. Not used: stream true (the text goes where the command line says, as it is generated unless --no-stream); seed 7 (token choice is greedy, nothing is drawn). At the value that changes nothing: n 1, top_p 1.
```

Every field of a body falls into one of these classes (`serving_options.py`, beside the program, holds them as data):

| class | fields | what the sample does |
|---|---|---|
| read | `messages`, `tools`, `chat_template_kwargs`, `max_tokens`, `max_completion_tokens` | the messages, tool schemas and template options go to the checkpoint's chat template; the limit is the request's own limit of new tokens. Two limits that differ are an `ERROR` |
| stated | `model` | its last part is printed and compared with the name of the checkpoint directory; what stands in front of it -- an organisation, or the path of a directory -- is not printed (`".../Qwen3.8-27B-NVFP4"`). Another name is not an error: the run decodes the directory it was given, and says so |
| not used | `seed`, `stream`, `stream_options`, `user`, `metadata`, `store`, `service_tier`, `parallel_tool_calls` | named with the reason: nothing is drawn under greedy decoding, the text goes where the command line says, one process has no account, no queue and nothing to store, and tool calls in the output are not parsed. The value is printed for `seed` and `stream` only: what somebody wrote into the other fields is not printed back |
| accepted at the value that changes nothing | the table below | accepted at that value and at `null`; at any other value the run ends in one `ERROR` line before anything is loaded, which names the field, its value, the reason and what is accepted |
| not known to this sample | any other field | printed by its name and ignored: the sample cannot say whether such a field would change the output. A name that is not a plain word is printed as a JSON string |

The fields that would change the output, and the values they are accepted at:

| field | accepted | another value is refused because |
|---|---|---|
| `temperature` | `0`, `null` | token choice is greedy: the token of the largest logit at every step |
| `top_p` | `1`, `null` | it shapes the distribution a token is drawn from, and nothing is drawn here: token choice is greedy |
| `top_k` | `0`, `-1`, `null` | it shapes the distribution a token is drawn from, and nothing is drawn here: token choice is greedy |
| `min_p` | `0`, `null` | it shapes the distribution a token is drawn from, and nothing is drawn here: token choice is greedy |
| `n` | `1`, `null` | a request gets one text; --sequences N decodes the same prompt in N sequences |
| `best_of` | `1`, `null` | a request gets one text: nothing more is generated to choose among |
| `use_beam_search` | `false`, `null` | there is no beam search: one sequence per prompt, greedy |
| `length_penalty` | `1`, `null` | there is no beam search: one sequence per prompt, greedy |
| `frequency_penalty` | `0`, `null` | no penalty is applied to the logits |
| `presence_penalty` | `0`, `null` | no penalty is applied to the logits |
| `repetition_penalty` | `1`, `null` | no penalty is applied to the logits |
| `logit_bias` | `{}`, `null` | no bias is applied to the logits |
| `logits_processors` | `[]`, `null` | nothing processes the logits: the token of the largest one is taken, over the whole vocabulary |
| `bad_words` | `[]`, `null` | nothing processes the logits: the token of the largest one is taken, over the whole vocabulary |
| `allowed_token_ids` | `null` | nothing processes the logits: the token of the largest one is taken, over the whole vocabulary |
| `watermarking` | `false`, `null` | nothing processes the logits: the token of the largest one is taken, over the whole vocabulary |
| `stop` | `[]`, `null` | stop strings are not served: a sequence ends at an end token of the checkpoint or at its limit of new tokens |
| `include_stop_str_in_output` | `false`, `null` | stop strings are not served: a sequence ends at an end token of the checkpoint or at its limit of new tokens |
| `stop_token_ids` | `[]`, `null` | a sequence ends at the end tokens of the checkpoint and at no other |
| `ignore_eos` | `false`, `null` | an end token ends a sequence, and nothing is decoded past one |
| `min_tokens` | `0`, `null` | an end token ends a sequence whenever it comes; --force-tokens N decodes exactly N tokens, none of them an end token, instead |
| `repetition_detection` | `null` | a sequence ends at an end token of the checkpoint or at its limit of new tokens, whatever it repeats |
| `thinking_token_budget` | `null` | reasoning a model writes before its answer is part of the text, and no budget is put on it |
| `include_reasoning` | `true`, `null` | reasoning a model writes before its answer is part of the text: the output is not parsed |
| `logprobs` | `false`, `null` | a run writes text and, with --dump-tokens, token ids; no log-probabilities |
| `top_logprobs` | `0`, `null` | a run writes text and, with --dump-tokens, token ids; no log-probabilities |
| `prompt_logprobs` | `null` | a run writes text and, with --dump-tokens, token ids; no log-probabilities |
| `logprob_token_ids` | `null` | a run writes text and, with --dump-tokens, token ids; no log-probabilities |
| `echo` | `false`, `null` | the prompt is not written back with the text |
| `skip_special_tokens` | `true`, `null` | special tokens are left out of the text |
| `spaces_between_special_tokens` | `true`, `null` | special tokens are left out of the text |
| `response_format` | `{"type": "text"}`, `null` | constrained output is not served: the text is what the greedy tokens decode to |
| `structured_outputs` | `null` | constrained output is not served: the text is what the greedy tokens decode to |
| `structural_tag` | `null` | constrained output is not served: the text is what the greedy tokens decode to |
| `guided_json` | `null` | constrained output is not served: the text is what the greedy tokens decode to |
| `guided_regex` | `null` | constrained output is not served: the text is what the greedy tokens decode to |
| `guided_choice` | `null` | constrained output is not served: the text is what the greedy tokens decode to |
| `guided_grammar` | `null` | constrained output is not served: the text is what the greedy tokens decode to |
| `tool_choice` | `"auto"`, `null` | tool schemas are rendered into the prompt by the checkpoint's chat template; the output is neither constrained nor parsed |
| `function_call` | `null` | it is the older name of tool_choice, and the output is neither constrained nor parsed |
| `functions` | `null` | it is the older name of tools, the field tool schemas are read from |
| `add_generation_prompt` | `true`, `null` | the prompt ends where the checkpoint's chat template opens the reply |
| `continue_final_message` | `false`, `null` | the prompt ends where the checkpoint's chat template opens the reply |
| `add_special_tokens` | `false`, `null` | the prompt is what the checkpoint's chat template renders, encoded as it is: no special token is added |
| `chat_template` | `null` | the messages are rendered by the checkpoint's own chat template |
| `documents` | `[]`, `null` | the checkpoint's chat template is given messages and tool schemas, nothing else |
| `truncate_prompt_tokens` | `null` | a prompt is encoded whole |
| `reasoning_effort` | `null` | an option of the checkpoint's chat template goes into chat_template_kwargs |
| `extra_body` | `{}`, `null` | it is how a client library is handed the fields it adds to a request, not a field of the body it sends: its fields go to the top level of the body |

The table holds the fields of the public chat request and of the sampling parameters commonly sent with it that ask
for something this sample leaves out: sampling, stop strings, constrained output, a processor of the logits, parsing of
the output, another prompt than the checkpoint's chat template renders. A field under a name the table does not hold
is in the last class above: printed and ignored. `extra_body` is in the table because a request file written from
client code can carry it: a client library merges what it is handed under that name into the top level of the body
it sends, so a body that still holds the name would be decoded without the fields inside it.

So a body that asks for sampling ends like this, before the plan:

```text
[00] ERROR --messages request.json: "temperature": 0.6 would change the output and is not served: token choice is greedy: the token of the largest logit at every step. Accepted: 0, null, or the field left out
```

Which limit of new tokens applies to a request: `--force-tokens N` where it is given; else the limit the request body
names; else `--max-tokens N`; else 256. Each request of a run has its own. A limit that was given and does not apply is
said in a line (`its own "max_tokens": 64 applies, not --max-tokens 32: the flag is the limit of a request that names
none`).

Two lines of a run with a checkpoint say what a request meets here. Both are printed before
anything is loaded:

```text
[00] greedy decoding: the token of the largest logit at every step; the checkpoint's own generation settings (do_sample true, temperature 1.0, top_k 20, top_p 0.95 in generation_config.json) are not applied
[00] first token: a prompt goes through the decode step, one step per prompt token (--prompt-route decode-step, the default: no prefill kernel on this route): 58 decode steps before the first new token of the default prompt, as long as 58 new tokens take. No text is written until then; the first token line of the report has the time
```

With `--prompt-route prompt-pass` the second line names the parts of every prompt -- per sequence count, where the counts
of a run feed other parts -- and what serves the blocks of a pass, read from the plan of the pass ("The prompt pass"
below). This is the line of a pass on reference chains alone; where a kernel row serves a block of the pass it names,
block by block, what a kernel serves and what a reference chain (`of a pass a kernel serves ...; a reference chain
serves ...`):

```text
[00] first token: a prompt goes through prompt passes (--prompt-route prompt-pass), a part of two tokens or more as one pass: 58 tokens of the default prompt as 58 tokens; every block of a pass is a reference chain: no prefill kernel. No text is written until then; the first token line of the report has the time
```

Where a kernel row serves a block of a pass -- a linear-attention layer in the stack `fe-cublas` on
compute capability 10.0, at one and at four sequences -- the same words name it instead: `of a pass a kernel serves
linear_attention.prompt; a reference chain serves add_norm_quantize, projection.fp8.in, ...`.

The first states the decoding rule beside what the checkpoint's `generation_config.json` names, so a run
never differs from those settings silently. The second states what a prompt costs here: no stack of
this sample prefills a prompt with a kernel of its own, so a prompt of N tokens is N decode steps and takes as long as
N new tokens before the first new token appears. It gives a count and no time, because before the load a run has no
time of its own to give; the `first token` line of the report has the measured one. In the runs of 2026-11-17 on
compute capability 10.0, a prompt of 29 tokens took 4.3 s before the first new token on the stack `fe-cublas` (0.15 s
per step) and the 58 tokens of the default prompt took 7.8 s on the cuDNN Frontend rows of the stack `native`, the rows
`fe-entries` selects today without the attention preparation's row (0.13 s per step): orientation values of single runs
on a shared GPU, as every timing
on this page.

What is not here, and is not planned for a sample: a network interface of any kind; a request queue, or admission of
work while a step runs; different prompts in one step; sampling; stop strings, constrained output, logit processors;
parsing of tool calls in the output (tool schemas are rendered into the prompt, the output is text); a download from a
hub; an automatic choice of the stack.

## What the default run is

A run that names no stack is a run of the stack `native` ("The stack `native`: every block on a kernel" below): every
block of a decode step on a kernel entry of cuDNN Frontend or on a call of FlashInfer, on the stored weights, and the
step recorded once as a launch sequence and replayed for every token ("The recorded step" below). That holds with a
checkpoint and without one. A package the stack calls that is not installed stops the run before anything is loaded:
one `[00] ERROR` line that names the package and the command that installs it, exit code 1. No other stack takes its
place: the stacks `fe-entries`, `fe-cublas` and `reference` are for functional validation and run only where `--stack`
names one.

The reduced model keeps every layer width and reduces what the run prints as reductions: 2 of 64 layers (one linear-attention
and one attention layer), a vocabulary of 15,520 ids, seeded weights and a synthetic byte-level tokenizer. The weights are drawn
on the CPU generator and stored in the model's three formats, so the 8-bit and 4-bit paths are exercised. Two properties of
the seeded weights are choices, not accidents: the projections that write back into the residual stream are drawn at a quarter
of the unit scale, and the output head is a seeded permutation of the embedding table. The second makes the greedy token
decidable by a wide margin, and it means the produced ids are a walk through that permutation: with seeded weights the layers
move the logits, not the choice. The layers are verified block by block.

The stack `fe-cublas` is a functional-validation stack, not a fast path, taken by `--stack fe-cublas` alone. The
linear-attention step runs on cuDNN Frontend's fused kernel;
every multiply runs on cuBLAS over a bf16 copy of the quantised weights, which moves 2 bytes per weight element where the
stored formats hold 1 or 0.56; the rest runs in PyTorch; and every launch is issued from Python, one block after the other.
It exists to prove the loader, the loop, the state handling and the tie-out, and it is the correctness oracle of the
stack `native`. So is `fe-entries`, the cuDNN Frontend rows of `native` with every other block on a fallback row, and
`reference`, every block in PyTorch. A run of one of them says so in one line behind its load (`launched from Python:
fe-cublas is a functional-validation stack, taken by --stack alone ...`). Their timings are for orientation only.

### The recorded step

On the stack `native` the plain decode records its step once and replays it. The load ends in a stage of its own,
`capture`: one pass of the step's Python on PyTorch's capture stream, in which every launch of the step is recorded and
none runs -- every block's launch, the token choice, a copy of the chosen ids into the buffer the lookup reads, and
the adds that move the position rows on. From then on a token is one launch of that sequence and one host read of
4 bytes per sequence: no Python runs between two blocks. `--no-capture` launches every block from Python instead:
the same kernels, the same tokens.

One launch of the recording is not a launch of the step. `cudnn.GdnDecodeFused` keeps its reader tickets per recording
and zeroes them inside it, on first use: one fill of PyTorch's in front of the fused step's first launch, shared by
every linear-attention layer of the step. So the recorded step holds one launch that the same step launched from
Python does not have. The adapter states that launch from the entry it built (the kernel's name, the count, what is
initialised), the `step recorded` line counts it by name beside the token choice, never inside it, and the kernel
check holds it at its place (below). A launch in a recording that no row states is not taken in: it fails the check.

What a recorded launch keeps is the address of every operand, so nothing a step reads may be selected by a host
integer. The token a step is fed and the rows of the position it stands at -- the position rows and slots the
attention preparation reads, the lengths the attention core reads -- stand at fixed addresses, set from the state's
tables and moved on in place by the step's own last launches. Four things a step launched from Python has for free
are code in front of every replay: the capacity test (a replay past the capacity is refused and launches nothing),
the ids the loop hands over (copied into the buffer the lookup reads, unless the loop hands over that buffer
itself), the position rows (one host integer says where they stand, and they are set again where it is not the
state's position), and the state (a sequence replays on the state it was recorded on, and a fresh state gets a
sequence of its own at its first replay).

The tensor a replayed step returns is that buffer: the step's own last copy has written the chosen ids into it, the
loop reads them from it, and handed back it is what the next step's lookup reads, as it then is. So a step is fed
the ids it is handed whatever they are: ids changed in place in the returned tensor are fed without a copy and
without a test that could miss the change, and any other tensor is copied in. The next step writes the buffer
again, so a caller that keeps the ids of a step past the next one copies them. What the state and the record keep
of a step are the ids as the token choice left them, in a tensor of the sequence's own.

Whether a step can be recorded is the plan's data, decided before anything is loaded: every block of the plan says
whether a recorded sequence can hold its calls -- an adapter to an entry or to a library call, the lookup and the
token choice can; a reference chain and a multiply over a copy cannot, because they form a table or a scalar on the
host per call or shape their launches by the position. Two kinds of step are recorded: the plain decode step -- one
token per sequence, no draft tokens --, which this section describes, and the verify step of a run with draft tokens
with the decode step of its prompt ("The recorded verify step", below); the passes of a drafter are not. A run prints
exactly one line behind each load: `step recorded: ...`, with what the recorded sequence holds, or `launched from
Python: ...` with the reason -- a functional-validation stack, `--no-capture`, a block of the plan on a fallback row,
a verify step whose kept count is its caller's, or a recording this installation declined (the session is then left
as it was, PyTorch's current stream put back, and the run goes on from Python). The count of the first line is the CUDA runtime's where the installation states what the sequence
holds, and is then held against the plan kernel by kernel; elsewhere it is the plan's count, and worded so.

A replayed step is held to the same step launched from Python. The record of a run holds the ids the loop handed to
every step, and the checks launch those steps again from Python from a fresh state, each step behind the prompt on
the ids the step in front of it chose, as the loop feeds it: the ids fed, the ids chosen and the logits, byte for byte
(`recorded step`; with a checkpoint from position 0 through the first eight steps that feed on their own token and
across the first page boundary of the attention cache; the seeded run, every step). Behind the request the run reads
the step's own tail, which no recomputation sees: the ids buffer holds the last chosen ids and the position rows
stand where the request left the state. Under the kernel check a line holds two replayed steps of the traced pass to
the same steps launched from Python: the same kernels and copies, in their order and launch shapes, the stated fill
directly in front of the fused step's first launch and nowhere else (held by its name, its count and its place; its
launch shape is PyTorch's own and is not compared), and behind them the copy of the chosen ids and
the position updates. A recorded step that does not compute what the steps launched
from Python compute is a failed check and a failed run, never a fall-back. The report prints the GPU-busy time of
both forms under the profiler, each with its launches, and states nothing about what bounds a step.

What a recorded sequence keeps: the tensors of the recorded pass stay in a pool of the sequence's own for as long as
it lives, in whole blocks of PyTorch's allocator. The memory sentence counts it (`QwenDense.recorded_step_bytes`: one
block of 2 MiB, and for the logits of a step a block of 20 MiB from 1 MiB on): 2 MiB at 1 sequence of the published
model and 22 MiB at 4 and at 8, 2 MiB at 1, 4 and 8 sequences of the two-layer model -- what PyTorch's reservation
grew by in runs at each of those counts on compute capability 10.0 (2026-11-24). It is an allowance from those runs:
at more sequences the activations of a step are not counted, and a run prints what its recordings took beside what
its plan counted (`recorded step, memory in a pool of its own`). For the two recordings of a run with draft tokens
the sentence counts this arithmetic twice -- at the rows of the verify step, sequences x tokens, and at the
sequences of the prompt's step: 22 MiB + 2 MiB at one sequence and six tokens of the published model and
2 MiB + 2 MiB for the two-layer model, which is what the two recordings of such a run took on compute capability
10.0 (2026-12-16). Where the drafter's passes are recorded too, the sentence counts their two sequences
(`QwenDenseDrafter.recorded_passes_bytes`: one block of 2 MiB, two where the first pass of the sequence runs at five
rows or more): 2 MiB for the passes of a first step, and for the passes of a step behind a verify step 2 MiB at 1
to 3 draft tokens and 4 MiB at 4 and 5 -- what those recordings took at one sequence on compute capability 10.0
(2026-12-17) and, at 1, 3 and 5 draft tokens, on compute capability 10.3 and 10.7 (2026-12-18). The run prints what
each recording took beside the count (`recorded steps, memory in pools of their own`).

No CI lane of this repository runs a recorded step: the stack calls a library that the runners do not have. The cells
of the GPU test that hold it run where the library is installed.

### The recorded verify step

A run with draft tokens on the stack `native` records launch sequences on the state of its session with the
drafter, behind the warm-up: the verify step, replayed once per step of speculative decoding, and the decode step of
its prompt on token 0 of that state, replayed once per prompt token. On a GPU class the drafter's four row-scaled
kernel rows name (the list in "The checkpoint's drafter"), where every block of a draft pass is on a kernel row or
is PyTorch's own, the `k` passes of the drafter of a step are recorded too, as two sequences: those of a step behind
a verify step and those of the first step behind a prompt, each replayed in front of the verify step. A step is
then two replays and one host read, and no block call of it is launched from Python; the one pass of 15 block calls
in front of every prompt token but the first stays launched from Python.
Where blocks of the drafter run on reference chains the passes are NOT recorded: they are launched from Python,
block call by block call, in front of every replay -- `k` passes of 18 block calls. The run says all of it in the
one line behind its load (`verify step recorded: ...; prompt step recorded: ...; drafter's passes recorded ...`, or
`...; launched from Python: the drafter's passes -- ...; the drafter's passes are not recorded: ...`), the `steps`
line of its report names the replays and the block calls launched from Python beside them, and no rate is printed.
`--no-capture` launches every block of every step from Python: the same kernels and the same tokens.

A step launched from Python selects three things by a host integer: the row of the kept-count table the fused
linear-attention step reads, the rows of the position tables, and the greedy token the next window starts with. A
recorded launch keeps addresses, so the recorded verify step reads each of them at a fixed address and writes it
itself, behind its token choice, in this order:

1. the pair the host reads -- the window as the lookup read it and the greedy id after each of its tokens -- by two
   copies, in front of everything that writes the window;
2. the kept count by the greedy rule, formed from the window and the chosen ids on the device
   (`sampling.kept_on_device`: the count `sampling.accepted` returns from the host read);
3. the kept-count row the next step's fused step reads (`TokenSlots.kept1`), the row of the kept token among the step's
   rows (`DecodeState.kept_index`), and the window's token 0: the greedy id of that row;
4. the position rows of the verify step, moved on by the kept tokens, the first included (`Cursor.advance(by=)`).

The host still makes ONE read per step: the pair (`Session.read` of the tensor `Session.speculate` returned), on which
it forms the same count and says it (`Session.accept`). Behind a replay that is the host's record of what the device
did: a count that is not the rule's on the pair the session read, or a pair the session was not handed to read, is a
`ValueError`. The drafted tokens -- the drafter's proposals, or the forced ones -- are copied into the window behind
its token 0 in front of every replay.

What a step launched from Python has for free is code in front of every replay: the capacity test, the state the
sequence was recorded on, and ONE writer outside a recording (`Session._hand_over`) that holds each of those buffers
to the host's account of the run and writes it where the two differ -- behind the prompt, behind steps launched from
Python (a tap of the checks, a traced step), behind a reset in place, behind a restored snapshot. It never writes
what the last replay's own launches left right, and its writes are counted (`Session.handed`): a writer that wrote in
front of every replay would repair a wrong tail step by step and hide it. A step launched from Python reads none of
these buffers and runs none of these launches: it is the reference of every check.

A replayed verify step is held to the same step launched from Python as the decode step is: the record of the run
holds the window as it was fed (copied in front of the replay), the chosen ids and the logits the replay left, and
the drafter's proposals, and the checks launch every recorded step again from Python and hold all of it byte for
byte. Three lines hold what that recomputation cannot see (`recorded step`, under the comparison with decode steps):
the pair as the host read it against the record; the step's own last launches, read behind the request against
arithmetic from host integers; and what the writer outside the recordings wrote -- in front of the first step, and
nothing behind it. Each recorded sequence is held against its plan as the decode step's is: the plan's launches
kernel by kernel, the fill of the fused step's reader tickets (sized by the sequences of the step, stated by the
adapter), and PyTorch's own launches counted together: the lookup, the stated copies and updates behind the token
choice, and at least one launch left for the token choice, whose launches no row states. Where the step is recorded
a sequence is refused that does not hold a kernel the plan names as often as the plan launches it, whose fill of the
reader tickets is not the stated one, or that leaves no launch for the token choice. One launch too few or too many
of PyTorch's own is not refused there: it counts as a smaller or a larger token choice, and the GPU test holds the
token choice of both recorded sequences to its two launches.

What is not recorded, and says so: more than 5 draft tokens (the recorded verify step serves 1 to 5); a session
that verifies its caller's drafted tokens without a drafter, and a verify step that is handed its count
(`Session.verify`): the count is its caller's; the functional-validation stacks; a GPU class on which a block of the
verify plan or of the prompt's plan is on a fallback row. The traced pass of a run with draft tokens launches its
steps from Python: the replays themselves are not traced.

## The stack `native`: every block on a kernel

`--stack native` is defined by its rows, not by what is installed: every block of the decode step runs on a kernel
that works on the stored weights. Seven are entries of cuDNN Frontend, four are calls of a library, FlashInfer, and
the token embedding lookup is PyTorch's gather. On compute capability 10.0 at 148 SMs, 10.3 at 152 SMs and 10.7 at 212 SMs, the classes that ran, a step of
the 64-layer model is 484 launches on these kernels and no block is on a fallback row: 338 launches of cuDNN
Frontend -- the norm entry's 129, the projection entry's 64, the fused gate / up entry's 64, the fused step's 48, the
gate entry's 16, the attention preparation entry's 16 and the row quantise entry's 1 --, 145 calls of FlashInfer --
the MLP's 64 down multiplies, the 64 out-projections, the multiply of the output head and the attention core's 16 --
and PyTorch's gather. On a 10.x class the row of the in-projection does not name -- one its form has not run
on -- that block stays on its fallback row. What this sample holds an entry to is its documented numerics contract (the band of its row)
and its launch facts.

The stack is built block by block. A block no kernel serves for a run -- on another GPU class, at another row count,
at other layer widths -- stays on a fallback row: the one it has in `fe-cublas`, or, for the attention core in
`fe-entries`, a row of these two stacks alone, the same reference chain with the reason that holds on a pool of
pages. Both tables of a run print such a row with its reason (`fallback: <reason>`).
Seven entries of cuDNN Frontend and four
calls of a library, FlashInfer, serve the stack:

| block | launches per step (64 layers) | what `native` launches | what the kernel check holds |
|---|---|---|---|
| token embedding lookup | 1 | PyTorch's gather | its name, its count and its place in the wiring order |
| residual add + RMSNorm + quantise | 129 | `cudnn.AddNormQuantDecode`, waiting for the launch before it and releasing the launch after it (`PDL True`, `PDL_RELEASE True`), in one of five forms by call site (the table below); compute capability 10.x | the entry's own symbol and launch shape, its count and its place in the wiring order |
| 8-bit in-projection | 64 | `cudnn.Fp8ProjectionDecode` on the stored 8-bit weight, the kernel stated whole: one K slice per weight tile of 128 rows, a ring of 8 stages, the weight stream ahead of the wait, 32 tensor-memory columns released late, waiting for the launch before it and releasing the launch after it (`SPLIT_K 1`, `MMA_M 128`, `STAGES 8`, `TMEM_COLS 32`, `PREWAIT_WEIGHTS True`, `HOLD_TMEM True`, `PDL True`, `PDL_RELEASE True`), at one of two weight shapes by call site (the table below); compute capability 10.0, 10.3 and 10.7, 1 to 32 rows | the entry's own symbol and launch shape, its count and its place in the wiring order |
| linear-attention step | 48 | `cudnn.GdnDecodeFused` launched as a dependent of the launch before it and releasing the launch after it at entry (`PDL True`, `PDL_RELEASE True`) | the entry's own symbol and launch shape, its count and its place in the wiring order |
| MLP gate / up + SiLU x up + quantise | 64 | `cudnn.SwigluFp4Decode` on the stored 4-bit weight in the entry's own row order, the kernel stated whole: the token tile of the row count (8 tokens up to 8 rows), two weight stages issued ahead of the wait, the weight stream on the evict-first L2 policy, a persistent grid of at most 148 thread blocks, waiting for the launch before it (`TOKEN_TILE 8`, `PREWAIT_STAGES 2`, `L2_EVICT_FIRST True`, `MAX_CLUSTERS 148`, `PDL True`); compute capability 10.x, 1 to 64 rows | the entry's own symbol and launch shape, its count and its place in the wiring order |
| gate + quantise | 16 | `cudnn.AttentionGateQuantDecode` with 256 threads per thread block, releasing the launch after it at entry (`THREADS 256`, `PDL_RELEASE True`); compute capability 10.x | the entry's own symbol and launch shape, its count and its place in the wiring order |
| 8-bit out-projection | 64 | `flashinfer.gemm.bmm_fp8` on the stored 8-bit weight (`BACKEND auto`): the library chooses the kernel among its own; needs FlashInfer ("The rows a library serves" below); compute capability 10.x | its name, its count and its place in the wiring order; the kernel the library launched is printed, never gated |
| MLP down | 64 | `flashinfer.gemm.mm_fp4` on the stored 4-bit weight, with the library's CuTe DSL backend and outside any tuning context (`BACKEND cute-dsl`, `TUNED False`): the library's own pick for the shape, its split-K kernel class for this weight; needs FlashInfer; compute capability 10.x | its name, its count and its place in the wiring order; the kernel the library launched is printed, never gated |
| the 4-bit quantise in front of the output head | 1 | `cudnn.RowQuantizeFp4Decode` on the final norm's rows, at the model's hidden width, waiting for the launch before it and releasing the launch after it directly behind its own wait (`WIDTH 5120`, `PDL True`, `PDL_RELEASE True`); compute capability 10.x, rows 1-1,024; run on compute capability 10.0 at 148 SMs and, inside this sample's runs of 2026-12-15, on 10.3 at 152 SMs and 10.7 at 212 SMs | the entry's own symbol and launch shape, its count and its place in the wiring order |
| output head | 1 | the same call of `flashinfer.gemm.mm_fp4` on the stored 4-bit weight, on the codes and the block scales the quantise in front of it wrote, handed over as they are: the library's persistent kernel class for this weight; needs FlashInfer; compute capability 10.x | its name, its count and its place in the wiring order; the kernel the library launched is printed, never gated |
| attention preparation | 16 | `cudnn.AttentionPrepareDecode` on the layer's cache as a pool of pages, the kernel stated whole: three position rows in the sections of the published rotary width, pages of 64 positions, 64-bit positions and slots, an ordinary launch (`POSITIONS 3d`, `SECTION (11, 11, 10)`, `PAGE_SIZE 64`, `POSITION_DTYPE int64`, `SLOT_DTYPE int64`, `PDL False`, `PDL_RELEASE False`); compute capability 10.x, 1 to 1,024 rows | the entry's own symbol and launch shape, its count and its place in the wiring order |
| attention core | 16 | `flashinfer.decode.trtllm_batch_decode_with_kv_cache` on the pool of pages the preparation wrote, through the page table and the lengths the state holds for the run's maximum length (`KV_LAYOUT HND`, with the library's own backend for these GPU classes): the library's paged decode attention, whose kernels are precompiled binaries; needs FlashInfer and its kernel-binary package ("The rows a library serves" below); compute capability 10.x, rows 1-1,024; run on compute capability 10.0 at 148 SMs and, inside this sample's runs of 2026-12-15, on 10.3 at 152 SMs and 10.7 at 212 SMs. Not within one bf16 unit of the reference chain: its band is the bound of a stated model ("The attention core on the library" below). `--provider attention.core=torch_ref.attention` names the key that both chain rows have and selects, on each stack, that stack's own chain row: the same chain and the same bytes, printed with the reason of the stack that runs (an override takes the row of the run's stack where that row names the same call, and the first declared row of its key elsewhere) | its name, its count and its place in the wiring order; the kernel the library launched is printed, never gated |

The norm block is called at five kinds of site in a step, and its kernel is called in another form at each: the
first call of a step starts the residual stream from its operand, every later call adds to it in place; and each call
writes what the block after it reads. The provider row names the form of every call site (`NORM_FORMS` in
`model_samples/qwen_dense/configs.py`), the model's wiring names the site of every call (`QwenDense.sites()`), and a
host test holds the two to each other. The in-projection is called in one
form at two weight shapes, and the same two places name the shape of each call (`PROJECTION_SITES`):

| block | call site | calls per step (64 layers) | form of the entry there |
|---|---|---|---|
| residual add + RMSNorm + quantise | `linear_attention.first` | 1 | [ADD False, STORE_RESIDUAL True, BF16_OUT True, QUANT e4m3_static] |
| residual add + RMSNorm + quantise | `full_attention.first` | 0 | [ADD False, STORE_RESIDUAL True, BF16_OUT False, QUANT e4m3_static] |
| residual add + RMSNorm + quantise | `linear_attention` | 47 | [ADD True, STORE_RESIDUAL False, BF16_OUT True, QUANT e4m3_static] |
| residual add + RMSNorm + quantise | `full_attention` | 16 | [ADD True, STORE_RESIDUAL False, BF16_OUT False, QUANT e4m3_static] |
| residual add + RMSNorm + quantise | `mlp` | 64 | [ADD True, STORE_RESIDUAL False, BF16_OUT False, QUANT nvfp4] |
| residual add + RMSNorm + quantise | `output_head` | 1 | [ADD True, STORE_RESIDUAL False, BF16_OUT True, QUANT None] |
| 8-bit in-projection (linear attention QKVZ / attention QKV) | `linear_attention.qkvz` | 48 | [OUT_FEATURES 16384, IN_FEATURES 5120] |
| 8-bit in-projection (linear attention QKVZ / attention QKV) | `full_attention.qkv` | 16 | [OUT_FEATURES 14336, IN_FEATURES 5120] |

A call site is named by what the normed rows feed: a layer's mixer (the layer's kind; `.first` for the first call of a
step, which has no residual stream yet), its MLP, the output head. A linear-attention step reads the normed bf16 rows
beside the 8-bit operand of its in-projection, an attention layer reads the 8-bit operand alone, an MLP reads 4-bit
codes, and the final norm writes bf16 rows only: the output head's operand is quantised by a launch of its
own. Each form is one compiled kernel of the entry and one entry instance of the adapter, which serves a call with the
instance of its site and decides nothing. The forms cannot be told apart by a launch record -- one kernel id, grid
(1, 1, 1), block (640, 1, 1) and 80 B of shared memory at 1 row in every form -- so the kernel check holds them where
they do show: the form of each site against the entry instance's own form, the instance that served each call of the
traced steps (the call log), and the kernel's symbol, which carries the form's text. A run prints which instance served
how many calls of a step: 1, 47, 16, 64 and 1 on the 64-layer model.

The sixth form of the table, `full_attention.first`, is the first call of a step whose first layer is an attention
layer. The published model starts with a linear-attention layer, so a step of it never calls that form (0 above): it is
the form of an attention layer's input norm with the residual mode of a first call. A reduced model that starts with an attention layer calls it -- `--layers 1`, 5, 9 and so on, because the
reduced model keeps the last layers of the published order -- and the run table below has that run.

The entry serves one hidden width, the published model's 5120, and the row says so (`widths` in `configs.py`). A
checkpoint of the family with another hidden width is not this row's: its norm block stays on the reference chain in
both stacks, on every GPU class.

The in-projection of a layer multiplies the 8-bit operand its input norm wrote by the layer's merged 8-bit weight:
`qkv` and `z` of a linear-attention layer (16384 x 5120), the query with its gate half, the key and the value
projection of an attention layer (14336 x 5120). `cudnn.Fp8ProjectionDecode` is one weight shape per entry instance, so
the row names the shape of each of its two call sites and the adapter holds one instance per shape; the kernel's form
is the same at both and is stated whole in the row, so the entry never runs on its own pick. Unlike the norm's forms
the two shapes do show in a launch record: one thread block per 128 weight rows, grid (128, 1, 1) and (112, 1, 1),
block (256, 1, 1), 139,520 B of shared memory at 1 row. What a record does not show -- the ring depth is in it only
through the shared memory, the tensor-memory columns and their release, the wait and the release not at all -- the
kernel check holds on the objects and in the kernel's symbol, which carries the rendering
(`..._n16384k5120s1r1_m128g8t8c32_w1h1p1q1_...`). A run prints which instance served how many calls of a step: 48 and
16 on the 64-layer model.

Two fields of that form are performance fields of the entry: the tensor-memory columns and their release
(`TMEM_COLS 32`, `HOLD_TMEM True`). The row states them like every other field, so the entry never picks them.

The kernel multiplies on the stored format, so the loader keeps the merged 8-bit codes of the in-projections for a plan
with this row (one byte per weight element: 4.8 GiB on the published model). It keeps the bf16 copy of a weight only
where a block of the run reads one: a run in which every sequence count is this row's holds no copy of the
in-projections (9.7 GiB on the published model), and a run with a sequence count on the fallback row, or with the row
selected away, holds both. The reference blocks of the checks read copies; for these weights the checks make theirs for
one call at a time ("What a run holds of a weight" below).
The scale the kernel reads is the fp32 product of the operand's static scale and the weight's scale, one element built
on the host once per layer. The row claims compute capability 10.0, 10.3 and 10.7 and 1 to 32 rows -- the classes its form
has run on, a limit that is kept as it is until the row is run on another class. On 10.0 it has run at 1, 4, 9, 16, 17
and 32 rows (the run table below); on 10.3 and 10.7 the entry ran in the row's form at every row count from 1 to 32 and both
weight shapes, and this sample at 1, 4, 9, 16, 17 and 32 sequences ("What ran on compute capability 10.3 and 10.7" below).
On every other class and from 33 rows the block stays on its multiply over a copy
(`fallback: bf16 copy of 8-bit weights`), as it does for a checkpoint of the family whose layer widths give other
weight shapes, and with a weight merged at one scale per row (`merge_rule="own_scale"` of a session) the plan declines
the row by name: the entry reads one scale per weight. The 8-bit out-projection is not this row's: in a plain step a
library multiply serves it. In a step of several tokens per sequence the out-projection of a
linear-attention layer is this entry's as well, on rows of its own (the section "The verify step").

**What ran on compute capability 10.3 and 10.7** (2026-12-15; a GB300 with 152 SMs and a VR200-class part with 212 SMs,
aarch64 hosts; cuDNN Frontend 1.36.0 from this checkout, PyTorch 2.14.0, CuTe DSL 4.8.0 compiling with CUDA 13.4 and,
on the stack `native`, FlashInfer 0.7.2.post1; correctness only, nothing timed). The same on each of the two. First the
entry alone, with a driver that is not part of this repository, in the form of this
row, at both weight shapes and every row count from 1 to 32: every launch inside the entry's bound against its fp64
reference, three launches of a call the same bytes, the bytes of the entry's own pick, and a row alone the bytes it
has in a batch; then the entry's own suites at the two weight shapes (274 cases), with a golden set recorded on that
part whose hashes are those of the set of compute capability 10.0. Then this sample, at 1 and 4 sequences: the
default run and `--stack fe-entries` end in `[00] PASS` with the in-projection on its entry -- inside its band, equal
between one sequence alone and the sequence among 4 (a gate on these classes), the kernel check on the entry's symbol and
launch shape at both call sites -- and on the stack `native` no block is on a fallback row, so the step is recorded
and replayed there as on 10.0. The default run ended in `[00] PASS` in the same way at 9 and 16 and at 17 and 32
sequences, the first and the last row count of the entry's 16-row and 32-row token tiles, and the verify cells of this
repository's tests at 12 and at 24 rows (two and four sequences of six tokens, on the stack `fe-entries`) passed. The
27B checkpoint ran on the stack `native` as well: the plan asked for about
28.2 GiB, the recorded step held 484 launches on exact rows, `[00] PASS`.

The MLP's first multiply is one call of `cudnn.SwigluFp4Decode`, one launch: the kernel
multiplies the 4-bit operand the MLP's norm wrote by the merged gate / up weight (34816 x 5120) on its stored 4-bit
codes, forms SiLU of the gate half times the up half and quantises the 17,408 values of a row to 4-bit codes with
their block scales, where the fallback row is a multiply over a copy followed by a reference chain. The row states the
kernel whole, so the entry never runs on its own pick. Its token tile follows the row count, which makes it four rows
of one key by row range (the sentence under the table of this stack names them); the other four fields are the same in
all four. A launch record shows the row: one launch per call, grid (1, 1, 148), block (192, 1, 1) and 231,424 B of
shared memory in the token tiles of 8, 16 and 32 rows, 230,400 B in the one of 64. The token tile shows in the
kernel's symbol (`..._h5120_i17408_t8_pw2_evf_c148_pdl_...`) and in the form, compared on the objects.

The kernel reads its weight in tiles of 128 rows -- 64 gate channels, then the up channels of the same 64 -- with the
block scales of those rows in the 128 x 4 layout, and a checkpoint stores the gate rows and the up rows as two tensors.
That layout is the provider's, not the loader's: the adapter says how the merged stored tensor is laid out
(`stored_layout`, which calls the entry's own helper `interleave_gate_up`: a permutation of bytes, nothing is
requantised), a session collects the layouts of its plans, and the load keeps the weight once, in that order, and no
bf16 copy of it: 6.0 GiB on the published model where the copies are 21.2 GiB. Two plans of one run that multiply on
one weight in two row orders -- the layouts of two providers, or a provider's layout in one plan and the checkpoint's
row order in another -- are a wrong table, an error with the plans of the run, before anything is built or read. The
reference blocks of the checks read copies in the checkpoint's row order, made for one call from the interleaved
bytes ("What a run holds of a weight" below).

The operand comes from the norm kernel as packed codes with their block scales in the 128 x 4 layout, and the entry
reads both as they are. The scalar it multiplies each sum by is the fp32 product of the operand's global scale and the
weight's, and the global scale it quantises with is the fp32 reciprocal of the scale its consumer reads the codes
with: one element each, built on the host once per value. A 4-bit operand that does not come from a kernel -- the norm row selected away with `--provider`, or one
row of a batch in a check -- has its block scales row by row, and the adapter brings them into the layout itself: a
launch of this block, never of its producer. The row claims compute capability 10.x, 1 to 64 rows and the published
widths; it has run at 1, 4, 8, 9, 16, 17, 32, 33 and 64 rows on compute capability 10.0 (the run table below). On
compute capability 12.x, and for a checkpoint of the family with another hidden or MLP width, the block stays on its
multiply over a copy (`fallback: bf16 copy of 4-bit weights`).

### The attention preparation: pages, slots and positions

The preparation of an attention layer is one call of `cudnn.AttentionPrepareDecode`, one launch.
Per row of a step the kernel normalises every query and key head row, rotates its rotary part by the row's position,
copies the gate rows beside the queries and writes the key and the value row into the layer's cache; the fallback row
is a chain of PyTorch operators, called once per token. The kernel writes a PAGED cache, and three words go with it.
A *page* is 64 positions of one sequence. The *pool* of a layer holds the pages of all sequences in one tensor, keys
in the first half of its last axis and values in the second; a sequence owns a run of pages for the whole run, because
the set of sequences is fixed. And a row is told where it goes by its *slot*, the flat index of its position's row in
the pool: sequence x pages of a sequence x 64 + position.

So a session whose plan has this row builds its attention cache as such a pool (`state.PagedKvCache`: the adapter says
which layout it needs), and with it the constant tables the kernel reads: the cos / sin row of every position, and for
the step that starts at a position the positions and the slots of its rows. The position of a step reaches the kernel
as a row of those tables, taken from the cache and from nowhere else. A text position is one number, so the three
position rows of the form hold the same value; and moving on by one position, or by the count a verify step kept,
launches and copies nothing. Every other stack, and a run this row does not serve, keeps the cache it had: two tensors
with one run of positions per sequence.

The adapter converts nothing: the entry reads four views of the in-projection's row (the queries with their gates, the
keys, the values), the layer's two norm weights, the table rows and the two halves of the pool, and writes the pool and
two output buffers of the call's own. Nothing is launched between the in-projection's kernel and this one. The
kernel check holds that on compute capability 10.0, 10.3 and 10.7, where the in-projection is an exact row (up to 32 rows) and both
are judged one by one. Where the in-projection is on its fallback row -- on a class its row does not name, and
past 32 rows -- its launches are attributed by family, and a PyTorch launch between the two would be counted among
them. The attention core behind it is the library's kernel in `native`, which reads the pool through the state's
page table and lengths ("The attention core on the library" below). In `fe-entries` it is still the reference chain: it
reads the pool through the cache's accessors -- the pages of a sequence as one run of positions, by views and host
integers alone -- as it reads the contiguous cache of the other stacks, and its launches are attributed to its
families.

The row states the kernel whole and claims compute capability 10.x and 1 to 1,024 rows -- a step of one token per
sequence or of several, one launch for all its rows -- at the published attention widths: 24 heads of width 256 on 4
key / value heads, a rotary width of 64 in the sections 11 + 11 + 10 (`widths` in `configs.py`; the sections are read
from a checkpoint's configuration). Past 1,024 rows, on compute capability 12.x and for a checkpoint of the family with another head width, rotary width or rotary section the block stays on the
reference chain, on a contiguous cache. The entry's own page lists compute capability 10.3 and 10.7
as not run on a device: on those classes a cell of this sample is its first run.

The kernel rounds at other points than the reference chain: its norm is fp32 arithmetic with an approximate root and
one rounding to bf16, and a rotated value is rounded once where the chain rounds it three times. Its band is therefore
the entry's own contract against a twin at the kernel's rounding points ("The checks of a run" below), and its bytes
are not the chain's: on the seeded model the ids hash is the stack `fe-cublas`'s, and a greedy run on a checkpoint follows
its first other token.

What ran with this row (2026-11-20; compute capability 10.0, 148 SMs; a shared GPU: correctness only; `fe-entries` in
PyTorch 2.13.0, `native` in PyTorch 2.14.0 with FlashInfer 0.7.2.post1). The default run of both kinds, plain and with
draft tokens, on the four stacks, beside the same runs of the tree before the row. On `fe-cublas` and `reference` every
line was the line it had
been but ONE, the environment line: its source hash now covers the entry's files, the contract of the paged pools and
the module a call of an entry runs in front of its launch, so that an edit of any of them shows in the line a run
prints. On `fe-entries` and `native` every ids
hash was the one it had been (`1509c0dd53ac`, and `11bfb9f9bcf5` with draft tokens), the logits were 1.00 bf16
unit from the reference's, inside the band of 4, and the kernel check passed, with 18 of the 20 block calls of a step on kernels on `native` and 13 of the 20 on `fe-entries`, and of a verify step 18 of the 20 and 14 of the 20. A traced step of the
two-layer model was 130 kernel launches on `fe-entries`, where it had been 179, and 69 on `native`, where it had been
118. The entry's line on `fe-entries` read 408,576 query and key elements at one sequence, none of them another byte
than the twin's, and 1,634,304 at four, 7 of them another byte and none outside its band. Verify sessions of 1 x 6, 16 x
2 and 4 x 8 rows, 80 plain steps at two sequences across the first page boundary, and seeded runs at 85 and at 1,024
sequences passed too: at 1,024 sequences one launch prepared the 1,024 rows of a step, 1,023 of 418,381,824 elements
were another byte than the twin's, none was outside its band, and one sequence alone wrote the bytes it wrote among the
1,024. The memory sentence of that day did not count what the checks of a run hold for every sequence: at 85 and at
1,024 sequences a run held more than the sentence named, and fit the GPU it ran on. The sentence counts that part since
2026-11-21 (the section "Support per GPU class" says what it counts and what it leaves out).

On the published checkpoint the performance mode passed on both stacks, its blocks judged at positions 0-15, 63, 64, 312
and 313 -- the two on either side of the first page boundary, on the pool -- and the kernel check of its traced steps
with 467 of the 484 block calls of a step on kernels on `native` and 338 of the 484 on `fe-entries`. Those two runs
were made before the mode observed its GPU. With the observation (2026-11-21, the same checkpoint, prompt and GPU
class, a shared GPU again) the mode passed on both stacks with the same judged positions and the same counts, and
its report carried the `GPU` lines; what a run observes of a shared GPU is no figure for this page. The greedy
text is not the text of the run before the row. On either stack the plain run of the default prompt takes another token
at its 12th new token, where the two highest logits are the same two tokens in the other order: on `fe-entries` they
were 2.0 apart before the row and are 0.25 apart with it, while the two row sets differ by 1.6 on average over the
twenty highest logits of that step and by 3.6 at most; on `native` 0.375 and 0.125, against 0.9 and 1.8. The reference
blocks, fed the same tokens, have them 0.625 apart. The speculative recipe of the section "Speculative decoding" ended
in `[02] PASS` at the end token, twice with the same figures on each stack: on `native` 230 new tokens in 70 steps (3.30
kept tokens a step; 12, 18, 12, 4, 13 and 11 steps kept one to six tokens), on `fe-entries` 254 in 76 (3.36; 16, 15, 13,
7, 8 and 17), where the runs before the row wrote 231 in 71 and 204 in 63. Its kernel check passed over 16 traced steps,
with 467 of the 484 block calls of the verify step on kernels on `native` and 386 of the 484 on `fe-entries`. In these
runs every block call of the drafter ran on its reference block: the drafter had no kernel row then (the note at the
head of the dated runs of the section "Speculative decoding").

Seven runs with one thing wrong each, every one in a fresh interpreter (`fe-entries`, one sequence). A row that names one
position row passed its checks, with 12 of the 20 block calls of a step on kernels. A row that names
pages of 16 positions ended in `[00] ERROR`: the entry declined the pool at its first use. A slot table one row late, a
position table one row late, a twin with its rotary halves exchanged and a write accessor of the cache that exchanges
two pages each ended in `[00] FAIL` on the entry's line. The READ accessor with two pages exchanged -- what the
attention core reads -- ended in `[00] PASS`: a run's own checks hold what the kernel wrote; none of them compares
what that chain reads with anything, and the layer moves the seeded logits by less than the band. The read accessor
is held by tests, not by a run: by the host case of a session on stand-ins, whose tokens differ, by the host case of
the paged cache against the plain one, and by the two cells of the GPU test that read the pool by index arithmetic
of their own. With the defect planted, the host case of the paged cache failed and so did the cell of the reference
chains, on compute capability 8.0; the cell of 80 steps reads the pool the same way and was not run with it. A check
on a device of what the attention core reads is the row of the core's own kernel in `native`: that kernel reads the
pool through the page table and the lengths, and every call is judged against the reference chain ("The attention
core on the library" below).

What a consumer needs beyond a kernel's bytes is launched by the consumer, never inside the producer's call. The MLP's
down multiply reads the codes of the gate / up kernel with their block scales in the layout the kernel writes
(128 x 4): the library's multiply reads that layout and is handed them as they are (on its fallback row, in
`fe-entries`, the multiply over a copy gathers them when it dequantises). And the final norm's form ends at the bf16
rows: the 4-bit operand of the output head is formed from them by a block of its own, `output_head.quantize`, with a launch of its own -- on `native` and
`fe-entries` by the row quantise entry, whose codes and block
scales the head's multiply is handed as they are; everywhere else by the reference's quantiser.

So a run with a checkpoint prints under its kernel table:

```text
per step: 484 launches on 12 exact rows, checked one by one in the wiring order; the launches of 0 fallback calls and of the host path are attributed by family
```

On `--stack fe-entries`, the cuDNN Frontend rows alone:

```text
per step: 339 launches on 8 exact rows, checked one by one in the wiring order; the launches of 145 fallback calls and of the host path are attributed by family
```

and its kernel table names the four blocks on fallback rows, each with its reason. The default run on the two-layer
model prints 20 launches on 12 exact rows, and `fe-entries` 14 on 8 with 6 fallback calls.

**What is checked**, in every run of this stack (its kernel check cannot be switched off), for every launch of the
traced steps: the provider row's form is the entry's own form, compared on the objects; a launch of an entry carries
the entry's own symbol and exactly the launch shape the entry states -- at 1 row on compute capability 10.0 with 148
SMs grid (96, 1, 1), block (256, 1, 1) and 42,112 B of shared memory for the fused step, grid (3, 1, 1), block
(256, 1, 1) and no shared memory for the gate, grid (1, 1, 1), block (640, 1, 1) and 80 B for the norm in every form,
grid (128, 1, 1) or (112, 1, 1) by the weight's shape, block (256, 1, 1) and 139,520 B for the in-projection, grid
(1, 1, 148), block (192, 1, 1) and 231,424 B for the fused gate / up step --; every exact kernel is there once per
call, in the wiring order; and a kernel of a library, which no entry states, is held by its name, its count and its
place, with the kernel the library launched printed on the line of its row. For the norm block and the in-projection
all of it holds per call site. A
difference fails the run with a sentence that names the block, and for a form the call and its site.

**What this stack is not, today.** Its step is recorded and replayed on compute capability 10.0, 10.3 and 10.7 alone, the classes on
which every block of it is a kernel: where a block is on a fallback row the step is launched from Python, and the run
says so. And where a neighbour is on a fallback row a kernel's launch knobs change nothing: the
fused step, the norm, the in-projection and the quantise of the head's operand wait for the launch before them and
release the launch after them, the
fused gate / up step waits for the launch before it, the
gate releases the launch after it, but around a kernel that sits between fallback rows the launches are
PyTorch's and cuBLAS's, which neither release early nor start early, so there both knobs are exercised and change
nothing. Kernels of the stack meet at the gather and the first norm of a step and, on compute capability 10.0, 10.3 and 10.7, in the chain
of a layer's input: the norm releases at its own wait, the in-projection behind it starts on that release, streams
its weight and waits for the norm before it reads the 8-bit operand; in a linear-attention layer the fused step
starts on the in-projection's release and waits before it reads the projection's rows. They meet in every MLP as
well, on each 10.x class: the MLP's norm releases at its own wait, the gate / up kernel behind it starts on that
release, issues two stages of its weight and waits for the norm before it reads the 4-bit operand, its block scales
and the two scalars. The kernel signals the launch after it before its last output tile is written (it has no knob
for that). In `fe-entries` the down multiply behind it is a fallback row, launched without the attribute, and starts
when the kernel has completed; in `native` it is the library's kernel, which the library launches with programmatic
dependent launch at its own default and which waits for the launch before it at its start. The library launches its
8-bit multiply the same way: in `native` it starts on the release of the fused step or of the gate, and waits. And it
launches its attention the same way behind the attention preparation's kernel, an ordinary launch that releases nothing
early: the kernel waits before it reads the queries and the pool; that it waits in front of its read of the page table
and the lengths is not established, so those two are constants of the state that no launch writes. Kernels of the stack
meet at the end of a step too, on each 10.x class: the final norm releases at its own wait, the quantise of the head's
operand behind it starts on that release, loads its one scale -- a constant the adapter formed on the host -- and
waits for the norm before it reads the rows; it releases the launch after it directly behind its own wait. In
`fe-entries` the head behind it is a fallback row and starts when the kernel has completed; in `native` it is the
library's multiply, which on compute capability 10.0 starts on that release and waits before it loads the codes and
the block scales. Each
row of `configs.py` says what the launch before it must not write and what the launch after it must wait for. With `--provider
linear_attention.step=fe.gdn_decode_fused` the stack runs the fused step in its `fe-cublas` form instead (no wait, no
release); both kernel tables then print the row in that form.

`--stack fe-entries` is every cuDNN Frontend row of `native` with each block that a library serves there on its
fallback row. It needs no package beyond cuDNN Frontend and PyTorch, and it is the stack the GPU test
of this area runs, so the rows of the entries stay verified wherever that test runs. The two stacks differ in four
rows: the MLP's down multiply, the output head, the 8-bit out-projection and the attention core, which `native` hands
to FlashInfer; `fe-entries` keeps the three multiplies on the multiplies over a copy of `fe-cublas` and the attention
core on its reference chain.

### The rows a library serves

Three blocks of the stack are multiplies of a library on the stored weights, and `native` has a row for each on compute capability 10.x: `flashinfer.mm_fp4` for the MLP's down multiply, `flashinfer.mm_fp4_head`
for the output head (the same call on the vocabulary's weight), and `flashinfer.bmm_fp8` for the out-projection (in a verify step behind the projection entry's
rows, which keep the linear-attention layers' call). A fourth is the attention core, `flashinfer.decode_attention`: the
library's paged decode attention over the pool of pages the attention preparation writes ("The attention core on the
library" below). FlashInfer is a package of this stack alone: the sample's own stack calls it, the `nvidia-cudnn-frontend` package does not depend on it. It is
imported inside the adapters of the rows that call it, on a device; no other stack and no plan on stated device facts
imports it. Such a plan is made through the helper layer (`model_samples.blocks.plan` with a `DeviceFacts` of your
own; the program has no flag for it) and shows these rows without the package -- as `unverified in CI`, because no
requirement file of this repository's tests names the package. Install it with

```bash
pip install -c samples/models/constraints-native.txt -r samples/models/requirements-flashinfer.txt
# the library's kernel-binary package, at the library's own version: published on the library's release index, not on PyPI
pip install --no-deps --index-url https://flashinfer.ai/whl -c samples/models/constraints-native.txt -r samples/models/requirements-flashinfer-cubin.txt
```

The second line installs the kernels of the attention core: precompiled binaries, which a run reads and never fetches
("What the first run does"). Each requirement file is a lower bound; the constraints file pins the versions the stack
was last run and checked with -- PyTorch 2.14.0, CuTe DSL 4.8.0, FlashInfer 0.7.2.post1 and apache-tvm-ffi 0.1.11 -- and
the kernel-binary package `flashinfer-cubin` 0.7.2.post1, which the library reads at its own version alone. So in an
environment that has another PyTorch the line replaces it, and its cuDNN with it: an environment of its own is the safe
place for `native`. FlashInfer requires `nvidia-cudnn-frontend` itself; run `pip install -e .` again if pip lists
that package among what it installed. The adapters hold the version of FlashInfer alone, to a validated one
(`VALIDATED` in
`model_samples/providers/flashinfer_calls.py`). Without either package a run on compute capability 10.x stops before
anything is loaded: `[00] ERROR the stack native cannot run:` and one sentence that names the package that is
missing, its command above and `--stack fe-entries`, the functional-validation stack that runs the cuDNN Frontend rows
without them; exit code 1, and no other stack takes the place of the sample's own. With the packages installed and
with another version of one it ends in `[00] SKIP` before anything is loaded, exit code 0, by a sentence that names the
version. On compute capability 12.x no row of the library serves, and the stack runs without the package.

The 4-bit multiply is held exactly. The library picks the kernel of a call itself, by the shape and the GPU -- one of
two kernel classes, in a grid of its own choice -- and that pick is a function of the call as long as nothing has
tuned the operation in the process. The library names a kernel module by a GPU class: those two classes are of the
module of compute capability 10.0, which every 10.x class launches from, and on another class a call can launch a
kernel of that class's own module instead (on 10.7 from 33 rows). The kernel check reads a kernel's name on the class
the plan states: the module of that class is the multiply's beside the first one's, the module of any other class is a
kernel no block launches, and the run fails by its name. So the row says `TUNED False`, the kernel check holds that form on every call, and the line of the row names the
kernel the library launched -- its class and with it the shape the library picked: printed, never gated. The same call inside a
tuning context of the library (`flashinfer.autotune`), or after one has tuned the operation in the process, is not the
row's form: the call log reads `TUNED True`, and the kernel check fails with the form it found beside the form the row
names. `TUNED` is a statement about this process: the library's tuner is tuning, or has tuned the operation here. A
tuning store that a caller attached to the library is not seen by it (the sample attaches none); a tactic replayed from one shows in the kernel the run names on the row's line, and is not gated. The 8-bit
multiply is the other case, by design: which kernel serves `bmm_fp8` is the library's choice among its
own -- its tuner's where one has run, else its first candidate -- so the kernel check holds the launch as one of the kernels the call can launch, prints the kernel that was launched on the row's line, and never fails on which it is. A member is a cuBLASLt kernel of 8-bit operands or the library's own CUTLASS multiply of 8-bit operands; a long
kernel name is printed with its length and a digest, so that two such names are told apart. In every run of this page the library launched its own CUTLASS multiply there.

### The attention core on the library

In `native` on compute capability 10.x the attention core is one call of the library per attention layer and step,
`flashinfer.decode.trtllm_batch_decode_with_kv_cache`, the library's paged decode attention, with the library's own
backend for these GPU classes and `kv_layout="HND"`: one launch for all rows of the step. The adapter converts nothing and launches nothing. It hands the library the query rows as
the attention preparation wrote them, the two halves of the pool of pages, the rows of the state's page table and the
lengths of the step (`state.PagedKvCache.attended`), the run's maximum length, the chain's scale `256 ** -0.5` as a
number of the host, a workspace, a zero counter buffer of the library's own size and an output buffer of the call's
own. The page table is `[sequences, width]` of 32-bit entries: the width is the pages of the run's maximum length
(`--max-model-len`; 2,051 by default, 33 pages) rounded up to a multiple of four, a column past a sequence's own pages
names its last own page, and a slack row follows the last sequence, so that every entry a kernel could read names a
page of the pool. The lengths are what each sequence holds after the step. The workspace is 394 MiB, one per device
and process, and the memory sentence counts it once.

The library checks almost nothing of what it is handed and reads it all the same, so the adapter checks: lengths or a
page table that are not 32-bit words, a strided view of either, a table of another width than the maximum length's,
one off a 16-byte boundary or on another device, a strided output and a step past the maximum length are each a
`ValueError` that names the operand. A table of 64-bit words gives wrong bytes without an error at two sequences and
the right bytes at one sequence of one page, which is why the host case holds it at two sequences of two pages.

**The row is not within one bf16 unit of the reference chain.** The kernel documents no numerics contract, and its
rounding points are not established. Its band, `attention_bf16_weights`, is the bound of a stated model of the
kernel's arithmetic -- every softmax weight and the divisor carry one rounding at eight significant bits, the output
one rounding to bf16 -- declared before any run of the row and never taken from a measured distance. An element is
inside when it is finite and within `2**-8 x (spread + |chain|)` plus one spacing of bf16 values at the chain: `chain`
is the reference chain's value before its rounding, `spread` the weighted magnitude of the values it attends to. A run
prints the band once and, for the block, the largest share of its bound an element used (printed, not gated); an
element outside is a finding, never a wider band. The call writes nothing, and the pool is held byte for byte at every
call. What the band cannot see is one wrong, missing or extra row among thousands whose softmax weight is below the
band's term: a host case pins a value row off by one slot among 2,051 attended rows as inside.

**Which kernel is launched follows the run.** The library has several kernels for this attention and chooses among
them, and the grid, by the run's maximum length, the sequences, the tokens per sequence and the GPU's SM count; the
sample derives none of it. The kernel check holds the launch by the family's name, its count and its place, and the line of the row names the
kernel the library launched: for one sequence at a maximum length of 2,051 on compute capability 10.0 with 148 SMs, in
a decode step and in a verify step of six tokens, the variant `MultiCtasKvCgaVarSeqQ8Kv256StaticGroupedSwapsAbForGen`,
in grid (5 x T, 4, 1) at T tokens per sequence, block (512, 1, 1), with 178,456 B of shared memory. The row's `compute capability
10.x` says where the table selects it, not where it ran: the runs of this row are on compute capability 10.0 with 148
SMs and, inside this sample's runs of 2026-12-15, on 10.3 with 152 SMs and 10.7 with 212 SMs. On another 10.x class,
or another SM count, the run holds that class's kernel binaries, judges the block in its
band and holds the launch by the family's name, as on every class. Every run prints the kernel the library launched on
the row's own line of the kernel check (`.. by name; the library launched <kernel> x <n> over the traced steps`):
printed, never gated. The order is held as for every exact row: nothing may be
launched between the preparation's kernel and this one, or between this one and the gate's.

The library states no batch invariance for this call and the sample states none: the bytes of one sequence alone can
differ from the same sequence among several, where another kernel or another split of the key rows serves the two. The
batch line counts the block among those that are equal or differ, gates nothing on it and prints that sentence
beside it.

### The output head's quantise on its entry

The 4-bit operand of the output head is formed by a launch of its own, behind the final norm.
This sample has a block for it, `output_head.quantize`, between the final norm and the head in every stack, and on
`native` and `fe-entries` its row is `cudnn.RowQuantizeFp4Decode` (compute
capability 10.x, 1 to 1,024 rows, hidden width 5120; run on compute capability 10.0 at 148 SMs and, inside this
sample's runs of 2026-12-15, on 10.3 at 152 SMs and 10.7 at 212 SMs). Above 1,024
rows, on another GPU class or with another hidden width the block is the reference's quantiser, as on `fe-cublas` and
`reference`: the table of such a run reads `torch_ref.quantize` with `fallback: reference chain` for it, and its
kernel table holds the block's launches by PyTorch's family.

What the row is and is not. The entry's kernel is one thread block per row, and the kernel check holds its launch to the launch shape the entry states. It writes the block scales of the live rows: the sample passes buffers of its own, in whole bands of 128 rows, so the padded rows of its scale buffer are not written, and nothing reads them. What a run holds is the entry's documented
contract, the band `row_quantize_fp4`: every block-scale byte that of the kernel's rule, every code one of the two
adjacent codes its two approximate reciprocals admit. The reference chain's own codes are not inside that band -- it
writes the code 0 for a negative value that rounds to zero, where the kernel keeps the sign -- so the block is
compared with a twin written at the kernel's rounding points, not with the chain.

What ran with this row (2026-11-23; compute capability 10.0, 148 SMs; a shared GPU: correctness only; `native` in
PyTorch 2.14.0 with FlashInfer 0.7.2.post1 and its kernel-binary package, every other stack in PyTorch 2.13.0). The
default run of both kinds, plain and with draft tokens, on the four stacks, beside the same runs of the tree before the
change that brought this row. That change also put the attention core of `native` on the library's kernel and counts
the checks of the
sequences beyond the first into the memory sentence, so lines of those two moved with this row's. Every ids hash was
the one it had been (`1509c0dd53ac`, and `11bfb9f9bcf5` with draft tokens). On `fe-cublas` and `reference`
every line was the line it had been but these: the environment line's source hash, which now covers the entry's files;
one row more in every served-by table, `output_head.quantize  1  PyTorch  torch_ref.quantize  any  fallback: reference
chain`; the by-provider line, `fallbacks 9 (cuBLAS over copies 4, PyTorch chains 5)` where it read `fallbacks 8
(cuBLAS over copies 4, PyTorch chains 4)` on `fe-cublas`, and `fallbacks 10 (PyTorch chains 10)` where it read
`fallbacks 9 (PyTorch chains 9)` on `reference`; the block calls of a step, 21 where they were 20 (111 where they were
110 with draft tokens); the batch-invariance line of `fe-cublas`, which counts one block more; and
the memory sentence of the plain run on `fe-cublas`, which names the part of the checks and asks for about 3.9 GiB
where it asked for about 3.7. On `native` the block read 18,240 block scales at one sequence, none another byte than
the twin's, and 291,840 codes, 581 of them the second code of their bracket and none outside (72,960 and 1,167,360 at
four sequences, 2,181 second codes); the head behind the entry was the bytes of its twin, and the kernel check passed:
a traced step of the two-layer model was 22 kernel launches and 1 copy, where it had been 69 and 4 with the attention
core and this block on their reference chains, and 20 of the 21 block calls of a step were on kernels,
where 18 of 20 had been. On
`fe-entries` the block read 556 and 2,326 second codes, none outside, and a traced step was 93 kernel launches, where
it had been 130, with 14 of the 21 block calls of a step on kernels. No logits line of the plain run moved on `native`; on `fe-entries` the
head's line read 23.2% of elements one bf16 unit from the reference's at four sequences, where it had read 23.3%, at
the same largest distance of one unit. In the run with draft tokens the head's line of the verify steps read 23.2% on
`fe-entries` as well, where it had read 23.3%; and on `native` the largest logit distance of the kept tokens from the
decode steps of the same tokens read 0.52 bf16 units, where it had read 1.00.

The row's range, both sides of its boundary: at 1,024 sequences one launch of grid (1024, 1, 1) quantised the 1,024
rows of a step -- 298,844,160 codes, 559,695 of them the second code of their bracket on `native` and 595,654 on
`fe-entries`, none outside -- and both runs passed; at 1,025 sequences on `native` the block was the reference's
quantiser, the library's head multiply read its row-by-row block scales, and the run passed its bands and its kernel
check. A verify session of 16 sequences of five tokens quantised its 80 rows in one
launch of grid (80, 1, 1) on both stacks, none of 4,096,000 codes outside. With the two adapters of a `native`
session called block by block, at 1 row and at 129, the head's logits were the same bytes with the padded rows of the
scale buffer as the adapter returned them, set to zero, and set to a pattern that is no finite value. Two runs with
one thing wrong each failed: with the scale handed un-inverted, by the block's own line (18,240 of 18,240 block
scales not the twin's byte); with the scale buffer zero-filled in front of the launch, by the kernel check, which
named PyTorch's fill kernel between the final norm's launch and the entry's.

The checkpoint, one sequence, the default prompt. On `native` the run passed with 244 new tokens (ids hash
`7d767f68e358`, ended at the end token): 484 launches of every one of the 32 traced steps on exact rows, in the wiring order; 486 kernel launches and 2 copies per traced step in all, where
there had been 638 and 5 with 467 launches on exact rows; the block over 16 calls 5,120 block scales, none another byte than the
twin's, and 81,920 codes, 41 of them the second code of their bracket, none outside; the memory sentence asked for
about 28.3 GiB and the device grew by 24.48 GiB, where they had been 27.9 and 24.09. The tokens are not those of the
tree before the change, which decoded 216 to the end token (ids hash `265cd5861efc`): they moved with the attention
core's library row, whose kernel is inside its band and is not the reference chain's bytes (runs of 2026-11-22, in
which this row moved no token). On `fe-entries` the run passed with the 256 new tokens it had before (ids hash
`f0c662ba6d0b`): 339 launches of a step on exact rows; 35 second codes, none
outside. The performance mode's `kernels` lines read `484 launches per step on exact rows: cuDNN
Frontend 338, FlashInfer 145, PyTorch 1` on `native` and `339 launches per step on exact rows: cuDNN Frontend 338, PyTorch 1` on
`fe-entries`. The speculative recipe of this page (five drafted tokens, its draft vocabulary, 256 new tokens; every
block of the drafter on its reference chain, as in every run of this paragraph) passed
twice on `native` with equal figures -- 2.89 kept tokens per step over 80 steps, ids hash `e40d030b6c26` --, its
verify step 484 launches on exact rows, where the tree before the change kept 3.30
tokens per step over 70 steps of another text with 467 launches of a verify step on exact rows; and once on `fe-entries`, with the tokens
and the figures it had before -- 3.36 kept tokens per step over 76 steps, ids hash `bc7666f08a83` --, its verify step
387 launches on exact rows. The drafter of these runs was on its reference blocks in every block call, as in every
run of this page dated before 2026-12-15.

### What the first run does

FlashInfer builds what a call needs when the call is first made: the kernel of a 4-bit multiply is compiled in the
process, and the 8-bit multiply is a module the library compiles with the installed
CUDA compiler and ninja and keeps in its own cache directory (`.cache/flashinfer` under the home directory, or under
the directory `FLASHINFER_WORKSPACE_BASE` names) -- more than a minute on the machine these rows were
written on, once per machine. A run of `native` therefore makes each call of a library row on scratch operands while
it plans, after the memory sentence has held and before anything is loaded: at the run's row count and, for a run of
several sequences, at the rows of one sequence, which its batch-invariance check calls (the kernel of the 4-bit
multiply is compiled per range of row counts). It says so
in one line, `[00] planning: first use of FlashInfer <version>: ...`, and the `plan` figure of its stage line is what
that cost. A call the library refuses for the operands the adapter built ends the run in `[00] ERROR`; whatever else
keeps the library itself from importing, building or launching there ends it in `[00] SKIP`, with the type of the
exception and nothing loaded. A fault of the adapter's own code is neither: it is raised as it is.

A kernel the library builds can print a line of its own to standard output: the kernel class of the 4-bit multiply
for compute capability 10.7 prints one for every kernel it builds, on a machine whose cache of the library does not
hold it yet. Standard output is the generated text and nothing else, so during a first use what Python writes there
goes to standard error with the run's own lines; `> answer.txt` holds the text alone on a first run as on a later
one. What native code or a child process of the library writes to the descriptor itself is not rerouted.

Of that first use a run prints its own lines and none of the library's informational ones. FlashInfer logs through
loggers of its own, at the level the variable `FLASHINFER_LOGGING_LEVEL` names when the library is imported, and at
`info` where the variable names none: at that level it prints a line on standard error for every module it builds with
the CUDA compiler (the 8-bit multiply's and the launcher of the attention among them) and two for every kernel of the
4-bit multiply it compiles and keeps, the second with a path of its cache directory. Before it imports the library a run
sets that variable to `warning` for its process and for every process it starts, where the environment names no level
-- the variable unset, empty, or blanks alone --, so none of those lines is printed; the library's warnings and errors
still reach standard error. A level that is set in the environment stays: with `FLASHINFER_LOGGING_LEVEL=info` the
library prints its lines, some with a path of its cache directory. A text there that is no level name of Python's
logging module ends the run in `[00] ERROR` while it is planned, before the library is imported, in a line that names
the variable: the library's import would raise on it.

The kernels of the attention core are not built: they are precompiled binaries the library reads from files -- from
the directory `FLASHINFER_CUBIN_DIR` names, else from its kernel-binary package `flashinfer-cubin` where that has the
library's own version, else from its cache directory -- and a file it does not find it would download. A sample never
lets it. Before the library is first reached the run switches that download off for its process and for every process
it starts (`FLASHINFER_NO_DOWNLOAD`), and says so in a line of its own, `[00] planning: first use of the paged decode
attention of FlashInfer <version>: ...`: a kernel binary comes from the package or from a directory filled
beforehand, never from a fetch inside a run. The library does not always refuse a binary it lacks: where the missing
file is not the first one its kernel selection reads, it raises nothing, prints lines of its own with a path of its
installation and launches another kernel of the set. So the sample does not rely on the refusal. Before its first
call of the attention it reads the manifest and the header of the library's kernel set, holds the manifest to the
SHA-256 the library itself names for it, and holds every kernel binary
the header's table names for this call -- the data types, the head width, the paging and the page -- on the GPU's
class to the SHA-256 the manifest lists for it: 44 binaries on compute capability 10.0, more than a run reads, because
which of them a step reads is the library's selection and the sample models none of it. A binary that is missing or
is not the manifest's file, or a manifest that is not the library's, ends the run in `[00] SKIP` before the library's
attention is called, so a run that passes
cannot meet a missing binary at a later step. Then the library builds a launcher with the installed CUDA compiler and
ninja, once per machine and kernel-binary directory, and the plan makes one scratch call per step shape of the run --
its sequences and one sequence alone, at the tokens per sequence of each of its plans, at the run's maximum length.
What a run does by what the installation holds:

| the installation | the run |
|---|---|
| the package at the library's version, the directory variable unset | holds the package's files, then reads them |
| neither the package nor the variable, and the library's cache directory without a file of the set | `[00] SKIP`: the package is not installed, with its command |
| the variable set, no package, and the directory without a file of the set, or with a manifest that is not the library's | `[00] SKIP`: the directory does not hold them -- how many are missing or changed, or that its manifest is not there or is not the library's --; fill it, or install the package |
| the package at the library's version, with a binary of the set missing or changed, or a manifest that is not the library's | `[00] SKIP` that says how many of the set are missing or changed, or that the manifest is not the file the library names, and no command: the line above leaves an installed package as it is. Install it anew, with `--force-reinstall` added to that line |
| the package at another version than the library's | `[00] SKIP` at plan time with both versions and the command: the library would ignore the package |
| the variable set while the package is installed | `[00] SKIP` at plan time that names the variable and the package: take one of the two away |
| the package's metadata without its module, or its module without the metadata | `[00] SKIP` at plan time that says which |

Every such `SKIP` comes before anything is loaded, with exit code 0, and names no local path; in the last three the
library is not imported. Where the package cannot be installed, fill a directory beforehand and name it with
`FLASHINFER_CUBIN_DIR`, on a machine without the package: with the library's own command `flashinfer download-cubin`,
which fetches every file of every kernel set of the library (this page has not run it), or by copying such a directory
from a machine with the same GPU model -- the binaries are per architecture, and the choice among them follows the
SM count. The run then holds and reads that directory with the download switched off, and a file of the set that is
missing there is the `SKIP` of the table: a directory that holds only what earlier runs of the library fetched for
their own steps does not hold the set.

On compute capability 12.x neither the gate entry nor the norm entry serves; both blocks then stay on their reference
chains (`fallback: reference chain`) in both stacks. The row of the
projection entry claims compute capability 10.0, 10.3 and 10.7 only, the rows of the fused gate / up entry compute capability 10.x:
on 12.x both multiplies are over copies.

The rows of the table below are runs made before the attention preparation had its row: in each of them that block ran
on its reference chain, over one contiguous cache, and the counts of a row are those of that plan (the runs with the row
are in the section on the attention preparation, above). With its library rows the stack ran on compute capability 10.0
on 2026-11-18 (a 148-SM part, PyTorch 2.14.0,
CuTe DSL 4.8.0, FlashInfer 0.7.2.post1: the versions `constraints-native.txt` pins): the first two rows of the table.
Every other row is a run of 2026-11-17 on the cuDNN Frontend rows of the stack, as `--stack native` selected them
then and `--stack fe-entries` selects them today without the attention preparation's row (PyTorch 2.13.0): the three library rows were fallback rows in those runs, and the counts
of launches, copies and weights in them are those of `fe-entries`. Where every sequence count of a run is
at most 32 and no row is selected away, the projection row and the gate / up row serve each count: the run holds the
in-projections and the gate / up weights on their stored codes alone, and the reference of its checks reads bf16
copies made on demand. From 33 sequences the in-projections have their copies, and from 65 the gate / up weights:

| run | result |
|---|---|
| the default run with the library rows, `--stack native` | `[00] PASS` at 1 and at 4 sequences, with the ids hash of the stack `fe-cublas`. A traced step of the two-layer model is 118 kernel launches and 4 copies; 17 are judged one by one: the ten launches of the cuDNN Frontend entries in the launch shape their entries state, the gather and the library's launches by name -- the two down multiplies in the library's kernel class `Sm100BlockScaledSplitKGemmKernel`, grid (40, 1, 2), block (192, 1, 1), 231,424 B of shared memory. The three library rows were inside the band of the reference multiply: the out-projection and the down multiply over 114 calls each, the largest distance one bf16 unit on fewer than 0.05 % of the elements; the output head over 57 calls, every element equal. The kernel the library chose for the out-projection was its own CUTLASS multiply at both call sites. The run kept all 9 weights of its multiplies on their stored format alone, and at 1 sequence the reference read 1,035 copies made on demand |
| the checkpoint with the library rows, `--stack native`, one sequence, the default prompt, 32 new tokens | `[00] PASS`: 451 launches of every one of the 32 traced steps on exact rows, in the wiring order; the library launched the 64 down multiplies in its split-K kernel class and the output head in its persistent one, grid (1, 1, 148). 1,422 kernel launches and 5 copies per traced step in all. Replay held; 8 of 8 provider blocks inside their bands; the 257 weights held the bytes of their load before and after the checks, and the reference read 12,850 copies made on demand, the largest 2.37 GiB; the token line reported. The memory lines are in the section on checkpoints |
| the default run, `--stack native` on 2026-11-17 | `[00] PASS` at 1 and at 4 sequences, with the ids hash of the stack `fe-cublas`. A traced step of the two-layer model is 179 kernel launches and 13 copies (303 and 25 with the gate / up block on its fallback row); 12 are judged one by one.  The norm entry was inside its band in the four forms this model calls -- over 285 calls at 1 sequence 583,680 normed elements, 4 of them on the other bf16 value around the normalised value, and 1,203,840 codes and block scales, each that of the nearest value; nothing outside -- and equal alone and among 4. The projection entry was inside the band of the reference multiply at both weight shapes (114 calls; the largest distance one bf16 unit, on fewer than 0.05 % of the elements, where the multiply over a copy it replaces is one unit off on 25.9 %), and equal alone and among 4. The fused gate / up entry was inside its band over 114 calls: at 1 sequence 124,032 block scales, each the byte of the fp64 chain, and 1,984,512 codes, 1,927 of them another code than the fp64 chain's, the farthest at 89 % of its bound; at 4 sequences 7,758 of 7,938,048 codes; nothing outside, and equal alone and among 4. The gate entry was inside its band (350,208 bytes at 1 sequence, each the code of the nearest bf16 value; 1,400,832 at 4, one of them the code of the other value around the gated value, inside the margin), and equal alone and among 4. At each count the reference read 460 copies of in-projection and gate / up weights made on demand (four per step and reader, 0.33 GiB the larger), and the four weights held the bytes of their load before and after the checks (`stored weights`) |
| the four-layer model, `--stack native --layers 4 --sequences 1` | `[00] PASS`: all five forms a 64-layer model calls (the input norm of a later linear-attention layer is the fifth), four in-projections, three at 16384 x 5120 from one instance and one at 14336 x 5120 from the other, and four gate / up calls; 22 launches of a step judged one by one, each entry's in the launch shape the entry states. Its memory sentence asked for about 4.4 GiB; PyTorch reserved 4.4 GiB and the device grew by 4.6 GiB -- on the reduced models the sentence is an estimate (the last section has the runs) |
| the one-layer model, `--stack native --layers 1 --sequences 1` | `[00] PASS`: the sixth form, `full_attention.first` -- the model is one attention layer, so the first norm of a step is its input norm. 7 launches of a step judged one by one (the gather, three norm calls, the in-projection at the attention layer's weight shape, the gate / up call and the gate), each entry's in the launch shape the entry states; the three norm calls served by three instances, and the symbol of the first carries its form (`store`, `e4m3_static`, wait + release). The norm entry inside its band over 171 calls: 291,840 normed elements, 4 of them on the other bf16 value around the normalised value, and 601,920 codes and block scales, all those of the nearest value; the projection entry inside its band over 57 calls; the gate / up entry inside its band over 57 calls |
| the checkpoint, one sequence, the default prompt, 32 new tokens | `[00] PASS`: 322 launches of every one of the 32 traced steps on exact rows, in the wiring order, each entry's in the launch shape the entry states; 2,908 kernel launches and 200 copies per traced step in all (6,876 and 584 with the gate / up block on its fallback row). The call log of a step: the five forms of the norm entry served 1, 47, 16, 64 and 1 calls, each from its own instance, and the two instances of the projection entry 48 and 16. Replay held; 8 of 8 provider blocks inside their bands; the norm entry over 2,064 calls with 4,014,080 normed elements, 40 of them on the other bf16 value, and 10,813,440 codes and block scales, 3 of them not those of the nearest value, nothing outside; the projection entry over 1,024 calls, the largest distance one bf16 unit on fewer than 0.05 % of the elements; the fused gate / up entry over 1,024 calls with 1,114,112 block scales, each the byte of the fp64 chain, and 17,825,792 codes, 12,528 of them another code than the fp64 chain's, the farthest at 96 % of its bound, nothing outside; the gate entry over 256 calls with 1 of its 1,572,864 bytes the code of the other bf16 value around the gated value, inside the margin; the token line reported. The reference read 6,400 copies of in-projection and gate / up weights made on demand, and the 128 weights held the bytes of their load before and after the checks; the memory lines are in the section on checkpoints |
| the default run, `--stack fe-entries` | `[00] PASS`, the lines of the default run of 2026-11-17 above; also as the L0 cell of the area's GPU test |
| `--stack native --provider linear_attention.step=fe.gdn_decode_fused`, 1 sequence | `[00] PASS` |
| `--stack native --provider projection.fp8.in=cublas.bf16_dequantized`, 1 sequence | `[00] PASS`: the in-projection back on its multiply over a copy, so its weights have their copies and the reference's copies made on demand are those of the gate / up weights alone |
| `--stack native --provider mlp.gate_up=cublas.bf16_dequantized+torch_ref.silu_mul_quantize`, 1 sequence | `[00] PASS`: the gate / up block back on its multiply over a copy (303 launches a step again), so its weights have their copies and only the in-projections are made on demand |
| `--stack native --provider add_norm_quantize=torch_ref.add_norm_quantize` | `[00] PASS` at 1 and at 4 sequences: the norm block on its reference chain, so the gate / up entry is handed block scales row by row and brings them into its kernel's layout itself; inside its band at both counts and equal alone and among 4 |
| `--stack native --sequences 8,9` | `[00] PASS` at 8 and at 9 sequences: the gate / up entry in its 8-row token tile at 8 and in its 16-row tile at 9, in the same launch shape (the tile shows in the form and in the symbol, `_t8_` and `_t16_`); the projection entry in its 16-row token tile at 9 (147,712 B of shared memory per thread block); both inside their bands, and each sequence alone equal to itself among 8 and among 9 |
| `--stack native --sequences 16,17` | `[00] PASS` at 16 and at 17 sequences: the gate / up entry in its 16-row and in its 32-row token tile, the projection entry in its 16-row and in its 32-row token tile (164,096 B of shared memory per thread block, the grids as at 1 row), each launch in the shape the entry states; inside their bands, and each sequence alone equal to itself among 16 and among 17. From 17 rows the embedding's gather is PyTorch's vectorized gather, held by name like the kernel of fewer rows. A traced step is 178 kernel launches and 13 copies, 12 judged one by one |
| `--stack native --sequences 32,33` | `[00] PASS` at both counts. 32 is the last row count of the projection row; at 33 the in-projection is on its multiply over a copy, so the load of the run keeps both forms of the in-projections -- the codes for the 32 sequences, the copies for the 33 -- and the copies made on demand at either count are those of the gate / up weights alone. The gate / up entry in its 32-row token tile at 32 and in its 64-row tile at 33 (230,400 B of shared memory per thread block); at 33 a traced step is 186 kernel launches, 10 judged one by one |
| `--stack native --sequences 64` | `[00] PASS` at the last row count of the gate / up rows: the 64-row token tile, grid (1, 1, 148), block (192, 1, 1) and 230,400 B of shared memory, as the entry states; inside its band over 114 calls -- 7,938,048 block scales, 7 of them another byte than the fp64 chain's, each inside its interval, and 127,008,768 codes, 122,754 of them another code than the fp64 chain's, the farthest at 91 % of its bound -- and each sequence alone equal to itself among 64. The memory sentence of this run was short (the last section) |
| `--stack native --sequences 64,65` | `[00] PASS` at both counts: at 65 the gate / up block is on its multiply over a copy (`fallback: bf16 copy of 4-bit weights`; 308 launches a step), so the load of the run keeps both forms of the gate / up weights and no copy is made on demand at either count |

The fused step has the same launch shape in both of its forms, grid (96, 1, 1), block (256, 1, 1), 42,112 B at 1 row:
that it waits and releases shows in its symbol and in its form, not in a launch record. With the norm block on its entry the greedy tokens of a checkpoint run of this stack are not those of the run before it had the row: the
kernel rounds the normed value once from fp32 and breaks an exact 4-bit tie by its own reciprocal, and on a model with
4-bit activations that is another token after a few steps, as it is between two reference stacks (the section on
checkpoints). The projection entry accumulates in fp32 in a fixed order and rounds once, where the multiply over a
copy rounds its unscaled sum and the scaled result; on the checkpoint run with that row the 32 produced tokens were
those of the run before it. The fused gate / up entry rounds the gate and the up product once each from an fp32 sum
and forms SiLU with approximate instructions, where the fallback row rounds a multiply over a copy and every step of
its reference chain: with this row the produced tokens of the checkpoint run moved again (another ids hash), and over
the 16 checked steps 14 greedy tokens were the reference's -- as many as a second reference with the other
accumulation precision has. The runs of this section are on compute capability 10.0; the stack has run on 10.3 and
10.7 as well ("What ran on compute capability 10.3 and 10.7" above) and on no other GPU class.

## A checkpoint from local disk

`--model DIR` runs a checkpoint of this architecture in the build with 8-bit projections and a 4-bit MLP and output head.

| you need | |
|---|---|
| GPU | compute capability 10.x or 12.x **and**, for the 27B checkpoint, about 28 GiB of free memory on the sample's stack `native` on compute capability 10.0, 10.3 and 10.7; on the functional-validation stack `fe-cublas`, about 57 GiB (about 60 GiB on compute capability 12.x, where the first launch of the fused step takes about 3 GiB more): in practice a data-center Blackwell GPU. A 32 GB card prints the memory sentence and exits 0. The checkpoint has run on compute capability 10.0, 10.3 and 10.7 on the stack `native`, and on 10.0 and 10.3 on the stack `fe-cublas` |
| disk | 22 GB for the checkpoint |
| packages | `pip install -r samples/models/requirements.txt`; on compute capability 10.x also the two packages of the sample's stack ("The rows a library serves") |
| time | on the stack `fe-cublas`, launched from Python: about two and a half minutes for the default prompt with 256 new tokens (the seconds are below) |

The sample was last run with:

| | |
|---|---|
| checkpoint | `nvidia/Qwen3.8-27B-NVFP4`: 3 shards, 2,194 tensors, 21.9 GB; licence field on its model card `apache-2.0`, not gated (card read 2026-11-10) |
| manifest hash | `95049016a247`, printed in the first line of a run: a SHA-256 over every shard's name, size and header (tensor names, formats, shapes, offsets), not over the values |
| packages | tokenizers 0.23.3, jinja2 3.1.6, safetensors 0.8.0; the lower bounds of `samples/models/requirements.txt` (0.21.1, 3.1.6, 0.4.3) pass the host tests of the text and weight readers |
| run | 2026-11-12, compute capability 10.0 (aarch64), in two environments: PyTorch 2.14.0 with CuTe DSL 4.8.0, and a fresh environment built by the lines of this file with PyTorch 2.15.0 and CuTe DSL 4.8.1. Three prompts at one sequence (two plain user turns, one with a tool schema and the reasoning switched off) and one prompt at two sequences; text out, `[00] PASS` in every run, the token line reported. The run before it was on compute capability 10.3 (2026-11-11) |
| provider rows | every row of the stack `fe-cublas` ran in that run: `cudnn.GdnDecodeFused` of cuDNN Frontend 1.33.0 from this checkout, cuBLAS through PyTorch 2.14.0 and 2.15.0, the PyTorch chains |
| a request body, the text on standard output | 2026-11-17, compute capability 10.0 (x86, a 148-SM part, PyTorch 2.13.0, CuTe DSL 4.8.0). On the stack `fe-cublas`, the request body of the section "A request body and its options" on standard input, with standard output and standard error on two pipes: `[00] PASS`; the answer arrived on standard output in 39 pieces, one per decode step, the first after the 29 steps of the prompt, and its line break after the last, before the first line of the report; standard output held the text and that line break, standard error every line of the run. On the stack `native`, the default prompt as a request body with its own limit of 32 new tokens, written with `--text-out` and `--no-stream`: `[00] PASS` with the ids hash and the kernel lines of the same prompt given with `--prompt`, the text in the file. On the stack `fe-cublas` again, the same request body at two sequence counts (`--sequences 1,2`): `[00] PASS`; standard output held the one text, written with the first count, and the second count reported the same text for its sequence 0 |

The sample downloads nothing. Fetching the checkpoint is your own step, for example
`hf download nvidia/Qwen3.8-27B-NVFP4 --local-dir /data/Qwen3.8-27B-NVFP4` (the command comes with the packages of the
requirement file); it needs 22 GB of free disk, and the weights carry their own licence, which is not this
repository's. The files read: `config.json`, `tokenizer.json`,
`chat_template.jinja` (or the template in `tokenizer_config.json`), `generation_config.json` for the end tokens, and the
`*.safetensors` shards. A path that is not a directory is an `ERROR` that says nothing is downloaded; a directory that
lacks one of the files, or holds one that is not what its name says, is an `ERROR` that names the file; so is a copy
that is not whole: a shard that the index file (`model.safetensors.index.json`) or the shards' numbering asks for and
that is not there, or a shard that does not hold the bytes its header describes (a download that was cut). A checkpoint of
another architecture or in other storage formats is a `SKIP` that names the first tensor that does not fit.

What happens, in order: the tokenizer, the template and the shard headers are read (no weights); every prompt is rendered
and encoded; the plan is resolved and printed with the memory the run needs, and a GPU with less free memory is a `SKIP`
with exit code 0 before a tensor is read. As part of the plan every cuDNN Frontend entry of the stack builds its kernel
for the run's sequence counts on scratch operands: an entry asks what it needs of the installed toolchain where it
builds, so a CuTe DSL that cannot build for the GPU is a `SKIP` in the entry's own words here, not an error after the
weights are read. Then the weights are read, merged (query, key and value; `qkv` and `z`; the
beta and alpha rows, beta first; gate and up) and dequantised to bf16 copies where the stack holds one (the stack `native` keeps a weight
its kernels multiply on its stored format), each entry's kernel is launched once, the step is recorded where the run records it, and each prompt
is fed through the decode step and decoded greedily to an end token or to its limit of new tokens. The text of sequence 0
goes to standard output as it is generated; reasoning the model writes before its answer is part of that text.

How long it takes on the stack `fe-cublas`, launched from Python, as orientation values of one run (compute capability 10.3, the default prompt, 256 new tokens, the
checkpoint in the page cache): about two and a half minutes. About 6 s until the first step (import, read, merge,
dequantise, compile, warm-up); 14 s for the 58 prompt tokens; 54 s for 225 new tokens, a quarter of a second per token on
this stack; 12 s for the traced pass; and about a minute for the checks. The text of sequence 0 is written while the
loop runs: each piece between the host read of one step and the launch of the next, flushed, so its write is part of
that step's turnaround (`--no-stream` writes the text once, after the report, and keeps the write out of every timed
step). On standard error a run prints one line before the prompt and the decode loop (`[00] decoding: ...`) and one
before the checks (`[00] checks on ...`), and nothing while either of the two runs.

Memory, in GiB (2^30 bytes), as the memory lines of a run print it: the stack `fe-cublas`
holds every weight as a bf16 copy, 50.1 GiB for this checkpoint, and its plan asks for about 56.7 GiB free with one
sequence and the default prompt: the copies, the state and working memory, which is an eighth of the copies for a model
of this size (2 GiB for the default run). A run with this checkpoint held 51.5 GiB in PyTorch at its peak, reserved
55.2 GiB from the device, and the device grew by 55.4 GiB. A GPU with less free memory than the 56.7 GiB is a `SKIP`
before a tensor is read. A 32 GB GPU cannot run this stack with a checkpoint of this size; it prints the
memory sentence and exits 0. On compute capability 10.0, 10.3 and 10.7 the stack `fe-entries` keeps the in-projections on their stored
8-bit codes alone, 4.8 GiB where their copies are 9.7 GiB, and the gate / up weights on their stored 4-bit codes alone,
6.0 GiB where their copies are 21.2 GiB: it holds 30.0 GiB of weights, and its plan asks for about
37.1 GiB -- the weights, the state, working memory (an eighth of the weights held and a quarter of the stored tensors
kept) and 0.33 GiB for the one copy its checks make at a time. A run on compute capability 10.0 held 31.4 GiB in
PyTorch at its peak, reserved 36.7 GiB, and the device grew by 36.9 GiB: inside the sentence by 0.2 GiB. The stack `native`
keeps the weights of its three library rows on their stored codes as well -- every weight a multiply reads: it holds
18.8 GiB of weights, and its plan asks for about 28.2 GiB, 2.37 GiB of it for the one copy its checks make at a time
(the output head's is the largest) and 0.38 GiB of it the workspace the library's attention is handed. A run before
that row, whose plan asked for 27.9 GiB, held 22.4 GiB in PyTorch at its peak, reserved 23.9 GiB, and the device grew
by 24.1 GiB. The working
memory is an allowance taken from runs, not a bound: the room
a run took beyond its weights did not shrink with the copies it left out -- 5.3 GiB with every weight as a copy, 6.9 GiB
with the stored in-projections beside every copy and 6.6 GiB with the stored in-projections alone (two runs of
`native` before it had the gate / up row), 6.9 GiB with the in-projections and the gate / up weights on their stored
formats alone. The checks of the last run read 6,400 copies of in-projection and gate / up weights made on demand, 128
per step and reader, and printed what they cost. The checks of the run of `native` with its library rows read 12,850
copies made on demand.

The prompt goes through the decode step, one step per token (the `first token` line says so), and a step issues 484 block
calls from Python: on the run above about twelve thousand kernel launches and a thousand small copies per step, with the
GPU busy for about a quarter of the period. That is what this stack is: it reads 51.6 GB per step where the model in its
stored formats needs 17.9 GB, and it is bound by the launch path, not by the GPU. The stack `fe-entries` on compute
capability 10.0, 10.3 and 10.7 reads the in-projections on their stored codes, 5.2 GB where the copies are 10.4 GB, and the gate / up
weights on theirs, 6.4 GB where the copies are 22.8 GB: 30.0 GB per step,
and its `bytes per step` line says so. The stack `native` reads every weight of a multiply on its stored codes there:
17.9 GB per step, the model's own bytes. The timings a run prints are orientation
values of that run and no more; no rate of this stack is a number to quote.

The checks of a run with a checkpoint cover the first 16 steps of every prompt: replay, every provider block
teacher-forced against the fp64-accumulated reference with the bands below, the tokens, and with more than one sequence
the batch invariance. The block check is what verifies the providers, and it holds on trained weights with the same bands
as on seeded ones.

The token line of a checkpoint is `REPORTED`: it fails on a logit that is not finite and is judged against no band. The
model quantises its MLP inputs to 4 bits and its projection inputs to 8, so a difference of one bf16 rounding in a
multiply becomes a different code in the next quantiser, 64 layers deep. Two reference stacks that differ only in their
accumulation precision (fp64 against IEEE fp32) were up to 52 bf16 units of the largest logit (13.0 logits) apart over 80
steps of one prompt and chose another greedy token at 13 of them; the provider stack was up to 54 units (13.5 logits)
from the fp64 reference over the same steps. In the three 16-step windows the runs above checked, the provider stack was
8.7 to 10.3 logits from the reference and a second reference 7.5 to 11.4. No declared band separates a correct stack
from a failed one here. A band in bf16 units of the largest logit is 8, 16 or 32 logits wide by that logit's binade, and
the distance of two correct stacks does not follow the binade: 128 units, beyond which a stack that returns zeros
passes, are 8 logits where a window's largest logit is below 16, which is less than two correct stacks were apart. And a
greedy token is decidable only where its margin exceeds twice the band, which no step of these runs reached. So the line
prints what it measured (the provider stack's distance, the number of greedy tokens equal to the reference's, and the
same two figures for a second reference with the other accumulation precision) and gates on finite logits only. A
defect of a provider shows in the block check. A defect in what both stacks share, the reading of the checkpoint
included, shows in neither: the area README says what verifies that.

Which steps are checked: the first 16 of the prompt. This checkpoint's chat template opens a conversation that has no
system turn with a fixed one of its own, and a plain `--prompt` reaches the text of the prompt only after it, at token 45 of
the 58 of the default prompt. The checked window of every plain prompt is therefore the same 16 tokens of that
preamble. A `--messages` file with its own system turn or with tool schemas has another window. The runs above cover
three distinct windows (the preamble, a system turn, a tool schema), not one per prompt, and none of them reaches a
decode step.

`--dump-tokens` writes the produced ids for use outside the run. Greedy decoding is not the checkpoint's own default
(its generation settings sample, which every run with a checkpoint says in its `greedy decoding` line).

## The checkpoint's drafter

A checkpoint of this family can carry a second, small network beside the model: a drafter. In speculative decoding the
drafter proposes the next few tokens from the model's last hidden row, and the model then checks all of them in one step
instead of producing them one by one. `nvidia/Qwen3.8-27B-NVFP4` carries one.

**What is here today is its loader and its draft pass, both reached from the library**
(`QwenDenseDrafter`, `model_samples/qwen_dense/drafter.py`). A pass runs through the blocks of a plan: every block has a
reference chain in every stack, and in `native` and `fe-entries` blocks of a pass run on kernels of cuDNN Frontend
where the GPU has their rows. A session that is handed the drafter runs its passes
in front of every verify step (`Session.speculate`, in the section "The verify step"), and a run with draft tokens
(`run.py --draft-tokens N`) drafts with it (the section "Speculative decoding"). A plain run neither reads the drafter nor
drafts: `--draft-vocab` without draft tokens is a usage error. The loader
is called from Python, from the root of this checkout:

```python
import sys

sys.path.insert(0, "samples/models")
from model_samples import Checkpoint
from model_samples.qwen_dense import QwenDense, QwenDenseDrafter

checkpoint = Checkpoint.describe("/data/Qwen3.8-27B-NVFP4")  # config.json and the shard headers: no tensor is read
model = QwenDense.describe(checkpoint)
drafter = QwenDenseDrafter.describe(checkpoint, model, draft_vocab="draft_vocab.json")
print(drafter.manifest_text())  # which tensors, and what a load makes of each
weights = drafter.load(checkpoint, "cpu")  # or a CUDA device
```

It needs the packages of `samples/models/requirements.txt` and the checkpoint on local disk, as `--model` does, and a
list of token ids, `draft_vocab.json`, which the recipe below makes.

Called as above, `load` also reads the model's embedding table, which the last line of the manifest below leaves out:
248,320 x 5,120 elements in bf16, 2.37 GiB for the published checkpoint. A caller that has loaded the model passes the
table it holds, `drafter.load(checkpoint, device, embedding=table)`: the drafter then reads none and keeps no second
copy. The load also makes bf16 copies of the five weights and of the listed head rows, which the reference blocks of
the draft pass multiply on: 1.42 GiB with 65,536 ids, the last line of the manifest. `copies=False` leaves them out.

The loader does three things, each from the checkpoint itself.

**It finds the drafter's tensors and says what a load makes of each.** They sit under one prefix of the checkpoint
(`mtp.` in the published one), all stored in bf16: two norm weights in front of a multiply twice the hidden width wide,
one attention layer with its MLP at the model's widths, and a final norm. The drafter has no embedding table and no
output head of its own; it reads the model's. The list is bound from `config.json` and the shard headers, beside the
model's list and before a tensor is read. A checkpoint without a drafter, or with one that is another network -- more
than one layer, an embedding table of its own, a tensor that is missing, stored in another format or of another shape,
a tensor under the prefix that is not on the list -- is declined there with a sentence that names what does not fit
(a `NotImplementedError`, which the program prints as `SKIP`). For the published checkpoint the loader prints:

```text
drafter of checkpoint Qwen3.8-27B-NVFP4 (local): 15 tensors of its own under 'mtp.', 3 of the model's
  tensor                                        stored                at load
  mtp.pre_fc_norm_embedding.weight              bf16 [5120]           pre_fc_norm_embedding: as stored
  mtp.pre_fc_norm_hidden.weight                 bf16 [5120]           pre_fc_norm_hidden: as stored
  mtp.layers.0.input_layernorm.weight           bf16 [5120]           input_norm: as stored
  mtp.layers.0.self_attn.q_norm.weight          bf16 [256]            q_norm: as stored
  mtp.layers.0.self_attn.k_norm.weight          bf16 [256]            k_norm: as stored
  mtp.layers.0.post_attention_layernorm.weight  bf16 [5120]           post_norm: as stored
  mtp.norm.weight                               bf16 [5120]           final_norm: as stored
  mtp.fc.weight                                 bf16 [5120, 10240]    fc: 8-bit codes, one scale per row
  mtp.layers.0.self_attn.q_proj.weight          bf16 [12288, 5120]    rows 0 to 12,287 of qkv: 8-bit codes, one scale per row
  mtp.layers.0.self_attn.k_proj.weight          bf16 [1024, 5120]     rows 12,288 to 13,311 of qkv: 8-bit codes, one scale per row
  mtp.layers.0.self_attn.v_proj.weight          bf16 [1024, 5120]     rows 13,312 to 14,335 of qkv: 8-bit codes, one scale per row
  mtp.layers.0.self_attn.o_proj.weight          bf16 [5120, 6144]     o: 8-bit codes, one scale per row
  mtp.layers.0.mlp.gate_proj.weight             bf16 [17408, 5120]    rows 0 to 17,407 of gate_up: 8-bit codes, one scale per row
  mtp.layers.0.mlp.up_proj.weight               bf16 [17408, 5120]    rows 17,408 to 34,815 of gate_up: 8-bit codes, one scale per row
  mtp.layers.0.mlp.down_proj.weight             bf16 [5120, 17408]    down: 8-bit codes, one scale per row
  model.language_model.embed_tokens.weight      bf16 [248320, 5120]   embedding: the model's table
  lm_head.weight                                4-bit [248320, 5120]  head: its rows at the 65,536 ids of the draft vocabulary, as stored
  lm_head.input_scale                           fp32 scalar           head_quant: the static scale of the head's 4-bit operand
  draft vocabulary draft_vocab.json: 65,536 ids of the model's 248,320, in ascending order (65,536 entries listed, none dropped)
  loaded, besides the model's embedding table: 0.57 GiB (8-bit weights 0.40, norm weights 0.00, head rows 0.18)
  and the bf16 copies its reference blocks multiply on (a load keeps them unless told copies=False): 1.42 GiB (of the five weights 0.79, of the head rows 0.62)
```

**It quantises the weights of the drafter's five multiplies to 8 bits when it loads them**
(`weights.quantize_fp8_per_channel`): the checkpoint stores them in bf16, two bytes per element, and a loaded drafter
holds one byte per element and one scale per row. A row of a weight is one output channel of its multiply, and the
rule is per row:

- the scale is the row's largest magnitude divided by 448, the largest value of the 8-bit format (E4M3), formed in
  fp32. It is never below 1 / (448 x 512), so a row of zeros has a scale too;
- a code is the element divided by that scale, rounded to the nearest value of the format, to the even code on a tie,
  and saturating at +-448. The division is a division in fp32, not a multiplication by the reciprocal of the scale:
  where a quotient sits exactly between two codes the two can give different codes.

A row is quantised by itself, so the weights that feed one multiply are concatenated first: query (with its gate half),
key and value; gate and up. A multiply over these codes applies the scale of each row to its result. The rule is fixed
this closely because the codes are an operand: a kernel that reads them computes with exactly these bytes. A host test
pins it, bytes and scales, against a quantiser written from the format's definition
(`test/python/misc/test_model_samples_drafter.py`).

**It cuts the drafter's output head out of the model's.** A drafter proposes from a part of the vocabulary, the *draft
vocabulary*: a JSON list of token ids. The loader takes each listed id once, in ascending order, and only ids the model
has, and says how many entries it dropped. The drafter's head is then the rows of the model's 4-bit output head at
those ids -- packed codes and block scales byte for byte as the checkpoint stores them, with the head's own global
scale and the static scale of its operand -- and `head_ids` gives the token id of every row. A file that is not a JSON
list of whole numbers, or that lists no id of the model, is refused with a sentence that names the file by its own
name (a `ValueError`, which the program prints as `ERROR`); so is a checkpoint's drafter that is given no
list, and that sentence points to this section.

**A recipe for the list.** Any ids of the model can be listed. One way to choose them needs nothing but this sample:
let the model answer prompts of the kind you will give it, write the ids of every run with `--dump-tokens`, and list
what the model read and wrote in those runs, then the lowest ids that are not among them until the list is as long as
you want it. The files of both kinds of run are read alike: a run with draft tokens writes the same
`prompt_ids` and `ids`, and the kept count of every step beside them.

```bash
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --prompt "Why is the sky blue?" --dump-tokens ids_1.json
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --messages chat.json --dump-tokens ids_2.json
```

```python
import collections
import itertools
import json

dumps = ["ids_1.json", "ids_2.json"]  # the files --dump-tokens wrote, one or more
rows = 65536  # how many ids to list

seen = collections.Counter()
for path in dumps:
    with open(path) as f:
        for run in json.load(f)["runs"]:
            for sequence in run["prompt_ids"] + run["ids"]:
                seen.update(sequence)
listed = [token for token, _ in seen.most_common(rows)]  # what the model read and wrote, most frequent first
unseen = (token for token in itertools.count() if token not in seen)
listed += itertools.islice(unseen, rows - len(listed))  # then the lowest ids not among them
with open("draft_vocab.json", "w") as f:
    json.dump(sorted(listed), f)
```

**The draft pass.** A loaded drafter runs its pass on reference blocks -- plain PyTorch with fp64 accumulation, as
every block of the model that has no kernel yet -- in every stack (`QwenDenseDrafter.body`, `propose`, `draft`), but
for the blocks that are kernels on the two checked stacks (the tables below): four entries of cuDNN Frontend, four
more on the GPU classes their rows name, the token choice of a draft vocabulary of 65,536 ids, and on `native` the attention
core and the head, which are calls of the library that stack calls. One
pass is 18 block calls. The body is 15 of them: the embedding of a token and a hidden row of the model -- the row the
model's output head reads, behind its final norm -- are each normed and laid side by side, the embedding half first;
one multiply makes of them the residual stream of the pass; one attention layer with its MLP follows, at the model's
widths and on a cache of the drafter's own; a final norm gives the output rows. The head is 3 calls on one row per
sequence: the 4-bit quantisation of the head's operand, the multiply over the listed rows of the model's output head,
and the token of the largest logit -- the first of equal columns, then the token id of that column.

Every 8-bit operand of a pass is quantised per row of the step, at a scale formed from the row
(`weights.quantize_fp8_per_row`): the scale is the row's largest magnitude, taken over its bf16 values, divided by 448
and never below 1 / (448 x 512); a code is the element *multiplied by the reciprocal* of that scale; the division, the
reciprocal and the product are fp32 operations. This is a third rule beside the static scale of the model's
activations and the division of the weights above. Where a quotient sits exactly between two codes the two rules can
give two codes: the product then lands just above the midpoint and takes the code above, where the division takes
the even one. A host test holds a row with two such elements. A multiply then applies, to each element of its
result, the scale of the operand's row and the scale of the weight's row, the two multiplied in the accumulation
type. The first norm block quantises its two halves as one row, so both share one scale.

`draft` is the passes of one step of speculative decoding. The first pass runs over the rows it is handed: per
sequence the final-norm rows of the model's last step and, for each, the token that follows it -- one row per token of
a verify step, or one row behind a prompt. Of its output the row of the last kept token goes to the head: a view, by a
host integer. Every later pass runs at one row per sequence, on the pass's own output row and its own last proposal,
one position further. A pass writes the keys and values of its rows into the drafter's cache at their positions and
is told where they stand; it writes nothing of the model.

A draft step from Python, behind the call of the loader above (its `model`, `drafter` and `weights`):

```python
import torch
from model_samples.blocks import DeviceFacts, plan

# the blocks of the drafter's table.  Stated facts of a GPU class serve on the CPU; on a GPU, hand over the device
table, source = drafter.provider_table, drafter.table_source
blocks = plan(table, drafter.regimes, DeviceFacts((10, 0)), 1, 1, "reference", model=drafter, source=source)


def call(block, index, *operands):  # one block of pass `index`
    return blocks[block](*operands)


cache = drafter.state(1, 64, "cpu")  # the drafter's own cache: one sequence, up to 64 positions
hidden = torch.zeros((1, model.geometry.hidden), dtype=torch.bfloat16)  # [rows, hidden]: final-norm rows of the model
ids = torch.tensor([198], dtype=torch.int32)  # [rows]: the token that follows each of those rows
drafts = drafter.draft(call, weights, cache, hidden, ids, 0, 0, 5)  # position 0, row 0 kept, five passes
print(drafts.tolist())  # [sequences, passes]: the proposed token ids
```

These lines share the load of the call above -- the drafter's weights with their copies, and the model's embedding
table -- and the cache they make; they read nothing of the checkpoint. `plan` resolves the drafter's table as it
resolves a model's, for a GPU class, a number of sequences, the tokens per sequence and a stack. On the stack
`reference`, as here, every block is its reference chain, which serves any row count: one plan runs a pass over any
number of rows. A kernel row serves the row counts it names: a session resolves the table at one row per sequence
and at the rows of its widest pass, and a call is served by the plan of its rows. `call(block, pass, *operands)` runs one
block, as a family's step calls its blocks, with the pass, counted from 0, where a step has the layer. `hidden` and
`ids` are the rows of the step, sequence by sequence: per row the model's final-norm row -- the row its output head
reads -- and the token that follows it. `position` is where the first row of every sequence stands, `kept` the row
of a sequence the step goes on from (0 behind one row), and `passes` the number of tokens to propose. Here the
hidden rows are the caller's to supply; a session that is handed the drafter supplies its own -- the rows its
model's last step left -- and runs these passes in front of every verify step (`Session.speculate`, in the section
"The verify step").

| block | calls per pass | provider key | entry [form] |
|---|---|---|---|
| token embedding lookup | 1 | `torch.index_select` | torch.index_select |
| RMSNorm of the embedding rows and of the hidden rows + one quantisation per row over both | 1 | `torch_ref.pre_fc_norm_quantize` | torch_ref.pre_fc_norm_quantize, fallback: reference chain |
| 8-bit multiply, a scale per weight row and per row of the step | 5 | `torch_ref.linear` | torch_ref.linear, fallback: reference chain |
| (residual add +) RMSNorm + quantise per row | 2 | `torch_ref.add_norm_quantize` | torch_ref.add_norm_quantize, fallback: reference chain |
| attention preparation | 1 | `fe.attention_prepare_decode` | cudnn.AttentionPrepareDecode [POSITIONS 3d, SECTION (11, 11, 10), PAGE_SIZE 64, POSITION_DTYPE int64, SLOT_DTYPE int64, PDL False, PDL_RELEASE False] |
| attention core | 1 | `flashinfer.decode_attention` | flashinfer.decode.trtllm_batch_decode_with_kv_cache [KV_LAYOUT HND] |
| gate + quantise per row | 1 | `torch_ref.gate_row_quantize` | torch_ref.gate_row_quantize, fallback: reference chain |
| SiLU x up | 1 | `torch_ref.silu_mul` | torch_ref.silu_mul |
| quantise per row | 1 | `fe.row_quantize_fp8_decode` | cudnn.RowQuantizeFp8Decode [WIDTH 17408, PDL False, PDL_RELEASE False] |
| residual add + RMSNorm | 1 | `fe.add_norm_quant_decode` | cudnn.AddNormQuantDecode [PDL True, PDL_RELEASE True, ADD True, STORE_RESIDUAL False, BF16_OUT True, QUANT None] |
| 4-bit quantisation of the head's operand | 1 | `fe.row_quantize_fp4_decode` | cudnn.RowQuantizeFp4Decode [WIDTH 5120, PDL True, PDL_RELEASE True] |
| output head over the listed rows | 1 | `flashinfer.mm_fp4_head` | flashinfer.gemm.mm_fp4 [BACKEND cute-dsl, TUNED False] |
| token choice over the listed rows | 1 | `fe.row_argmax_decode` | cudnn.RowArgmaxDecode [WIDTH 65536] |

This is the table of the stack `native` at the published widths, for a draft vocabulary of 65,536 ids, on a GPU class
of compute capability 10.x that the four rows of the second table below do not name. Four blocks are entries of the package on every GPU of compute capability 10.x, on `native`
and on `fe-entries`, at 1 to 1,024 rows -- the attention preparation, in the form of the model's,
so a run builds one kernel for both (`cudnn.AttentionPrepareDecode`); the quantisation of the MLP's product, each row
under its own scale (`cudnn.RowQuantizeFp8Decode`); the final norm, in the form of the model's final norm
(`cudnn.AddNormQuantDecode`); and the 4-bit operand of the head (`cudnn.RowQuantizeFp4Decode`, in the form of the
model's). The preparation's kernel writes a pool of pages, so the drafter's cache is one there -- a pool of its own,
with its own position and slot tables for the two row counts of a pass.

On `native` two more blocks are calls of FlashInfer, the rows the model's own attention core and output head have
there. The attention core is the library's paged decode attention over the drafter's pool, through the pool's own
page table and lengths, at 1 to 1,024 rows; on `fe-entries` it is the reference chain, which reads the same pool
through the cache's accessors. The head is the library's 4-bit multiply on the listed rows: the load lays those rows
out a second time, in the layout that kernel reads (`QwenDenseDrafter.laid_out`, `weights.tile_scales`), and keeps
the copy the reference chain multiplies on beside it; on `fe-entries` it is the chain. That multiply takes a weight
whose row count is a multiple of 8, and the rows of the head are the ids the list keeps -- each once, so a list that
names an id twice holds fewer rows than entries. The row serves a list of such a count (`listed_ids_modulo_8 0`); with
any other count the head stays on its reference multiply, and the plan's table and the last line of the run say so.

The token choice is `cudnn.RowArgmaxDecode` on both checked stacks for a list of 65,536 ids -- the one width that
entry serves, and the row names it (`listed_ids 65536`): per row the lowest column of the largest logit and the id
the list holds for that column, in one launch, the bytes of the reduction and the indexed read it stands for. A list
of any other size is not that row's: the block is then those two launches of PyTorch's (`torch.argmax+lookup`). The
seeded run draws a list of a quarter of the reduced model's vocabulary, 3,880 ids, so its token choice is PyTorch's;
the recipe above makes a list of 65,536. For the same reason the plan prints the entry's row as `unverified in CI`: no
test of this repository launches that row from the sample (the entry's own tests run the entry at this width), and
a checkpoint run with such a list is where the sample launches it.

Three blocks of a pass are PyTorch's own launches on the device, on the operands they are handed and with nothing
formed on the host -- the embedding lookup, SiLU x up, and the token choice of a list of another size. They are no
reference chains and no fallbacks: the table names none for them, a recorded launch sequence can hold them, and the
last line of a run counts them apart ("on PyTorch's own launches"). The kernel check holds the lookup by its
kernel's name and what the other two launch as it holds a chain's, by family: the `fallback calls` its line counts
and the relation `fallback` of its records are the check's words for launches attributed by family, and say
nothing of the row. On every other stack, GPU class and width the
blocks of the table that a kernel serves are reference chains
(`torch_ref.attention_prepare`, `torch_ref.attention`, `torch_ref.quantize`, `torch_ref.add_norm_quantize`,
`torch_ref.quantize`, `torch_ref.linear`) on a plain cache and the token choice is PyTorch's launches, and the chain
rows serve any row count.

On the GPU classes listed below the next table the same two stacks have a kernel row in front of four more of these
chains, the blocks that take or form one scale per row:

| block | calls per pass | provider key | entry [form] | rows of a call |
|---|---|---|---|---|
| RMSNorm of the embedding rows and of the hidden rows + one quantisation per row over both | 1 | `fe.norm_pair_quant_decode` | cudnn.NormPairQuantDecode [PDL False, PDL_RELEASE False] | 1 to 1,024 |
| 8-bit multiply, a scale per weight row and per row of the step | 5 | `fe.fp8_projection_decode` | cudnn.Fp8ProjectionDecode [SCALE_FORM per_channel_row, TMEM_COLS 32, PREWAIT_WEIGHTS True, HOLD_TMEM True, PDL False, PDL_RELEASE False] + one of 5 forms, by call site | 1 to 32 |
| (residual add +) RMSNorm + quantise per row | 2 | `fe.add_norm_quant_decode` | cudnn.AddNormQuantDecode [PDL False, PDL_RELEASE False] + one of 2 forms, by call site | 1 to 1,024 |
| gate + quantise per row | 1 | `fe.attention_gate_row_quant_decode` | cudnn.AttentionGateRowQuantDecode [PDL False, PDL_RELEASE False] | 1 to 160 |

These four rows name the GPU classes of `configs.DRAFT_ROW_SCALED_CLASSES`, each by its name, one line a class:

- compute capability 10.0
- compute capability 10.3
- compute capability 10.7

On a class of compute capability 10.x that is not in this list those blocks are their chains, and on 12.x every block
of a pass that has a chain is on it. No row of these four
launches inside a dependent-launch chain (`PDL False`); the one launch of a pass that waits for one of theirs is the
final norm's, a dependent launch (`PDL True`) behind the down multiply, and it waits for the end of that ordinary
launch. SiLU x up has no kernel row on any stack or GPU class: it is PyTorch's own launches, as the embedding lookup
is.
A session resolves the table twice -- at one row per sequence and at the rows of a verify step, where the body of the
first pass behind such a step runs -- and holds the two answers to one another: one row serves a block at both row
counts, each entry makes its first launch at both before the first step, and a call is served by the plan of its
rows. Where the first pass has more rows than a kernel row serves, the block is on its chain in every pass of that
session -- the multiply from 33 rows, the gate from 161.

The multiply is called at five sites and the norm + quantise at two, and the family hands each call the name of
its site (`QwenDenseDrafter.sites()`). A reference chain is one function at every site; a kernel row names a form
per site (`configs.DRAFT_PROJECTION_FORMS`, `configs.DRAFT_NORM_FORMS`), and one entry instance is built for each.
What differs between the sites (`configs.DRAFT_PROJECTION_SITES`, `configs.DRAFT_NORM_SITES`):

| block | call site | what differs there |
|---|---|---|
| 8-bit multiply, a scale per weight row and per row of the step | `fc` | weight 5120 x 10240 |
| 8-bit multiply, a scale per weight row and per row of the step | `qkv` | weight 14336 x 5120 |
| 8-bit multiply, a scale per weight row and per row of the step | `o` | weight 5120 x 6144 |
| 8-bit multiply, a scale per weight row and per row of the step | `gate_up` | weight 34816 x 5120 |
| 8-bit multiply, a scale per weight row and per row of the step | `down` | weight 5120 x 17408 |
| (residual add +) RMSNorm + quantise per row | `input` | no add: its rows are the residual stream |
| (residual add +) RMSNorm + quantise per row | `mlp` | the branch is added to the residual stream first |

`drafter.state(sequences, capacity, device)` is the cache: keys and values per position, zero at the start of a
prompt set, with no position of its own. With `page=` it is a pool of pages of that many positions with tables of
its own (`tokens=`: the rows per sequence of the first pass behind a verify step), which a session builds where a
block of the drafter's plans asks for one; a pass takes either layout at its own rows per sequence
(`cache.for_pass(rows / sequences)`), and a pool refuses a row count it has no tables for; the call behind a prompt
pass, which writes through the accessors alone, takes either at any row count (`cache.for_write`). The attention of a row
reads every position of its sequence from 0 to its
own, so a position in front that no pass wrote is read as those zeros and nothing refuses it: filling the cache over
a prompt, one body pass per position, is the caller's. A session with the drafter does it in `prefill`. A step
whose passes would write past the cache is refused before its first pass. With the copies and that cache,
`drafter.memory_bytes(sequences, capacity)` is what a loaded drafter holds on the device besides the model's
embedding table: 2.00 GiB at the published widths
with 65,536 ids, one sequence and 2,051 positions (a pool of pages holds whole pages and its tables, about 1 MB more
there: `cache_bytes`). Where a row of the plan reads the head in a second layout -- the library's multiply on
`native` -- the load holds that layout too, 20 MiB at 65,536 ids (`layout_bytes("head")`,
`memory_bytes(..., layouts=("head",))`), and the memory sentence of a run counts it. A pass on a load without its
copies is an error that names `copies=True`, and so is a second layout asked of such a load.

**What holds the pass.** The blocks on kernels are judged by the checks of a run with draft tokens, each in the
band of its row against the same block of the drafter's plan on the reference stack (the section "The verify step":
"The checks of a speculative step"; the bands of the row-scaled blocks: the paragraph "The kernel rows of a pass"
below). The attention core is held in the band of the model's attention core
(`attention_bf16_weights`: every element inside its bound against the reference chain before its rounding to bf16),
the head within one bf16 rounding, the token choice by the bytes of its ids. Every other block is its own reference
chain or PyTorch's own launches, so the tie-out of a run judges none of those.
The drafter's blocks are held to their definitions and to each other at one row and at several, and their proposals
are reported against the model's own tokens on a checkpoint; they are not compared with another implementation of
the drafter in this repository (one second evaluation of its network was made by hand, outside this repository:
it is among the runs below).

- *To their definitions* (host tests, `test/python/misc/test_model_samples_drafter.py` and
  `test_model_samples_weights.py`): the row quantiser and the joint quantiser of the two normed halves against a
  quantiser written in the test from the 8-bit format, scales and codes; the gate with its one rounding and SiLU x up
  with its two against their formulas, element by element; the multiply with a scale per row of both operands
  against a loop over the code values; the token choice on stated logits with equal columns. Those are the
  functions. The blocks that call them are held one layer up: every block of the drafter's plan, as the plan builds
  it, against the function it stands for on stated operands, and one body pass through the plan's blocks against
  the same pass written out from the functions, rows and cache, then the head block by block.
- *To each other*: a pass over 2 and over 6 rows of a sequence gives the rows and the cache of that many passes of
  one row, byte for byte, at one sequence and at two; a recording stand-in for the blocks shows what every pass of
  a step is handed, for every kept count 0 to 5: the row of the last kept token, then the pass's own output row, its
  own last proposal and the next position; and every block of a pass over two sequences gives, for each sequence,
  the bytes that sequence gives alone, its operands cut to the rows the block says it has per row of the step.
- *Against the model's tokens* (reported, no gate): the checkpoint run below, with the same pass run on wrong inputs
  beside it.

**The runs behind this section** (2026-11-17; PyTorch 2.13.0, safetensors 0.8.0; the published checkpoint, manifest
hash `95049016a247`). On the CPU, without a GPU:

- the recipe, on six `--dump-tokens` files that runs of this sample with the checkpoint wrote (three prompts,
  2026-11-12, compute capability 10.0): they hold 2,341 tokens and 342 distinct ids; the list is those 342 and the
  65,194 lowest ids not among them, and the loader read it without dropping an entry;
- the manifest above: the checkpoint holds 15 tensors under `mtp.`, all in bf16, and the list names exactly those;
  nothing was read before the load. The call as it is written above read the model's embedding table too, 2,542,796,800
  bytes equal to the shard file's; a load that was handed a table read none;
- the head: all 65,536 rows of the loaded head equal the rows of the output head in the shard file at the listed ids,
  read there by the offsets of the shard's header -- 167,772,160 bytes of packed codes and 20,971,520 bytes of block
  scales -- and the two scalars are the file's;
- the 8-bit weights: every one of the 64,512 scales and of the 424,673,280 codes, checked a second way: the scale and
  the quotient formed in fp64 and rounded once to fp32, the code against the two midpoints around its value in a
  table written from the format's definition. No row is at the smallest scale. 2,021,676 quotients are exactly the
  midpoint of two codes, and each has the even code; a multiplication by the reciprocal of the scale would have given
  another code on 207,130 elements.

And the same load on a GPU of compute capability 10.0 (a 148-SM part): every byte of the five 8-bit weights, of the
norm weights and of the head rows equals the byte the CPU made, and every scale is the same bit for bit.

**The runs of the draft pass** (2026-11-18; PyTorch 2.13.0; a GPU of compute capability 10.0, a 148-SM part shared
with other users: correctness only, by hand, with drivers that are not part of this repository).

*The seeded drafter of the reduced model, at the published widths.* A pass over six rows of a sequence gave the rows
and the cache of six passes of one row, byte for byte, at one sequence and at two. `draft` with every kept count 0 to
5 behind six rows, and behind one row, gave the five proposals and the cache of the same passes made one row at a
time. The row quantiser gave, for a stated tensor, the codes and the scales the CPU gives. Every kernel of those
calls is PyTorch's or cuBLAS's, by name: the embedding lookup is PyTorch's gather, and the id of the chosen row and
the concatenations launch other PyTorch kernels than the gather. A second run printed the same bytes.

*The published checkpoint, against the model's own tokens* (reported; no line of it is a gate of this sample). The
model decoded three prompts greedily on the cuDNN Frontend rows of the stack `native` (the rows `fe-entries` selects
today without the attention preparation's row), 70 new tokens each: the default prompt and two arithmetic word problems
whose text is not part of this
repository, 58, 117 and 78 prompt tokens. The drafter then ran over each
of them teacher-forced: one body pass per prompt position fills its cache, and from the last prompt position on every
position is one draft step of five passes behind one row, handed the model's final-norm row of that position and the
token the model chose there. The list is the one the recipe above made in the runs of 2026-11-17: the 342 ids of six
dump files, then the lowest ids; the default prompt is one of the three prompts behind those dumps, the other two are
not.

- The first proposal equals the model's next token at 167 of 207 positions (46, 56 and 65 of 69 by prompt), the
  second at 128 of 204, the third at 94 of 201, the fourth at 70 of 198, the fifth at 54 of 195. At 4 of the 207
  positions the model's token is not in the list. Had a step started at every position, the proposals would have
  kept 2.37 drafted tokens a step on average over 195 positions: none at 37 of them, all five at 42.
- The same pass with one input wrong, first proposal, same positions: the two halves in front of the first multiply
  exchanged, 0 of 207; the hidden row replaced by zeros, 8 of 207; the hidden row of the position before, 108 of
  207; the hidden row of the position after, 150 of 207. The hidden row carries the proposal and the pass reads the
  right one. A row that is one position old is still a row of the same text: half of the proposals survive it.
- The first pass over six rows -- the six rows that end at a position, the last of them kept -- gave the five
  proposals of the pass behind one row at 36 of 36 positions.
- A plain fp32 evaluation of the drafter's network on the checkpoint's bf16 tensors -- no 8-bit codes, no quantiser
  per row, written for this run from the checkpoint's layout -- gave the pass's first proposal at 200 of 207
  positions and the model's token at 166. It is not part of this repository.
- With a cache of 194 positions the loaded drafter held 2,135,219,200 bytes, which is `memory_bytes(1, 194)`.

**The kernel rows of a pass.** Four of the blocks on kernels take or form one scale per row, and their rows serve
the GPU classes they name in the stacks `native` and `fe-entries` (the second table above, and the list below it). Each of their entries
computes what its chain computes, with the roundings of a kernel:

- `cudnn.NormPairQuantDecode`, the pair of norms in front of the first multiply: both halves normed, laid side by
  side with the embedding half first, and quantised to 8-bit codes with ONE scale per row over both halves. It
  writes codes and scales; the multiply behind it reads them.
- `cudnn.Fp8ProjectionDecode` in its form `scale_form="per_channel_row"`, the five multiplies: the weight's 8-bit
  codes as the load keeps them with their fp32 scale per weight row, the operand's codes with their fp32 scale per
  row of the pass -- both scale vectors are read on the device, the weight's first -- and bf16 rows out. One entry
  instance per weight shape (the five forms of the table above: split, tile and stages per shape), and one kernel
  per row count: the entry is compiled for the rows of both kinds of pass at the load.
- `cudnn.AddNormQuantDecode` in its form `quant="e4m3_row"`, the two norm + quantise calls: at `input` it starts the
  residual stream from its rows, at `mlp` it adds the branch to the stream in place; it writes codes with one scale
  per row, formed from the row, and no bf16 rows.
- `cudnn.AttentionGateRowQuantDecode`, the gate: `attn * sigmoid(gate)` with one rounding to bf16, then codes with
  one scale per row.

Three bands judge them (`tie_out.BANDS`). The multiply is judged against the reference multiply on the bf16 copies
in `bf16_rounding_row`: within one bf16 rounding, as the model's 8-bit multiplies are in `bf16_rounding`, with the
floor of the unit -- 2^-8 of the largest value -- taken from the element's own row and not from the whole call. The
operand carries a scale per row, so a row is judged as a call of its own: a row far below another row of its call is
not judged by that row's size. The other three write codes and row scales, and a code is
only comparable under its scale: in `norm_row_fp8` and `gate_row_fp8` the twin of the entry
(`torch_ref.PreFcNormQuantizeBracket`, `AddNormQuantizeBracket`, `GateRowQuantizeBracket`) computes per element the
two bf16 values around the exact result and the distance of that result from their midpoint; a row's scale must be
the rule's scale of a row maximum those values admit, and under the kernel's own scale every code must be the code
of the nearest value, or of the other one where the result is inside the entry's stated margin of the midpoint (20
fp32 units for the norms; for the gate `2 (|gate| + 5)` units, with the subnormal term of its contract below gate
-87 and exactly the zero of `attn`'s sign from -89). The line of such a block counts the row scales that are not the
nearest values' scale and the codes that are the other value's, and fails on a scale no admitted maximum gives, on
a code of neither value and on the other value's code beyond the margin. The residual stream the norm leaves is
compared byte for byte.

One row serves a block in every pass: the paragraph "A session resolves the table twice", under the second table
above, says how the two row counts are held to one another and from which row count a block is on its chain, and
the plan table shows it. The checks of a run with a kernel row in the drafter's plan judge the drafter's blocks
under a line of their own ("the drafter's passes:"), teacher-forced like the model's, against the drafter's plan on
the stack `reference`; the kernel check holds every call of every pass to the entry's own launch facts at the rows
of that call (the first pass of a traced step has the step's rows, behind the prompt one per sequence; a row-wise
kernel's grid is its row count and the multiply is another kernel per count).

The drafter keeps the bf16 copies of its five weights on these rows too: the chains of the other stacks and the
reference of the checks multiply on them. And `--stack native` or `fe-entries` on another GPU class than compute
capability 10.0 runs these four blocks on their chains, as before.

What ran with these four rows, before the rows of the other four blocks were in the table (2026-12-15; compute
capability 10.0, 148 SMs; a shared GPU: correctness only; PyTorch
2.14.0, CuTe DSL 4.8.0, `native` with FlashInfer 0.7.2.post1). The default run with draft tokens (`--draft-tokens 5`)
on `native` and on `fe-entries`: the ids hash was the plain run's (`11bfb9f9bcf5`), and over the prompt's 25 passes
and the 10 steps of the run the four blocks were inside their bands -- the multiply at most 1.00 bf16 unit from the reference multiply in 375
calls, every row judged at its own size; of the codes the other three wrote (1,228,800 by the pair of norms, as many by the two norm + quantise calls,
737,280 by the gate) at most one per block was the other value's, inside the margin, and every row scale was the
nearest values'. The kernel check held 70 launches of a traced step on exact rows on `native` and 65 on `fe-entries`.
The cell of one draft pass on drawn operands passed at 6 and at 32 rows, at 160 rows with the multiplies on their
chain, and at 1,024 rows -- the last row count the pair of norms and the norm + quantise serve -- with the multiplies
and the gate on theirs. On the 27B checkpoint the nine calls were held to their reference blocks in two ways. The run's own checks
judged the four blocks on the checkpoint's weights: inside their bands on both stacks, the multiply at most 1.00
bf16 unit in 195 calls, row by row. And each stack answered one request twice, at three drafted tokens a step with a draft list
of 65,536 ids: once on the kernel rows, once with the four blocks selected on their reference blocks
(`--provider draft.<block>=<key>`). On `native` the two runs wrote the same 230 tokens and kept 2.48 tokens per step
in 93 steps on the kernel rows, 2.46 in 94 steps without them; on `fe-entries` the same 254 tokens, 2.72 per step in
93 steps both times. The two runs of a pair are not the same arithmetic in the drafter: the counts their steps kept
are not the same list on either stack, only close in the mean. No rate was read: the GPU was shared.

**What is not here.** The drafter has a draft pass reached from the library
(`QwenDenseDrafter.body`, `propose`, `draft`): the blocks of the tables above are kernels on the checked stacks where the tables have their row -- four entries of the package on compute
capability 10.x, four more on the classes their rows name --, the embedding lookup and SiLU x up are PyTorch's own launches, and every other block is a reference chain in every stack. A session that is handed the drafter runs its passes (`Session.speculate`, in the next
section); a run with draft tokens takes the list as `--draft-vocab FILE`, the loader as `draft_vocab=`. The drafter's table has no kernel row yet for SiLU x up, which stays PyTorch's launches, nor for the token choice of a list of another size than 65,536 ids, and none on a GPU class their rows do not name for the pair of norms in front of its first multiply, its five multiplies, its two norm + quantise calls or its gate. On `fe-entries` the attention core and the head are reference chains as well. The loader and the pass have run on the CPU and on three GPU classes, compute capability 10.0, 10.3 (a 152-SM part) and 10.7 (a 212-SM part); a class they have not
run on is uncovered, not passing. And the 8-bit weights are held to the rule above, not to the weights another
implementation makes of the same checkpoint: no such comparison is part of this repository.

## The verify step

Speculative decoding drafts a few tokens ahead and lets the model check them in one step: every sequence is fed the
token it kept last and the tokens drafted behind it -- `T` tokens per sequence at once -- and the step returns, for
each of them, the greedy token that follows it. A run keeps the drafted tokens up to the first one the model would
not have chosen, and goes on from there. This section is that step, the model's side of speculative decoding, and
the step a session makes of it and the drafter's passes (**The speculative step**, below). A run with draft tokens
runs the second (the section "Speculative decoding"); both are reached from the helper layer as well, and for a
verify step alone the caller names the tokens it is fed and how many of them are kept.

```python
decode = Session(model, text, sequences=1, stack="native")                          # one token per sequence: the decode step
verify = Session(model, text, sequences=1, stack="native", tokens=6, share=decode)  # six: the verify step, on the same load
print(decode.plan_table([verify]), file=sys.stderr)   # both plans before the load: nothing declines after it
decode.load()
verify.load()
next_ids = verify.verify(ids, accept)                 # ids [sequences, 6] -> next ids [sequences, 6], on the GPU
```

`Session(tokens=T)` resolves the provider table for `T` tokens per sequence; the rows of a step are `sequences x T`,
sequence by sequence. `verify(ids, accept)` is one such step: `next_ids[i, t]` is the greedy token after token `t` of
sequence `i`, given the tokens in front of it. `accept` is how many of the tokens behind the first the run keeps,
`0` to `T - 1` -- one number for the fixed set of sequences, so that the attention caches keep one position; the
next step then goes on `accept + 1` positions later. Which tokens to keep is the caller's rule: the method compares
nothing, reads nothing to the host and copies nothing. A session built with `tokens=` has no `prefill` and
no `step`: the decode step is a row of another plan, and a run that needs both has two sessions on one load, planned
together, as above.

The two sessions share the load and nothing else. Each has a state of its own -- recurrent state, history, caches,
position -- so a verify session starts at position 0 on a zero state, whatever the decode session has run: a prompt
prefilled through `decode` is no context of `verify`, and no error says so. What a verify session is to continue
reaches it through its own verify steps, `T` tokens at a time, keeping all of them.

**One session for a prompt and its verify steps.** A session built with `draft_tokens=k` does both: it feeds its prompt
through decode steps and then runs verify steps of `k + 1` tokens on the same state. Its plan table shows both plans,
and one memory sentence counts one state. The caller supplies the drafted tokens and says after the host read how many
were kept; handed the drafter, the session drafts them itself (**The speculative step**, below). Two sessions on one
load still share weights, never a state. How its prompt works on
that state follows the layout (**The prompt on that state**, below); how such a run is checked, and what ran, follows
the checks of a verify session (**The checks of a session that verifies behind its prompt**).

**The state.** The recurrent state after EVERY token of a step is written to a slot of its own, so the next step can
start from whichever token the run kept, with nothing copied. The slots are numbered token by token -- sequence `i`,
token `t` owns slot `1 + t x sequences + i` -- so token 0 of a sequence is its plain slot `i + 1`, and the layout of
one token per sequence is this layout at `T = 1`. The conv history of a sequence holds `T + 2` columns in its plain
slot: a step reads its three taps where the last step left them and writes the last two of them followed by its own
`T` rows. Keeping `n` tokens moves one number on the host; the kernel reads it from a constant table. An attention
layer inserts `T` positions per sequence, and token `t` attends up to its own.

**The prompt on that state.** The decode steps of the prompt of a session built with `draft_tokens=k` work on token
0 of its state of `k + 1` tokens per sequence: its slots are the plain slots, its history the columns 0 to 2, its
caches the same tensors, so the first verify step reads what the prompt left and nothing is copied.
`Session.prefill` feeds the prompt through the decode plan; `Session.verify(ids)` runs a step of the verify plan and
leaves its count open; the caller reads the greedy ids, counts the drafted tokens that equal the greedy token in
front of them (`sampling.accepted`: for several sequences the smallest count of the set, the one count that is
exactly greedy for every sequence) and says it with `Session.accept(count)`. A decode step behind a keep is not
built: `Session.step` is refused on such a session, and so is a second prompt behind its first verify step. The
capacity holds a whole window wherever a step starts: a step at position `p` needs `p + k + 1` positions, so a run
of a prompt and `n` new tokens is built with a capacity of `prompt + n + k - 1` -- its last step can start at the
last new token but one -- and a step that does not fit is a `ValueError` that names the capacity.

**Who serves it.** The block `linear_attention.step` is served by `fe.gdn_verify_fused`, `cudnn.GdnVerifyFused`: one
launch per layer for all tokens of all sequences. The step shape is a compile-time fact of that kernel, so the table
has one row per tokens count, 2 to 8, with `TOKENS` as a field of the form, for 1 to 16 sequences below six tokens per sequence and 1 to 4 from six -- the limits of the rows as they stand, kept until a wider step shape is run; eight tokens is what every form
of the entry holds on the classes it serves. A step shape beyond these is declined before the load, by name:
`cudnn.GdnVerifyFused serves 6 tokens per sequence of 2-8, sequences 1-4; this run has 5 sequences x 6 tokens per
sequence`. In the stacks `native` and `fe-entries` the row's form is `[PDL True, PDL_RELEASE True, TOKENS T]`: a dependent launch that waits for the in-projection only before it reads that launch's rows, and releases its
successor at entry. In `fe-cublas` it is `[PDL False, PDL_RELEASE False, TOKENS T]`. Neither the launch knobs nor the
tokens are in the kernel's name, which is cut in front of them: the form on the objects shows them, and the shared
memory of a thread block follows the tokens (126,512 B at six tokens and one sequence on compute capability 10.0).

Every other block is the row its own ranges give at `sequences x T` rows, as at any other row count. At one sequence
of six tokens the norm entry, the in-projection entry (compute capability 10.0, 10.3 and 10.7), the fused gate / up entry (the
8-token tile) and the attention gate entry keep their rows; at 16 sequences of five tokens -- 80 rows -- the
in-projection (rows 1-32) and the gate / up step (rows 1-64) are on their fallback rows, printed with their reasons.
The attention preparation keeps its row as well, one launch for all `sequences x T` rows of the step, each row at its
own position and slot; the attention core is the library's kernel in `native`, one launch for all rows of the step,
and a reference chain in `fe-entries`, called once per token.

**The out-projection.** In a decode step a library multiply serves the out-projection of every layer. In a verify step the 8-bit projection kernel serves the out-projection of a linear-attention layer -- the kernel of
the in-projections, at the weight shape 5120 x 6144 -- and keeps the library multiply for an attention layer's. So the
block has rows of `fe.fp8_projection_decode`, `cudnn.Fp8ProjectionDecode`, for a step of several tokens per sequence
alone, in the stacks `native` and `fe-entries`, and such a row serves one of the block's two call sites: the
linear-attention layers' call (`linear_attention.out`). The attention layers' call (`full_attention.out`) it hands on
to the next row: the library's multiply in `native`, the multiply over a copy in `fe-entries`. A plan of a verify step
then prints the block once per call site (the 64-layer model, `native`):

```text
projection.fp8.out at linear_attention.out  48       cuDNN FE    cudnn.Fp8ProjectionDecode                    rows 2-8 of 2-16 of a step of several tokens per sequence, the linear-attention layers' weight 5120 x 6144  none
projection.fp8.out at full_attention.out    16       FlashInfer  flashinfer.gemm.bmm_fp8                      any row count, weight 5120 x 6144                                                                           none; unverified in CI
```

The split of this kernel follows the rows of the step (sequences x tokens per sequence), and a split is fixed per entry instance, so every range is a row of its own (`VERIFY_OUT_ROWS` in `configs.py`):

| GPU class | rows of a step | K slices, weight tile, ring stages, token tile | launch: grid, block, shared memory of a thread block |
|---|---|---|---|
| compute capability 10.0 | 2 to 8 | 2, 64, 11, 8 | (80, 2, 1), (256, 1, 1), 103,808 B |
| compute capability 10.0 | 9 to 16 | 4, 64, 7, 16 | (80, 4, 1), (256, 1, 1), 84,352 B |
| compute capability 10.0 | 17 and more | -- | the multiply over a copy at both call sites: no row of the entry holds that many rows on this class |
| compute capability 10.3 and 10.7 | 2 to 8, 9 to 16, 17 to 32 | 4, 64, 7, and 8, 16, 32 | (80, 4, 1), (256, 1, 1), and 71,040 B, 84,352 B, 110,976 B |

A row states the kernel whole, so the entry never runs on its own pick: `[SPLIT_K 2, MMA_M 64, STAGES 11, TOKEN_TILE
8, TMEM_COLS 32, PREWAIT_WEIGHTS True, HOLD_TMEM True, PDL True, PDL_RELEASE True]` for 2 to 8 rows, with the weight's
shape at its call site (`OUT_FEATURES 5120, IN_FEATURES 6144`). The token tile follows the row count in the entry -- the smallest of 8, 16 and 32 that holds the rows -- and the entry takes it as a floor of its
form. A row names the tile of its range, so that the call log of a step shows the row count a call was made with: an
instance that is handed twelve rows states the 16-row tile, and the kernel check names it against the row. The
tensor-memory columns and their release (`TMEM_COLS 32`, `HOLD_TMEM True`) are performance fields of the entry, which the row states like every other field. The kernel is launched as a dependent
of the fused verify step, which releases the launch after it at entry: it starts under that kernel, streams its weight
and waits for it right before it reads the 8-bit codes; it releases its own successor after its last weight issue, and
the norm in front of the MLP waits before it reads the rows.

The two ranges of compute capability 10.0 are two byte classes of the entry: the out-projection of a step of 8 rows
and of a step of 9 are not the same bytes, by the split of each range. Inside a range the entry writes a
row's bytes alone as among the others, and the batch-invariance check gates it there on compute capability 10.0 (one
sequence alone runs on the entry instance of its step's range). The rows of compute capability 10.3 and 10.7 claim
what the entry admits; the entry's page lists this weight shape as unverified on those classes, where the rows have
run in the verify cells of this repository's tests alone (2026-12-15: steps of 6, 12 and 24 rows) and the
batch-invariance check does not gate them. By provider, a verify plan of `fe-entries` with such a row counts what the decode plan
counts on compute
capability 10.0, 10.3 and 10.7 -- cuDNN Frontend 7; fallbacks 4 (cuBLAS over copies 3, PyTorch chains 1) -- because the two 8-bit
projections count as one kind of block per provider and both providers have one there already. A plan of `native` counts FlashInfer 4
beside them at either step shape, and one fallback row fewer per library row.

The kernel multiplies on the stored 8-bit weight, and the load keeps the forms of this block per call site: the
codes of the linear-attention layers' out-projections for a plan with such a row, the bf16 copies of the attention
layers'. A run whose every plan is such a verify plan holds no copy of the linear-attention layers' out-projections
(2.8 GiB on the published model; their codes are 1.4 GiB), and the reference of its checks reads copies made from the
stored bytes, one call at a time. A run in which a decode session shares the load -- the snippet above -- keeps what
both plans read: the codes for the verify plan and the copies for the decode plan. The codes kept beside the copies
add about 1.9 GiB to the memory sentence of the published model: their 1.4 GiB and their share of the working memory.

**What the kernel table of a verify plan counts** (stack `fe-entries`, the 64-layer model, compute capability 10.0 with
148 SMs, one sequence of six tokens):

```text
per step: 387 launches on 9 exact rows, checked one by one in the wiring order; the launches of 97 fallback calls and of the host path are attributed by family
```

A verify step has other kernels than a decode step in two places: the fused step is the verify kernel, and the
out-projection of a linear-attention layer is the projection entry's where the decode step has a library multiply. The
97 block calls on fallback rows are the 64 down multiplies, the 16 calls of the attention core, the 16 out-projections
of the attention layers and the output head. On `native` those are the library's rows, and a run prints:

```text
per step: 484 launches on 13 exact rows, checked one by one in the wiring order; the launches of 0 fallback calls and of the host path are attributed by family
```

The launches of the drafter's passes are not part of the table: a traced step of a session with a drafter holds them
in front of the model's, and the kernel check attributes them like every launch. An entry of a pass is held to what
it states for the rows of its call: the body of the first pass runs at one row per sequence behind the prompt and at
the rows of a verify step behind one, so its sites carry the entry's facts at both row counts and a traced call is held
to those of the rows it logged.

**The checks.** A verify session is checked by the checks of every run (`tie_out.run_checks`), on its own steps:
replay; every provider block against its reference, teacher-forced; the greedy tokens against the reference stack,
which runs the same verify steps; one sequence alone against the sequence among several, with its `T` rows; the
kernel check. The reference of the verify block is `T` reference decode steps, each started from the state the
kernel left for the token before it: the block's line then says, token by token, that the state the kernel wrote
for a token is one decode step on from the state it wrote for the token before -- which is what "the state of the
kept tokens" means for every number of tokens a run may keep -- in the band of the decode step (`gdn_step`: a cell is
one value head of one sequence over the tokens of its steps).

And it is held against the decode steps themselves (`tie_out.verify_checks(verify, decode)`): the token stream of a
run of decode steps goes through verify steps that keep 0, 1, .., `T - 1` tokens in turn, so every count is kept at
least once and every step after the first starts from a state a partial keep left. Every row of every step is then
compared with the decode step of the same token (`tokens`: the greedy tokens and the logits, by the family's logits
band), and after every step the state the verify run stands on is compared with the state of the decode steps of
the kept tokens (`kept state`). A linear-attention layer whose history taps are the same bytes in both runs was fed
the same rows by both: there the recurrent state is gated by the state rule of the band. A layer that was fed other
rows -- a block in front of it is another kernel at another row count -- is printed, not gated; with no layer gated
the line is `REPORTED`.

On compute capability 10.0 (a 148-SM part), on the cuDNN Frontend rows of the stack `native` -- the rows `fe-entries`
selects today without the attention preparation's row; these runs were made before the stack had its library rows --,
the two-layer seeded model: at every step
shape that ran up to 32 rows -- 2, 6, 8, 9, 12, 16, 18, 24, 28 and 32 rows -- every greedy token of the verify steps was
the decode
steps', and the recurrent state of the kept tokens was within the band (at one sequence the same bytes); the kernel
check passed with the verify kernel in the shape its entry states and, at one sequence of six tokens, with 13 launches of a step on exact rows. Up to 16 rows the verify session runs the out-projection of the linear-attention layer on its kernel and the decode
session on a multiply over a copy, which rounds its unscaled sum and the scaled result where the kernel rounds once:
there the logits of the two runs were one bf16 unit apart at most, inside the family's band of 4, and the keys and
values an attention layer cached were not the same bytes -- printed, not gated, because the layer was fed other rows.
From 17 rows both sessions multiply over a copy: at three sequences of six tokens and at four of six, seven and eight
the logits and the caches were the same bytes again, and at nine and 16 sequences of two tokens the logits were within
half a unit (a multiply over a copy is another library kernel at another row count). At 16 sequences of three, four
and five tokens -- 48, 64 and 80 rows -- every greedy token was the decode steps' as well, and the kept state was
printed, not gated: from 33 rows of a step the in-projection is a multiply over a copy in the verify session and its
entry in the decode session of 16 sequences, so the linear-attention layer was fed other rows. The entry was inside
the band of the reference multiply at the first and the last row count of both ranges --
one sequence of two tokens and of eight, three of three, two of eight -- with one bf16 unit on fewer than 0.05 % of
the elements, and each sequence alone wrote the bytes it wrote among the others. At two and three sequences, on a
part of this SM count, the verify entry takes another form than at one sequence and at four: one thread block per
value head and sequence, each on an SM of its own, with 224,672 B of shared memory at six tokens and 231,744 B at
eight, the largest step that form holds. These are the runs of one GPU class. With its library rows the stack ran
seven of these step shapes on 2026-11-18 (PyTorch 2.14.0, FlashInfer 0.7.2.post1; the attention preparation on its
reference chain) -- one sequence of two, six and eight tokens, two and four sequences of six, four of eight and 16 of
two --: every greedy token of the verify steps
was the decode steps', the recurrent state of the kept tokens was within the band, and the kernel check passed, at
one sequence of six tokens with 17 of the 20 block calls of a step on kernels.

**The checks of a session that verifies behind its prompt.** `tie_out.speculative_checks(session, decode)` holds a
run of a session built with `draft_tokens=` against decode steps of the same tokens, line by line. It replays what
the session recorded -- its prompt, the windows it verified, the counts it kept -- from a zero state, and feeds the
decode session the kept tokens beside it. `tokens`: every kept row against the decode step of its position, by the
family's logits band, and the greedy rule of the loop -- every window starts with the greedy token kept last, every
kept drafted token is the greedy token in front of it. `kept state`: as for a verify session, above. `position`:
after the prompt and after every step the session stands where the decode steps stand and on the token the step
kept, and the session's own run ended there -- integers. `prompt`: after the prompt, what every layer stands on and
the logits of every prompt step are the decode session's bytes. `recorded`: the ids and logits of every step the
session recorded of its own run are the replay's bytes, so what the other lines judge is the run the session's own
methods ran. `bytes`: the logits of every kept row and every layer after every step are the decode session's bytes.
`rejected rows`: a second replay with other tokens behind the kept ones leaves the kept rows and the standing state
byte-identical. `acceptance`, for a scheduled run -- one whose drafted tokens are built so that a correct step keeps
a stated number of them (`tie_out.forced_drafts`): every step kept the count it was scheduled to keep, and every
count was kept. The schedule is held in the steps in front of the first near-tie among the compared rows: with that
near-tie in the first step no step is held to it, and the line is `REPORTED`, never `PASS`, and still fails on a
count that was never kept. `position`, `prompt`, `recorded` and `rejected rows` cannot fail by rounding and are gated on every
stack. `bytes` is gated on the stack `reference`, where a verify step is that many decode steps of one chain, and
`REPORTED` on a provider stack, where the two kinds of step launch other kernels for some blocks. On a checkpoint,
which declares no logits band, `tokens` is `REPORTED`: how many kept tokens equal the decode steps' and the first
that differs, with its sequence where there are several. The comparison is made once per run, on the session as its
run left it, and leaves it reset with its records. The session's own checks then replay the whole recorded run from
a zero state -- the prompt's decode steps under the block check of the decode plan, the verify steps under the block
check of the verify plan -- and its traced pass replays the prompt in front of the profiler and holds the verify
steps alone.

What ran (compute capability 10.0, 148 SMs; a shared GPU: correctness only). These are runs of 2026-11-17: `native`
selected the cuDNN Frontend rows then, the rows of `fe-entries` today without the attention preparation's row, and what
this passage states for `native` --
memory, launches, coverage -- is of those rows unless a sentence names the library rows. The seeded two-layer model, one
sequence,
five drafted tokens, a prompt of 8 tokens, 32 new tokens through 10 verify steps whose drafted tokens were scheduled to
be kept 0 to 5 in turn: on `native`, `fe-entries` and `fe-cublas` the 32 tokens were the plain session's; `tokens`
passed with 31 of 31 kept tokens equal to the decode steps' and the logits within 1.00 bf16 unit, inside the band of 4;
`kept state` was gated in the linear-attention layer; `position`, `prompt`, `recorded`, `rejected rows` and
`acceptance` passed; `bytes` was reported (on `native` 0 of 31 kept rows were the decode steps' bytes); the launches
and copies of every prompt step were those of a plain session's step in the same process; replay, the blocks of both
kinds of step and the kernel check passed, on `native` and `fe-entries` with 13 of the 20 block calls of a verify step on kernels: these were the runs
of 2026-11-17, in which both stacks selected the cuDNN Frontend rows. With its library rows, the attention preparation
on its reference chain as before, `native` passed the same lines on 2026-11-18 with 17 of the 20 block calls of a verify step on kernels. On `reference` every
line passed, `bytes` included, and the run ended in `RAN`. One sequence of two and of eight tokens, four layers, and
two sequences of six tokens (each with its own tokens, one count: the smallest) passed on `native` as well, and so did
the ends of the sequence range of such a session: four sequences of six tokens and 16 of two.

In one process on `fe-entries`, fourteen wrong loops each failed the line that is there for them. Three of them -- the
position moved by the kept count alone, another attention cache for the prompt, a row that attends over the whole
window -- passed `tokens` and `kept state` while they failed `position`, `prompt` and `rejected rows`. Four are wrong in
a method of the session itself, where the family's step is right -- `accept` does not tell the state which token was
kept, `accept` moves the position by the kept count alone, a step that is given its count does the same, the prompt is
fed to a state of its own -- so the comparison's replay held on `tokens`, `kept state`, `prompt` and `rejected rows`,
and each failed `position` or `recorded`. The forgotten count also ran on `fe-cublas`, where the kept state of no
layer was gated for it: `position` failed it there.

The run of `native` asked for about 3.6 GiB, reserved 3.6 GiB and grew the device by 3.8 GiB. At 16 sequences of two
tokens the run asked for about 3.6 GiB, reserved 4.3 GiB and grew the device by 4.4 GiB: the comparison keeps what the
session stands on after each step it replays -- 21 steps of 16 sequences in that run -- until its second replay has
ended, and the memory sentence does not count that.

On the published checkpoint (`native` on 2026-11-17, the rows `fe-entries` selects today without the attention
preparation's row; one sequence of six tokens,
the default prompt of 58 tokens through
`prefill`, then 10 verify steps fed a plain run's 32 new tokens with scheduled counts): `position`, `prompt`,
`recorded` and `rejected rows` passed; `kept state` was gated in 1 of 48 linear-attention layers; `tokens` was reported --
30 of 31 kept tokens were the decode steps' greedy tokens on the same tokens, the first that differs
kept token 13; replay, the blocks of both kinds of step and the kernel check passed, with 370 of the 484 block calls of a verify step on kernels. The sentence asked for about 40.0 GiB, PyTorch reserved 38.9 GiB and the device grew by
39.0 GiB, the GPU otherwise empty.

**The speculative step.** `Session.speculate` runs one step of speculative decoding: the drafter's passes, one
verify step, one host read. It is the step of a run with draft tokens, and is reached from
the library too. The drafter's
cache is filled by one pass of the drafter per prompt position, at one row. 

```python
from model_samples import Session, sampling

plain = Session(model, text, sequences=1, stack=stack, device=device, capacity=positions, checkpoint=checkpoint)
session = Session(model, text, sequences=1, stack=stack, device=device, capacity=positions, share=plain, draft_tokens=5, drafter=drafter)
print(plain.plan_table([session]), file=sys.stderr)  # every plan resolved; the plain table, one memory sentence for the run
plain.load()  # the model's weights are read here, once
session.load()  # the drafter is loaded here, with the model's embedding table
new = session.read(session.prefill([prompt]))  # the prompt: decode steps, and the drafter's passes over it; the first new token
while len(new) < limit:
    step = session.speculate()  # five passes of the drafter and one verify step of six tokens; nothing is read
    ((window, greedy),) = session.read(step)  # the ONE host read of the step
    kept = sampling.accepted(window, greedy)  # 0 to 5: the drafted tokens the model would have chosen itself
    session.accept(kept)  # the state stands at the last kept token; nothing is launched or copied
    new += greedy[: kept + 1]  # the tokens of this step: text can go out here, before the next launch
```

These lines share one load between the two sessions: the plain session reads the model's weights, once, and is what
the checks hold the loop against (`tie_out.speculative_checks`); the session with the drafter runs on them
(`share=plain`) and keeps the drafter's weights and its cache. `checkpoint`, `model` and `drafter` are those of the
loader's call in the section "The checkpoint's drafter". The session that loads is handed the checkpoint
(`checkpoint=`): a session that is handed none draws seeded weights, and the drafter of a checkpoint is refused
there, by name, where the session is built -- `checkpoint` is `None` for the seeded pair
(`QwenDenseDrafter.seeded(model)`). A drafter of another model's widths is refused there as well, by the first
width that differs. `text` is the tokenizer (`TextIO`), `stack` and
`device` a session's, `sys` the standard module, `prompt` the ids of one prompt, `limit` the new tokens asked for,
`positions` at least the prompt, the new tokens and four more: the last window reaches that far. The first
`plan_table` resolves every plan of the run and prints the plain session's table and one memory sentence for the
whole run, the drafter in it; `session.plan_table()` prints the session's own three tables. A session with a drafter
stands alone as well, without `share=`: it then loads the model itself. The loop reads the device once per step.
`drafter=` needs `draft_tokens=`, and a session with a drafter serves one sequence: one request, as the drafter rows
are for. On `native` the four library rows serve the decode steps of the prompt and the verify step of such a
session as they serve a plain run, and the drafter's passes call two of them, the attention core's and the output
head's (the section "The checkpoint's drafter"): on compute capability 10.x the session
needs FlashInfer at a validated version, and without it `plan_table` declines before anything is loaded, by the
sentence of the section "The rows a library serves"; `fe-entries` runs the same session on the cuDNN Frontend rows.

A step, in order. `speculate` hands the drafter what the step before left on the state: every final-norm row of
that step, by reference (`state.hidden`), and the greedy token after each (`state.greedy`); the position of its first
row; and how many drafted tokens the run kept of it, one host integer. The first pass runs over all those rows and
writes the drafter's cache at their positions; the row of the last kept token goes to the head; every later pass runs
at one row on the drafter's own row and proposal. The window is the greedy token the run kept last and the proposals,
one concatenation; then one verify step; then the pair `[sequences, 2, tokens]` -- the window, and the greedy token
after each of its tokens -- which the caller reads. A step launched from Python compares nothing: the count is the
caller's, from that read (`sampling.accepted`, `accept`). A replayed verify step forms the same count on the device
and moves on by it ("The recorded verify step"); the caller still reads the pair and says the count, which is then
held to the rule on that pair. The first step of a run has no verify step in front of it, so its first
pass runs at one row per sequence, over the last prompt position; from the second step on it runs at `S x T` rows.
A step that keeps fewer tokens than were drafted leaves the drafter's own rows in its cache behind the last kept
position; the first pass of the next step writes those positions again, from the model's rows, before a row reads
them. With `force=` (`[sequences, draft tokens]` int32 on the GPU) the step verifies drafted tokens of the caller's
in the place of the drafter's: the drafter runs all the same, and its own proposals are in the record
(`session.record.proposals`). On a session with a drafter `verify` is refused: a verify step without the passes in
front of it would leave the drafter's cache without its positions.

The plan table of such a session (`session.plan_table()`) has a third table under one line -- "the drafter: 18
block calls a pass; the first pass of a step behind a verify step runs at S x T rows, every other pass and every
pass over the prompt at S rows; every row of this table serves both row counts of this run" -- and the one memory sentence counts
the drafter: what its load and its cache hold (`memory_bytes`) and the working memory of a pass on reference blocks,
an allowance of twice the largest chunk of a weight a reference multiply converts to fp64 at a time
(`working_bytes`: 1.33 GiB at the published widths). At the
published widths with 65,536 ids and 2,051 positions the drafter adds 3.3 GiB: a run of a plain session and such a
session asks for about 32.8 GiB on `native` (compute capability 10.0, where its library rows keep the weights of the
down multiplies, the out-projections and the output head on their stored codes), about 43.6 GiB on `fe-entries` and
about 61.2 GiB on `fe-cublas`, where the same run without a drafter asks for about 29.5, 40.2 and 57.9 GiB. These are
arithmetic on stated facts; a measured run is below.

**The checks of a speculative step.** The blocks of the drafter that a provider's kernel serves are judged by the
block check of every run (`tie_out.run_checks`), on a line of their own -- `blocks  the drafter's passes: ...` --
over the passes of every judged step: each against the same block of the drafter's own plan on the reference stack, in
the band of its row (the per-row quantisation: the bytes of the codes and of the scales; the row-scaled blocks: the
paragraph "The kernel rows of a pass" above). A drafter whose plan is
reference chains alone has no such line: the block check judges none of them. `tie_out.speculative_checks` holds a
session with a drafter by two more lines.
Beside its replay it
writes the drafter's passes out a second time from books of its own: the kept tokens of the
run in order and, per kept position, the model's final-norm row of it. A position gets its pass when the token that
follows it is known -- a prompt position at one row, the positions a verify step kept in one call of that step's rows,
as the session launches them (a library's attention states no equality between its kernels at two row counts, and
these lines hold bytes); the passes of a step are then the head on the last of those rows and, for every later draft,
the body on the row and the proposal of the pass before, one position further. `drafter cache`: after the passes of
every step, the session's drafter cache up to the last kept position is that second run's, byte for byte -- it sees
the rows, tokens and positions of the first pass of a step and of the passes over the prompt. `draft proposals`: the
proposals the session's own run recorded for every step are that second run's -- it sees the row a step goes on
from and what every later pass is handed. Both runs call the same blocks: the two lines hold what the passes of a
step are handed, not the arithmetic of a block, which the tests of the section above hold. The session's own
checks replay the run with the passes and hold the proposals beside the ids and logits (`replay`). Its traced pass
holds whole steps as `speculate` runs them, fed the recorded drafted tokens: the sites of such a step are, for every
pass, the drafter's wiring with the pass's number in the place of the layer, then the model's, and the kernel check
holds the embedding lookups and the entries of the passes in that order -- every pass's, then the model's --, an entry
of the first pass at the rows of its call, attributes everything else a pass
launches to the drafter's fallback rows, and holds the model's part to the verify plan as before. The report of such a session has two acceptance lines: `kept tokens per step X.XX of 6 (1 + accepted drafted tokens /
steps), n steps; kept 1: .., .. 6: ..` and `accepted per draft: 1: x of n, 2: y of x, ..` -- per drafted token the
steps that kept it among those that kept the one before. A run whose steps verified drafted tokens of its caller's
prints `scheduled, not measured (reduction)` in their place. The rate line reads "not printed while blocks of the
drafter run on reference chains (kept tokens per step: the acceptance line)": a pass multiplies in fp64 on copies, and a rate
of such a loop would be read as a speed. The bytes of a step are stated: the verify step's arithmetic at its tokens
per sequence -- every weight once, six embedding rows, one recurrent state read and six written, three history
columns read and eight written, the caches up to the step's last position -- and a draft pass's, five times.

What ran (2026-11-18; compute capability 10.0, 148 SMs; a shared GPU: correctness only; `native` with its library
rows in PyTorch 2.14.0 with FlashInfer 0.7.2.post1, every other stack in PyTorch 2.13.0; the attention preparation on
its reference chain on every stack). The seeded
two-layer model with its seeded drafter, one sequence, five drafted tokens, a prompt of 8 tokens and 32 new tokens
through 10 steps of `speculate(force=)` whose drafted tokens were scheduled to be kept 0 to 5 in turn: on `native`,
`fe-entries` and `fe-cublas` the 32 tokens were the plain session's, and what the drafter proposed in those steps was
recorded beside the tokens they verified; every gated line of the comparison passed, `drafter cache` and
`draft proposals` in 10 of 10 steps; replay with the proposals and the blocks of both kinds of step passed; the
kernel check passed over 10 traced steps -- the embedding lookup of every pass and the model's in the wiring order,
everything else the passes launch attributed to the drafter's fallback rows -- with 17 of the 20 block calls of the verify step on kernels on `native` and 13 of the 20 on `fe-entries`; the acceptance line read "scheduled, not measured (reduction)"; and a second prompt set
behind `reset(fresh=False)` gave the ids, the kept counts and the proposals of the first. On `reference` every line
passed and the run ended in `RAN`. One, three and seven drafted tokens and the four-layer model passed on `native`
as well.

In one process on `native`, twenty-one runs with one thing wrong each, between two runs of the tree as it is. A
first pass one position off, the pass of one prompt position left out, a drafted token where the kept one belongs
and the rows of an older step each failed `drafter cache`; the row select at row 0, a later pass fed the model's row
again, fed the proposal of two passes before, or one position off each failed `draft proposals` and passed
`drafter cache`; in all eight the ids were the plain session's and `tokens`, `prompt` and `rejected rows` passed. A
second lookup in the model's table inside a pass, a copy between two exact rows of the model and the pair read
twice each failed the kernel check with its own sentence. A forgotten kept count, a position moved by the count
alone, a row that attends over the whole window and a count taken from the schedule failed the lines that are there
for them, as they do without a drafter. So did three ways of feeding the prompt to something the verify steps do
not stand on -- a state of its own for the model's layers, another attention cache, another view of the history
columns: each failed `prompt` and passed `drafter cache` and `draft proposals`. With the whole state apart, the rows
a drafter reads among it, the session was refused at its load, by name: its warm-up step found no row behind its
prompt step. A drafted token emitted by the caller failed no line of the comparison --
the window of the next step is the session's -- and showed in the ids against the plain run's. A replay without the
prompt was refused by name: such a session has no step in front of its prompt.

On the published checkpoint (the cuDNN Frontend rows -- the rows `native` selected when this run was made and
`fe-entries` selects today without the attention preparation's row, with every block call of the drafter on its
reference block; PyTorch 2.13.0 --, one sequence, five drafted
tokens; the default prompt, 58 tokens through
`prefill`; then the loop above on the drafter's own proposals until the end token or 256 new tokens; the draft
vocabulary of this README's recipe as the runs of the section above made it -- the 342 ids of six dump files, then
the lowest ids; the default prompt is one of the three prompts behind those dumps): the loop ended at the end token
after 204 new tokens in 63 steps and kept 3.22 tokens a step (1 + 140 accepted drafted tokens / 63 steps, every step
counted in full); 14, 11, 11, 9, 10 and 8 steps kept one to six tokens; the first drafted token was accepted in 49
of 63 steps, the second in 38 of those 49, the third in 27 of 38, the fourth in 18 of 27, the fifth in 8 of 18. It
is a figure of this list and this prompt, reported; no line of it is a gate of this sample. The same loop with
the passes handed something else (reported): zeros in the place of the hidden row kept 1.04 tokens a step, the
hidden rows of another text 1.05, the two halves in front of the first multiply exchanged 1.00 -- without the
model's row the drafter adds next to nothing --; a later pass fed the model's row again kept 2.48; a later pass one
position off kept 3.25, as many as the loop itself: acceptance does not see that shift, `draft proposals` does. On
the first 16 steps `drafter cache`, `draft proposals`, `position`, `prompt`, `recorded` and `rejected rows` passed;
`tokens` was reported -- 38 of 46 kept tokens were the decode steps' greedy tokens on the same tokens, the first
that differs kept token 13 -- and the loop's text is another text than a plain run's from its 14th new token on: a
verify step and a decode step launch other kernels for some blocks, and a greedy run follows its first other token.
Replay with the proposals, the blocks of both kinds of step and the kernel check over 6 traced steps passed, with
370 of the 484 block calls of the verify step on kernels. The sentence asked for about
43.3 GiB, PyTorch reserved 40.0 GiB and the device grew by 40.2 GiB, the GPU otherwise empty.

With its library rows `native` runs three multiplies on other kernels -- inside the band of the reference multiply,
not to the bytes of a multiply over a copy -- and a greedy run on a checkpoint follows its first other token: the
plain run of the default prompt is another text there, and so is the loop. The same loop on `native` (PyTorch 2.14.0,
FlashInfer 0.7.2.post1; the attention preparation on its reference chain, and every block call of the drafter on its
reference block) ended at the end token after 231 new tokens in
71 steps and kept 3.27 tokens a step (1 + 161
accepted drafted tokens / 71 steps); 9, 16, 20, 9, 7 and 10 steps kept one to six tokens; the first drafted token was
accepted in 62 of 71 steps, the second in 46 of those 62, the third in 26 of 46, the fourth in 17 of 26, the fifth in
10 of 17. With the passes handed something else it kept 1.05, 1.04 and 1.00 tokens a step, 2.58 with a later pass
fed the model's row again and 3.31 with a later pass one position off. On the first 16 steps `drafter cache`,
`draft proposals`, `position`, `prompt`, `recorded` and `rejected rows` passed; `tokens` was reported -- 39 of 45 kept
tokens were the decode steps' greedy tokens on the same tokens, the first that differs kept token 17. Replay with the
proposals, the blocks of both kinds of step and the kernel check over 6 traced steps passed, with 451 of the 484 block calls of the verify step on kernels, the 16 out-projections of the attention layers on the library's own CUTLASS multiply. The sentence asked for about
32.2 GiB, PyTorch reserved 28.8 GiB and the device grew by 28.9 GiB, the GPU otherwise empty. The drafter's blocks
are not compared with another implementation of the drafter in this repository.

**Memory.** The memory sentence of a verify plan counts the state of its step shape -- a recurrent state per
(sequence, token), `T + 2` history columns per sequence -- beside the flat working memory of every plan of the
reduced models. The figures of this paragraph are those of the runs on the cuDNN Frontend rows, above. Up to 32 rows of
a step PyTorch reserved between 0.5 GiB less and 0.1 GiB more than the sentence said: one sequence of six tokens, with
the decode session on the same load, asked for about 3.6 GiB, reserved 3.6 GiB
and grew the device by 3.8 GiB; the verify session alone, which keeps the out-projection of the linear-attention
layer on its codes without a copy, asked for about 3.5 GiB, reserved 3.6 GiB and grew the device by 3.8 GiB; three
sequences of three tokens, with the decode session on the same load, asked for about 3.6 GiB, reserved 3.1 GiB and
grew the device by 3.3 GiB -- half a GiB below its sentence, in each of its runs; every other step shape up to 32
rows reserved 3.6 GiB. Beyond 32 rows the sentence of that day was short, as it was
for a decode plan beyond 33 sequences: 16 sequences of three, four and five
tokens -- 48, 64 and 80 rows -- asked for about 4.0, 4.0 and 4.4 GiB, reserved 4.3, 5.6 and 7.0 GiB and grew the
device by 4.5, 5.8 and 7.1 GiB, 0.5 to 2.7 GiB more than the sentence said. Since 2026-11-21 the sentence counts
what the checks of a session hold for every sequence beyond the first, a session of several tokens by its rows (the
section "Support per GPU class" has the count, its reach and the runs); the figures of this paragraph are those of
their day.

**What the entry states about one sequence alone.** `cudnn.GdnVerifyFused` is replay-identical, and it states no
batch invariance between one sequence and several: one sequence takes another association of the gated norm's sum
than two and more, so the last bits of its output may differ by design (`docs/operations/determinism.md`: "Replay
only"). The rows therefore gate no batch invariance on this block; a run with more than one sequence prints whether
the bytes were equal and, beside it, this statement.

**What is not here.** Kernels for every block of the
drafter: where no kernel row serves a block of its passes it is a reference chain -- on `native` four of the thirteen blocks on a class of compute capability 10.x that the drafter's four row-scaled rows do not name and ten on 12.x, on `fe-entries` two where those rows name the class, six on another class of 10.x and ten on 12.x --, and an ordinary run with
draft tokens prints no rate; the performance mode reports one, as an orientation figure wherever a step of its timed requests was launched from Python, and says why. A drafter at more than one sequence. Without a drafter nothing decides how many tokens to keep:
the caller says it. One count
per step for all sequences: a step that keeps another number of tokens per sequence needs a position per sequence
in the attention blocks, which is not built. A decode step behind a keep: a session built with `draft_tokens=`
feeds decode steps for its prompt alone, in front of its first verify step. The report of a verify session
(`Session.report()`) states its step timings and its traced pass
and says of three lines that they are not stated -- the first-token line (nothing is prefilled through verify
steps), the rate (a step is not one token), and the bytes of a step (the family's arithmetic is the decode step's:
one embedding row, one recurrent state and three history columns per sequence). A session built with `draft_tokens=`
states its first-token line and prints no rate -- its drafted tokens are its caller's -- and the bytes of a step of
such a session are not stated either. With a drafter it states the bytes of its step and its acceptance. The
kernel check and the coverage line of such a session are about its verify
steps: the decode steps of its prompt are replayed in front of the traced window and their kernels are not observed,
which the run says beside its kernel verdict; what they launch was compared with a plain session's step in the runs
above, by the driver of those runs. In `fe-entries`, the attention core, the attention
layers' out-projection and the MLP's down multiply, which `native` runs on the library's kernels. Recorded passes
of the drafter on a class where its blocks run on reference chains: the verify step and the prompt's decode step are
recorded and replayed there, the drafter's passes are launched from Python. A verify step of more than eight tokens per sequence, of more than 16 sequences, or of more than 4 at six tokens
and more: declined by name. The verify step
has run on compute capability 10.0 and, in the GPU cells of this repository's tests (2026-12-15: steps of 6, 12 and
24 rows on the stack `fe-entries`), on 10.3 and 10.7; every other class is uncovered, not passing. On 10.3 and 10.7
the batch-invariance check does not gate the rows of the out-projection, and the entry's page lists their weight
shape as unverified there.

## Speculative decoding

`run.py --draft-tokens N` runs speculative decoding with the checkpoint's drafter in one process, for one request; `--speculative-config JSON`
takes the object a client sends in the flag's place. The
prompt goes through decode steps; then every step is the drafter's passes -- N of them, five in the commands of this page -- ONE verify step of the
drafted tokens behind the token the run kept last, one host read, and the acceptance on the host: the loop keeps a
drafted token while it equals the greedy token of the row in front of it. The drafter is the one of the section "The
checkpoint's drafter", on the rows of its own table for the run's stack and GPU (four of its blocks on kernels of
cuDNN Frontend on the checked stacks, eight on the GPU classes the rows of the other four name, on `native` its attention core and its head on calls of FlashInfer, the others on reference chains or on PyTorch's own launches); the step is
`Session.speculate` of the section "The verify step". The loop itself is in the program.

```bash
python samples/models/run.py --draft-tokens 5                      # the stack native: 2 layers, seeded weights, a seeded drafter: self-checking
python samples/models/run.py --draft-tokens 5 --stack fe-entries   # a functional-validation stack: no package beyond cuDNN Frontend and PyTorch

# with a checkpoint: the packages and the download of the first command block of this page, and a draft vocabulary
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --draft-tokens 5 \
    --draft-vocab draft_vocab.json --messages request.json --max-tokens 256 > answer.txt
# the same run, from the object a client sends
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 5, "use_local_argmax_reduction": true}' \
    --draft-vocab draft_vocab.json --messages request.json --max-tokens 256 > answer.txt
```

| you need | |
|---|---|
| for the default run | this checkout and a GPU of compute capability 10.x or 12.x: no checkpoint. The stack is `native`, as for a plain run |
| for the stack `native` on compute capability 10.x | FlashInfer at a validated version (the section "The rows a library serves"): the verify step and the decode steps call its multiplies on the stored weights, and the drafter's passes its attention and its 4-bit multiply. Without it the run stops before anything is loaded with `[02] ERROR the stack native cannot run:` and the package's name, exit code 1; `--stack fe-entries`, a functional-validation stack, runs the cuDNN Frontend rows without the package |
| with `--model` | the packages of `samples/models/requirements.txt`, the checkpoint on local disk (22 GB), and a draft vocabulary: a JSON list of token ids, `--draft-vocab FILE`. The recipe of the section "The checkpoint's drafter" makes one from the files `--dump-tokens` writes, of either kind of run. Without a list the run ends in one `ERROR` line that names that recipe |
| GPU memory with the 27B checkpoint | with a list of 65,536 ids and the default context length a run asks for about 61 GiB free on the stack `fe-cublas` (about 64 GiB on compute capability 12.x); on the stack `fe-entries` for about 44 GiB on compute capability 10.0, 10.3 and 10.7 and about 64 GiB on compute capability 12.x; on the stack `native`, whose library rows need FlashInfer and its kernel-binary package (the section "The rows a library serves"), for about 33 GiB on those three classes. That is the model as a plain run holds it, a state of six tokens per sequence, and the drafter with the bf16 copies its reference blocks multiply on. These are arithmetic on stated facts; the runs at the end of this section measured compute capability 10.0 |

**What a run is.** A prompt of N tokens is N decode steps and N - 1 passes of the drafter before the first token; then
every step is five draft passes and one verify step of six tokens, and keeps one to six of them. A run says so before it
loads anything, as a rule and counts, never as a time:

```text
[02] prompt of 58 tokens = 58 decode steps and 57 passes of the drafter before the first token; then every step is 5 draft passes and one verify step of 6 tokens, and keeps 1 to 6 of them
```

With `--prompt-route prompt-pass` the prompt is fed in prompt passes, with ONE call of the drafter behind each, and the
line says so ("A run with draft tokens on the route", in the section "The prompt pass").

Every token of a speculative run after the first is a greedy token of a verify step; the first is the greedy token of
the prompt's last decode step. The drafter decides how many tokens a step keeps, never which. In the stacks `native` and
`fe-entries` on compute capability 10.0 a verify step and a decode step launch different kernels for two blocks (the linear-attention step, and the out-projection of the
linear-attention layers up to 16 rows of a step); in `fe-cublas` for one, the linear-attention step. The speculative run
is compared with decode steps of the same tokens at the steps the family's declared band decides. On a checkpoint, which
declares no band, the comparison is reported: there a verify step and a decode step of the same tokens do not choose the
same greedy token everywhere (this page has the run), so the text of a speculative run and the text of a plain run
part early; each is the greedy text of its own kind of step.

The generated text goes to standard output piece by piece: the tokens a step kept are written between its host read and
the next launch. Tokens of a step behind an end token or the limit of new tokens are not written. Every other line of
a run goes to standard error, as for a plain run.

**The default run** -- `--draft-tokens 5` and no other flag -- needs no checkpoint: the reduced seeded model with its seeded drafter (`QwenDenseDrafter.seeded`,
a draft vocabulary of a quarter of the ids drawn from the seed). Seeded weights draft nothing a model accepts, so the
run prints one more reduction -- "acceptance is scheduled, not measured: the drafted tokens of every step are replaced
by the plain run's tokens for 0, 1, .., 5 positions in turn and by another token behind them" -- and schedules: a plain
session of the same process decodes the token stream first, and every step verifies drafted tokens that are cut from
it (`speculate(force=)`, `tie_out.forced_drafts`). The drafter still runs every pass and its own proposals are
recorded; the count a step keeps is still the comparison's. With the default 32 new tokens that is 10 steps that keep
0, 1, 2, 3, 4, 5, 0, 1, 2, 3 drafted tokens. The acceptance line of such a run reads `scheduled, not measured
(reduction)`. A run of fewer new tokens than the schedule needs to keep every count once (17 at five drafted tokens)
is an `ERROR` before the plan; left to its default, the count follows the schedule.

| flag | default | meaning |
|---|---|---|
| `--draft-tokens N` | -- | makes the run one with draft tokens: N drafted tokens a step, a whole number from 1. It stands for the object `{"method": "mtp", "num_speculative_tokens": N, "use_local_argmax_reduction": true}`, and a run prints one line for it |
| `--speculative-config JSON` | -- | the speculative configuration of a client, as the text of a JSON object; it makes the run one with draft tokens as well. Every key is answered (the table below), and a run prints one line for it. Beside `--draft-tokens N` the object is the one that is read, and the two must name one count: two counts are one `ERROR` line of the run, before the plan |
| `--draft-vocab FILE` | -- | read only beside one of the two flags above. With `--model`, required: the JSON list of token ids the drafter proposes from. Without `--model` the flag is an error: the seeded run draws its list from the seed |
| `--sequences N` | `1` | accepted at 1 only: a run with draft tokens serves one request. Another count, the list a plain run takes, or a word is one `ERROR` line of the run, before the plan: "a session with a drafter serves one sequence: one request, as the drafter rows are for" |
| `--force-tokens N` | `32` without `--model`, or what the schedule needs if that is more; off with it | produce exactly N new tokens, none of them an end token: the end tokens are kept out of the token choice of the model. The drafter's proposals are not touched: one may be an end token, which the model never chooses, so the step that verifies it keeps nothing from that proposal on |
| `--stack`, `--provider BLOCK=KEY`, `--check-kernels` | as in a plain run | the stack of the model's blocks and of the drafter's (the row of a block of the drafter follows the stack, the GPU and, for its token choice, the size of the draft vocabulary, as its own table has them: a pass has kernel rows of cuDNN Frontend in `native` and `fe-entries` alone, and the two library rows in `native` alone), and the rows of the MODEL's blocks in both kinds of its steps: a row selected with `--provider` must serve the verify step and the decode step, or the plan declines by that row's sentence. A block of the drafter (`draft.<block>`) is selected in the drafter's plan: `--provider draft.projection=torch_ref.linear` puts the five multiplies of a pass on their reference chain where a kernel row would serve them; the reference of the checks is not changed by it |
| `--dump-tokens FILE` | -- | the file of a plain run with `"sample": "qwen_dense/02_speculative_decode"`, the drafted tokens of a step (`draft_tokens`) and, per prompt, `kept`: the drafted tokens every step kept |
| `--model`, `--prompt`, `--messages`, `--benchmark-card`, `--benchmark-cell`, `--max-tokens`, `--max-model-len`, `--temperature`, `--text-out`, `--no-stream`, `--layers`, `--reference-precision` | as in a plain run | the flag table at the top of this page; a request body is answered field by field ("A request body and its options"); under `--max-model-len` the limit of new tokens is held together with the rows the last verify step writes behind the last new token (one fewer than the drafted tokens), so the limit that fits is that many smaller than in a plain run |
| `--no-capture` | recorded on `native` | launch every block of every step from Python: the verify step and the prompt's decode step too. The same kernels and the same tokens |
| `--dump-census FILE` | -- | not with draft tokens: a usage error. A plain run writes the launch records of a decode step |
| `--perf`, `--perf-warmup N`, `--perf-steps N`, `--perf-requests N`, `--perf-report FILE`, `--perf-clock-lock MHZ` | -- | the performance mode at this count of draft tokens (the sample README, "The performance mode": "With draft tokens"): the decode rate of the loop, in a report that states what the steps of its timed requests launched from Python, by a count. `--perf-steps` counts the new tokens of a request behind its first. Not with `--stack reference`, `--force-tokens`, a limit flag, several prompts or `--perf-trace-records`; a flag of the mode without `--perf` is a usage error |

A usage error is printed on every host, before anything is imported, with exit code 2. An `ERROR` line of the run -- two
counts, a `--sequences` other than 1 -- is printed by the run, which starts with its imports and the check that a CUDA
GPU is there: on a host without one the same command ends in `[02] SKIP needs a CUDA GPU`, exit code 0, and the mistake
is said where the run can start.

**The speculative configuration.** `--speculative-config` takes the JSON object that says how tokens are drafted,
as a client writes it. A key of this object selects what is launched, so -- unlike a field of
a request body -- nothing of it is printed and ignored: a key is read, accepted at the value that changes nothing (and
at `null`, which is the key left out), or refused, each by name (`serving_options.py` holds the three tables as data):

| key | answer | accepted | another value is refused because |
|---|---|---|---|
| `method` | read; must be named | `"mtp"` | the drafter is the checkpoint's own, the method mtp; no other method is served |
| `num_speculative_tokens` | read; must be named | a whole number from 1 | it is the number of tokens a step drafts: a whole number from 1 |
| `use_local_argmax_reduction` | read; must be named | `true` | the draft token is the largest of the listed rows of the head: the one form of the drafter's head this sample runs |
| `rejection_sample_method` | accepted at the value that changes nothing | `"standard"`, `null` | a drafted token is kept while it equals the greedy token in front of it: nothing is drawn |
| `draft_sample_method` | accepted at the value that changes nothing | `"greedy"`, `null` | the drafter proposes the token of its largest logit |
| `enable_adaptive_verification` | accepted at the value that changes nothing | `false`, `null` | every step verifies every token it drafted |
| `disable_padded_drafter_batch` | accepted at the value that changes nothing | `false`, `null` | one request: there is no batch of drafts to pad |
| `parallel_drafting` | accepted at the value that changes nothing | `false`, `null` | the drafter's passes run one after the other, each on the proposal of the pass before |
| `use_heterogeneous_vocab` | accepted at the value that changes nothing | `false`, `null` | the drafter proposes ids of the model's own vocabulary |
| `model`, `quantization`, `revision`, `code_revision`, `draft_load_config`, `draft_lm_head_quantization` | refused at any value | `null` | the drafter is the checkpoint's own, loaded as its loader loads it |
| `index_share_for_mtp_iteration` | refused at any value | `null` | it overrides a field of the drafter's own configuration: the drafter runs as its checkpoint describes it |
| `max_model_len` | refused at any value | `null` | the drafter has no context length of its own: its cache has the positions of the model's (--max-model-len) |
| `synthetic_acceptance_rates`, `synthetic_acceptance_length`, `fly_window_size`, `fly_entropy_threshold`, `fly_entropy_top_k` | refused at any value | `null` | the tokens a step keeps are decided by the greedy comparison: an acceptance that is drawn, scheduled or loosened is not served |
| `num_speculative_tokens_per_batch_size` | refused at any value | `null` | one request: the number of drafted tokens is one number (num_speculative_tokens) |
| `enforce_eager`, `tensor_parallel_size`, `draft_tensor_parallel_size` | refused at any value | `null` | one process on one GPU, launched from Python |
| `moe_backend`, `attention_backend`, `kv_cache_dtype` | refused at any value | `null` | which kernel serves a block is a row of the table a run prints (--stack, --provider) |
| `disable_eagle_block_drop`, `disable_lookahead_block_hashes`, `prompt_lookup_max`, `prompt_lookup_min`, `suffix_decoding_max_tree_depth`, `suffix_decoding_max_cached_requests`, `suffix_decoding_max_spec_factor`, `suffix_decoding_min_token_prob`, `dspark_draft_topk`, `xpress_topc` | refused at any value | `null` | it is an option of another speculative method, or of a cache keyed by content, which a sample does not have |

A key no row holds is an `ERROR` that names it. The three keys that are read must be named: this sample has no
default for a key that selects the method or the launch set. The count of drafted tokens is any whole number from 1 to
the parser; which counts a stack serves is its rows' answer, at the plan: a provider stack holds a verify step of two to
eight tokens per sequence, so eight drafted tokens end in a `SKIP` with that row's sentence before anything is loaded,
and the stack `reference` serves any count (the seeded run as far as the new tokens its schedule needs fit the context
length). Another count runs the same way, its kernels checked against the plan of its own step shape. The key names and the values of
this table are those of the public JSON object of this name as it stood on 2026-10-31. A run prints one line for the
object, with the names of its keys and the values the table knows:

```text
[02] --draft-tokens 5: read: method "mtp", num_speculative_tokens 5, use_local_argmax_reduction true.
[02] --speculative-config: read: method "mtp", num_speculative_tokens 5, use_local_argmax_reduction true. At the value that changes nothing: draft_sample_method "greedy".
[02] ERROR --speculative-config: "use_local_argmax_reduction" is not named: the draft token is the largest of the listed rows of the head: the one form of the drafter's head this sample runs. Accepted: true
```

**What a run reports.** The report of a plain run, and in the place of its rate two acceptance lines: `kept tokens
per step X.XX of 6 (1 + accepted drafted tokens / steps), n steps; kept 1: .., .. 6: ..` and `accepted per draft: 1: x
of n, 2: y of x, ..` -- per drafted token the steps that kept it among those that kept the one before. Every step counts
in full, the last one included, whose tokens behind an end token are not written. The acceptance length is a figure of
this run's prompts and of this draft-vocabulary list; it is not comparable with a figure made with another list. Nor
with a figure of another stack: a greedy run follows the first token its stack chooses otherwise (this section's last
runs have three). The rate line reads "not printed while blocks of the drafter run on reference chains (kept tokens per step: the
acceptance line)": a draft pass multiplies in fp64 on copies, and a rate of such a loop would be read as a speed. The
`bytes per step` line is the verify step's arithmetic at six tokens per sequence and a draft pass's, five times. A
draft pass is charged its weights as the blocks of the drafter's plan read them: where the kernel row serves the five
multiplies they read the stored 8-bit codes and the fp32 row scales, half the bytes of the bf16 copies a reference
chain reads, and the head reads the copy of its listed rows. The
`text out` line says how many tokens came out in how many steps. The report is printed before the checks.

**What a run proves, per stack.** The default run proves the loop on the seeded model and says per stack what it
gated. The lines are those of `tie_out.speculative_checks` (the section "The verify step" has each), one line of the
run's own, and the checks of every run.

| stack | what is gated |
|---|---|
| every stack | `tokens`: every kept token is the decode step's on the same tokens, inside the declared band, and the loop's greedy rule holds -- every window starts with the greedy token kept last, every kept drafted token is the greedy token of the row in front of it. `ids`, the run's own line: the new tokens are the plain session's of the same process (a drafted token that a loop emitted reaches no other line). `acceptance`: every step in front of the first near-tie among the compared rows kept the count it was scheduled to keep, and every count from 0 to 5 was kept; with that near-tie in the first step no step is held to its schedule, and where every count was kept the line is then `REPORTED`, never `PASS`, and gates nothing -- a count that was never kept still fails it. `position`: the session stands where the decode steps stand, an integer. `prompt`: after the prompt, what every layer stands on and the logits of every prompt step are the decode session's bytes. `rejected rows`: a second replay with other tokens behind the kept ones is byte-identical -- a kept row does not read what a rejected draft wrote. `drafter cache`, `draft proposals`: what the drafter's passes are handed. `kept state`: the recurrent state of a linear-attention layer both runs fed the same rows, inside the fused step's band. `replay`, with the drafter's proposals, byte-identical |
| `reference` | also `bytes`: the logits of every kept row and what every layer stands on after every step are the decode steps' bytes. The run compares the reference with itself block by block and ends in `[02] RAN reference stack (no provider checked)`, or in `[02] FAIL` |
| `fe-cublas`, `native`, `fe-entries` | also the blocks of both kinds of step against the reference, teacher-forced; `bytes` is reported. On `native` and `fe-entries`, where the device has their rows, also the blocks of the drafter's passes that a kernel serves, on a line of their own |
| `native` and `fe-entries`, and any stack with `--check-kernels` | also the kernel check of whole steps: the lookups and the entries of the drafter's passes and the verify plan's rows one by one, an entry of the first pass at the rows of its call, everything else a pass launches attributed to the drafter's fallback rows |

On `native`, at one sequence of six tokens on compute capability 10.0 with 148 SMs, a run proves what the verify step
proves -- on the 64-layer model 484 of the 485 block calls of a verify step on kernels, on the two-layer model of the default run 20 of 21; on `fe-entries`, without
the library rows, 387 of the 485 and 15 of 21 -- now
behind a real
prefill, in one session, with kept counts the comparison decides. Blocks of the drafter are on kernels where the stack and the device have their rows: the last line of the seeded run on `native`
before the verdict is, on a GPU class the drafter's four row-scaled rows name, "the drafter ran 10 of its 13 blocks on provider kernels
(draft.pre_fc_norm, draft.projection, draft.norm_quantize, draft.attention.prepare, draft.attention.core,
draft.gate_quantize, draft.activation_quantize, draft.final_norm, draft.head.quantize, draft.head: judged against the
reference on the line of the drafter's passes), none on a reference chain and 3 on PyTorch's own launches, which a
recorded step can hold (draft.embedding, draft.silu_mul, draft.token_choice)", and on the other GPUs of compute
capability 10.x "the drafter ran 6 of its 13 blocks on provider kernels (draft.attention.prepare,
draft.attention.core, draft.activation_quantize, draft.final_norm, draft.head.quantize, draft.head: judged against
the reference on the line of the drafter's passes), 4 on reference chains (the drafter's table names no kernel for
them in this run) and 3 on PyTorch's own launches, which a recorded step can hold (draft.embedding, draft.silu_mul,
draft.token_choice)". On `fe-entries` the attention core and the head are on their chains, and where the list holds
65,536 ids the token choice is on its kernel on both stacks. Where the plan put every block on its chain it is "the
drafter ran on reference blocks: none of its blocks was compared with a provider (the drafter's table names no kernel
for them in this run)". Either sentence is about the rows of the sample's table that serve the run, not about which
kernels the package has. A block the run
itself put on its chain with `--provider draft.<block>=<key>` where the table has a kernel row is named as selected
there; a block whose kernel row does not serve the run -- the multiply where the first pass of a step has more than 32
rows -- is a chain of this run like the others. "Judged" is read from the run's checks, not from the plan: it is
said of the blocks a call of which they judged, and a block on a kernel row that a pass ran in front of a step the
checks held, and of which they judged no call, fails the run
by a line of its own (`blocks  the drafter's passes: no call of ... was judged`); so does a block that a prompt pass
calls on a kernel row and of which a check that fed the passes again judged no call
(`blocks  the prompt's passes: no call of ... was judged` in the checks of a run,
`blocks of a pass  no call of ... was judged` in a check of the passes; in the comparison of the passes at two sizes
there is a line per side, which starts with the size of that side's passes,
`blocks of a pass  the passes of up to 1,024 tokens per sequence: no call of ... was judged`; what that count holds and
where it ends is under "A kernel row without a judged call" in "The prompt pass"). "Ran" is read from the calls the
run's passes made, not from the plan either. A request that ends at its first new token runs the head of no pass: its
checks ask for no judged call of the head's blocks, and
the line then ends "; no pass of this run called the other 3 blocks of its plan (draft.head.quantize, draft.head,
draft.token_choice)"; behind a prompt of one token such a request makes no pass at all, and the line is "the drafter
made no pass in this run and none of its blocks was called: its plan selected provider kernels for 8 of its 13 blocks
(...), reference chains for 4 (...) and PyTorch's own call for 1 (draft.embedding)". The warm-up step of the load is
no request's and is not counted. A run of several prompts says both words over all of them: "ran" of a block a pass of
any prompt called, "judged" of a block a call of which the checks of any prompt judged.

On a checkpoint `position`, `prompt`, `recorded`, `rejected rows`, `drafter cache`, `draft proposals`, replay, the
blocks and the kernel check are gated as on the seeded model; `tokens` is reported, with the first kept token that
differs; nothing is scheduled and no plain run is made for the ids, so the tokens a checkpoint run writes are held by no
line of that run: the loop that writes them is the one the default run proves. The comparison covers the first 16 steps
behind the prompt, the block check the first 16 prompt steps and the first 8 steps, the traced pass 16 steps. The last
line of a run is the verdict of a plain run with the tag `[02]` ([../README.md](../README.md) has the table).

**Which rows served the drafter in the dated runs.** In every run of this page dated before 2026-12-15 -- the runs
below, and those the other sections quote of this recipe -- every block call of the drafter ran on its reference
block: the drafter had no kernel row then. On compute capability 10.x the stacks `native` and `fe-entries` select
kernel rows for it today -- four, and eight on the GPU classes the rows of the other four name (the section "The checkpoint's drafter") --,
and a run on them is not the same arithmetic in the drafter: its steps keep other counts than those runs' did.
`--provider draft.<block>=<key>` for those blocks, with the keys of their reference rows as the plan table of the
drafter prints them, selects the rows those runs ran on.

**What ran** (2026-11-19; PyTorch 2.13.0; compute capability 10.0, 148 SMs; a shared GPU: correctness only; `native` on
the cuDNN Frontend rows -- the rows it selected when these runs were made and `fe-entries` selects today without the
attention preparation's row). The
default run -- the seeded two-layer model with its seeded drafter, a prompt of 26 tokens, then 32 new tokens in 10
steps scheduled to keep 0, 1, 2, 3, 4, 5, 0, 1, 2 and 3 drafted tokens -- ended in `[02] PASS` on `fe-cublas`,
`native` and `fe-entries` and in `[02] RAN reference stack (no provider checked)` on `reference`. In each of the four
the 32 new tokens were the plain run's of the same process (ids hash `11bfb9f9bcf5`, which is also what a plain run with
`--sequences 1 --force-tokens 32 --stack native` printed), nothing was written to standard output, and every gated line
of the table above passed, `acceptance` with 10 of 10 steps on their scheduled count. `bytes` passed on `reference`
and was reported on the other three. On `native` and `fe-entries` the kernel check passed over 10 traced steps, with
13 of the 20 block calls of the verify step on kernels. On `native`, three drafted tokens (`"num_speculative_tokens": 3`) passed in 13 steps; eight ended in `[02] SKIP cudnn.GdnVerifyFused serves 8 tokens per
sequence of 2-8, sequences 1-4; this run has 1 sequences x 9 tokens per sequence` before anything was loaded. The
four-layer model (`--layers 4`, on the stack `fe-cublas`) passed. The memory sentence of the default run asked for about
6.3 GiB on `fe-cublas` and `reference` and about 6.1 GiB on `native` and `fe-entries`; PyTorch reserved between 3.8
and 4.6 GiB in the four runs, and the device grew by about 0.2 GiB more in each.

In one process on `native`, three runs with draft tokens with one thing wrong in the loop each, between two runs of the
tree as it is, which passed; each of the three ended in `[02] FAIL`. A drafted token written out where the verify step
chose another failed `ids` alone; one drafted token kept beyond the compared count failed `tokens`, `drafter cache`,
`draft proposals`, `acceptance` and `ids`; one kept below it failed `acceptance` alone.

With its library rows (2026-11-20; `native` in PyTorch 2.14.0 with FlashInfer 0.7.2.post1; the same GPU class; the
attention preparation on its reference chain) the
default run on `native` ended in `[02] PASS` with the same 32 new tokens: ids hash `11bfb9f9bcf5`, the plain run's of
its process. Every gated line of the table above passed, `acceptance` with 10 of 10 steps on their scheduled count,
and the kernel check passed over 10 traced steps, with 17 of the 20 block calls of the verify step on kernels. Three drafted tokens passed in 13 steps. The memory sentence of the default run asked for about
5.7 GiB. Without FlashInfer installed the same command ended in `[02] SKIP flashinfer.gemm.bmm_fp8 needs
flashinfer-python 0.7.2.post1, which is not installed: ...` before anything was loaded, exit code 0.

**The last run of this recipe with a checkpoint** is the one with seven blocks of the drafter on kernels, on `native`:
the four of the run before it, the attention core and the head on the library's kernels, and the token choice of the
65,536-id list on `cudnn.RowArgmaxDecode` (2026-12-16; cuDNN Frontend 1.36.0, CuTe DSL 4.8.0, PyTorch 2.14.0,
FlashInfer 0.7.2.post1; the same checkpoint, command, prompt and list as the runs below; compute capability 10.0,
148 SMs; a shared GPU: correctness only). It ended in `[02] PASS` at the end token: 230 new tokens in 82 steps, 2.84
kept tokens a step; 20, 20, 19, 8, 6 and 9 steps kept one to six tokens; the first drafted token was accepted in 62 of
82 steps, the second in 42 of those 62, the third in 23 of 42, the fourth in 15 of 23, the fifth in 9 of 15; ids hash
`e40d030b6c26`. `position`, `prompt`, `recorded`, `rejected rows`, `drafter cache` and `draft proposals` passed on the
first 16 steps and the seven blocks of the drafter's passes were inside their bands: the attention core at 0.624 of
its bound at the largest, the head within one bf16 unit, the 160 bytes of the token choice's ids those of the
reference. The kernel check passed over 16 traced steps, 524 launches of a step on exact rows, the token choice's five
among them. The same run on a GB200 (compute capability 10.0, 152 SMs) printed the same counts and the same ids hash.
That run launched every step from Python, and the four blocks that take or form one scale per row were on their chains
in it.

The run before it had four blocks of the drafter on kernels (2026-12-15, the same command and class): the same 230
tokens in 83 steps, 2.81 kept tokens a step; 24, 17, 18, 9, 5 and 10 steps kept one to six tokens; 59 of 83, 42 of 59,
24 of 42, 15 of 24 and 10 of 15. With three of the four on kernels and the drafter's attention preparation on its
reference chain, the same command on that day wrote the same 230 tokens in 85 steps: 2.74 kept tokens a step; 20, 24,
20, 8, 5 and 8 steps kept one to six tokens; 65 of 85, 41 of 65, 21 of 41, 13 of 21 and 8 of 13. Each of these runs
differs from the one before it in rows of the drafter's table; what in them moves the drafter's proposals was not
separated by a run. The verify step decides the tokens, so the text is the same, and one prompt says nothing about
which row set keeps more: a kept-token figure is a figure of the drafter's row set as well as of the model's. The run
with four blocks launched every step from Python. With the verify step and the prompt's decode step
recorded (the same day, versions, checkpoint and command; compute capability 10.0, 152 SMs; a functional run:
correctness only) the run ended in `[02] PASS` with the same 230 tokens in 83 steps, the same kept counts and the
same ids hash, and so did the same command with `--no-capture`, token for token and count for count. The recorded
verify sequence held 502 launches and the prompt's 492; of the 575 block calls of a step, the 90 of the drafter's
five passes stayed launched from Python.

The runs before it had every block of the drafter on its reference chain. Those with the model's attention preparation
on its entry, on `native` and on `fe-entries` (2026-11-20; the same checkpoint, command, prompt and list as the two runs
below; compute capability 10.0, 148 SMs), have their figures in the section "The attention preparation: pages, slots
and positions". The two runs below were made before that row and are kept as the records of their row sets.

**The run with a checkpoint on the cuDNN Frontend rows, before the attention preparation's row** (2026-11-19; the
published checkpoint; cuDNN Frontend
1.34.0, CuTe DSL 4.8.0, PyTorch 2.13.0; compute capability 10.0, 148 SMs; a shared GPU: correctness only; `native`
selected those rows then, as `fe-entries` does today without the attention preparation's row; the third command of this
section as it is
written, and once more on the stack `fe-cublas`: the default prompt as a chat request body with `max_tokens`
256, 58 tokens through the prompt, five drafted tokens, the draft vocabulary of this README's recipe with 65,536 ids).
Both runs ended in `[02] PASS`, and both stopped at the end token. On `native` the loop wrote 204 new tokens in 63
steps: 3.22 kept tokens a step (1 + 140 accepted drafted tokens / 63 steps); 14, 11, 11, 9, 10 and 8 steps kept one to
six tokens; the first drafted token was accepted in 49 of 63 steps, the second in 38 of those 49, the third in 27 of 38,
the fourth in 18 of 27, the fifth in 8 of 18 -- the counts of the library loop in the section "The verify step", on the
same prompt and list. On `fe-cublas` it wrote 249 new tokens in 74 steps: 3.38 kept tokens a step (1 + 176 / 74; the
last step kept six tokens and the end token was its fourth, so the last two of them were not written); 13, 14,
14, 10, 11 and 12 steps kept one to six tokens; 61 of 74, 47 of 61, 33 of 47, 23 of 33 and 12 of 23. The stacks launch
other kernels for the same blocks and a greedy run follows its first other token: an acceptance length is a figure of
its stack as well as of its prompt and its list. In both runs `position`, `prompt`, `recorded`, `rejected rows`,
`drafter cache` and `draft proposals` passed on the first 16 steps, and replay with the proposals and the blocks of both
kinds of step passed; `tokens` was reported -- on `native` 38 of 46 kept tokens were the decode steps' on the same
tokens, the first that differs kept token 13; on `fe-cublas` 43 of 49, the first kept token 30. On `native` the kernel
check passed over 16 traced steps, with 370 of the 484 block calls of the verify step on kernels. The memory sentence asked for about 43.3 GiB on `native`, where PyTorch reserved 39.8 GiB and the device grew by
40.0 GiB, and for about 61.0 GiB on `fe-cublas`, where PyTorch reserved 58.5 GiB and the device grew by 58.7 GiB; the
GPU was otherwise empty at the start of each.

**The run with a checkpoint on `native` with its library rows, before the attention preparation's row** (2026-11-20;
PyTorch 2.14.0, FlashInfer
0.7.2.post1; the same checkpoint, command, prompt, list and GPU class; the attention preparation on its reference
chain), made twice with the same figures. Both runs
ended in `[02] PASS` at the end token. The loop wrote 231 new tokens in 71 steps: 3.27 kept tokens a step (1 + 161
accepted drafted tokens / 71 steps); 9, 16, 20, 9, 7 and 10 steps kept one to six tokens; the first drafted token was
accepted in 62 of 71 steps, the second in 46 of those 62, the third in 26 of 46, the fourth in 17 of 26, the fifth in
10 of 17 -- the counts of the library loop on `native` in the section "The verify step". `position`, `prompt`,
`recorded`, `rejected rows`, `drafter cache` and `draft proposals` passed on the first 16 steps, and replay with the
proposals and the blocks of both kinds of step passed; `tokens` was reported -- 39 of 45 kept tokens were the decode
steps' on the same tokens, the first that differs kept token 17. The kernel check passed over 16 traced steps, with 451 of the 484 block calls of the verify step on kernels, the 16 out-projections of the attention layers on the library's own CUTLASS multiply. The memory
sentence asked for about 32.2 GiB.

**The runs on compute capability 10.3 and 10.7** (2026-12-18; cuDNN Frontend 1.36.0, CuTe DSL 4.8.0, PyTorch 2.14.0,
FlashInfer 0.7.2.post1; a GB300, compute capability 10.3, 152 SMs, and a VR200-class part, compute capability 10.7,
212 SMs; functional runs: correctness only, nothing timed) are runs with draft tokens on these classes with the
drafter's four row-scaled blocks on their kernel rows there. On each class six pairs of runs on `native` -- the
seeded model and the 27B checkpoint (a list of 65,536 ids, a prompt of 58 tokens, `--max-tokens 256`) at 5, 3 and 1
draft tokens, each as the default run and with `--no-capture` -- ended in `[02] PASS`, the two runs of a pair token
for token and count for count. In every default run the drafter's passes were recorded beside the verify step: 146,
90 and 34 launches at 5, 3 and 1 draft tokens on the seeded model and 141, 87 and 33 with the checkpoint, the verify
step 37 and 502, and no block call of a step was launched from Python; with `--no-capture` a step launched 111, 75
and 39 block calls, and 575, 539 and 503 with the checkpoint. With the checkpoint the drafter ran 11 of its 13
blocks on provider kernels and none on a reference chain, the four row-scaled blocks inside their bands, and at 5
draft tokens the memory sentence asked for about 32.6 GiB. The checkpoint's 256 new tokens took 85, 96 and 142 steps on compute
capability 10.3 (3.00, 2.66 and 1.80 kept tokens a step) and 91, 99 and 142 on 10.7 (2.80, 2.58 and 1.80). The three
classes do not write the same text with this checkpoint: both runs part from the run of compute capability 10.0 at
new token 13, counted from 0, where the two tokens are the two leading logits of the verify step on 10.3 and on
10.7, 2 and 3 bf16 units apart -- a greedy run follows its first other token. The pair on `fe-entries` (the seeded
model, 5 draft tokens) ended in `[02] PASS` on both classes too, every step launched from Python as on every class.

**What is not here.** The whole drafter on kernels on every GPU: on `native` four of its thirteen blocks are reference chains on a class of compute capability 10.x that its four row-scaled rows do not name and ten on 12.x, on `fe-entries` two where those rows name the class, six on another class of 10.x and ten on 12.x. More than one request: `--sequences` is
accepted at 1. A rate of record: the performance mode reports the decode rate of a count of draft tokens with the class its run observed of itself, and a number of record is the median of several controlled runs. A count or a position per sequence. A recorded pass of the drafter in front of a prompt token: that one pass is launched from Python, and a run says so in one line, with its count. `--dump-census`. A text equal to a plain
run's on a checkpoint. Any GPU class but compute capability 10.0, 10.3 and 10.7: a run with draft tokens has been made on those three
only, on 10.3 and 10.7 on parts of 152 and 212 SMs, and a class it has not run on is uncovered, not passing.

## The prompt pass

A session can feed its prompt in **prompt passes** instead of one decode step per token: `Session(..., prefill="prompt-pass")`
of the helper layer. A pass extends every sequence by a chunk of `C` tokens at once, at `sequences x C` rows, from the
position the state stands at; what it leaves is what `C` decode steps over the same tokens leave, so `Session.step` goes on
behind it unchanged. The program takes the route by a flag, `--prompt-route prompt-pass`; its default, `decode-step`,
feeds every prompt through decode steps, and a run says which on its `first token` line.

```
python samples/models/run.py --prompt-route prompt-pass
python samples/models/run.py --model /data/Qwen3.8-27B-NVFP4 --prompt-route prompt-pass --prompt "Why is the sky blue?"
```

The default does not change by itself: a run never picks a route by the length of its prompt or by what is installed.
Nine blocks of a pass have a kernel row on compute capability 10.0 -- the recurrence of a linear-attention layer on
cuDNN Frontend's operation, the two projections around it on the decode step's rows, the add + RMSNorm + quantise on
the decode step's entry, the attention layer on the gated attention block, and the MLP and the head on the decode
step's rows, all below -- each where its row serves, and a reference chain elsewhere. The route is there to be
checked, not to be fast: no time of it has been measured and it states no speed, and a run
on it keeps a bf16 copy of every weight a chain of a pass multiplies on ("What the route costs" below).

On a provider stack the two routes need not write the same text. A pass of reference chains leaves behind the prompt
the bytes of decode steps of the reference stack, and one with a kernel row what that row's kernels round, inside
the band of the row; the decode steps of a provider stack leave what its kernels round, inside their bands.
Measured on a GPU of compute capability 10.0 with the 27B checkpoint, the default prompt and the stack `native`: the
first 13 generated tokens are the same by both routes and the 14th differs. On the stack `reference` the two routes
give the same tokens.

**The parts of a prompt.** A `prefill` call is cut into parts (`loop.prompt_chunks`). A full chunk is whole pages of the
attention cache (64 positions) at 8,192 rows a pass at most (`configs.PASS_ROWS`): `64 * floor(8192 / (64 * sequences))`
tokens per sequence -- 8,192 at one sequence, 2,048 at four, 512 at sixteen, 64 at 128. So a prompt of one sequence of up
to 8,192 tokens is ONE pass. A call that starts on a page border is full chunks and then the rest; a
call that starts off a border -- the second call of a prompt fed in two -- first runs to the next border, so every border
behind that part is one the same prompt has in one call. A part of two tokens or more is ONE pass; a part of one token is
a decode step of the session's own plan (a replay, where the session replays its step). Above 128 sequences a single
page of every sequence is more rows than a pass has, and the route is refused by name: route `decode-step` feeds any
number of sequences. A session can be built for smaller passes -- `Session(..., pass_rows=1024)`, a whole number of rows
from one page to the 8,192 of the family -- and feeds by the same rule then: for a GPU that does not hold the working
memory of a full pass, and for the checks below. A prompt of 8,192 tokens needs a session of 8,192 positions and the
new tokens behind them (`capacity`); in the program that is `--max-model-len 8193` at least, `8195` for three new
tokens (the flag table at the top of this page).

**What a pass leaves** (`QwenDense.prompt_pass`; the block calls are `wiring.prompt_pass`):

| item | behind a pass |
|---|---|
| recurrent state | of every linear-attention layer, in the slot of its sequence: moved on by `C` tokens |
| history | the three history taps of every sequence: the last three rows the layer was fed |
| attention cache | the rows of positions `p .. p + C - 1` of every attention layer, in either layout of the cache, read and written by host integers |
| position | `p + C` |
| final-norm row | of the LAST token of every sequence, `[sequences, hidden]`, one copy into a buffer the state keeps (`state.pass_hidden`): `state.hidden` behind a pass |
| next ids | the ids the head chose for the last row of every sequence: `state.greedy`, and what `prefill` returns |
| cursor of a recorded step | left alone: the first replay behind a pass holds it against the state's position and sets its rows from the tables |

**Who serves each block of a pass.** A pass has a provider table of its own (`configs.PROMPT_PROVIDERS`), printed under the
table of the step with the line `the prompt of this session goes through prompt passes of up to ... tokens per sequence`.
Its row-wise blocks are the step's blocks at the rows of the pass; a linear-attention layer is one block for its `C`
steps and an attention layer one block from its 8-bit operand to its branch; the head runs on the last row of every
sequence alone. The published 64 layers are 421 block calls a pass where a decode step is 485. **Every block of a pass
has a reference chain in every stack**, and its row says so; nine blocks have a kernel row above it on compute
capability 10.0 (below). This is the table of a pass on the stack `reference`, and of every stack on a GPU class
without a kernel row of a pass:

| block | calls per pass (64 layers) | provider key | entry [form] |
|---|---|---|---|
| token embedding lookup | 1 | `torch.index_select` | torch.index_select |
| residual add + RMSNorm + quantise | 129 | `torch_ref.add_norm_quantize` | torch_ref.add_norm_quantize, fallback: reference chain |
| 8-bit in-projection (linear attention QKVZ) | 48 | `torch_ref.linear` | torch_ref.linear, fallback: reference chain |
| linear-attention layer over the tokens of a pass | 48 | `torch_ref.gdn_prompt` | torch_ref.gdn_prompt, fallback: reference chain, the decode step's token by token |
| 8-bit out-projection (linear attention) | 48 | `torch_ref.linear` | torch_ref.linear, fallback: reference chain |
| MLP gate / up + SiLU x up + quantise | 64 | `torch_ref.linear+torch_ref.silu_mul_quantize` | torch_ref.linear + torch_ref.silu_mul_quantize, fallback: reference chain |
| MLP down | 64 | `torch_ref.linear` | torch_ref.linear, fallback: reference chain |
| attention layer over the tokens of a pass: in-projection, preparation, core, gate + quantise, out-projection | 16 | `torch_ref.attention_prompt` | torch_ref.attention_prompt, fallback: reference chain, its preparation and core token by token |
| 4-bit quantise of the output head's operand | 1 | `torch_ref.quantize` | torch_ref.quantize, fallback: reference chain |
| output head | 1 | `torch_ref.linear` | torch_ref.linear, fallback: reference chain |
| token choice | 1 | `torch.argmax` | torch.argmax |

The two blocks a pass has and a step has not run the step's reference chains token by token at the step's own shapes;
the row-wise chains give a row the bytes it has in a call of its own. So on the stack `reference` a pass leaves, byte
for byte, what its tokens leave as decode steps. On a provider stack the decode steps behind a pass run on the stack's
kernels, as they did: a pass and those steps differ by what the kernels round otherwise. No check holds that
distance to a band: the comparison below reports its largest value on every line it cannot gate.


**A linear-attention layer of a pass on cuDNN Frontend's entries.** Five blocks of a pass have a kernel row above
their chain; the block of a linear-attention layer is the first, and it has three, of which a plan takes the first
that serves. On compute capability 10.0, in the stacks `fe-cublas`, `native` and
`fe-entries`, at the published widths (a hidden width of 5,120, 16 key heads, 48 value heads of width 128) and the
conv's four taps, the table of a pass has this line instead:

| block | calls per pass (64 layers) | provider key | entry [form] |
|---|---|---|---|
| linear-attention layer over the tokens of a pass | 48 | `fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16` | cudnn.ops.causal_conv1d, cudnn.linear_attention.gated_delta_net and cudnn.GatedNormQuantPrefill, one call each for the pass, with the beta / alpha projection on a cudnn.pygraph matmul of bf16 operands, numerical note BATCH_INVARIANT, one call for the pass as well |

That is the first of the three rows, "The gate values on the bf16 multiply" below. The second,
`fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates`, runs the same three entries and
keeps the chain's own function for the gate values ("The conv and the gated norm on their entries" below): it
serves where the first does not (a checkpoint of another hidden width). The third,
`fe.gated_delta_net+torch_ref.gdn_chains`, runs the recurrence alone on its entry, between the chain's own functions:
it serves where the first two do not (a checkpoint whose conv has another width). A pass is put on a row by an
override of the block (`--provider linear_attention.prompt=fe.gated_delta_net+torch_ref.gdn_chains`), and the table
every run prints names the row each block is on. All three rows make the same call for the recurrence, so that
call comes first.

The recurrence of the layer over the whole pass -- every token of every sequence -- is ONE call of the public operation
`cudnn.linear_attention.gated_delta_net`:

```
gated_delta_net(q, k, v, g, beta, cu_seqlens, initial_state=<the layer's pool>, state_indices=<the slots of the sequences>,
                output_final_state=True, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True, safe_gate=True,
                a_log=<A_log>, dt_bias=<dt_bias>)
```

* **The default form.** The row names no field: no `plan_name` and no `batch_invariant` is passed, so the engine and its
  plan for the call's shape are the operation's own choice, and a later default of the operation reaches the sample
  with no change here. The one field a row may name is `PLAN`, which the adapter passes as the operation's
  `plan_name`: a plan of the operation that its own ranking does not put first is then one value in one row. No
  declared row names it. A plan the installation does not offer is a `SKIP` in the operation's words where the
  operation takes the same operands in its default form; any other decline is an `ERROR`. The sample imports no
  engine, planner or kernel module of the operation.
* **The state.** The pool is the decode step's: fp32 `[slots, 48, 128, 128]`, slot 0 the null row, sequence `i` at slot
  `i + 1`. The operation reads it at the slots of the sequences and writes it back there, in place, so the state
  behind a pass is the state the fused decode step and the verify step read next.
* **The operands.** Queries and keys `[rows, 16, 128]`, values `[rows, 48, 128]`, the alpha logits as `g` and the beta
  logits as `beta` `[rows, 48]`, all bf16, the rows sequence by sequence under `cu_seqlens`. Queries and keys are
  normalised and the gates formed in the kernel; the decay comes from the layer's `A_log` and `dt_bias`.
* **A part is a call.** A prompt that is one pass is one call a layer; the row's ceiling is the rows of a pass
  (`PASS_ROWS`), never a number of its own. A longer prompt is fed in the parts of the route, and each part is a call
  of its own on the pool the part before left: the operation then plans each part's shape, not the whole prompt's.

On the second row the block runs the reference chain's own functions around the call, token by token as the chain
does. One operation of the conv and of the beta / alpha projection is not made token by token: the last rounding to
bf16 of each. It is elementwise, so a pass collects the values of its tokens in front of it, in the accumulation
precision, and rounds them in one call for every 1,024 rows of the pass (`ROUNDING_GROUP_ROWS`): the bytes of the
rounding token by token, at one call of it a group in place of one a token. What serves each call of the layer in a
pass on that row:

| call of a linear-attention layer | served by | why |
|---|---|---|
| recurrence | `cudnn.linear_attention.gated_delta_net`, one call a layer and pass | the public operation takes the rows of a pass and the pool as they are |
| causal conv + SiLU, with its history | reference chain (`torch_ref.gdn_conv`), token by token, its last rounding once a group of tokens | on this row the chain. cuDNN Frontend's causal-conv operation takes contiguous, aligned rows and a history buffer of its own and rounds once where the chain rounds every tap's product: the first row ("The conv and the gated norm on their entries") calls it, with a twin and a band of its own |
| beta / alpha projection | reference chain (`torch_ref.gdn_gates`) | no entry of cuDNN Frontend serves it apart from the fused step |
| gated RMSNorm + 8-bit quantise | reference chain (`torch_ref.gdn_norm_quantize`) | on this row the chain. `cudnn.GatedNormQuantPrefill` serves the step at 1 to 16,384 rows a call: the first row calls it, with a twin and a band of its own |
| 8-bit in-projection, out-projection (blocks of their own) | the decode step's rows at few rows of a pass and a graph of the sample's own behind them, where they serve; else the reference chain (`torch_ref.linear`) | the paragraphs "The two projections of a linear-attention layer" and "The graph of a projection" below |

So that row stands for an operation between chains, and its key says so: `torch_ref.gdn_chains` in the
key stands for the three functions of the chain in the table above and is no function of `torch_ref` itself.
`--provider`-style overrides reach the rows: a session built with
`overrides={"linear_attention.prompt": "fe.gated_delta_net+torch_ref.gdn_chains"}` runs its passes on this row, one
built with `overrides={"linear_attention.prompt": "torch_ref.gdn_prompt"}` on the chain alone; an override that
names a block only a pass has selects its row in the passes and is no override of the steps. On another GPU class, on
the stack `reference` and for a checkpoint with other head counts the chain serves, as the table above says. The row
names the class it has run on, compute capability 10.0: 10.3 and 10.7 are in the operation's own range, and the row
is widened when it has run there. The adapter reads no stack -- the three provider stacks select the same row and
make the same call --; the GPU cells of the row run the stack `fe-entries`, which needs no library beside cuDNN
Frontend, and the launch list of a pass was read there.

**The band of the second row** (`gdn_prompt_op`) is the one the operation's own tests hold it to: its bf16 output and its
final state under an rms ratio of 2e-2 against an fp64 recurrence (`test/python/linear_attention/test_la.py`). Here the
twin is the reference chain run token by token from the same state, and in every call the line holds: the rows in
front of the gated norm and the state in the slots of the call's sequences, each under that ratio; every value finite;
every other slot of the pool, the null slot included, and the conv history byte for byte; and the 8-bit codes the block
returns byte for byte those the chain's own gated norm and quantisation make of the block's own rows -- that part of
the block is the chain, so what the block returns is held, not only what the operation returns. The share of bytes
equal to the chain's own codes is printed, not gated: the two stand on rows that differ inside the band. The operation
accumulates the state over the tokens of a call in its own order and precision where the chain rounds it to fp32 token
by token, so no bracket of two values holds the distance; an error in the layout of an operand moves the ratio to
order one.

**The ratio is an average over a call**, the form of the operation's own tests, and this is the one band of the sample
that is not judged element by element. One value head of one sequence, or one row among many, can be wrong under it:
the more rows a call has, the more. The line therefore prints beside it the largest ratio of one (sequence, value head)
of a call -- for its rows and for its state -- and of one single row, each with its layer and place. They are printed
and gate nothing: no band is declared for a cell.

**The conv and the gated norm on their entries.** The second kernel row of the block, below the row of "The gate
values on the bf16 multiply" and above the row of the recurrence alone. A plan takes the first row that serves, so
a pass runs on it with no override where the row above does not serve and this one does: on compute capability
10.0, in the three provider stacks, at the published head counts and the conv's four taps, at another hidden width
than the published one (elsewhere in a command its key
selects it: `--provider linear_attention.prompt=fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+torch_ref.gdn_gates`,
or `overrides=` of a session). On that row every part of the layer is ONE call for every token of every sequence of the
pass, three of them on entries of cuDNN Frontend:

| call of a linear-attention layer | served by | how it is called |
|---|---|---|
| causal conv + SiLU, with its history | `cudnn.ops.causal_conv1d`, one call a layer and pass | `causal_conv1d(x, weight, None, "silu", initial_states=<the history of the sequences' slots>, return_final_states=True)`: `x` is `[sequences, channels, tokens]` over one contiguous copy of the pass's conv rows, the history `[sequences, channels, 3]`; what the operation returns as the history behind the call is written back into the slots |
| beta / alpha projection (the gate values) | reference code (`torch_ref.gdn_gates`), one call a layer and pass | no entry of cuDNN Frontend serves it apart from the fused step: it stays the chain's function, handed every row of the pass at once where the chain hands it one row a sequence, once a token. The function is row-wise and keeps no state; a checked pass holds its values to the chain's byte for byte (the line `gate values`, below). With `--reference-precision ieee-fp32` the row keeps the chain's calls, one a token, their rounding once a group of tokens as on the row of the recurrence alone |
| recurrence | `cudnn.linear_attention.gated_delta_net`, one call a layer and pass | the call described above, the same on both rows |
| gated RMSNorm + 8-bit quantise | `cudnn.GatedNormQuantPrefill(device, 48, eps, bf16=True, quant="e4m3_static")`, one call a layer and pass | `entry(o, z, norm_weight, out_scale, codes, out)`: `o` the rows the recurrence returned, `z` the gate rows as the in-projection left them, the norm weight as stored, the scale as one fp32 element; `codes` and the bf16 rows `out` are buffers of the call |

The band of the row (`gdn_prompt_entries`) holds every part to its own entry's band, on the operands that entry was
handed in the same call, so no part is charged with the distance of the part in front of it:

* **the conv** sums its four products in fp32 and rounds once, where the chain rounds every product to bf16: its
  bytes are not the chain's, by its arithmetic. Every element is held within `3e-2 + 3e-2 x |reference|` of the conv
  with one rounding (`torch_ref.gdn_conv_rows`), the band the operation's own tests hold it to for bf16 operands
  (`test/python/causal_conv1d/cutedsl/test_causal_conv1d_bulk_sm100.py`); the history it returns is the chain's, byte
  for byte. The line prints the share of its bytes that are those of the conv with one rounding, and the chain's.
* **the recurrence** is held to the operation's band as on the row of the recurrence alone, against the chain's recurrence token by
  token on the BLOCK'S conv rows; every other slot of the pool byte for byte.
* **the gated norm** documents a rounding chain and no tolerance -- fp32 arithmetic and one rounding to bf16 --, so
  every element of its bf16 rows is held within one bf16 unit, row by row, of the chain's gated norm of the block's
  own rows: the two bf16 values around the normalised value are that close. Its codes are held byte for byte to the
  static rule on the bf16 rows the entry wrote (`weights.quantize_fp8`: the reciprocal of the scale formed in fp32 and
  one multiplication, the entry's documented last step). The chain divides by the scale, so its codes of the same
  rows are a printed share.

**The gate values** are no part of that band. They are made by the chain's own function in one call for the rows of
the pass, and nothing in that function reads another row, a position or a state -- but that the multiply inside it
sums a row's products to the same bf16 value at both row counts is the library's doing and stated nowhere. So every
checked pass computes both: the adapter's one call, and the chain's calls token by token at the decode step's shapes,
which the twin keeps of the same call. A line of its own, `gate values`, compares them element for element and
prints the count compared and the count that differ; it passes at zero differing values and on finite values alone.
A call that hands it values of another shape than the chain's -- none at all included -- fails it by the count of
the chain's values.
No band stands behind it. A plain pass makes the one call and no other. The line is the only one that sees a single
value on the other side of a rounding: the recurrence such a value feeds stays far inside the operation's band.
The one call is the row's way where the run accumulates in fp64, the default: the two sums of a row are then far
closer than a bf16 step, and no value was seen to differ. Under fp32 accumulation (`--reference-precision ieee-fp32`)
a few values in ten thousand come out on the other side of a rounding, so there the row keeps the chain's calls, one
a token, with their rounding once a group of tokens as on the row of the recurrence alone; the line then compares
those calls with the twin's and says so.

Printed beside them and gated nowhere: the rms ratios against the chain's OWN rows and state, the conv's distance
included; the shares of code bytes equal to the chain's; the largest ratio of one (sequence, value head) and of one
row. The seven byte lines of a held pass and the hand-over line are those of the row of the recurrence alone: the twin returns the
chain's own result and leaves the chain's state and history, so a held pass goes on as a pass of reference chains.
In the kernel check of a traced pass every call of the block launches at least one kernel of the conv and of the
recurrence -- named and counted, never pinned -- and exactly one of the gated norm's entry. The row has run on
compute capability 10.0; 10.3 and 10.7 are in the entries' own ranges and the row is widened when it has run there.

**The gate values on the bf16 multiply.** The first kernel row of the block
(`fe.gated_delta_net+fe.causal_conv1d+fe.gated_norm_quant_prefill+fe.batch_invariant_matmul_bf16`), the row a pass
takes with no override on compute capability 10.0, in the three provider stacks, at the published widths. It is the
row above with these changes; every other call of it is that row's:

* **the gate values** are ONE call of a graph the sample builds with `cudnn.pygraph`, `y = matmul(activation,
  weight)` on bf16 operands under the numerical note `BATCH_INVARIANT` (`providers/fe_graph.py`: `MatmulBf16Graph`):
  the normed rows of the pass `[rows, 5120]` and the stored weight `[96, 5120]` as its transposed view, each read
  where it stands, into `[rows, 96]` bf16. The engine the package plans the graph on is read back and held to
  `batch_invariant_gemm`; it sums in fp32 and rounds once. The graph is built while the run is planned, one per row
  count; a call never builds and is held to the rows of its own plan, so a graph another plan built in the same
  process serves none of its calls. No multiply of a library is left in a call of the block.
* **the queries, keys and values** go to the recurrence as three column ranges of the conv's rows where they stand,
  not as three copies: the operation reads a column slice of a wider per-token buffer whose token pitch and column
  offset are multiples of 16 bytes (`docs/operations/LinearAttention.md`), and a row of the conv is 20,480 bytes with
  the keys at byte 4,096 and the values at byte 8,192. The conv's rows are a buffer of the call's own, written by
  the conv's launches alone. The copy of the pass's rows in front of the conv stays: the row hands the conv its rows
  as the row above does, contiguous channel-last rows of the call's own, and the rows of a pass are a column range of
  the in-projection's. The conv's operation also reads token rows that stand at a pitch in a wider buffer, for
  inference (`docs/operations/causal_conv1d/causal_conv1d.md`); neither row hands it such rows.
* **the alpha and beta logits** go to the recurrence as views as well, as the two column ranges of the multiply's
  rows where the multiply wrote them, not as two copies: a row of the logits is 192 bytes, the beta logits at byte 0
  and the alpha logits at byte 96. They are `[rows, 48]` operands the kernels do not move through TMA: what they
  rest on is the document's general sentence, that operands may be strided views, and not its 16-byte sentence,
  which is about the rank-3 operands. And **`cu_seqlens`** is a tensor of the plan: made at the block's first call for a
  pass size -- its first use, while the run is planned -- and handed to every later call, which launches nothing
  for it.
* **the history** is read and written where the session keeps it. The slots of the sequences are a range, and the
  state says so where it makes the slot ids: the tensor, and the same slots as host integers (`state.SequenceSlots`),
  which the pool of every linear-attention layer carries to the block. The block is handed the session's tensor,
  finds the range by the identity of that tensor and by its count of in-place writes, which must stand as it stood
  where the state made the pair -- two facts the host holds: it reads no value of the tensor, on the host or on
  the device -- and takes the histories of the pass as ONE slice of the pool. A contiguous copy of the slice is the
  conv's initial state, and the slice itself is where the conv writes the history behind the pass (its keyword
  `final_states_out`; the two may not share memory, which is why the copy stays). In a run with draft tokens the
  pool holds more columns a slot than a pass moves on; the slice keeps the pool's slot pitch and the other columns
  are not written. The bytes are those of the row above's gather and scatter in every slot and column
  (`test_a_call_of_the_row_of_the_multiply_leaves_the_bytes_of_the_call_that_gathers_and_scatters`). With slot ids
  that are not the session's own tensor, with that tensor once it has been written in place (its slots are then
  known by its values alone), and on an installed package whose conv has no `final_states_out`, the block makes
  the row above's statements: the cast, the gather and the scatter. The bytes are the same either way, so the
  block says which way its last call took the history (`history_by`: `"pool"` or `"index"`). The block's first use,
  while the run is planned on a GPU, is a call on scratch operands and leaves its word as any call does: behind
  planning `history_by` is already set, to `"pool"` where the installed conv has `final_states_out`, whatever way
  the calls of the run then take. So a run that times or counts a call of this row reads the word behind that call,
  for every call it counts.

A call of the row so does without six launches of the row above: the cast of the slot ids, the gather and the
scatter of the history, the two copies of the logits and `cu_seqlens`. Launches of PyTorch's are left only in front
of the multiply: two statements of the block -- the copy of the pass's rows and the copy of the history that is the
conv's initial state -- and those the conv's operation makes itself around its kernels, the copy of the history it
leaves into the pool among them. The block's two, against eight with the row above's statements, are counted on the
host as the operations of a call that write values
(`test_a_call_of_the_row_of_the_multiply_writes_values_in_two_statements_of_its_own`); which launches the conv makes
is its own choice for the call. The count of record is the launches of a traced call on a GPU.

**What orders the launches of a call.** Each launch's own wait; no launch of PyTorch's stands between the multiply
and the recurrence, so nothing but those waits orders them:

| launch | starts | reads what an earlier launch wrote |
|---|---|---|
| the launches of PyTorch's and the conv's kernels, in call order | each when the launch in front of it has ended: none carries the dependent-launch attribute, none releases its dependents | each the result of the one in front |
| the bf16 multiply | where the package launches it as a dependent, when the item in front of it in the stream releases it or ends. That item is the conv operation's copy of the history into the slice of the pool, which need not be a kernel: on a state of one token per sequence, where the slice is one dense block, it is a device-to-device memory copy. Kernel or memory copy, it requests no overlap, and the toolkit lets a dependent launch overlap only with a kernel in front of it in the stream that requests it: when that copy has ended. It waits in front of its first read | the normed rows of the pass, written in front of the block |
| the recurrence's first launch (the L2 norm of the queries and keys) | when the multiply releases its dependents: at the multiply's entry in a pass of few rows (its engine's choice; 64 rows at most on some GPU classes), at its end otherwise. Its first statement is its wait, which returns when the multiply has ended. The multiply allocates its tensor memory behind that release; this launch allocates no tensor memory, no shared memory and no barrier, so while it waits it holds nothing the multiply still needs | the conv's rows -- not what the multiply writes |
| the recurrence's set-up launch, then its kernel | each waits, in front of its first read of memory, for the launch directly in front of it; none releases its dependents, and neither does the first launch, so none starts before the multiply has ended | the kernel reads the logits behind its wait: the set-up launch has ended, so the first launch has, so the multiply has -- its rows are complete |
| the gated norm + quantise | when the recurrence has ended: it carries no attribute | the rows the recurrence returned |

The band of the row is the row above's (`gdn_prompt_entries`), part by part. The line `gate values` holds the
kernel's values to the chain's -- the twin's own function token by token at the decode step's shapes, in the run's
accumulation, independent of the kernel -- in the band of every multiply that rounds once, `bf16_rounding`: every
value finite and within one bf16 unit of the chain's. It prints the count compared and the count outside the band,
which gates at zero, and beside them the count of another byte than the chain's and the largest distance in units,
which gate nothing. This is the one line whose rule differs between the two rows: on the row above, whose values are
the chain's function in one call, it is a line of bytes as before, and no other line, band or number moved. The
recurrence of the row reads the kernel's values, so the chain's recurrence it is held to is fed those values too, as
it is fed the block's conv rows: its band stays the operation's own, on the operands it was handed. In the
kernel check of a traced pass a call of the block launches at least one kernel of the conv, of the recurrence and of
the multiply, and exactly one of the gated norm's entry. Where the row does not serve -- another GPU class, another
width -- the block is on the row below it that does, by the table of the pass, which every run prints: nothing is
chosen at run time and nothing falls back on a failure. The row names compute capability 10.0, as the row above does.

**The two projections of a linear-attention layer.** The in-projection and the out-projection of a linear-attention
layer are blocks the decode step has too. In a pass each has two rows above its chain, and every row count of a pass
is on exactly one of them or on the chain: at few rows the step's own row -- the same key, band, form and weight
shapes, at the rows of a pass (`configs._step_rows`) --, and behind it a graph this sample builds itself
(`fe.batch_invariant_matmul_fp8`, the next paragraph). On compute capability 10.0, in a pass of up to 32 rows on the
stack `native`, the table of a pass has these lines instead:

| block | calls per pass (64 layers) | provider key | entry [form] |
|---|---|---|---|
| 8-bit in-projection (linear attention QKVZ) | 48 | `fe.fp8_projection_decode` | cudnn.Fp8ProjectionDecode [SPLIT_K 1, MMA_M 128, STAGES 8, TMEM_COLS 32, PREWAIT_WEIGHTS True, HOLD_TMEM True, PDL True, PDL_RELEASE True] + one of 2 forms, by call site |
| 8-bit out-projection (linear attention) | 48 | `flashinfer.bmm_fp8` | flashinfer.gemm.bmm_fp8 [BACKEND auto] |

and in a pass of 64 rows or more, on the stacks `native` and `fe-entries`, these:

| block | calls per pass (64 layers) | provider key | entry [form] |
|---|---|---|---|
| 8-bit in-projection (linear attention QKVZ) | 48 | `fe.batch_invariant_matmul_fp8` | cudnn.pygraph matmul x two scalar scales, numerical note BATCH_INVARIANT [OUT_FEATURES 16384, IN_FEATURES 5120] |
| 8-bit out-projection (linear attention) | 48 | `fe.batch_invariant_matmul_fp8` | cudnn.pygraph matmul x two scalar scales, numerical note BATCH_INVARIANT [OUT_FEATURES 5120, IN_FEATURES 6144] |

| block | row of a pass | stacks | rows of a pass |
|---|---|---|---|
| in-projection | `cudnn.Fp8ProjectionDecode` on the stored codes, in the step's form | `native`, `fe-entries` | 2 to 32 |
| in-projection | the graph on the stored codes | `native`, `fe-entries` | 33 to 8,192 |
| out-projection | the library's 8-bit multiply on the stored codes, `flashinfer.gemm.bmm_fp8(backend="auto")` | `native` | 2 to 63 |
| out-projection | the graph on the stored codes | `native` | 64 to 8,192 |
| out-projection | the graph on the stored codes | `fe-entries` | 64 to 8,192 |

Under a weight merge rule that keeps one scale per weight row (`merge_rule="own_scale"` of a session) the graph,
which reads one scale per operand, is no row of the run -- its rows name the weight they multiply on with one scale
(`one_scale` in `configs.py`), and the plan passes them over -- and a pass runs the in-projection on its chain and
the out-projection on its chain from 64 rows: no adapter of the graph is built, and the table of the pass names the
chain and says why in the chain's row (`cudnn.pygraph matmul x two scalar scales, numerical note BATCH_INVARIANT
takes one scale per weight; the merge rule 'own_scale' keeps one per weight row`).

On `fe-entries` an out-projection of 2 to 63 rows is its chain: that stack has no library row, and the graph's row
starts where it was run. What counts is the rows of a pass, `sequences x C`, not its tokens: 32 tokens of one sequence
and 8 tokens of four are on the in-projection's entry, 33 tokens of one sequence and 9 of four on its graph. So a
prompt of one sequence of 8,192 tokens runs both projections on the graph, and a short prompt -- or the short last
part of a long one -- runs them on the step's rows. The table of a pass a run prints before the load, and what its
`first token:` line there says of the blocks of a pass, are of the full chunk (`Session.pass_table`,
`Session.pass_blocks`): for a part of up to 32 rows they name the graph where the part runs the entry. What ran is
named by the lines under `blocks of a pass` and by the performance mode: its report and the line of its time to first
token are read from the plan of every part the prompt was fed in (`Session.fed_blocks`). The in-projection is on a
kernel row in every pass, its entry or the graph, and is named once; on `fe-entries` a prompt of 26 tokens names the
out-projection under its chains, and a prompt of a full chunk and a short remainder names it in both lists, each time
with its passes (`projection.fp8.out (passes of 26 tokens)`).
An override of the step's in-projection (`--provider projection.fp8.in=torch_ref.linear`) selects no row of a pass.
Where the graph serves it, the full chunk's plan multiplies on the stored 8-bit codes of both weights, so the load
keeps them whatever the step's rows are, and every part runs on the row the table names for its rows; a part whose
row reads a stored form that no plan of the load named runs on the row of the full chunk's plan instead
(`Session.pass_plan`). On the stacks
`fe-cublas` and `reference`, on compute capability 10.3, 10.7 and every other class, and for a checkpoint with other
weight shapes both blocks are their chains: the rows name the class they have run on at the rows of a pass, and are
widened when they have run on another. The step's rows of the entry for the out-projection of a verify step are no
rows of a pass. On the stack `native` the library is asked for where its row serves: a pass does not fall to the
chain when it is not installed, the run stops with the library's name. In a pass only the linear-attention layers
call the two blocks; the projections of an attention layer are inside its own block (`attention.prompt`): its
reference chain, or the gated attention block ("The attention layer on the gated attention block", below).

**The graph of a projection** (`providers/fe_graph.py`). Behind the step's rows a projection is ONE graph of cuDNN
Frontend's public graph API (`cudnn.pygraph`) with three operations -- the multiply of the two 8-bit tensors, the
product of their two static scales, and the product of both as the bf16 output:
`y = mul(matmul(activation, weight), mul(sa, sb))`, the graph the page of the multiply describes
(`docs/operations/Matmul.md`, "Batch-invariant FP8 and FP4 forward"). The graph asks for the numerical note
`BATCH_INVARIANT` and nothing else: it names no engine, passes no knob and sets nothing of the process, so which
engine plans it is the package's own choice under the note. The adapter reads the name of that engine back from the
planned graph and holds it to the one the row has run on, `batch_invariant_gemm`; an installation that plans the
graph on another engine is a SKIP that names both.

- **The weight** is the stored 8-bit tensor the decode step's rows multiply on, handed over as its transposed view:
  the graph declares `[K, N]` with the strides of the stored `[N, K]` rows. The load keeps no second layout of the
  weight and a call copies nothing; the two scales are one fp32 element each on the device, made before the block's
  first call from the scales of its call site -- at the load, or where a pass of another size has its plan
  resolved. A call launches the kernels of the graph's engine and nothing else, and waits for nothing. Nothing of
  the multiply names a weight row (`any_row_order`): the gated attention block of the same run asks the load for
  the in-projection of ITS call site in its own band order, which is one row order of that weight and not two, and
  rows the graph wrote on a weight kept in such an order would carry it to their reader.
- **One graph per row count.** A graph is one row count and one weight shape. The plan of a pass builds the graph of
  ITS rows while the run is planned -- the full chunk's before the load, where a decline belongs; another part size
  at its first pass -- and the process keeps it for every session. The load launches the full chunk's graphs once on
  zero operands. A call never builds: a call at another row count than its plan's is an error that names both
  counts, also where a graph of that row count exists in the process.
- **Where the rows start.** The first row count of each row is where the graph was timed against what served that
  row count before it, on the operands of a pass (`configs.GRAPH_IN_FIRST`, `configs.GRAPH_OUT_FIRST`): the chain for
  the in-projection behind the entry's 32 rows, the library's multiply for the out-projection on `native`, the chain
  on `fe-entries`. The rows are of compute capability 10.0, where they were run; the engine's own range is wider.
- **Its kernels.** Which kernel the engine launches for a call is its plan for the shape -- it picks the tile of its
  multiply by the rows --, so the row names none. The kernel check holds every call of the graph to the kernels of
  that engine by name (`cudnn_kernel_cutlass_kernel_cudnngemmbatch_invariant_...`, the id `batch_invariant_gemm`),
  at least one a call, and prints what was launched with its count; a kernel of that engine in any other call fails
  by the call's name, and so does a kernel of another operation's engine in a call of the graph. The engine's
  kernel carries no dependent-launch attribute at this graph: it starts when the launch in front of it has ended.
- **Batch invariance** is what the graph asks of its plan; the row states no GPU class on which a pass is gated on
  it, and one sequence alone against the same sequence among several is not run for a pass.

All four rows keep the band of the step's rows, `bf16_rounding` -- every element finite and within one bf16 rounding
of the twin's, the reference multiply on the same operands: the graph accumulates in fp32 and rounds once, as the
entry does -- and a row-wise block of a pass is held to one bar beside its band (`tie_out.ROW_WISE_BANDS`): every row
of every bf16 output of a call at a cosine above 0.999 against the same row of the twin's (`tie_out.BLOCK_COSINE`).
The largest distance of an element is printed beside it with the count of elements beyond 0.02
(`tie_out.BLOCK_ABSOLUTE`) and gates nothing. The in-projection's entry keeps the launch order of the step -- it
waits for the norm in front right before it reads the 8-bit operand and releases its successor early --: behind it
in a pass stands the first launch of the linear-attention block, a launch of PyTorch's own on both of that block's
rows, which carries no dependent-launch attribute and starts when the kernel has ended.

**The attention layer on the gated attention block.** The fourth block of a pass with a kernel row. On compute capability 10.0, on
the stacks `native` and
`fe-entries`, a pass of one sequence (2 tokens to the rows a pass admits: `PASS_ROWS`, 8,192 today) or of four (2
tokens to a quarter of those rows each: 2,048 today) runs every attention layer on `cudnn.GatedAttentionBlockFwd` in its
EXTEND form with 8-bit projections and bf16 attention (provider key `fe.gated_attention_block_extend`): ONE call per
attention layer over the whole chunk, from the 8-bit operand of the in-projection to the layer's branch. The table of
such a pass names the block in the layer's row
(`attention.prompt ... cuDNN FE  cudnn.GatedAttentionBlockFwd  1 sequence x 2-8,192 tokens, ... pages of 64`) and
counts it under `cuDNN FE`, with the norm's row (below) and the graph of the two projections, in front of the recurrence's row
(`by provider: cuDNN FE 3 | cuDNN FE + PyTorch 1 | fallbacks 4 (PyTorch chains 4) | PyTorch 2` on the stack `fe-entries` at four
sequences; at one sequence the entry of the quantise of the head's operand is counted with them, `by provider: cuDNN FE 4 |
cuDNN FE + PyTorch 1 | fallbacks 3 (PyTorch chains 3) | PyTorch 2`; on `native` the library's rows of the MLP's down multiply
and the head stand behind the recurrence's, at one sequence `by provider: cuDNN FE 4 | cuDNN FE + PyTorch 1 | FlashInfer 2 |
fallbacks 1 (PyTorch chains 1) | PyTorch 2 | unverified in CI: 2`); the table `kernels, planned` prints the row's form behind the entry
(`cudnn.GatedAttentionBlockFwd [thd True, cu_seqlens True, kv_source paged, paged_kv_page_size 64, quant bf16_attention]`).
The rows' upper ends are read from `PASS_ROWS`, not written beside it: whoever changes the
rows of a pass changes what these rows claim, and runs the block's cells -- which take their longest prompt from the
same name -- at the new length first. At 8,192 tokens the one call of a layer covers 128 pages of the cache. Every other shape, stack and class keeps the reference chain: the other sequence
counts, the stacks `fe-cublas` and `reference`, and every class the block's calls of this sample have not run on.

So does a load whose merge rule keeps one scale per weight row (`merge_rule="own_scale"` of a session). The block
multiplies on the layer's merged in-projection with its one scale, and its rows say so (`one_scale` in `configs.py`):
under that rule the plan passes them over, the load is asked for no band order, and the table of the pass names the
block in the chain's row (`attention.prompt ... torch_ref.attention_prompt ... fallback: reference chain, its
preparation and core token by token (cudnn.GatedAttentionBlockFwd takes one scale per weight; the merge rule
'own_scale' keeps one per weight row)`). The block's row by name
(`--provider attention.prompt=fe.gated_attention_block_extend`) declines such a run before the load, with that
sentence and the rule to load with.

| stage of the call | what it reads and writes |
|---|---|
| in-projection | the stored 8-bit codes of the layer's merged weight in the block's band order -- the queries of every head, the gates, the keys, the values -- which the load keeps for the layer (`stored_operands`, `fe.attention_band_order`) |
| norm and rotation of queries and keys | the layer's two norm weights as `1 + w`, formed in fp32 and rounded to bf16 once; the cos / sin rows of the chunk's positions from the state's table, their halves side by side |
| cache write | the keys and values of the chunk into the layer's pool of pages (64 positions a page), at the slots the state's tables name: the rows the decode step's preparation and attention core read next |
| attention | every token over the positions its sequence holds up to its own, through the state's page table and lengths |
| gate, 8-bit cast, out-projection | the gate on bf16 rows, the cast at the layer's static scale, the out-projection on its stored codes |

A call is eight launches, in that order -- the multiply, the norm and rotation, the cache write, the attention's setup,
the attention, the gate, the cast and the multiply again -- with nothing launched between them. In front of the first
the adapter prepares the call with launches of PyTorch's own -- a layer's norm weights and the cos / sin rows of the
table once each, at several sequences the rows of the state's tables -- and the row declares that family beside its
eight kernels, so the kernel check of a pass counts them to the call. The block is called in
the form its row names (`thd True, cu_seqlens True, kv_source paged, paged_kv_page_size 64, quant bf16_attention`: the
adapter passes exactly these) and declared for the exact shape of a call (`sequences x tokens` rows, no pad row) on
the session's own pool and page table, once per shape and launch stream. The full chunk's declaration is made and compiled while the run
is planned, before the load, in the layout the session's state will have -- the pages of its capacity, the page-table
row of the run's maximum length -- so the first pass of a full chunk calls the declaration its plan made; the load
launches it once where a full chunk fits the pages a sequence owns. The declaration of any other chunk size is made at
the first pass of that size (minutes on the first run of a machine, nothing on a later one). The scales of a layer are
the block's four per-tensor scalars, written in front of a call whose scales are not those of the call before it; a
model with several attention layers shares one declaration among them. At one sequence the cos / sin rows and the
slots are views of the state's tables; at four they are copied sequence by sequence into buffers of the declaration,
one launch each.

A declaration holds what its launches write -- its workspace, those buffers, the scales of the layer it was last called
for -- so the process keeps one per launch stream: PyTorch's current stream on the device where the block is declared
and called. The sessions of one stream share a declaration, and the stream runs their calls in the order they were
issued, one after another; sessions on two streams, which nothing orders, have a declaration each. A pass on another
stream than the one its run was planned on declares the block again at its first call.

The block is not the layer's reference chain at other rounding points alone -- its attention runs over the chunk at
once -- so its call is held to a **band** against the chain kept stage by stage (`tie_out`, band
`attention_block_extend`), per call:

| item | bar |
|---|---|
| branch, gated attention output | the cosine of every sequence's rows above 0.999 |
| cache | the pool rows of the call's positions are, bitwise, the keys and values the block's attention read; every key row and every value row of them -- one position of one key / value head -- is at a cosine above 0.999 against the chain's row; every other byte of the pool is untouched |
| 8-bit operand of the out-projection | bitwise the cast of the block's own gated output |
| every value | finite |

The rows a call writes into the cache are not the chain's bytes, and every decode step behind the pass reads them. A
row the block made wrongly, wrote and read is, bit for bit, the row its attention read, so the bitwise item cannot see
it: the cosine of each key row and each value row against the chain's row is what holds it, at the band's one bar (a
row of zeros is at cosine 0).

Printed with the line and not gated: how far the rows the block wrote and its 8-bit codes are from the chain's own
bytes -- the block rounds its keys, values and gated output at other points than the chain -- and the distance of the
gated output element by element, counted against 0.02 below magnitude 2 and from it on. That is the bar of the block's
own tests against their twin, which rounds where the block rounds. **Against this sample's chain it is not held element
by element**, and the distance grows with the data: on seeded weights single elements in a million lie beyond 0.02
(0.0234); on the published checkpoint, over the 16 attention layers of a prompt of 58 tokens, 178 of 5,686,445
elements below magnitude 2 did, the largest 0.1016 away, and 1,136 of 15,187 from that magnitude on, the largest 0.25
-- with every cosine at 0.9998 or above. So the number is asserted nowhere in the sample, and a call on another
layer's scales or norm weights can stay inside the cosine.

Printed under the line and not gated either: the smallest cosine of ONE row of a call -- one position of one sequence
-- against the chain's row, of the gated output and of the branch, each with the row's layer, sequence and position.
The two gated cosines are taken over all rows of a sequence at once, so one wrong row of a long call stays inside
them: a row of zeros among `N` rows of equal norm lowers the cosine by about `1 / (2N)`, which is under the bar's
margin from about 500 rows on. No bar is declared for one row -- its margin on real weights is not established -- so
the line names the row and gates nothing.

What no line of the band holds is held where it can be held byte for byte, without a GPU
(`test/python/misc/test_model_samples_prompt_block.py`, on a block that records its calls): the operands the adapter
hands the block for a layer are that layer's -- its stored codes, its norm weights, its four scales in effect at the
call --, the cos / sin rows are the state's rows of the call's positions, and the slots, the page table and the
lengths are those of the call. Two items of the block's contract are judged nowhere in this sample and rest on the
block's own tests: that a prompt leaves the same rows whatever chunks it is fed in, and whatever the page of the pool.

**The add + RMSNorm + quantise on the decode step's entry.** One more block of a pass has a kernel row above its
chain. On compute capability 10.0, in the stacks `native` and `fe-entries`, at the published width (hidden 5120), the
table of a pass has this line instead:

| block | calls per pass (64 layers) | provider key | entry [form] |
|---|---|---|---|
| residual add + RMSNorm + quantise | 129 | `fe.add_norm_quant_decode` | cudnn.AddNormQuantDecode [PDL True, PDL_RELEASE True] + one of 6 forms, by call site |

It is the decode step's row at the rows of a pass (`configs._step_rows`): the same entry, key, band and launch form,
and the same six forms by call site -- a layer's input norm writes the 8-bit operand of the in-projection, and the
normed bf16 rows where a linear-attention layer reads them; the norm in front of an MLP writes 4-bit codes; the final
norm writes bf16 rows. A norm of a pass is ONE launch over every row of the pass, 129 launches a pass at the published
layers, where the chain is PyTorch's launches. What the row states for itself:

* **Its rows: 2 to 8,192.** The entry serves 8,192 rows a call, the rows of the longest pass; the step's own row ends
  at 1,024. A part of one token is a decode step and takes the step's row.
* **Its class: compute capability 10.0**, the one class the row has run on at the rows of a pass. On 10.3, 10.7 and
  12.x, in the stacks `fe-cublas` and `reference`, and for a model of another width, the chain serves.
* **Its launch form: the step's**, early release included (`PDL_RELEASE`). In a pass every launch behind a norm is one
  of PyTorch's -- the first launch of the reference chain of the in-projection, of an attention layer, of the MLP's
  gate / up or of the head's quantise --, which carries no dependent-launch attribute and starts when the norm's
  kernel has ended. A row that puts a kernel of cuDNN Frontend behind a norm of a pass has to state, as the step's
  table does for its pairs, that this kernel waits in front of its first read of the norm's rows.
  Four rows do, and are the exceptions to the sentence above. The in-projection's, in a pass of up to 32 rows on these
  stacks: there the launch behind a layer's input norm is that entry's, the step's own pair, which waits for the norm's
  kernel right before it reads the 8-bit operand. (In a pass of 33 rows or more the in-projection is on the graph the
  sample builds, above. That row states that its kernel carries no dependent-launch attribute: like a launch of
  PyTorch's it starts when the norm's kernel has ended, and the norm's early release changes nothing for it.)
  And the gated attention block's, at one sequence and at four on these stacks: the first kernel of a call is the
  block's multiply of the in-projection, which reads the 8-bit operand the layer's input norm wrote. It is a kernel of
  cuDNN Frontend's matrix-multiply engine; where that engine launches it as a dependent launch (its template's own
  constant, not the block's switch), it waits for the kernel in front of it at the head of every role that reads or
  writes global memory. What the adapter launches in front of a call -- PyTorch's, above -- stands between the two
  where it runs.
  The MLP's gate / up entry, in a pass of 2 to 64 rows on these stacks (below): the step's own pair with the norm in
  front of the MLP. The entry takes the norm's 4-bit operand as it is, in one launch, and every role of its kernel
  waits for the norm's kernel in front of its first read of the operand and of its scales and in front of every store;
  what it loads above a wait is its own weight.
  And the entry of the quantise of the head's operand, at one sequence on these stacks (below): the step's pair with
  the final norm. It waits in front of its first read of the row; the one load in front of that wait is the layer's
  constant scale.

**The band of that row** is the step's (`add_norm_quant`: the norm at the kernel's rounding points). In a pass two bars
stand beside it on the block's line (`of a pass: ...`): every row of every bf16 output of a call is held at a cosine
above 0.999 against the same row of the twin (`tie_out.BLOCK_COSINE`, gated), and the largest distance of an element
is printed with the count of elements beyond 0.02 (`tie_out.BLOCK_ABSOLUTE`), which gates nothing. The band is the
tighter statement of the two.

**The MLP and the head on the decode step's kernel rows.** Four more blocks of a pass have a kernel row above their
chain on compute capability 10.0: the decode step's own rows -- the same entry, form, band and twin -- at the rows of a
pass. In the stack `native` the table of a pass of one sequence of 64 tokens has these lines instead -- and so has the
table of every longer pass, where the gate / up line is its interim row's, below --; in `fe-entries`
it has the two lines of cuDNN Frontend's entries, and the two multiplies stay on their chains:

| block | calls per pass (64 layers) | provider key | entry [form] |
|---|---|---|---|
| MLP gate / up + SiLU x up + quantise | 64 | `fe.swiglu_fp4_decode` | cudnn.SwigluFp4Decode [TOKEN_TILE 64, PREWAIT_STAGES 2, L2_EVICT_FIRST True, MAX_CLUSTERS 148, PDL True] |
| MLP down | 64 | `flashinfer.mm_fp4` | flashinfer.gemm.mm_fp4 [BACKEND cute-dsl, TUNED False] |
| 4-bit quantise of the output head's operand | 1 | `fe.row_quantize_fp4_decode` | cudnn.RowQuantizeFp4Decode [WIDTH 5120, PDL True, PDL_RELEASE True] |
| output head | 1 | `flashinfer.mm_fp4_head` | flashinfer.gemm.mm_fp4 [BACKEND cute-dsl, TUNED False] |

* **MLP gate / up.** The entry serves a pass of 2 to 64 rows -- sequences x tokens per sequence --, each row count on
  the row of its token tile (2-8, 9-16, 17-32, 33-64), as in a verify step, and a pass of more rows on its interim
  row, the next item. Its operand
  is the quantised row of the norm in front of the MLP. Where that norm is on its kernel row (above: these two
  stacks), the operand comes in the entry's layout and the call is the entry's one launch, as in a decode step.
  Behind the norm's reference chain the block scales come row
  by row, and the block brings them into its layout by launches of PyTorch's, which the kernel check of a pass names
  beside the entry's kernel. An
  override of the step's block (`--provider mlp.gate_up=torch_ref.linear+torch_ref.silu_mul_quantize`) selects no row
  of a pass. The step is then on the chain by the override, and the full chunk and every part of a pass are on the
  entry by their rows: the plan of the full chunk reads the 4-bit codes of that weight in the entry's row order, so
  the load keeps them, beside the bf16 copy the step's chain reads. (A part whose row reads a stored form the load
  did not keep runs the block on the row of the full chunk's plan, `Session.pass_plan`; with the interim row no part
  of this block is such a part.) What the performance mode says served the passes of a prompt is read from the plan
  of every part (`Session.fed_blocks`): it names the block under its kernels at every length of a prompt.
* **MLP gate / up above 64 rows: an INTERIM row** (`configs.GATE_UP_INTERIM_ROW`, rows 65 to 8,192). A pass of more
  rows than one token tile runs the same entry in ONE launch -- the entry's own grid of 64-token tiles, in the form of
  the row of 33 to 64 rows: the same kernel, band, twin and stored weight, nothing of the form changed --, so every
  row count of a pass, 2 to 8,192, is on exactly one row and none is on the chain in these two stacks, at every
  sequence count of a pass. It is the decode step's kernel at the rows of a pass, **an interim and not a prefill
  kernel of this block**: its grid reads the whole weight once per token tile, it was written for the rows of a
  step, and this file states no time of it at the rows of a pass. It stands in for the block's reference chain,
  which evaluates the block in fp64 through PyTorch. **A kernel written for the rows of a pass replaces this row**:
  a change of that one name in the table of a pass, with the four rows of the token tiles and the chain as they
  are. A call on this row binds its two scalars as a call on every row of the entry does: as elements made before
  the first call from the static scales of the load, never in a call. Launch order at these rows: as at 64 -- the
  kernel signals the launch after it before its last output tiles are written; in `native` that launch is the
  library's down multiply, which waits in front of its first load, in `fe-entries` the chain's, which starts when
  the kernel has ended. A run counts the row as the kernel row it is -- with it a pass of one sequence in `native` has
  no block on a fallback row at any row count -- and the row says of itself that it is an interim
  (`ProviderRow.interim`): the first-token line of the performance mode names the block once more, `of them on an
  interim row: mlp.gate_up`, and keeps `not a time to first token of record` ("What is not here" below).
* **MLP down.** The library's 4-bit multiply at every row count of a pass, 2 to 8,192. Behind the entry it reads the
  entry's operand as it is, the decode step's pair. Behind the chain -- a gate / up that a selection puts on it --
  the block scales come row by row, and the block
  brings them into its layout by a launch of PyTorch's: the kernel check of a pass names that launch beside the
  library's kernel.
* **The head.** A pass calls its head on the last row of every sequence, so a plan of a pass resolves the three blocks
  of the head at one row per sequence -- the rows they are called with, not the rows of the pass: their rows are
  selected, their entries asked, compiled and used for the first time at that count. The quantise entry reads one
  block of memory and makes no copy; the last row of one sequence is that, the last rows of several are a strided
  view. So its row serves **one sequence**, and the chain serves two or more. The library's multiply serves the head
  at every sequence count of a pass, 1 to 128, on the entry's codes or on the chain's.
* **The bands** are the decode step's: `swiglu_fp4`, `bf16_rounding`, `row_quantize_fp4`. Beside its band, every bf16
  output of a call of such a row is held, row by row, to its twin's at a cosine above 0.999; the largest distance of
  an element is printed against 0.02 and gates nothing. A call that writes 4-bit codes with their block scales -- the
  gate / up entry, the head's quantise entry -- has no bf16 output: it is held at the same cosine on the rows its
  codes stand for, every code times the scale of its block, against the same rows of its twin's. The gate / up's
  twin returns one code per element, and where its own scaled value is within the bound of the encode scale of the
  midpoint of two codes -- `torch_ref.NVFP4_ENCODE_BOUND`, 5 x 2**-23 of the value; the midpoint itself included --
  it lists both (`torch_ref.nvfp4_code_bracket`): the kernel's encode goes through two approximate reciprocals and
  may write either. There the cosine reads the twin's row at the kernel's code where that code is the twin's second
  one and the block has the twin's scale byte; a code off the bracket, and every code of a block with another scale
  byte, is compared with the code the twin returned. One thing this reading cannot see: at an exact tie under a
  static scale and a block scale that are powers of two the entry's page states one code (round to nearest even);
  there the cosine takes either as well, and the tie rule is the entry's own suite's to hold. The bracket is formed
  from the twin's values alone, the bar stays 0.999 and the band `swiglu_fp4` is judged as it is; the block's line
  says behind the bar how many codes were read so
  (`with <n> codes at a rounding tie of the fp64 chain read as the chain's`). The line of the head's quantise has
  no such clause: its rows are held to the bytes its twin returned. A held pass goes on
  with the chain's own result behind such a call, so its byte lines stay gated. The `blocks of a pass` line of a run counts these rows beside the norm's, the recurrence's,
  the projections' and the gated attention block's -- `9 of 9 kernel rows` for one sequence in `native`, at 1,024
  tokens as at 64 --, with a line
  per block under it, and `kernels, a pass` holds every call to the row of its block.
* **Where these rows do not serve**: the stacks `fe-cublas` and `reference`, and every other GPU class -- compute
  capability 10.3 and 10.7 have not run them. The table of a pass has the chains' lines there.

**What the route costs on a provider stack today.** The reference chains of a pass multiply on bf16 copies of the
weights. The plan of a pass is one of the session's plans, so the load of a session with a pass keeps a bf16 copy of
every weight a chain of a pass multiplies on -- also of those the decode step reads on their stored format alone, and
of the two projections where a row of a pass multiplies on their stored codes: the chain of an attention layer reads
the copies of both of its projections (`Session.uncopied_weights`) -- and
the memory sentence counts them: for the published 64 layers about 51 GiB more in the stack `native` on compute
capability 10.3 and 10.7 (about 34 GiB in `fe-entries`), and about 15 GiB in the stack `native`
on compute capability 10.0, where the library multiplies the down projections and the head, and the entry the gate /
up, on their stored format in the step and in every pass and the load keeps no copy of those (the checks make the
copy their chains read, per call); about 13 GiB in `fe-entries` there, where the gate / up alone is read so in both;
none in `fe-cublas`, which holds a copy of every weight for its step.
It also counts the record of the prompt's parts and
the working memory of ONE pass, the largest a session of the run can feed -- a full chunk, or as many tokens per
sequence as the session has positions where those are fewer; the sessions of a run feed one after the other --: about
7.3 GiB at 8,192 rows, where the widest reference multiply holds its sums in fp64, their scaled copy and its result
beside its operand, and about 1.2 GiB at 1,024 rows, where a chunk of its weight in fp64 is the most. For a session
with a drafter it also counts the final-norm rows that pass hands over, which the session holds to the end of the
drafter's call behind the pass (`QwenDense.pass_rows_bytes`: arithmetic on the one tensor, two bytes a row and
column, 80 MiB at 8,192 rows). The working memory of that call is no term of the sentence: the call runs when the
pass has returned its own, and each of its two multiplies is narrower than the widest multiply of a pass; no run on
a GPU has read it. A run that does not fit is a SKIP with its estimate, before anything is allocated.
Where the block serves the attention layers of a pass, the load keeps the in-projection's codes in the block's band
order **beside** the copies the layer had: the bf16 copies of its two projections stay, for the chain the block is
judged against, and the working memory of the block's declarations is not in the sentence yet.

**The prompt record.** The session keeps the whole prompt, the tokens of every `prefill` call, the parts it was fed in and
one row per part -- the ids of the part's last token, the logits and the ids behind it (`Session.prompt_record`); its
`record` holds the steps behind the prompt alone. A prompt fed in several calls is one prompt. A prompt comes before the
first step.

**The checks.** `tie_out.run_checks` feeds the kept prompt again by the route, in the parts the run fed it in and launched
from Python -- in its own replay and in the reference stack's, whose session is built on the same route -- and holds the
row of every part with the steps: the first new token is part of `replay` (of a replayed run: the steps behind the prompt
are launched again from Python behind it, and the `recorded step` line names their positions). The traced pass feeds the
prompt the same way in front of its window; the kernels of the prompt's passes are not in that window, and the run
says so beside its kernel verdict. Both sides of these checks ran the same passes, so they do **not** hold a pass against
decode steps -- a pass that is wrong is wrong alike on both -- and a line under `tokens` says so. Where a kernel row
serves a block of the passes, the passes fed again run under a hook (`tie_out.PassTap`): every call of that block is
judged in the band of its row against its twin, from the state the pass left, on `blocks` lines of their own (`the
prompt's passes:`), and with the kernel check one pass is traced on its own behind the steps' check (`kernels, a pass`,
below). Where such a call writes the attention cache -- an attention layer on the gated attention block -- one line
more stands behind those `blocks` lines, `cache rows`: the rows of the call's positions are kept once, as the call left
them, and read again behind the prompt, in front of the first step. These passes go on with the block's own results,
as the run's do, so the rows are the block's own; a row that is no longer, byte for byte, what its call left there
fails the line by its layer, and the run. A run without such a call prints no such line.

```
  cache rows        the prompt's passes: every row a judged call wrote into the cache of its layer is, behind the prompt, byte for byte what the call left there (<rows> pool rows of <n> attention layers)    PASS
```

**A kernel row without a judged call.** What the plans of the passes serve on a kernel row and what the hook judged
are read apart, so that a feed whose calls never reach the hook cannot pass on lines it does not print. A block that
a pass calls and that the plan of a pass serves on a kernel row -- a row with a band of its own -- is owed a judged
call; without one the check that fed the passes fails on a line that names the block. The checks of a run print it
for the passes they feed again, the pass check and `tie_out.prompt_checks` for the passes they hold, and the
comparison at two sizes ("A pass of more than 1,024 rows" below) once per side, behind the size of that side's
passes. As the host tests print the three, on the row of the recurrence (the third for a side whose passes hold up
to 64 tokens):

```
  blocks            the prompt's passes: no call of linear_attention.prompt was judged against its twin, and the plan of a pass serves it on a kernel row    FAIL
  blocks of a pass  no call of linear_attention.prompt was judged against its twin, and the plan of a pass serves it on a kernel row    FAIL
  blocks of a pass  the passes of up to 64 tokens per sequence: no call of linear_attention.prompt was judged against its twin, and the plan of a pass serves it on a kernel row    FAIL
```

The count is of block names over the passes of one feed -- the passes a run's checks feed again, the passes a pass
check holds, the passes of one side: the kernel rows of the plans of every size of pass that feed fed, each name
once, and one judged call of a block pays for its name. That is where it ends. It does not count how many calls of a
block were judged, at which layers, in which passes or at which size of pass: a block whose calls were judged in the
passes of one size and in no pass of another is not named by it, and neither is one that was judged at one layer of
several. The count of calls on the block's line is lower then, and no line of these checks holds it to a number. In a
held pass a call that did not reach the hook goes on with the row's own result, so the byte lines of that check can
fail where that result is not the chain's bytes. Nothing is
owed for a block on a row without a band of its own (a reference chain, PyTorch's own call, a kernel whose row claims
the chain's bytes: the hook calls it as it is), for a row the plan keeps for a block that no pass of the model
calls, or for a part of one token, which is a decode step; and the checks of a run ask the count only of a session
that fed a prompt by the route. Whether a judged call is inside its band is the verdict of the block's own line.

**The pass check of a run.** A run of the program on the route therefore makes one check more, behind its other checks
and on every stack -- `--stack reference`, whose plain run checks nothing else, included: `tie_out.pass_checks(session,
prompts, max_tokens)` builds a session of the stack `reference` on route `decode-step` on the run's load, feeds both the
prompt from a fresh state and prints the comparison below under one line that says what was held. Its outcome is
counted into the run's last line: a pass that leaves one item wrong fails the line of that item and the run ends in
`[00] FAIL`, exit code 1. What it holds:

| run | held | why |
|---|---|---|
| the seeded run | the whole prompt | 26 tokens, one pass |
| a checkpoint | the first 64 prompt tokens, fed as a prompt of their own; the whole prompt where it is shorter | the comparison costs a decode step of the reference stack per held token and sequence; the first line names both counts (`the first 64 of 1,300 prompt tokens`) |
| any run with `--pass-check-tokens N` | the first N prompt tokens (from 2), fed as a prompt of their own; with `all`, or where the prompt is shorter, the whole prompt | the count is the caller's: the run of record of a long prompt is held whole once, at that cost |
| a stack whose decode step has a block on a kernel (by its plan, not by its name), held tokens whose last part is one token | the held tokens without the last | that part is a decode step on kernels, behind which no byte is gated; the passes are held byte for byte and the first line says so. Of the run's checks the `tokens` line alone holds that step -- it is fed in front of the steps whose blocks are judged: inside the band the family declares for its logits, and on finite values where it declares none (a checkpoint) |
| a prompt of one token | nothing: `REPORTED` | it has no pass |

What it does not hold, and who does. Without `--pass-check-tokens all`, the passes behind the first 64 tokens of a
checkpoint's prompt, and so the hand-over from one pass of such a prompt to the next: the host tests and the GPU cells
hold whole prompts of several passes, a host test pins this limit, and the same test holds that the flag lifts it. A
mix-up between the sequences of a checkpoint run: every sequence of such a run carries the same prompt, so rows of
another sequence are the same bytes (the prompts of the seeded run differ, and the host tests feed a prompt per
sequence). The second session's state and its record (two bytes per logit of every held token and sequence) are not
in the memory sentence.

```
[00] pass check: the prompt's passes against decode steps of the reference stack, a decode step per held prompt token (the whole prompt of 26 tokens)
pass check (the whole prompt of 26 tokens; the passes of stack native against decode steps of the reference stack)
prompt passes against decode steps (4 sequences, a prompt of 26 tokens fed as 26 tokens; 2 layers)
  parts             the parts are those of the route's rule for 1 call, from host integers    PASS
  ...
```

Where a kernel row serves a block of the run's passes -- on compute capability 10.0 the recurrence of a
linear-attention layer in the provider stacks, the two projections around it on their rows and, in the stacks
`native` and `fe-entries`, the add + RMSNorm + quantise, at one sequence and at four the attention layer on the gated
attention block, and blocks of the MLP and of the head -- the table
of the pass names it and the line under it counts it: on the stack `fe-entries`, `by provider: cuDNN FE 4 | cuDNN FE +
PyTorch 1 | fallbacks 3 (PyTorch chains 3) | PyTorch 2` at one sequence, where the block and the entry of the head's
quantise serve beside the norm, the graph of the two projections and the recurrence, `by provider: cuDNN FE 3 | cuDNN
FE + PyTorch 1 | fallbacks 4 (PyTorch chains 4) | PyTorch 2` at four, where the block does, and `by provider: cuDNN FE
2 | cuDNN FE + PyTorch 1 | fallbacks 5 (PyTorch chains 5) | PyTorch 2` at another count; on the stack `fe-cublas`, `by
provider: cuDNN FE + PyTorch 1 | fallbacks 7 (PyTorch chains 7) | PyTorch 2`, the recurrence's row alone; on `native`
each of the first three lines has `FlashInfer 2` behind the recurrence's row, for the MLP's down multiply and the
head, and two chains fewer, and ends in `unverified in CI: 2`. The pass
check prints the lines of "A pass with a kernel row" below: the seven lines of a held pass, then `blocks of a pass`,
on the row a pass takes by default `gate values`, `hand-over` and, with the block, `next token`. A line of them that
fails is the run's `FAIL` too: a pass of such a run that hands over no recurrent state ends it in `[00] FAIL` on the
line `recurrent state`, as on reference chains.

`tie_out.prompt_checks(session, decode, prompts)` is the comparison itself: it holds a session of the route against
a session that feeds decode steps, on one load, one line per item of the table above:

```
prompt passes against decode steps (16 sequences, a prompt of 65 tokens fed as 64 tokens + 1 decode step; 2 layers)
  parts             the parts are those of the route's rule for 1 call, from host integers    PASS
  position          the pass's state stands at 65, the decode steps' at 65, behind 65 tokens    PASS
  recurrent state   the states of 1 linear-attention layer, the null slot included, byte-identical    PASS
  history           the three history taps of every sequence byte-identical    PASS
  attention cache   the rows of positions 0 to 64 of 1 attention layer, and every row behind them, byte-identical    PASS
  last rows         the final-norm row of every sequence byte-identical    PASS
  first new token   the ids behind the prompt and the row of each of its 2 parts (the ids of its last token, the ids behind it, their logits) byte-identical    PASS
```

That is the stack `reference`. `last rows` holds the final-norm rows as the state keeps them behind the prompt -- the
last part's: here a decode step's, a pass's own where the prompt ends in a pass -- and `first new token` holds the row
of every part against the decode steps' record at the part's last position, so a pass in front of the last part is
held too. `attention cache` holds every row behind the prompt as well, which a pass leaves untouched: with caches of
one layout every byte of them; with a paged cache against a plain one every position both hold, read position by
position, and the rest of the paged cache's last page against the zeros of a reset state. The integer lines (`parts`,
`position`) are gated on every stack. The byte lines are gated where both sides ran reference chains alone, and that
is read from the plans the two sessions resolved, never from the names of their stacks (`Session.step_kernels`: the
blocks of a decode step whose row is not the reference chain itself): no block of the decode step of the session on
route `decode-step` on a kernel, and the session of the route either the same or with a prompt that goes through
passes alone. A provider stack whose `--provider` overrides put every block on its reference row is gated like the
stack `reference`. A pass that is held here computes on every stack what a pass of reference chains computes (a kernel
row is judged beside it, below), so a pass of the stack `native` is held
to the bytes of decode steps of the stack `reference`; the GPU test does that for a pass of 1,024 rows. Where decode steps run on kernels -- those of the session on route
`decode-step`, or a part of one token of the session of the route -- no band is declared for the distance: a byte
line is `REPORTED` there with its largest distance and the reason, never `PASS`, and holds finite values alone -- a
value that is not finite on either side fails it. The session on route `decode-step` keeps a row of every step of
the prompt; one whose record is shorter (`record_steps`) is refused by name, and so is one built with draft tokens
(the rows of its prompt are in another record than the one read here) -- both in front of the first reset.

Equal bytes are not enough for a `PASS`. On every stack a byte line fails, by its own name, where a tensor it
compares is missing on one side (a pass that kept no chosen ids fails `first new token`, it does not stop the
comparison), has another shape, or holds a value that is not finite on either side: the same NaN in the pass's
tensor and in the decode steps' is equal bytes and fails. The floating-point tensors that gate reads are the states
(`recurrent state`), the taps (`history`), the keys and values in bf16 and the stored tensors of a cache that are
floating point (`attention cache`), the final-norm rows (`last rows`) and the logits behind every part (`first new
token`); ids and stored integers are compared by their bytes alone.

**A pass with a kernel row.** Where a kernel row serves a block of a pass -- the recurrence on the operation, the
attention layer on the gated attention block -- the seven lines above are of a HELD pass: the prompt is fed under
the hook with the chain's result going on behind every call of a kernel row. The row is still
called at every layer and judged there, from the chain's own state, and every other call of the pass computes what a
pass of chains computes -- so the byte lines keep their gate. What goes on is always the chain's result: where the
twin of a row is not the chain itself -- the twin of the norm's entry is the norm at the kernel's rounding points,
which writes what the form of the call's site writes -- the chain is called once more from the same state. Four
things follow the seven lines on the row a pass takes by default, the conv and the gated norm on their entries, five
with the block; on the row of the recurrence alone there is no line `gate values`, the block's line and band are
that row's (`gdn_prompt_op`) and the sub-line of `kernels, a pass` names `cudnn.linear_attention.gated_delta_net`
alone. The first counts the blocks the run's passes have on a kernel row: the row of a linear-attention layer alone
on `fe-cublas`; in the stacks of the norm's row that row too, the block's at one sequence and at four, and each row
of a projection the passes have -- the in-projection's, its entry in a pass of up to 32 rows and the graph's behind
them; the out-projection's, the library's on `native` below 64 rows and the graph's from 64 rows.
The line of the norm stands above the linear-attention layer's:

```
    add_norm_quantize         <calls> calls  residual stream equal; ... normed elements, ... of them the other bf16 value around the normalised value; ...; 0 outside; of a pass: the cosine of a row of a bf16 output >= ... (gated above 0.999), the largest distance of an element ..., ... beyond 0.02 (printed, not gated)  [band: add_norm_quant]  PASS
```

With the row of a linear-attention layer alone:

```
  blocks of a pass  1 of 1 kernel row of the passes inside their bands against the fp64-accumulated reference chain, every call from the chain's own state (the lines above are of that held pass)    PASS
    linear_attention.prompt   <calls> calls  conv: ... of ... elements outside the conv's band, ...; conv history equal; rows in front of the gated norm: rms ratio ... at the worst call; state in the slots of the sequences: rms ratio ... at the worst call (both against the chain's recurrence on the block's own conv rows); every other slot untouched; gated norm: ... of ... elements beyond one bf16 unit of the chain's gated norm of the block's own rows, ...; the codes the static rule's of the entry's own rows, byte for byte; ... (printed, not gated)  [band: gdn_prompt_entries]  PASS
    band gdn_prompt_entries: ...
  gate values       linear_attention.prompt: the beta / alpha logits of <calls> calls, each call's from ONE call of cuDNN Frontend's bf16 multiply over the rows of its pass (fp32 sums, one rounding), against the chain's function token by token at the decode step's shapes (fp64-accumulated): <n> values compared in the band bf16_rounding (finite and within one bf16 rounding), 0 outside it; <n> are another byte than the chain's, the largest distance <units> bf16 units    PASS
  hand-over         the same prompt as the run feeds it, the kernel rows' own results going on, against the decode steps: the ids behind <n> of <n> parts equal; ...; recurrent states: rms ratio ... at the worst layer (<layer>), printed and not gated: no band is declared for it (the state a kernel row leaves is judged in the band of its block, above); attention caches: every row behind the prompt byte-identical to the decode steps'    PASS
  kernels, a pass   of a prompt pass: <calls> block calls with <launches> launches, each call's held to the row of its block by name; <n> of <n> calls of an operation with an engine of its own launched its kernels (<sequences> x <tokens> tokens)    PASS
    linear_attention.prompt (layers ...): its 2 operations with an engine of their own launched <count> kernels of cuDNN Frontend a call (printed, not gated)
```

Where the attention layer is on the gated attention block too the first line counts its row with the others (`6 of 6
kernel rows` beside the norm, the recurrence, the graph's rows of the two projections and the interim row of the
gate / up, at four sequences in a pass of more than 64 rows on `fe-entries`), the attention
layer's line stands under theirs with the smallest cosine
of one row of a call under it, each band prints its text once, and the ids of the feed of `hand-over` have a line
of their own:

```
    attention.prompt          <calls> calls  branch cosine >= ..., gated output cosine >= ..., key row cosine >= ..., value row cosine >= ...; <n> gated elements below magnitude 2, <n> of them beyond 0.02, largest distance ...; ...  [band: attention_block_extend]  PASS
      rows: the smallest cosine of one row against the chain's row: gated output ... at layer <layer>, sequence <s>, position <p>; branch ... at layer <layer>, sequence <s>, position <p> (printed, not gated)
    band attention_block_extend: ...
  next token        the ids behind the prompt and behind each of its <n> parts are those of the decode steps    PASS
  kernels, a pass   of a prompt pass: <calls> block calls with <launches> launches, each call's held to the row of its block by name; the exact kernels of <n> calls of several held in the order of their row, with nothing between them; <n> of <n> calls of an operation with an engine of its own launched its kernels (<sequences> x <tokens> tokens)    PASS
```

* `blocks of a pass`: the band of every kernel row, as above, with the block's line and the band's text as a run prints
  them; under the line of an attention layer on the gated attention block, the smallest cosine of one row of a call
  against the chain's row, with its place -- printed, never gated.
  A projection on its row has a line of its own there, in the words of its band and with the bar of a row-wise block
  behind them, and the count in front of the lines is of every kernel row of the passes:

  ```
      projection.fp8.out        <calls> calls  largest distance ... bf16 units; ...% of elements differ by one unit; of a pass: the cosine of a row of a bf16 output >= ... (gated above 0.999), the largest distance of an element ..., ... beyond 0.02 (printed, not gated)  [band: bf16_rounding]  PASS
      band bf16_rounding: finite and within one bf16 rounding
  ```
  A block that a held pass calls on a kernel row of its plan, and of which the hook judged no call, fails the
  comparison on a line of this name, by its own name ("A kernel row without a judged call" above has the line and
  the reach of its count).
* `gate values`: on the row a pass takes by default, the beta / alpha logits the row fed its recurrence, made in one
  call of the bf16 multiply for the rows of the pass, against the chain's function token by token, every value
  within one bf16 unit, with the count compared ("The gate values on the bf16 multiply" above). On the row below it,
  whose one call is the chain's own function, the line compares byte for byte ("The gate values" above). The row of
  the recurrence alone prints no such line: its gate values are the chain's calls.
* `hand-over`: the same prompt once more, fed as the run feeds it -- the operation's own result going on, layer after
  layer -- against the decode steps: the row of every part by the rule of a run's `tokens` line (the logits inside the
  family's band, the ids equal wherever the reference's margin decides them; reported where the family declares no
  band), with the count of parts whose ids are equal. It is another feed of the prompt and no finer band: what it
  adds to the block's line is the pass as the run makes it, with what the layers add up to. The band of the seeded
  model, 4 bf16 units of the largest reference logit, is a gate here up to 8 layers (`configs.py`:
  `LOGITS_BAND_VALIDATED_LAYERS`), the depth it is validated at: on compute capability 10.0, with one sequence, the
  line read 0.89 units at 4 layers and 2.57 at 8 behind a prompt of 16 tokens, and 2.41 at 8 behind one of 1,024. The
  distance is the row's rounding carried through the layers' quantisers, and it grows with the depth as the distance
  of any two correct stacks does. At 16 layers the line read 3.08 units behind the prompt of 16 tokens, but 1,024
  tokens through decode steps of a provider stack, with no pass, were 4.28 units from the same reference at the
  largest step, every id equal: the band would fail a correct run of that length, so 16 layers are reported. At 32
  layers the line read 3.70 units while the decode steps of a provider stack, with no pass, were 4.40 from the same
  reference; at 48 and 64 layers it read 5.03 and 5.19, and decode steps with no pass 5.20 to 6.11 over the 16 steps,
  every id equal. A band that fails correct stacks separates nothing, and the number is not widened for depth. With
  more than 8 seeded layers (`--layers`) the line therefore prints the distance beside the band, held to nothing, and
  ends in `REPORTED` where everything it still gates holds: finite logits and states, the cache rows behind the
  prompt, and the ids behind the prompt wherever the reference's margin decides them -- a wrong token fails the line,
  and the run, at every depth. The distance of the
  recurrent states behind the prompt -- the operation's against the decode steps' -- is printed and never gated: no
  band is declared for it, and the state the row leaves in a call is judged in the band of its block. The rows
  behind the prompt of every attention cache are gated byte for byte against the decode steps': this feed leaves
  them untouched too, whatever serves its blocks, and a write there fails the line by the layer's name. The feed runs
  without a hook, as a run does, so the rows of the prompt's own positions are not read at their calls here: what a
  call of the block wrote is held to the end of the prompt on the held pass (`attention cache`, the chain's rows
  going on) and, with the block's own rows going on, by the checks of a run in the passes they feed again (`cache
  rows`, "The checks" above) -- not by this line.
* `next token`, where the attention layer of the pass is on the gated attention block: of the same feed as
  `hand-over`, the ids `prefill` returned, the ids the state keeps and the ids of the last token of every part and
  behind it are those of the decode steps, byte for byte -- whatever the decode steps run on, and whether or not the
  family declares a band for its logits. It is one more gated line: eight where seven gate.
* `kernels, a pass` (`tie_out.pass_kernel_check`; `prompt_checks(..., kernels=True)`, and a run's own checks where they
  check kernels): one pass, the first part of the prompt, is fed once more under the profiler with a host read of
  the check's own behind every block call, so that its launch records can be cut into the calls of the wiring. Every
  kernel must be one a pattern names and one of its call's block; every call of the operation must launch at least
  one kernel of the operation's engine (`cudnn_kernel_cutlass_frost_gdn_...`, the id `gdn_forward`), and a kernel of
  that engine in any other call fails by the call's name. A call of a projection's graph is held the same way to the
  kernels of ITS engine (the id `batch_invariant_gemm`): an engine's kernels are no kernels of another engine's
  call. The exact kernels of a call -- the eight of the gated attention block -- are held by name, by count and in
  the order of the row, and nothing may stand between the first of them and the last: no other kernel and no copy;
  what the adapter launches in front of them is of the family its row declares. Which kernels an engine launches
  for a call, and how
  many, is its plan for the call's shape: they are printed with their counts and never gated, so a later default of
  the operation does not fail the check. What the pass itself launches behind its last block call -- the copy of
  the last row of every sequence into the state, a kernel of PyTorch's at several sequences -- is held to PyTorch's
  families and counted on the first line. Where the records cannot be had or cut, nothing was observed, and the
  line says why; a run of the program whose other checks hold then ends in
  `[00] RAN <stack> stack (kernels not observed: <reason>)`, never in `PASS`, also where its traced steps hold.
  The traced pass has 32,768 rows x layers at most (`tie_out.TRACED_PASS_ROW_LAYERS`): the chains of
  a pass launch token by token and the profiler keeps a record of every launch. Of a longer part the first tokens
  are traced, as a pass of their own from position 0, and the line names both counts (`1 x 512 tokens, the first of
  the 8,192 of the part: ...` at the published 64 layers); the wiring the check holds is the same at every size.

Where the held feed judged an attention layer in one call, the `attention cache` line also holds two kinds of byte of
the held pass's own cache, on every stack and where the line is `REPORTED` too (decode steps on kernels): a row
behind the prompt that is not the zeros of the reset state -- up to the last row of the last page --, and a row of
a judged call's positions that is not, byte for byte, what the pass went on with there, at the end of the prompt.
For that the comparison keeps one copy of the rows of every judged call -- the prompt's rows once per attention
layer, 4,096 bytes a position at the published widths, 32 MiB a layer at 8,192 tokens -- and no copy of the cache. A
row that a part of one token wrote is held by neither.

One sequence alone against the same sequence among several is not run for a pass: no kernel row of a pass names a GPU
class on which it is batch-invariant.

**A pass of more than 1,024 rows.** The decode steps of its tokens are what a pass is held to up to 1,024 rows: the
cells of `prompt_checks` feed passes of that size at most (`pass_rows=1024`). At 8,192 rows of the published layers the
decode steps of one comparison cost more than a check can spend, so a larger pass is held in a second form,
`tie_out.pass_size_checks(session, smaller, prompts)`: two sessions of the route on one load, the same prompt from a
fresh state, one in passes of its own size and one in smaller passes, on the lines of the comparison above:

```
prompt passes against smaller prompt passes (1 sequence, a prompt of 8192 tokens fed as 8,192 tokens against 8 x 1,024 tokens; 2 layers)
  parts             the parts of both sides are those of the route's rule for 1 call, at up to 8,192 and up to 1,024 tokens per sequence a pass, from host integers    PASS
  position          the larger passes' state stands at 8192, the smaller passes' at 8192, behind 8192 tokens    PASS
  recurrent state   the states of 1 linear-attention layer, the null slot included, byte-identical    PASS
  history           the three history taps of every sequence byte-identical    PASS
  attention cache   the rows of positions 0 to 8191 of 1 attention layer, and every row behind them, byte-identical    PASS
  last rows         the final-norm row of every sequence byte-identical    PASS
  first new token   the ids behind the prompt and the row of every part end both sides share, 1 of 1 (the ids of its last token, the ids behind it, their logits) byte-identical    PASS
```

The eight passes of 1,024 rows are held to the decode steps of their tokens part by part, and the one pass to those
eight. What this form sees is everything that depends on the SIZE of a pass: a row-wise chain whose rows depend on the
row count, a buffer or an index that ends below the pass, the hand-over between two passes, the row of a part. What it
cannot see is an error both sizes share beyond position 1,024; for that the pass of 8,192 rows is held to 8,192 decode
steps directly where they are affordable -- in the host tests at a tiny geometry (level L0), and in a GPU test at two
layers of the published widths (level L1) -- and not at the published 64 layers. `attention cache` holds every row
behind the prompt here too, between a paged and a plain cache as in the comparison above. The byte lines are gated
where both sides ran reference chains alone, read from the plans of the two sessions and never from the names of
their stacks: with a part of one token as a decode step on kernels (`Session.step_kernels`), or a block of a pass on
a kernel whose row claims the chain's bytes (the rows of their pass plans), a byte line is `REPORTED` with the
reason, never `PASS`. A prompt the rule cuts into the same parts for both sessions -- one no longer than a pass of the
smaller session -- would hold a pass to itself: the comparison refuses it by name, in front of the first call.

A kernel row with a band of its own -- the recurrence on the operation, a projection on its row, the norm on its
entry, the attention layer on the gated attention block -- is held in this form as in the first: both
sides are fed under the hook with the chain's result going on, so the seven lines are of held passes and keep their
gate, and the row is called, and judged in its band, at every layer of every pass of both sizes. Behind the seven
lines `blocks of a pass` has a line per side, with the block's line under it and the band's text once, `gate values`
has a line per side on the row a pass takes by default, and
`hand-over` feeds the larger pass once more as the run feeds it, against the smaller passes as they are held: the row
of every part end both sides share by the rule of a run's `tokens` line (the row behind the prompt is one of them),
finite recurrent states, and the rows behind the prompt of every attention cache byte for byte; the distance of the
recurrent states is printed and never gated. Where the hook of a side judged no call of a block that the side's
passes call on a kernel row, that side has a failing line of its own, which starts with the size of its passes
(`blocks of a pass  the passes of up to 1,024 tokens per sequence: no call of ... was judged`); its count is that
side's, over all the passes of the side ("A kernel row without a judged call" above).

```
  blocks of a pass  1 of 1 kernel row of the passes of up to 8,192 tokens per sequence inside their bands against the fp64-accumulated reference chain, every call from the chain's own state (the lines above are of those held passes)    PASS
    linear_attention.prompt   <calls> calls  ...  [band: gdn_prompt_entries]  PASS
  blocks of a pass  1 of 1 kernel row of the passes of up to 1,024 tokens per sequence inside their bands against the fp64-accumulated reference chain, every call from the chain's own state (the lines above are of those held passes)    PASS
    linear_attention.prompt   <calls> calls  ...  [band: gdn_prompt_entries]  PASS
    band gdn_prompt_entries: ...
  gate values       the passes of up to 8,192 tokens per sequence: linear_attention.prompt: the beta / alpha logits of <calls> calls, ...: <n> values compared in the band bf16_rounding (finite and within one bf16 rounding), 0 outside it; ...    PASS
  gate values       the passes of up to 1,024 tokens per sequence: linear_attention.prompt: the beta / alpha logits of <calls> calls, ...: <n> values compared in the band bf16_rounding (finite and within one bf16 rounding), 0 outside it; ...    PASS
  hand-over         the same prompt as the run feeds it, the kernel rows' own results going on, against the smaller passes as they are held above: the ids behind 1 of 1 part ends both sides share equal; ...; attention caches: every row behind the prompt byte-identical to the smaller passes'    PASS
```

Where the attention layer of a pass runs on the gated attention block, the passes of both sizes do: the block's line
stands under each side's `blocks of a pass`, which then counts one kernel row more -- every call of the block against the
layer's reference chain on the operands and the state of the same call, by the band of its row: one call over 128
pages for the pass of 8,192 tokens, eight calls for the passes of 1,024 -- and behind `hand-over` the line `next
token` holds, of the larger pass as the run makes it, the ids `prefill` returned, the ids the state keeps and the ids
at every part end both sides share to the smaller passes'. The `attention cache` line also holds the bytes of the
larger passes' own cache that no rounding moves, as in the first form. Seven lines gate where no row of the block
serves, eight here:

```
    attention.prompt             1 calls  branch cosine >= ...  [band: attention_block_extend]  PASS
    attention.prompt             8 calls  branch cosine >= ...  [band: attention_block_extend]  PASS
  next token        the ids behind the prompt and behind every part end both sides share, 1 of 1, are those of the smaller passes    PASS
```

**What is refused**, each by a `ValueError` that names it, in front of the first block call: more sequences than the
rows of a pass leave a page each for (128 at 8,192 rows, 16 in a session built with `pass_rows=1024`);
a `pass_rows` that is no whole number from one page to 8,192 rows, or one on route `decode-step`;
a session with draft tokens and no drafter; a session with a drafter whose call of the drafter behind a pass would
run a block that is not a reference chain (below), or of more than one sequence; a session of
several tokens per sequence; a pass of fewer than two tokens, of more than 8,192 rows, or behind a verify step; a
prompt behind the first step; a token stream of such a run (`tie_out.Stream.of`: its record starts behind the
prompt); a pass check of a session on route `decode-step`. The program prints the session's refusal as `[00] ERROR
--prompt-route prompt-pass: ...` before anything is planned, and that of a run with draft tokens as `[02] ERROR
--prompt-route prompt-pass: ...`.

**A session with a drafter on the route** (`Session(prefill="prompt-pass", draft_tokens=, drafter=)`; the program:
`--prompt-route prompt-pass --draft-tokens N`). The drafter's cache of a prompt holds one key and one value per position in front of the
last, each made from the final-norm row of that position and the token that follows it. On route `decode-step` a
pass of the drafter at one row writes it in front of every prompt step. On the route the session feeds part by part:
in front of every part that pass over the position in front of it -- in front of the prompt pass, which writes its
own last row into the buffer the row before stands in; a part of two tokens or more as ONE prompt pass, which hands
back the final-norm rows of all its rows (`QwenDense.prompt_pass(every_row=True)`), and behind it ONE call of the
drafter over the positions of the part but the last (`QwenDenseDrafter.write`, `wiring.draft_write`: the six calls
of a draft pass up to its cache write -- a prompt position has no proposal); a part of one token as the decode step
of the prompt, on the prompt's decode plan. A prompt of 8,192 tokens is then one pass and one call of the drafter at
8,191 rows in place of 8,192 decode steps and 8,191 passes of the drafter.

That call has a provider table of its own (`configs.DRAFT_WRITE_PROVIDERS`; as a model of a plan,
`QwenDenseDrafter.write_model()`): its five blocks, under the names they have in a pass, at 1 to 8,191 rows -- the
rows of the largest pass but the last. The rows of the drafter's own table serve a pass of the drafter at the row
counts of a step and say nothing of this call. **Every block of the call is its reference chain in every stack**, and
its row says so; the lookup is PyTorch's own launch. The session resolves a plan of the call per size of the call,
as it does for a pass (`Session.write_plan`, by the rows per sequence of the call): the plan of the call behind a
full chunk with its own plans, printed under the drafter's table with the line `behind a prompt pass the drafter is
called once, 6 block calls ...` and first launched with the load; the plan of another size in front of the first
launch of the `prefill` call that meets it. The call names its plan where it is made: behind a part of two tokens
it has one row, behind a part of the tokens of a verify step and one the rows of that step -- the two row counts
at which a pass of the drafter is served by the drafter's own plans -- so its rows do not say which plan serves
it. This is its table in every stack and on every GPU class:

| block | calls per call | provider key | entry [form] |
|---|---|---|---|
| token embedding lookup | 1 | `torch.index_select` | torch.index_select |
| RMSNorm of the embedding rows and of the hidden rows + one quantisation per row over both | 1 | `torch_ref.pre_fc_norm_quantize` | torch_ref.pre_fc_norm_quantize, fallback: reference chain |
| 8-bit multiply, a scale per weight row and per row of the step | 2 | `torch_ref.linear` | torch_ref.linear, fallback: reference chain |
| (residual add +) RMSNorm + quantise per row | 1 | `torch_ref.add_norm_quantize` | torch_ref.add_norm_quantize, fallback: reference chain |
| attention preparation | 1 | `torch_ref.attention_prepare` | torch_ref.attention_prepare, fallback: reference chain |

The passes of such a session, the decode step of a part of one token and the drafter's passes run on the rows of
their own tables, as those of a session without a drafter do. A pass works on token 0 of the session's state of N + 1
tokens per sequence (`DecodeState.prompt_layers`): the rows of its plan are those of a session of decode steps, and
every block call is handed operands of the same shapes, strides and values -- the history view of a linear-attention
layer apart, which keeps the stride of its pool. That view is handed to no entry as one block, with one exception:
on the first row of the linear-attention block (compute capability 10.0) the conv is handed the slice of the pool as
`final_states_out`, at the pool's pitch, and the operation copies the history it leaves into it.
A part of one token is the
decode step of the prompt on the rows of that step. The drafter's own rows are called at the two row counts of a step
-- one row, and the rows of a verify step -- and at no other: the call behind a pass goes to its own plan at every
size. That plan alone is held to reference chains, which is read from the plan (no row whose band is not `same`) and
not from the name of the stack: no band is declared for the cache the call writes, so a row off its chain there is
refused where the plan is resolved (`RouteRefused`), by the block, the call and the row, and such a session feeds its
prompt on route `decode-step` until a kernel row of the call comes with a band for that cache. The drafter's cache is
taken in either layout. A pool of pages has the position
and slot rows of the two row counts of a step; the call behind a pass has the rows of a part, writes through the
accessors of the cache and reads no table, so it takes the pool at its own rows without them
(`PagedKvCache.for_write`), and a block that asked such a pool for the rows of its tables would be refused by the
count. At calls of 1, 2, 62, 63, 64, 65, 8,190 and 8,191 rows the pool holds, read through the accessors, the
bytes of one buffer per sequence. The comparison is `tie_out.drafted_prompt_checks`: the session against one on route
`decode-step`, on one load -- the parts, the position, what every layer stands on, the last row, the first new token,
the drafter's cache behind the prompt with zeros from the last prompt position on, the window, the greedy ids, the
kept count and the drafter's proposals of every step behind the prompt, and the drafter's cache at the end --, gated
byte for byte where both ran reference chains alone and reported elsewhere. With a second session on the route on
its other side, built for fewer rows a pass (`Session(pass_rows=)`), the same lines hold a pass and its one call of
the drafter to smaller passes with theirs: the form in which the pass of 8,192 rows is held on a GPU, where the
decode steps of its tokens cost too much.

**A run with draft tokens on the route** (`--prompt-route prompt-pass --draft-tokens N`, one sequence). The run says
before the load what its prompt is fed as, and the first-token line of its report names the route:

```text
[02] prompt of 26 tokens in prompt passes (--prompt-route prompt-pass) as 26 tokens, the drafter called once behind every pass and for one pass in front of every part but the first, before the first token; ...; then every step is 5 draft passes and one verify step of 6 tokens, and keeps 1 to 6 of them
```

Its own checks (`tie_out.speculative_checks`, `tie_out.run_checks`) feed the prompt by the route on both of their
sides, in the parts the run recorded, and write the drafter's rows a second time at the launch shapes of the route; the
line `prompt` holds the session against the plain session of the same load, fed the same passes on a state of one
token per sequence. A check that fed such a prompt through decode steps would hold a route the run did not take: it
fails by name, on the line that holds the run's own record. Behind them the run makes two checks more and counts both
into its last line:

* the **pass check** (`tie_out.pass_checks`), as for a plain run on the route, with the decode steps of a session
  built with the run's draft tokens on the reference stack: the seven lines of a pass against decode steps, on the
  state layout the run has;
* the **draft check** (`tie_out.draft_pass_checks`): the same prompt and the same steps on a session with the same
  drafter on route `decode-step` of the run's own stack -- the parts, the position, what every layer stands on, the
  last row, the first new token, the drafter's cache behind the prompt, the window, the greedy ids, the kept count and
  the drafter's proposals of every step, and the drafter's cache at the end. The parts and the position are whole
  numbers and are gated on every stack. Every other line is gated byte for byte where both sides ran reference chains
  alone, and `REPORTED` where a block of either side ran a kernel -- no band is set for the drafter's cache, so the
  proposals and the kept counts of the two routes are printed there and decide nothing. A row written behind the prompt
  fails on every stack. `--pass-check-tokens N` bounds both checks.

A run whose drafter is not called behind a pass fails its verdict on the lines `drafter cache` and `draft proposals`
of its own checks and on the draft check's, with the pass check passing: the passes are right and the drafter was
handed nothing. The performance mode on the route with draft tokens names the route, the parts, the passes and the
drafter's calls in its first-token line and in its file (`protocol.prompt`: `route`, `parts`, `passes`,
`decode_steps`, `pass_blocks`, `drafter_passes`, `drafter_calls`, `drafter_call_fallbacks`), and is of class
`orientation` while a block of a pass or of the drafter's call is on a fallback row (`blocks of the drafter's call
behind a prompt pass on fallback rows`): the call is a reference chain in every stack, so no time on this route is a
figure of record.

**The performance mode on the route** (`--perf --prompt-route prompt-pass`). Every request feeds its prompt in passes,
so the time to first token is the route's; the definition of the statistic is the one of every run. The judged
positions are timed positions (the first 16, a page boundary, the last two), the pass check runs behind the checks of
the checked request, and the report names the route, the tokens of the prompt, how many passes fed them, the parts and
what served those passes (`route prompt-pass: 1 pass, 26 tokens; ...`; the file: `protocol.prompt.passes`,
`decode_steps`, `pass_blocks`) -- words read from the plan of every part the prompt was fed in
(`Session.fed_blocks`), not from the full chunk's, so they change with the table and with the rows of a part: block
by block, what a kernel serves, what a library call over a copy of the weights and what a reference chain. While a
block of a pass is on a fallback row -- a reference chain, a library call over a copy -- the run is of class
`orientation` (`blocks of a prompt pass on fallback rows`) and its line ends in `not a time to first token of
record`: kernel rows beside chains do not make that time a figure of record. Nor does a kernel row that is an
interim row: while a block of a pass is on one, the line names it behind the kernels (`of them on an interim row:
...`) and ends in the same words, the file lists it (`pass_blocks.interim`), and the class has the reason `blocks of
a prompt pass on interim rows`. What marks such a row is an attribute of the row, not what the row says it serves,
and the row counts for the passes that ran on it: a prompt of one token is a decode step and runs no pass, so its
run names no interim row and has no such reason.

**What is not here.** A kernel under every block of a pass beyond one shape -- on compute capability 10.0 the stack
`native` at one sequence, at every row count of a pass; up to 64 rows the line of a run there no longer ends in `not
a time to first token of record`, above them it still does, for the interim row --, and a time to first token of
record: no time of the route has been measured, and this file
states no speed and no time of it. A prefill kernel of the MLP's gate / up: above 64 rows a pass runs the decode
step's entry in one launch, an interim row, until that kernel takes its place. The kernel rows
of a pass are those of a linear-attention layer -- its conv, its recurrence and its gated norm on their entries and
its gate values on the bf16 multiply of a graph, the row a pass takes by default, or a row below it by an override of
the block; its two projections on the rows of
"The two projections of a linear-attention layer" above --,
the add + RMSNorm + quantise in the stacks `native` and `fe-entries`, the gated attention block of an attention
layer, at one sequence and at four on those stacks, and those of the MLP and the head: the MLP's gate / up -- above
64 rows on its interim row --, its down multiply on the stack `native`, the quantise of the head's operand at one
sequence, the head's multiply on the stack `native`. The quantise of
the head's operand at two sequences or more and the attention layer at any other
sequence count or on the stack `fe-cublas` are reference chains. Those rows on
another GPU class than compute capability 10.0 -- 10.3 and 10.7 wait for a run of each row there, and a class the
block has not run on is uncovered, not passing. A prompt longer than one pass in one call of the operation. Any time
of a kernel row in a pass: the rows were run for what they compute. The working memory of the block in the memory
sentence, and a load that drops the bf16 copies of the two projections the block multiplies on. A pick between the
norm's entry and cuDNN Frontend's norm operation at the rows of a pass. A pass in a recorded sequence. The route with
draft tokens in the program or on a provider stack, and any time of it; the drafter's cache in pages on the route on
a GPU -- the rows that ask for one are kernel rows, so the pool was held at the rows of a part on the host alone;
draft tokens of the caller behind passes. A default that follows the prompt's length.

## Who serves each block (stack `fe-cublas`)

| block | calls per step (64 layers) | provider key | entry [form] |
|---|---|---|---|
| token embedding lookup | 1 | `torch.index_select` | torch.index_select |
| residual add + RMSNorm + quantise | 129 | `torch_ref.add_norm_quantize` | torch_ref.add_norm_quantize, fallback: reference chain |
| 8-bit in-projection (linear attention QKVZ / attention QKV) | 48 / 16 | `cublas.bf16_dequantized` | torch.matmul over a bf16 copy, fallback: bf16 copy of 8-bit weights |
| linear-attention step | 48 | `fe.gdn_decode_fused` | cudnn.GdnDecodeFused [PDL False, PDL_RELEASE False] |
| 8-bit out-projection | 48 / 16 | `cublas.bf16_dequantized` | torch.matmul over a bf16 copy, fallback: bf16 copy of 8-bit weights |
| MLP gate / up + SiLU x up + quantise | 64 | `cublas.bf16_dequantized+torch_ref.silu_mul_quantize` | torch.matmul over a bf16 copy + torch_ref.silu_mul_quantize, fallback: bf16 copy of 4-bit weights |
| MLP down | 64 | `cublas.bf16_dequantized` | torch.matmul over a bf16 copy, fallback: bf16 copy of 4-bit weights |
| attention preparation | 16 | `torch_ref.attention_prepare` | torch_ref.attention_prepare, fallback: reference chain |
| attention core | 16 | `torch_ref.attention` | torch_ref.attention, fallback: reference chain over a plain per-layer cache |
| gate + quantise | 16 | `torch_ref.gate_quantize` | torch_ref.gate_quantize, fallback: reference chain |
| 4-bit quantise of the output head's operand | 1 | `torch_ref.quantize` | torch_ref.quantize, fallback: reference chain |
| output head | 1 | `cublas.bf16_dequantized` | torch.matmul over a bf16 copy, fallback: bf16 copy of 4-bit weights |
| token choice | 1 | `torch.argmax` | torch.argmax |

485 block calls per step on the full model, 21 on the two-layer model and 35 on the four-layer one. By provider: cuDNN
Frontend 1; fallbacks 9 (cuBLAS over copies 4, PyTorch chains 5); PyTorch as the natural provider 2.

## Who serves each block (stacks `native` and `fe-entries`, compute capability 10.0)

| block | calls per step (64 layers) | provider key | entry [form] |
|---|---|---|---|
| token embedding lookup | 1 | `torch.index_select` | torch.index_select |
| residual add + RMSNorm + quantise | 129 | `fe.add_norm_quant_decode` | cudnn.AddNormQuantDecode [PDL True, PDL_RELEASE True] + one of 6 forms, by call site |
| 8-bit in-projection (linear attention QKVZ / attention QKV) | 48 / 16 | `fe.fp8_projection_decode` | cudnn.Fp8ProjectionDecode [SPLIT_K 1, MMA_M 128, STAGES 8, TMEM_COLS 32, PREWAIT_WEIGHTS True, HOLD_TMEM True, PDL True, PDL_RELEASE True] + one of 2 forms, by call site |
| linear-attention step | 48 | `fe.gdn_decode_fused` | cudnn.GdnDecodeFused [PDL True, PDL_RELEASE True] |
| 8-bit out-projection | 48 / 16 | `flashinfer.bmm_fp8` | flashinfer.gemm.bmm_fp8 [BACKEND auto] |
| MLP gate / up + SiLU x up + quantise | 64 | `fe.swiglu_fp4_decode` | cudnn.SwigluFp4Decode [TOKEN_TILE 8, PREWAIT_STAGES 2, L2_EVICT_FIRST True, MAX_CLUSTERS 148, PDL True] |
| MLP down | 64 | `flashinfer.mm_fp4` | flashinfer.gemm.mm_fp4 [BACKEND cute-dsl, TUNED False] |
| attention preparation | 16 | `fe.attention_prepare_decode` | cudnn.AttentionPrepareDecode [POSITIONS 3d, SECTION (11, 11, 10), PAGE_SIZE 64, POSITION_DTYPE int64, SLOT_DTYPE int64, PDL False, PDL_RELEASE False] |
| attention core | 16 | `flashinfer.decode_attention` | flashinfer.decode.trtllm_batch_decode_with_kv_cache [KV_LAYOUT HND] |
| gate + quantise | 16 | `fe.attention_gate_quant_decode` | cudnn.AttentionGateQuantDecode [THREADS 256, PDL_RELEASE True] |
| 4-bit quantise of the output head's operand | 1 | `fe.row_quantize_fp4_decode` | cudnn.RowQuantizeFp4Decode [WIDTH 5120, PDL True, PDL_RELEASE True] |
| output head | 1 | `flashinfer.mm_fp4_head` | flashinfer.gemm.mm_fp4 [BACKEND cute-dsl, TUNED False] |
| token choice | 1 | `torch.argmax` | torch.argmax |

By provider: cuDNN Frontend 7; FlashInfer 4; PyTorch as the natural provider 2; 4 rows
unverified in CI.
The table is the one of `native`. `fe-entries` has the same rows but FlashInfer's four, which are the reference chain
of the attention core over the pool of pages and its
three multiplies over a copy of `fe-cublas`: cuDNN Frontend 7; fallbacks 4 (cuBLAS over copies 3, PyTorch chains 1);
PyTorch as the natural provider 2.
The two 8-bit projections count as one kind of block per provider, and on this class they have two: the in-projection
is cuDNN Frontend's, the out-projection FlashInfer's (a multiply over a copy in `fe-entries`). The six forms of the norm
row and the two weight
shapes of the projection row, by call site, are in the section on the stack `native`. The row of the MLP's gate / up
multiply is the one of 1 to 8 rows; three more rows of the same key name the other token tiles: `TOKEN_TILE 16` from 9
to 16 rows; `TOKEN_TILE 32` from 17 to 32 rows; `TOKEN_TILE 64` from 33 to 64 rows. From 65 rows the block is the
multiply over a copy of `fe-cublas`. On a 10.x class the in-projection's row does not name, the
in-projection is the multiply over a copy of `fe-cublas`: cuDNN Frontend 6; FlashInfer 4; fallbacks 1 (cuBLAS over
copies 1); 4 rows unverified in CI. On compute capability 12.x no row of the library serves, so the
three multiplies are over copies again; the gate / up multiply is over a copy too, and the gate + quantise row, the
attention preparation row, the norm row and the row of the head's quantise are the reference chains of `fe-cublas` as
well: cuDNN Frontend 1; fallbacks 9 (cuBLAS over copies 4, PyTorch chains 5).

| GPU classes | sequences | regime | note |
|---|---|---|---|
| any | 1 and more | launch-bound | a step is one launch or more per block, issued from Python or replayed as one recorded sequence; no byte-bound form is declared, and the sequence count at which one would win is not measured on any class |

## The checks of a run

Against the plain-PyTorch reference of every block, which keeps the chain's casts and accumulates in fp64
(`model_samples/tie_out.py` has the definitions):

| check | what must hold |
|---|---|
| replay | the same inputs from a fresh state give byte-identical ids and logits |
| blocks, teacher-forced | every value finite; every multiply within one bf16 rounding of the reference, element by element; the linear-attention step inside its band (below); in the stacks `native` and `fe-entries`, the gate + quantise entry, the add + RMSNorm + quantise entry and the attention preparation entry each inside its band against its twin, and the fused gate / up entry inside the error bound of its contract around the fp64 chain (below) |
| tokens | the logits of the two stacks, each run end to end on its own state, are finite. On the reduced seeded model they are also within the declared logits band (`configs.py`: 4 bf16 units of the run's largest reference logit), and the greedy token equals the reference stack's at every step whose margin exceeds twice that band; steps below it are counted and printed as near-ties. The band is a gate up to 8 seeded layers, the depth it is validated at (`configs.py`: `LOGITS_BAND_VALIDATED_LAYERS`): with more layers two correct stacks can be farther apart than the band, so the distance is printed beside it, held to nothing, and the line is `REPORTED` where the logits are finite and the greedy tokens hold by the same rule -- a wrong token still fails it. On a checkpoint no band is declared and the line is `REPORTED` (the section on checkpoints says why). The largest logit distance and the number of equal greedy tokens are printed either way |
| batch invariance | one sequence alone gives the bytes it has among 4; the sequence that runs alone rotates with the step, so every row of the batch is covered: a gate for the linear-attention step on compute capability 10.0, 10.3 and 12.0 (in its `native` form on 10.0 alone: on 10.3 and 10.7, where that form has run inside this sample's runs, the line is printed) and for the gate + quantise entry, the add + RMSNorm + quantise entry, the attention preparation entry and the fused gate / up entry on 10.0, for the FP8 projection entry on 10.0, 10.3 and 10.7, a printed fact for every other block and class |

The band of the linear-attention step is judged twice. Over the whole run: more than 99.9 % of its 8-bit output bytes
equal, more than 99.9 % of its recurrent state within 1e-4 and all of it within two bf16 units of the state's largest
value, every value finite, the conv history byte-identical and the null slot untouched. And per cell, which is one value
head of one sequence in one layer (one block of the step's launch grid, so its natural unit of failure): over the run more
than 99 % of the cell's output bytes equal and more than 99.9 % of the cell's state within 1e-4.

The state band has a share and a cap because a state "within 1e-4 everywhere" does not hold against an fp64-accumulated
reference: the fused step rounds its gates and conv taps to bf16 as the reference chain does, and where its fp32 sum falls on the
other side of a rounding midpoint one head's state moves by up to a few 1e-3 while the rest agrees to fp32 rounding. The band
tolerates such a move of one head at one step. Measured on runs of this sample with four layers and with one and four
sequences, the worst cell of a run had up to about 0.5 % of its output bytes different, half of what the band allows,
and under 0.01 % of its state outside 1e-4, less than a tenth of it.
The band still catches a value head of one sequence that is wrong at every step, from two of its 128 output bytes or
0.1 % of its state's elements on; a NaN anywhere; any error of the wiring or of an operand's layout; a write to the null
slot; and any element beyond the cap. One wrong output byte of one head at every step stays inside it. The step's line also
prints the state's rms ratio (the rms of the difference over the rms of the reference state, at the worst call) as a second
view of the same comparison; it is printed, not gated.

The reference rounds three values of the step to bf16 once from their fp64 value -- the gate logits, the rows in front of
the gated norm, the gated norm (`model_samples/providers/torch_ref.py`: `round_bf16`). A cast of an fp64 tensor to bf16
goes through fp32: a value within half an fp32 unit of the midpoint of two bf16 values becomes that midpoint there and
then takes the even neighbour, whichever side it stood on. A difference of that kind would be the reference's own
rounding, not the kernel's, so the step's reference does not make it at those three.

The SiLU of the conv is the exception, and the one value of the step the reference does not evaluate in its
accumulation precision. The kernel sums the four rounded products in fp32, forms the SiLU there with an approximate
exponential and an approximate division, and rounds that fp32 value to bf16. What it rounds is not the correctly
rounded SiLU, so near the midpoint of two bf16 values a rounding of the exact value -- one rounding from fp64, or a
rounding to fp32 and then to bf16 -- is often not the kernel's value. The reference therefore computes this value in
fp32 as well (`conv_silu_fp32`, in `gdn_conv`): the sum rounded to fp32, `e` = `exp(-x)` as the fp32 value nearest to
it, `d = 1 + e`, the reciprocal of `d`, its product with `x`, and one rounding of that fp32 value to bf16. The
multiplication by the reciprocal is the rule, not the division: the two differ in the last bit of the fp32 value, and
in the bf16 value where that bit decides. This is arithmetic near the kernel's, not the kernel's instructions: on the
data it was compared on it still returns another bf16 value than the kernel at about one element in 100,000, where a
rounding of the exact value does at three to four times as many; those are left to the band. It is one operation sequence
on every device -- the exponential is evaluated in fp64 by the device's own library and rounded to fp32, the other three
are IEEE operations -- and nothing of it is compiled at its first use. That does not guarantee equal values on every
device: the library's own last bit can decide the rounding of the exponential. Equal values are what was observed on the
data it was compared on: a GPU of compute capability 10.0, an aarch64 CPU and an x86 CPU returned the same fp32 value at
every element. From a sum of about 16.64 on, `1 + e` is 1 in fp32 and the value is the sum itself: a sum of four bf16
values is often exactly the midpoint of two bf16 values, and it then takes the even neighbour, at every step. A bf16
step at such an element is 0.125 or 0.25, and an element of a key or a value that differs by it moves whole rows of the
state through the delta rule, by far more than the 1e-4 the band counts its share at. The twin of a prompt pass on its
entries computes the SiLU of its conv by the same rule (`gdn_conv_rows`) and rounds its gated norm once
(`GdnPromptEntries.normed_of`): a pass is held against decode steps, so both sides round a value alike.

The gate + quantise entry is not compared with the reference chain of its block but with its twin, the same gate
written at the kernel's rounding points (`model_samples/providers/torch_ref.py`: `GateQuantizeQuotient`). The reference
chain rounds the sigmoid to bf16 and then the product; the kernel forms the gated value as the quotient
`attn / (1 + exp(-gate))`, rounds it once to bf16 and once to an 8-bit code, which is another function, one code apart on
rare elements. Its band (`gate_fp8`) is the numerics contract on the entry's page
(`docs/operations/attention/gate_quant_decode.md`), not a share: the twin forms the quotient in the reference's
accumulation precision and keeps the two bf16 values around it; every byte must be the code of one of the two, and the
code of the nearest one wherever the quotient is more than 2.5 fp32 units from their midpoint; every value finite. Inside
that margin the kernel's fp32 quotient may fall on the other side of the midpoint. The line prints how many bytes did;
one byte outside the two codes, or off the nearest one beyond the margin, fails the block.

The add + RMSNorm + quantise entry is compared with its twin too, the norm written at the kernel's rounding points
(`AddNormQuantizeBracket`), and its band (`add_norm_quant`) is the numerics contract on its page
(`docs/operations/normalizations/add_norm_quant_decode.md`), per output of a call. The kernel adds in fp32, normalises
in fp32, rounds the normed value once to bf16 and forms its codes from that bf16 value; the twin evaluates the same
value in fp64 and keeps the two bf16 values around it. The residual stream must be byte for byte `bf16(fp32(branch) +
fp32(residual))`. Every normed element must be one of the two bf16 values, and the nearest one wherever the value is
more than 20 fp32 units from their midpoint: the page states the kernel's fp32 value within 20 x 2^-24 of the fp64
one. 8-bit codes must be byte for byte the static quantisation of the normed rows the same call wrote; where a form
writes codes alone, each must be the code of one of the two bf16 values, the nearest one's beyond the margin. For 4-bit
codes the block scale must be `e4m3(global scale x (largest magnitude x fp32(1/6)))` of a block maximum the two values
admit, bit for bit, and under the block scale the kernel stored every code must lie in the bracket of the kernel's two
approximate reciprocals around the code of an admitted value -- two adjacent codes at most, and one wherever the
quotient is not within 5 x 2^-23 of a rounding midpoint, the bound the entry's own suite holds its codes to. Every
value finite. The line prints how many normed elements took the other bf16 value and how many codes are not those of
the nearest value; anything outside these sets fails the block.

The 4-bit codes of this kernel are not those of the reference chain's quantiser on every element, and the band does
not ask for that. Where a bf16 value over its block scale is exactly a 4-bit rounding midpoint, the kernel's code
follows its own reciprocal and the reference quantiser's follows the one it forms; on random rows at this model's
scales the two differ by one code on about 6 elements in 10,000. Both are quantisations of the same bf16 value. A
block that reads the kernel's codes is compared, teacher-forced, with its reference on those same codes.

The fused gate / up entry has a band of another kind (`swiglu_fp4`), again the numerics contract on its page
(`docs/operations/gemm_fusions/swiglu_fp4_decode.md`). The kernel accumulates the gate and the up product in fp32
over the 5,120 inputs, rounds each once to bf16, forms SiLU x up with an approximate exponential and division, rounds
the product to bf16 and writes 4-bit codes under block scales it forms from that value; nothing of the product is
stored. An fp32 sum of thousands of products is not within a few units of the fp64 one, so there are no two bf16
values to bracket it with. The twin (`GateUpFp4Bound`) evaluates the chain in fp64 on the exactly dequantised operands
and propagates an error bound to every element, with the terms the entry's own suite derives: the fp32 accumulation
over the input width, each bf16 rounding, the approximate instructions. Every block-scale byte must lie in the
interval of bytes that bound admits for the largest magnitude of its block, and every 4-bit code, read under the
block scale the kernel stored, must be within half a code step of the fp64 value plus that element's bound. Every
value finite. The line prints how many block scales and codes are not those of the fp64 chain rounded at the kernel's
rounding points, and the largest distance of a code from the fp64 value as a share of its bound; one byte outside
fails the block. The bound is wider than one bf16 rounding where the products cancel, which is the contract's own
statement, not a tolerance of this sample: on the published checkpoint no block scale was another byte than the fp64
chain's in the run of the default prompt and 3 of 1,114,112 were in a run of a chat request body, each inside its
interval; about 7 codes in 10,000 were another code in both.

The attention preparation entry is compared with its twin as well, the preparation written at the kernel's rounding
points (`AttentionPrepareRounded`), and its band (`attention_prepare`) is the numerics contract on its page
(`docs/operations/attention/attention_prepare_decode.md`). The twin takes the mean of the squares and its reciprocal
root in fp64 and rounds them to fp32 once, forms the two products of the norm in fp32 and rounds the normed value once
to bf16; a rotated value is one fp32 product and one fused sum, rounded once. Every query and key element must be within
one bf16 unit of the twin's value, taken at the larger of the two magnitudes, and a rotated element also within what its
two normed operands may move it by, each one unit off: the cosine times a unit of the operand the cosine multiplies and
the sine times a unit of the one the sine multiplies (the two operands change places between the two rotary halves).
The gate rows and the value rows must be the twin's bytes. The key and the value row of every row of the
step must stand at the page and the row of its position, which the judge forms from host integers -- the position of the
call, the sequences and the shape of the pool -- and from no table of the cache; and every other row of the pool must be
what it was before the call. Every value the call wrote must be finite: the queries, the gate rows, and the key and the
value rows of the step. The gate rows and the value rows are held finite beside their bytes, because the entry and the
twin copy them from the same operand: a NaN or an infinity in it is the same byte on both sides. The line prints how
many elements are not the twin's byte; one element outside its band, one gate or value bit, one copied value that is
not finite, or one row of the pool written where no row of the step belongs fails the block.

The token check has a declared band because a band taken from the run's own logit distance cannot fail. With seeded
weights it guards the path, not the layers: the layers move the logits by little (the two stacks are 1.0 to 1.4 units apart
with two to eight layers, and a fused step with its two gate rows exchanged moved that by a third of a unit), so a
defect of one block shows in the block check, and the token check catches what breaks the run as a whole: the state between
steps, the position, the output head, the token choice. That band, 4 units, is declared for the reduced seeded model; a
checkpoint declares none, and the section on checkpoints above says why its token line is reported.

The multiplies of this stack ask cuBLAS for the fp32 accumulator throughout: `model_samples/providers/library.py` switches
`torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` off for its call and restores it. With PyTorch's
default, cuBLAS may reduce the partial sums of a bf16 multiply in bf16; on compute capability 12.0 it did so for two of
this model's multiplies at 4 sequences, which put them more than a hundred bf16 units from the reference.

Batch invariance of the fused step on compute capability 12.x: the determinism page (`docs/operations/determinism.md`) has
no column for that class; its settings section records the fused step entries as verified on compute capability 12.0 with
the same statuses as on 10.0 and 10.3, and this sample's run agrees: the gate held at 2, 3 and 4 sequences. On that class
the two projection multiplies (cuBLAS) of a sequence differ in bytes between 1 and 4 sequences, inside their band; the run
prints it. On 10.7 every block was equal.

The provider stack and the reference stack read the same weights through the same loader and the same dequantisation
-- the reference reads bf16 copies, kept by the load or made from the stored tensor for one call -- and use the same
quantisers, so the checks above cannot see an error in either. `test/python/misc/test_model_samples_weights.py` pins
them against a decode written from the format definitions.

### What a run holds of a weight

A checkpoint stores a multiplied weight as 8-bit codes with one scale (the projections) or as packed 4-bit codes with a
block scale per 16 elements and a global scale (the MLP's two multiplies, the output head). The loader merges the
weights of one multiply and then keeps each in the forms the blocks of the run read, decided from the plans of every
sequence count before the first load:

| a block of the run | what the load keeps of its weight |
|---|---|
| reads a bf16 copy (every fallback row; every block of `--stack reference`) | the copy, 2 bytes per element |
| multiplies on the stored format (an adapter that says so: `stored_weights`) | the merged stored tensor: 1 byte per element of an 8-bit weight, 0.5625 of a 4-bit one; in the row order the adapter names, where it names one (`stored_layout`) |
| both kinds, at different sequence counts, in the two kinds of step of one load, or through `--provider` | both |

So a weight that every plan of the run multiplies on its stored format has no copy. Today three kinds of row do that:
the FP8 projection entry for the in-projections on compute capability 10.0, 10.3 and 10.7, the fused gate / up entry for the MLP's
first multiply on compute capability 10.x, and -- in a step of several tokens per sequence -- the FP8 projection entry
for the out-projection of the linear-attention layers. That last block is served by two rows, by call site, so its
forms are kept per call site: the linear-attention layers' weights as their row reads them, the attention layers' as
copies (the section "The verify step"). The second keeps its weight in the layout its kernel multiplies on, gate and up
rows interleaved in tiles of 64, with the block scales of those rows in the kernel's 128 x 4 layout: the same bytes
in another order, made once per weight when it is loaded. The MLP's down multiply and the output head have no row on
their stored format yet, and the loader keeps those forms for a host test's own blocks only. A session that runs on
weights loaded for another plan and finds a form missing, or a stored weight in another row order than its block
multiplies on, ends in an error that names the block, before its first step.

The reference blocks of the checks multiply bf16 copies. For a weight without one the checks make the copy
themselves, for one call, and drop it after the call (a host test holds that on the tensors: none of an earlier call
is alive when the next is made). Such a copy is made from the stored bytes as they are at the call -- the bytes the
weight's own block multiplies on. For a weight kept in a kernel's row order it is made from that order, a band of rows
at a time, into the checkpoint's: no second stored tensor stands between the kernel's bytes and the reference's copy,
so the checksum of the load covers what both read. As long as no block has written into its weight it is bit for bit the copy a load
would have kept, and no check line depends on which of the two a run has (a host test loads the same plan both ways
and compares every line). A block that did write would move its reference with it and pass its band, so the checks
hold that condition themselves: the loader takes a checksum of every weight it keeps on its stored format alone, and
the checks take it again before their first pass and after their last. A weight whose stored bytes are not those of
the load fails the run, named by block and layer (`stored weights`); in a run that keeps its copies the same defect
fails the block's band, because the reference reads the copy of the load. The memory sentence names the checks' part
-- the largest such copy, one at a time, beside what the checks hold for the sequences beyond the first ("Support per
GPU class") -- and the checks print what the copies cost:

```text
  this stack needs about 3.7 GiB on this GPU for 1 and 4 sequences, one count after the other, 0.47 GiB of it for the checks (the reference's bf16 copy of one weight at a time, where the run keeps none, and what they hold for the sequences beyond the first of a count); 177.7 GiB are free
  stored weights    4 of 4 weights this run keeps on their stored format alone hold the bytes of their load, before the checks and after them: the reference's copies were made from what was loaded    PASS
  on demand         the reference read 460 bf16 copies of weights this run keeps on their stored format alone (projection.fp8.in, mlp.gate_up): each made for one call and dropped after it; the largest 0.33 GiB, 110.1 GiB in all, 1.8 s of the checks (orientation only)
```

A run in which every weight has its copy prints the memory sentence without that part and neither of the two lines:
the output of the stack `fe-cublas` is what it was. Only the reference session of the checks makes copies per call: a session
whose own steps are timed, traced or checked is refused such a maker when it is built.

## The kernel check

`--check-kernels` adds a fifth check to a run. The other four compare the stack with the reference; this one compares
what was launched with what the provider table says is launched. It prints two tables and one line of `checks`:

| | printed | what it says |
|---|---|---|
| `kernels, planned` | before the load, from the plan alone | per block the kernels one call launches (its census entries) and how each is judged |
| `kernels, as the entries state them` | after the load | for every block that an entry of cuDNN Frontend serves: the launch shape the entry states for this run's row count (grid, block, shared memory of a thread block) and the symbol of the kernel it compiled |
| `kernels` | with the checks | the profiler's record of every launch of the traced steps (the first 32 steps of the run, replayed) against the two |

On the stack `fe-cublas` two blocks launch a kernel that is judged one by one:

| block | kernel | held |
|---|---|---|
| linear-attention step | `gdn_decode_fused`, the kernel of `cudnn.GdnDecodeFused` | one launch per layer and step, in the wiring order; its name is the symbol the entry compiled for this run's row count; grid, block and shared memory equal the entry's own launch shape exactly; and the form the provider row names (`PDL False`, `PDL_RELEASE False`: the entry's pick per row count, launched without a wait on its predecessor and without an early release of its successor) equals the entry's own form, compared on the objects, and the entry instance that served each call of the traced steps states the same (the call log, written after each call from the object that was called) |
| token embedding lookup | `embedding_gather`, the kernel PyTorch's index-select launches: one of three, by the number of rows and the size of a table row (a run launched the small-index kernel up to 16 rows and the vectorized gather from 17) | one launch per step, first in the step, known by its name; no launch shape is declared for it |

Every other block of this stack is a fallback row: a reference chain or a multiply over a bf16 copy. What such a row
launches is PyTorch's and cuBLAS's own choice by shape, row count and GPU, so its launches are attributed by family
(`pytorch`, `cublas`) to the fallback rows that sit between two judged kernels in the wiring order, and their number is
not a fact of the row. A launch that belongs to no declared family there, a kernel of an entry that no block declares,
and a copy between two judged kernels with no fallback row between them each fail the check by name. The kernels cuBLAS
chose are printed under the line and are not gated. A family is the kernels its patterns name (`census.FAMILIES`), and
a kernel of cuBLAS whose name holds nothing of the library's is named there by its own: `dgemm_largek`, which the fp64
multiply of a reference chain launched at six rows on compute capability 12.1, in the first pass behind a verify step
of a drafter that ran on reference chains. The token choice is the sample's host path: listed, not compared.
In a run with draft tokens the window of the verify step is the loop's own: behind the last pass it sets the proposals
side by side and the kept token in front of them, with concatenations of PyTorch's. Where the drafter's token choice is
PyTorch's launches, its row declares them; where it is an entry's kernel, they are listed as the loop's host path at the last
pass's token choice, and behind no earlier pass.

What the check cannot say. A kernel name does not prove a form: a generated symbol is the kernel's name followed by the
text of its compile-time arguments, cut at a fixed length, so two forms can share a symbol and a launch shape. That is
why the form is compared on the objects and the name only against the entry's own symbol. Registers per thread, and
the start and the end of every launch, are recorded in `--dump-census` and compared with nothing. Nothing the check
says is a timing.

The names themselves come from the profiler, and the profiler names a kernel wrongly in one situation: after a kernel
module was unloaded in the same process, a kernel loaded where the unloaded one had been can be recorded under the
unloaded kernel's name. Two raw CUDA kernels loaded, launched and unloaded in turn were recorded under each other's name
on about every second launch, while each wrote its own output; with every module kept loaded, never (PyTorch 2.13.0,
CUDA 13.0, a compute capability 8.0 GPU; the fused step in its two forms showed it on compute capability 10.0). The
kernel that runs is the right one; the name of its record is not. A run of this sample unloads nothing: its entries live
until the process ends, so its names are right. A longer process that builds and frees entries before it runs the check
-- a test session that runs two stacks one after the other -- can fail the check by name alone. It errs to that side
only: the expected symbols are read from the entry object that was called, so a stale name cannot make another kernel
pass. The area's GPU test runs the `fe-entries` sample in a fresh interpreter for this reason.

Where the profiler's launch records cannot be had (no profiler library in the environment, another profiler attached, a
trace that cannot be exported or read, records without launch arguments), the line reads `NOT OBSERVED` with the reason
and the run ends in `[00] RAN fe-cublas stack (kernels not observed: <reason>)` with exit code 0: its other checks
held, the one that was asked for observed nothing. The reason names no path. A failed check is `[00] FAIL` either way.

The seeded run of the stack `fe-cublas` with `--check-kernels` was last run on compute capability 10.0 (2026-11-13, a 148-SM part, PyTorch
2.13.0, CuTe DSL 4.8.0): `[00] PASS` at 1 and at 4 sequences, with the ids hash, the replay and the batch invariance of
the run without the flag. A traced step of the two-layer model is 471 kernel launches and 40 copies there. Two are
judged one by one: the gather, and the fused step, which the entry states and the profiler recorded as grid (96, 1, 1),
block (256, 1, 1) and 42,112 B of shared memory at 1 row, and grid (48, 4, 1), block (256, 1, 1) and 74,848 B at 4
rows. The other 469 are attributed by family: 16 or 17 of them are cuBLAS's, by the length of the cache, the rest
PyTorch's. The 40 copies are the host read and copies inside the fallback rows. At 17 sequences (2026-11-16, the same
part) it is `[00] PASS` as well, with 469 launches a step: from 17 rows PyTorch's index-select launches its vectorized
gather, and the embedding row's pattern names that kernel beside the two of fewer rows. The check has not been run on
another GPU class, and not with a checkpoint (where a traced step of this stack has about twelve thousand launches
and the trace the check reads grows accordingly): a class or a model it has not run on is uncovered, not passing.

## Support per GPU class

`cudnn.GdnDecodeFused` serves compute capability 10.x and 12.x and declines elsewhere; the sample then prints
`[00] SKIP cudnn.GdnDecodeFused serves compute capability 10.x or 12.x; this device is <cc>` and exits 0. The entry is
validated on compute capability 10.0 and 12.0 (`docs/operations/linear_attention/gdn_decode_flashinfer_backend.md`).
`nvidia-smi --query-gpu=name,compute_cap --format=csv` prints the compute capability of a GPU.

| compute capability | what has run on it: the seeded run on the stack `fe-cublas`, the default run until the stack `native` became it, unless a stack is named |
|---|---|
| 10.0 (data-center Blackwell, for example a GB200) | `[00] PASS`, verified at 1 and 4 sequences; batch invariance of the fused step gated and equal; the checkpoint run of the section above. With `--check-kernels`: `[00] PASS` at 1 and 4 sequences, the only class that flag has run on (the stacks `native` and `fe-entries` check their kernels in every run: on 10.0 and, in the runs of the next two rows, on 10.3 and 10.7). The stacks `native` and `fe-entries`: `[00] PASS` at 1 and 4 sequences and with the checkpoint, batch invariance of the fused step, of the gate entry, of the norm entry, of the projection entry and of the fused gate / up entry gated and equal. The default run -- the stack `native`, its step recorded and replayed -- `[00] PASS` at 1 and 4 sequences and with the checkpoint (2026-11-24) |
| 10.3 (for example a GB300) | `[00] PASS`, verified at 1 and 4 sequences; batch invariance of the fused step gated and equal; a checkpoint run before the one of the section above. The stacks `native` and `fe-entries` (2026-12-15, with the in-projection on its entry): `[00] PASS` at 1 and 4 sequences, batch invariance of the projection entry gated and equal and printed for every other block, every block equal. The default run -- the stack `native`, its step recorded and replayed -- `[00] PASS` at 1 and 4 sequences and with the checkpoint |
| 10.7 (a VR200-class part) | `[00] PASS`; batch invariance of the fused step is printed on this class (`REPORTED`), not gated: every block was equal in the runs so far. The stacks `native` and `fe-entries` (2026-12-15, with the in-projection on its entry): `[00] PASS` at 1 and 4 sequences, batch invariance of the projection entry gated and equal and printed for every other block, every block equal. The default run -- the stack `native`, its step recorded and replayed -- `[00] PASS` at 1 and 4 sequences and with the checkpoint |
| 12.0 (for example an RTX 5090) | `[00] PASS`, verified at 1 and 4 sequences; batch invariance of the fused step gated and equal. The checkpoint does not fit a 32 GB card: on one, the sample printed the memory sentence (about 59.7 GiB needed) and exited 0. The default run, on the stack `native`, has not run on this class |
| any other | `[00] SKIP`, by design. `--stack reference` runs the reduced model there on PyTorch alone, with the whole report, and ends in `[00] RAN reference stack (no provider checked)`: nothing is verified (seen on compute capability 8.0) |

A class the current checks have not run on is uncovered, not passing. That holds for the stacks `native` and
`fe-entries` on every class but 10.0, 10.3 and 10.7: the gate entry, the norm entry, the projection entry, the fused gate / up entry
and the attention preparation entry inside this sample, the fused step in its wait + release form, and the kernel
patterns of the check have run on 10.0 and, in the runs of 2026-12-15 of the rows above, on 10.3 and 10.7, where the batch
invariance of every entry but the projection entry is printed and not gated. What ran on 10.3 and 10.7 is this sample --
its bands, its kernel check, its batch-invariance lines --, not the suites of every entry it calls. The norm entry admits every compute
capability 10.x; its own page lists 10.3 and 10.7 as not run on a device. So does the page of the fused gate / up
entry, whose rows here claim every 10.x class as the entry does: on 10.3 and 10.7 the rows, the weight in the kernel's
row order and the memory sentence of that plan are held by this sample's runs alone. The row of the attention preparation entry claims every
10.x class in the same way, and its entry's page lists 10.3 and 10.7 as not run on a device: there the row, the paged
cache of its plan and the reads of the attention core on that cache are held by this sample's runs alone. The rows of the
projection entry for the out-projection of a verify step claim 10.3 and 10.7 as well, in the split of their rows there, and
are unverified: the entry's page lists that weight shape as not run on those classes. The four rows a library serves claim
every 10.x class too: beyond 10.0 they have run on 10.3 and 10.7 alone, in the same runs, where the kernel check names the
kernel the library launched for either multiply and for the attention core; on another 10.x class the rows are unrun. Not
seen so far is the build of the entries' kernels while a run is
planned: what a plan prints on a GPU for which the installed CuTe DSL cannot build (a `SKIP` in the entry's own words) is
held by a host test over a stand-in entry and was seen on a real GPU only with the entry's own toolchain question made to
decline, not on such an installation.

Memory of the seeded run on the stack `fe-cublas` (2 layers, 1 and 4 sequences): 1.7 GiB of bf16 copies; PyTorch held 2.5 GiB at its peak,
reserved 3.5 GiB and grew the device by 3.7 GiB on a compute capability 10.0 GPU. The sample asks for about 3.9 GiB
free there: 3.7 GiB for the weights, the state and the working memory, and 0.2 GiB for what its checks hold for the
three sequences beyond the first of the larger count (below). On compute capability 12.x
it adds an allowance of 3 GiB and asks for about 6.9 GiB: the first launch of the fused step reserves device memory outside
PyTorch's pool on that class. The need is stated once, for every sequence count of the run, before anything is loaded: the
copies, the working memory and the first launch are counted once, the state per count, and of the checks the part of the
count that holds the most. The run measures that launch and
prints what it took. Measured by this sample on a compute
capability 12.0 GPU of 32 GB: 3,124 MiB at the first launch of the 1-sequence form, nothing at the 4-sequence form, and
6.9 GiB of growth on the device over the whole run.
On the reduced models the memory sentence is an estimate: its working memory is a flat 2 GiB, and the runs of this
paragraph missed the sentence of their day by a few tenths of a GiB in either direction, with the copies of the
in-projections and of the gate / up weights, with both of their forms and with their codes alone. Over these runs on
compute capability 10.0 (one to four layers, 1 to 33 sequences) PyTorch reserved between 0.5 GiB less and 0.1 GiB
more than that sentence said, and the device grew by about 0.2 GiB more than PyTorch reserved. That sentence did not
count what the checks hold for the sequences beyond the first: the sentence of today asks 0.2 GiB more for a default
run than the figures below, and more with every further sequence. The default run on the cuDNN Frontend rows (`fe-entries` today
without the attention preparation's row; `native` selected the same rows until 2026-11-17), with the in-projections and
the
gate / up weights on their codes alone, asked for about 3.5 GiB, reserved 3.6 GiB and grew the device by 3.8 GiB; the
four-layer run asked for about 4.4 GiB, reserved 4.4 GiB and grew it by 4.6 GiB; the one-layer run asked for about
3.1 GiB, reserved 2.6 GiB and grew it by 2.8 GiB; `--sequences 32,33` on those rows, which keeps both forms of the
in-projections, asked for about 4.0 GiB, reserved 4.1 GiB and grew it by 4.2 GiB. The default run of `native` with
its library rows, which keeps every multiplied weight on its codes alone, asked for about 3.2 GiB, reserved 2.7 GiB
and grew the device by 2.9 GiB; its four-layer run asked for about 3.8 GiB, reserved 3.2 GiB and grew it by 3.4 GiB.
The room a run takes beyond its
weights does not follow the copies it leaves out: with every multiplied weight of the two-layer model on its stored
format alone (a driver's own blocks, 1.5 GiB of copies not made) a run asked for about 3.2 GiB, reserved 2.7 GiB and
grew the device by 2.9 GiB. So a GPU whose free memory is within half a GiB of the sentence of a run of one sequence
can still fail to allocate after the plan with these models; with the published checkpoint the working memory is an
eighth of the weights held and the runs stayed inside the sentence (the section on checkpoints).
Beyond the first sequence the sentence counts what the checks of a run hold, by arithmetic on the model's widths and
with no term taken from a run (`check_row_bytes` in `model_samples/qwen_dense/model.py` names every term). At their
largest moment -- the judge of the fused linear-attention step inside the checked replay -- the checks hold four
records of the run's steps (the ids and the logits of every recorded step), the state of the reference session, three
saves of the judged layer's pool and what the judge forms over it: the distance of the recurrent states, and four
fp64 tensors of the pool for a ratio that is printed and not gated. For the two-layer model at the default request
that is 47 MiB a sequence, where the state is 3 MiB a sequence. The sentence adds it for every sequence beyond the
first -- of a run of several counts for the count that holds the most, and of every other count its record --,
names it as the checks' part, and adds four tenths of it more for PyTorch's pool, which keeps blocks beyond the
tensors that are alive. A step of several tokens per sequence is counted by its rows. Nothing is added at one
sequence, where the working memory holds the checks of the runs it was taken from, and nothing on the stack
`reference`, which runs no checks: no sentence of a run of one sequence moved.
The share for PyTorch's pool is from runs (2026-11-21; compute capability 10.0, 148 SMs; a shared GPU: correctness
only; `fe-entries`, the default request, the tree before the count). A driver capped the pool of the process in front
of the sample's `main()` (`torch.cuda.set_per_process_memory_fraction`). Capped at the counted figure alone, a run of
256 sequences (16.3 GiB) and a run of 1,024 sequences (54.1 GiB) each ended in PyTorch's out-of-memory error inside
the judge of the fused step, with 3.4 and 12.5 GiB of the pool reserved and not allocated: free blocks into which the
next tensor, of 1.5 and of 6.0 GiB, did not fit. With a tenth of the checks' part more, 256 sequences failed the same
way; with a quarter more they passed (19.2 GiB allowed, 18.4 GiB reserved) and 1,024 sequences failed (65.8 GiB
allowed, 18.5 GiB of them reserved and not allocated); with four tenths more both passed -- 256 sequences with
20.9 GiB allowed and 19.9 GiB reserved, 1,024 sequences with 72.9 GiB allowed, 70.9 GiB reserved and a peak of
52.4 GiB allocated. Four tenths is the smallest of the three shares with which both counts passed. It is an allowance
from these runs and not a bound, and it is no part of the figure the sentence names for the checks.
The sentence with the count, against runs (the same day, the same GPU, the same request; `fe-entries` where no stack is
named; every run passed its checks):

| sequences | the sentence asked for | PyTorch held at its peak | PyTorch reserved | the device grew by |
|---|---|---|---|---|
| 33 | 5.8 GiB | 2.94 GiB | 3.83 GiB | 4.01 GiB |
| 64 | 7.9 GiB | 4.49 GiB | 6.04 GiB | 6.22 GiB |
| 85 | 9.4 GiB | 5.99 GiB | 7.77 GiB | 7.94 GiB |
| 85, `fe-cublas` | 9.4 GiB | 5.97 GiB | 7.75 GiB | 7.93 GiB |
| 85, `native` | 9.2 GiB | 5.70 GiB | 7.47 GiB | 7.65 GiB |
| 256, the pool capped at the sentence's figure | 20.9 GiB | 14.44 GiB | 19.86 GiB | 20.04 GiB |
| 1,024 | 72.9 GiB | 52.43 GiB | 73.08 GiB | 73.26 GiB |
| 1,024, the pool capped at the sentence's figure | 72.9 GiB | 52.43 GiB | 70.90 GiB | 71.07 GiB |
| 16 sequences of five tokens, a verify session alone | 8.7 GiB | 5.45 GiB | 6.71 GiB | 6.89 GiB |

In the eight runs of one sequence count PyTorch's peak was 0.6 to 3.2 % above the weights held, the state and the
count; in the verify session it was 2.5 % below them. That comparison holds where the checks' moment is the peak of
the run -- at every measured count above one sequence (33 to 1,024) and in the verify session; the GPU test of 85
sequences holds it within 5 % --, and at one sequence and in the default run the peak is another moment (a load, a
multiply of the reference), as it was before the count and covered by the flat working memory: reported here, not
held to the count. From 33 to 85 sequences the sentence stands 1.5 to 1.8 GiB above what a run takes, and 0.9 GiB at
256 sequences -- the flat working memory and the pool's share are both added to the count, and the direction is the
one that only refuses a run. At 1,024 sequences a run that is given the memory takes 0.4 GiB more than the
sentence, and the same run with its pool held to the sentence's figure passes. A run of one sequence asked for about
3.5 GiB, as it did before the count, held 1.80 GiB at its peak, reserved 3.58 GiB and grew the device by 3.76 GiB:
a quarter of a GiB more than its sentence, the miss this section states for the reduced models. A run of the
published checkpoint at one sequence asked for about 37.1 GiB on `fe-entries`, the figure it asked for before the
count.
`--sequences 64,65` asked for about 8.6 GiB, reserved 8.04 GiB and grew the device by 8.22 GiB; PyTorch held 5.85 GiB
at its peak, 0.4 GiB more than the weights, the two states and the count. That run showed a defect, which is removed:
the reference session of the first count -- its state and its record -- was still alive when its checks had returned,
in a reference cycle of the session's own (its stage clock held a closure over the session), until Python collected
it. The stage clock is handed the device now, so the reference session of a count stands in no reference cycle and is
released when its checks return; a host test holds that on two counts with Python's collection of reference cycles
switched off. The same run then held 5.53 GiB at its peak, 1.6 % above the weights, the two states and the count,
reserved the same 8.04 GiB and grew the device by the same 8.22 GiB, and but for its clocks and that peak it printed
the lines it had printed.
What the sentence leaves out, by the code (no run of these kinds was made). The token check holds four fp32 tensors of
every checked logit at a time; it is the larger moment from about 150 checked steps of the two-layer model -- a
request of more positions than that at many sequences -- and from 10 checked steps at the published widths, and such
a run can fail to allocate inside its checks behind a sentence that let it start. With a checkpoint the checks replay
a second reference stack: the count holds its moment, by the code, and not the third reference state that is alive
while the second one is reset. The comparison of a verify session with its decode session is not counted (the
section "The verify step"), nor are the records of the prompt of a session that verifies behind its prompt. And a
context beyond about 2,000 positions at many sequences rests on the attention chain's term alone.
Until 2026-11-21 the sentence counted the state alone and was short from about 33 rows of a step -- 33 sequences of a
decode step, sequences x tokens per sequence of a verify step --, on every stack. At 64 sequences the stack `fe-cublas`
asked for about 3.9 GiB, reserved
6.6 GiB and grew the device by 6.8 GiB; the cuDNN Frontend rows (`fe-entries` today without the attention preparation's
row) asked for about 3.8 GiB,
reserved 6.0 GiB and grew it by 6.2 GiB, and with `--sequences 64,65` for about 4.4 GiB, reserved 8.0 GiB and grew it
by 8.2 GiB; `--stack native --sequences 64,65` with its library rows asked for about 4.2 GiB, reserved 7.1 GiB and
grew it by 7.3 GiB. A
verify plan of 48 to 80 rows was short by 0.3 to 2.6 GiB (the section "The verify step" has the runs).
The four-layer run (`--layers 4`) holds 3.1 GiB of copies. The whole default run takes well under a minute on a data-center
Blackwell GPU: a second or two to plan, which includes building the entries' kernels for both sequence counts (1.1 to
1.7 s in the runs since that build became part of the plan, 3.6 s in the first of them; built after the load, the fused
step's kernel took 0.5 to 2.4 s for the first sequence count and 0.3 to 0.4 s for the next), about 5 s to draw the
weights, the rest for the decode and its checks. These are orientation values of single runs, not measurements of record.
