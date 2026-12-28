# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One GPU program of the model sample's tests at a time, on a card that cannot hold one for every process.

A cell of the ``test_model_sample_*`` modules runs a program that loads the sample's model: in a fresh interpreter, or in
the pytest process itself.  Several pytest processes may share one GPU -- the workers of a pytest-xdist run, or
independent processes that say so with ``CUDNN_TEST_SHARED_GPU=1`` -- and each starts its program when its cell comes up.
A card that holds a program of every process takes them side by side, and nothing here is taken.  On a smaller card the
programs that run at the same moment fill it, and the one that allocates last runs out of memory.

The memory gate of ``conftest.py`` does not hold that.  It waits for free memory in front of a test and runs a test again
that raised PyTorch's out-of-memory error: a fresh interpreter that runs out of memory ends with an exit code, which its
cell reads as a failed run, and "enough is free" is read by every waiting process at the same moment, before any of
them has allocated.

``turn()`` is an exclusive advisory lock on a file named by the GPU, in the temporary directory.  The pytest process
takes it before its program starts and holds it until the program has ended; the operating system drops it when the
process ends, however it ends.  It is taken only where ``needed()`` says so:

- ``processes()`` pytest processes may start a program on the GPU at the same moment, and they are at least two; and
- ``processes() * PROGRAM_BYTES`` is more than the card's total memory.

The waits of one test are bounded together (``wait_seconds()``): behind the bound its program runs without a turn.  So it
does where a turn cannot be had at all -- a platform without ``fcntl``, a GPU that states no id, a lock file that cannot
be opened or locked.  A wait and a program without a turn are said on standard error (``say``), and the turns of a
process are counted for the job log (``record``).

Not held: processes whose temporary directories differ do not see each other's lock; processes of different accounts
take no turns with each other -- the lock file is its owner's alone (``LOCK_MODE``), a process of another account cannot
open it, and its programs run without a turn and say so --; runs that count their processes differently may decide
differently on one card; a run that spreads its workers over several GPUs counts all of them on each, and so may take
turns on a card that holds a program of each worker it has there; and what the tests of other modules hold beside a
program is not counted."""

import contextlib
import os
import re
import tempfile
import time

try:
    import fcntl
except ImportError:  # a platform without advisory file locks: no turn is taken there
    fcntl = None

#: The device memory one program is counted at, the pytest process that starts it included.
PROGRAM_BYTES = 5 * 2**30
#: The processes counted on a GPU that ``CUDNN_TEST_SHARED_GPU=1`` declares shared: the variable says that other pytest
#: processes use the GPU, not how many.
SHARED_GPU_PROCESSES = 4
#: The longest that the programs of one test wait for their turns, in seconds, all of them together ...
WAIT_SECONDS = 600
#: ... and the largest share of the per-test deadline of ``conftest.py`` where ``CUDNN_TEST_TIMEOUT`` sets one, so that the
#: waits of a test and its programs end inside its deadline.  Where the variable is not set the deadline is that file's
#: default, 1,500 s, and ``WAIT_SECONDS`` is this share of it.
WAIT_SHARE = 0.4
POLL_SECONDS = 0.2  # between two looks at a lock that another process holds
#: The mode of a lock file that a turn makes: its owner reads and writes it, and no other account opens it.
LOCK_MODE = 0o600

_own = {"held": False}  # this process holds the turn: a program it starts inside takes none of its own
_count = {"asked": 0, "waited": 0, "without": 0, "seconds": 0.0, "longest": 0.0, "longest of": ""}
_spent = {"test": "", "seconds": 0.0}  # what the programs of the test that runs have waited so far


def processes() -> int:
    """How many pytest processes may start a program on this GPU at the same moment: the workers of this pytest-xdist run
    -- one for a run without workers -- and at least ``SHARED_GPU_PROCESSES`` where the GPU is declared shared."""
    count = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    if os.environ.get("CUDNN_TEST_SHARED_GPU") == "1":
        count = max(count, SHARED_GPU_PROCESSES)
    return count


def card():
    """``(the id of the first visible GPU, its total memory in bytes)``: the device ``cuda:0`` of a fresh interpreter, under
    an id that every process on it forms alike.  None where there is no such GPU, or it states no id."""
    import torch

    if not torch.cuda.is_available():
        return None
    try:
        properties = torch.cuda.get_device_properties(0)
    except (RuntimeError, AssertionError):  # no device behind an availability that a host test states
        return None
    name = re.sub(r"[^0-9A-Za-z]+", "-", str(getattr(properties, "uuid", ""))).strip("-")
    return (name, int(properties.total_memory)) if name else None


def needed() -> bool:
    """Whether a program takes a turn here: several processes on a card that cannot hold a program of each."""
    if fcntl is None:
        return False
    count = processes()
    if count < 2:
        return False
    facts = card()
    return facts is not None and count * PROGRAM_BYTES > facts[1]


def directory() -> str:
    """Where the lock file lies: the temporary directory, which the workers of one run share."""
    return tempfile.gettempdir()


def wait_seconds() -> float:
    """The bound of a test's waits: ``WAIT_SECONDS``, and no more than ``WAIT_SHARE`` of a per-test deadline that is set."""
    deadline = float(os.environ.get("CUDNN_TEST_TIMEOUT") or 0)
    return min(WAIT_SECONDS, WAIT_SHARE * deadline) if deadline > 0 else WAIT_SECONDS


def say(line: str) -> None:
    """A line about a turn on the descriptor of standard error: pytest shows it with a failure of the test, and a run
    that captures nothing shows it as it is written.  The job log of a passing run has the count (``record``)."""
    try:
        os.write(2, f"[gpu-turn] {line}\n".encode(errors="replace"))
    except OSError:
        pass  # a diagnostic never fails the run


def _test() -> str:
    """The test that asks, as pytest names it."""
    return os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" ", 1)[0] or "a program outside a test"


def _process() -> str:
    """The process that asks: its worker of a pytest-xdist run, or its id."""
    return os.environ.get("PYTEST_XDIST_WORKER") or f"pid {os.getpid()}"


def _open(path: str) -> int:
    """The descriptor of the lock file, opened to read: an advisory lock asks for no write access.  A file made here is
    its owner's alone (``LOCK_MODE``): a process of another account cannot open it, the error is raised, and its program
    runs without a turn (``_take``).  The file is never written and never removed, and no mode is changed: a file that
    is there is opened as it is."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(path, flags)
    except FileNotFoundError:
        pass
    try:
        return os.open(path, flags | os.O_CREAT, LOCK_MODE)
    except PermissionError:  # made in between by another account: a sticky directory refuses to create over it ...
        return os.open(path, flags)  # ... and this open raises the refusal of a file that is that account's alone


def _left() -> float:
    """What the test that runs may still wait: the bound of a test's waits, less what its programs have waited."""
    if _spent["test"] != _test():
        _spent.update(test=_test(), seconds=0.0)
    return max(0.0, wait_seconds() - _spent["seconds"])


def _take(path: str, who: str):
    """The lock on ``path`` -> ``(its descriptor, or None where the program runs without a turn; the seconds it waited
    for a lock that another process held, 0 where none did)``.  Every look is one that does not block, so the wait ends
    at its bound whatever holds the lock."""
    try:
        descriptor = _open(path)
    except OSError as error:
        say(f"{who}: runs without a turn, the lock file {path} cannot be opened ({error.strerror})")
        return None, 0.0
    bound, start, told = _left(), time.monotonic(), False
    while True:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:  # another process holds it
            if time.monotonic() - start >= bound:
                os.close(descriptor)
                descriptor = None
                say(f"{who}: runs without a turn, none came within the {bound:.0f} s its test may still wait")
                break
            if not told:
                say(f"{who}: waits for its turn on the GPU, at most {bound:.0f} s ({path})")
                told = True
            time.sleep(POLL_SECONDS)
        except OSError as error:  # a file system that has no such lock
            os.close(descriptor)
            descriptor = None
            say(f"{who}: runs without a turn, {path} cannot be locked ({error.strerror})")
            break
    waited = time.monotonic() - start if told else 0.0
    _spent["seconds"] += waited
    if told and descriptor is not None:
        say(f"{who}: waited {waited:.0f} s for its turn on the GPU")
    return descriptor, waited


def _counted(record, waited: float, taken: bool) -> None:
    """One more program in this process's count of turns, and the count under the process's key of ``record``."""
    _count["asked"] += 1
    _count["without"] += not taken
    if waited > 0:
        _count["waited"] += 1
        _count["seconds"] += waited
        if waited > _count["longest"]:
            _count["longest"], _count["longest of"] = waited, _test()
    if record is not None:
        longest = f", the longest {_count['longest']:.0f} s: {_count['longest of']}" if _count["waited"] else ""
        text = f"{_count['asked']} asked; {_count['waited']} waited, {_count['seconds']:.0f} s in all{longest}; {_count['without']} ran without a turn"
        record(f"model sample: its GPU programs in turns, {_process()}", text)


@contextlib.contextmanager
def turn(record=None):
    """The turn of one program on its GPU, held while the block runs: ``with turn(): <start the program and wait for its
    end>``.  Yields whether a turn is held -- False where none is needed, where this process holds one already, and where
    none could be had.  ``record(key, text)``: where the count of this process's turns goes each time one is asked for
    (``frost_routing.measured``)."""
    if _own["held"] or not needed():
        yield False
        return
    descriptor, waited = _take(os.path.join(directory(), f"cudnn-frontend-tests-gpu-{card()[0]}.lock"), f"{_test()} ({_process()})")
    try:
        _counted(record, waited, descriptor is not None)
        _own["held"] = descriptor is not None
        yield _own["held"]
    finally:
        if descriptor is not None:
            _own["held"] = False
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)
