"""Weight snapshots for experiment/snapshot-vote (RTX_SNAPSHOT_STEPS, portable/config.py).

The trainer saves, after the optimizer update of each listed step n, everything the validation forward
reads: the model's state_dict (every parameter, the n-gram sign pool), the n-gram table (the forward's
`ngram_cache` IS the table on the port, not in the state_dict), the three rotary tables' frequencies and
attn_scale, and the forward's windows. At the end it saves final-preavg (right before the record's tail
averaging ships, track_1_short/tail_average.py) and final (the weights that produced final_val_loss, with
that loss and the canonical mask). tools/eval_snapshots.py reads them back.

step-n holds the weights after n optimizer updates (steps 0..n-1): the weights a `step:n/...` validation
would read, and the end of the 25-step window the `step:n/... train_loss_per_token` line averages.

Numerics: a capture only reads. Its copies are queued on the current CUDA stream into pinned host buffers
(non_blocking), so they are stream-ordered before every later kernel: no later update can race them, and
nothing a capture does feeds back into training. A writer thread waits for the copies and writes the file
with plain file writes (the GIL is released during each write; torch.save would hold it for the whole
CRC and write). PINNED_SETS buffer sets rotate; a capture blocks (wait_ms) only while every set is still
being written. Each set is one host buffer of the exact size, page-locked with cudaHostRegister (torch's
pinned allocator rounds every allocation up to a power of two: 8 GB for the 4.06 GB n-gram table).

Also recorded, per step snapshot: a CRC32 of the training inputs of its key window (the KEY_STEPS steps
before it). The evaluation replays the loader to rebuild that window and checks the CRC (its key for
routing is the mean final hidden state over those tokens, computed offline: the compiled training graph
is not touched).

File format (.snap; not a torch.save file): MAGIC, an 8-byte little-endian header length, a JSON header
{format, meta, tensors: [{name, dtype, shape, offset, nbytes}]}, zero padding to ALIGN, then each tensor's
raw bytes at data_start + offset (each ALIGN-aligned). Written to <file>.tmp, then renamed.
"""
import json
import os
import queue
import shutil
import threading
import time
import zlib
from pathlib import Path

import torch

FORMAT = "snapshot-vote/1"
MAGIC = b"SNAPVOTE1\n"
ALIGN = 4096
WRITE_CHUNK = 64 << 20
SNAPSHOT_ROOT = Path("logs/snapshots")
SUFFIX = ".snap"
FINAL_PREAVG, FINAL = "final-preavg", "final"
PINNED_SETS = 2
KEY_STEPS = 25  # the trainer's PRINT_EVERY: step-n's key covers the tokens of the step:n train-loss line
YARN_NAMES = ("yarn", "yarn_paired_head", "yarn_wide")


def step_label(n: int) -> str:
    return f"step-{n}"


def check_steps(steps: tuple[int, ...], total_steps: int):
    """Every step must be an update the run makes before its last one (the finals are saved anyway)."""
    bad = [n for n in steps if not 1 <= n < total_steps]
    if bad:
        raise ValueError(f"RTX_SNAPSHOT_STEPS: {bad} outside 1..{total_steps - 1} (this run makes {total_steps} updates)")


def key_window(n: int) -> tuple[int, int]:
    """The training steps [lo, n) whose batches make step-n's key (the last KEY_STEPS updates before it)."""
    return max(0, n - KEY_STEPS), n


def proof_line(steps: tuple[int, ...], run_dir: Path, file_bytes: int) -> str:
    return (f"SNAPSHOT_STEPS run steps={','.join(map(str, steps))} finals={FINAL_PREAVG},{FINAL} "
            f"dir={run_dir.as_posix()} bytes_per_file={file_bytes} buffers={PINNED_SETS} key_steps={KEY_STEPS}")


def model_tensors(model, ngram_table: torch.Tensor) -> dict:
    """Everything the validation forward reads, as live references (not copies)."""
    tensors = {f"model.{k}": v for k, v in model.state_dict().items()}
    tensors["ngram_table"] = ngram_table
    for name in YARN_NAMES:
        tensors[f"yarn.{name}.angular_freq"] = getattr(model, name).angular_freq
    return tensors


def forward_meta(model, cfg, schedule_step: int) -> dict:
    """The forward's windows and rotary scales. `cfg` is the trainer's ForwardScheduleConfig, `schedule_step`
    the step of its last advance_schedule (the evaluation rebuilds the mtp/prefix weights, which validation
    ignores, from the schedule at that step)."""
    return {"yarn": {name: {"attn_scale": float(getattr(model, name).attn_scale)} for name in YARN_NAMES},
            "forward": dict(ws_short=int(cfg.ws_short), ws_long=int(cfg.ws_long),
                            train_max_seq_len=int(cfg.train_max_seq_len), schedule_step=schedule_step)}


def _aligned(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def _byte_view(t: torch.Tensor) -> memoryview:
    return memoryview(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy())


def _dtype(name: str) -> torch.dtype:
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown dtype {name!r} in snapshot header")
    return dtype


def file_bytes(tensors: dict, meta: dict) -> int:
    """The size write_snapshot gives these tensors (the header is small; it is counted by its JSON)."""
    header = len(json.dumps(dict(format=FORMAT, meta=meta, tensors=[]))) + 200 * len(tensors)
    return _aligned(len(MAGIC) + 8 + header) + sum(_aligned(t.numel() * t.element_size()) for t in tensors.values())


def write_snapshot(path: Path, tensors: dict, meta: dict) -> int:
    """Write one .snap file (via <path>.tmp and a rename); returns its size in bytes."""
    entries, offset = [], 0
    for name, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        entries.append(dict(name=name, dtype=str(t.dtype).removeprefix("torch."), shape=list(t.shape),
                            offset=offset, nbytes=nbytes))
        offset += _aligned(nbytes)
    header = json.dumps(dict(format=FORMAT, meta=meta, tensors=entries)).encode()
    head = MAGIC + len(header).to_bytes(8, "little") + header
    data_start = _aligned(len(head))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb", buffering=0) as f:
        def write_all(view):
            while len(view):
                view = view[f.write(view):]
        write_all(memoryview(head + bytes(data_start - len(head))))
        for entry, t in zip(entries, tensors.values()):
            view = _byte_view(t)
            for lo in range(0, len(view), WRITE_CHUNK):
                write_all(view[lo:lo + WRITE_CHUNK])
            write_all(memoryview(bytes(_aligned(entry["nbytes"]) - entry["nbytes"])))
    os.replace(tmp, path)
    return data_start + offset


def read_header(path) -> dict:
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: not a snapshot-vote .snap file")
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    if header.get("format") != FORMAT:
        raise ValueError(f"{path}: format {header.get('format')!r}, expected {FORMAT!r}")
    header["data_start"] = _aligned(len(MAGIC) + 8 + size)
    return header


def read_snapshot(path, names=None, pin: bool = False) -> tuple[dict, dict]:
    """(tensors, meta) from a .snap file; `names` limits which tensors are read (default all)."""
    header = read_header(path)
    tensors = {}
    with open(path, "rb", buffering=0) as f:
        for entry in header["tensors"]:
            if names is not None and entry["name"] not in names:
                continue
            buf = torch.empty(entry["nbytes"], dtype=torch.uint8, pin_memory=pin)
            f.seek(header["data_start"] + entry["offset"])
            view, got = memoryview(buf.numpy()), 0
            while got < entry["nbytes"]:
                n = f.readinto(view[got:])
                if not n:
                    raise ValueError(f"{path}: truncated at {entry['name']}")
                got += n
            tensors[entry["name"]] = buf.view(_dtype(entry["dtype"])).reshape(entry["shape"])
    missing = set(names or ()) - set(tensors)
    if missing:
        raise KeyError(f"{path}: no tensors {sorted(missing)}")
    return tensors, header["meta"]


def map_tensor(path, name: str) -> torch.Tensor:
    """One tensor of a .snap file as a read-only memory map (pages load on first touch, the OS may evict them):
    the evaluation gathers rows of many n-gram tables without holding them all in RAM."""
    import numpy as np
    header = read_header(path)
    entry = next((e for e in header["tensors"] if e["name"] == name), None)
    if entry is None:
        raise KeyError(f"{path}: no tensor {name}")
    dtype = _dtype(entry["dtype"])
    width = torch.empty((), dtype=dtype).element_size()
    raw = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[width]
    count = entry["nbytes"] // width
    mapped = np.memmap(path, dtype=raw, mode="c", offset=header["data_start"] + entry["offset"], shape=(count,))
    return torch.from_numpy(mapped).view(dtype).reshape(entry["shape"])


class SnapshotSaver:
    """The trainer's side: pinned buffer sets, the capture points, and the writer thread."""

    def __init__(self, steps: tuple[int, ...], total_steps: int, run_dir: Path, template: dict, meta: dict, print0):
        check_steps(steps, total_steps)
        self.steps, self.run_dir, self.base_meta, self.print0 = steps, Path(run_dir), meta, print0
        self.cuda = all(t.is_cuda for t in template.values())
        self.file_bytes = file_bytes(template, dict(meta, yarn={}, forward={}))
        self.run_dir.mkdir(parents=True, exist_ok=True)
        need = (len(steps) + 2) * self.file_bytes + (1 << 30)  # + 1 GiB: final's canonical mask (316 MB) and slack
        free = shutil.disk_usage(self.run_dir).free
        if free < need:
            raise RuntimeError(f"RTX_SNAPSHOT_STEPS needs {need / 2**30:.1f} GiB in {self.run_dir}, {free / 2**30:.1f} GiB free")
        self.free, self.registered = queue.Queue(), []
        for _ in range(PINNED_SETS):
            self.free.put(self._buffer_set(template))
        self.work, self.done = queue.Queue(), queue.Queue()
        self.crc = {n: 0 for n in steps}
        self.error = None
        self.totals = dict(files=0, bytes=0, copy_ms=0.0, wait_ms=0.0, write_s=0.0)
        self.thread = threading.Thread(target=self._writer, name="snapshot-writer", daemon=True)
        self.thread.start()
        print0(proof_line(steps, self.run_dir, self.file_bytes), console=True)

    def _buffer_set(self, template: dict) -> dict:
        """Host tensors shaped like `template`, carved from one buffer (page-locked when on CUDA)."""
        sizes = [t.numel() * t.element_size() for t in template.values()]
        buf = torch.empty(sum(_aligned(n) for n in sizes), dtype=torch.uint8)
        if self.cuda:
            cudart = torch.cuda.cudart()
            err = cudart.cudaHostRegister(buf.data_ptr(), buf.numel(), 0)
            if err != cudart.cudaError.success:
                raise RuntimeError(f"cudaHostRegister of {buf.numel()} bytes failed: {err}")
            self.registered.append(buf)
        views, offset = {}, 0
        for (name, t), n in zip(template.items(), sizes):
            views[name] = buf[offset:offset + n].view(t.dtype).reshape(t.shape)
            offset += _aligned(n)
        return views

    def observe(self, step: int, batches):
        """Fold step's training inputs into the CRC of every key window that contains it."""
        for n in self.steps:
            lo, hi = key_window(n)
            if lo <= step < hi:
                for batch in batches:
                    self.crc[n] = zlib.crc32(batch.inputs_cpu, self.crc[n])

    def after_update(self, updates: int, model, ngram_table, training_manager):
        """Called after every optimizer update (`updates` done so far): captures step-<updates> if listed."""
        if updates in self.steps:
            lo, hi = key_window(updates)
            self.capture_state(step_label(updates), updates, model, ngram_table, training_manager, updates - 1,
                               data_crc32=self.crc[updates], key_window=[lo, hi])
        self.poll()

    def capture_state(self, label: str, updates: int, model, ngram_table, training_manager, schedule_step: int,
                      extra: dict | None = None, **meta):
        """capture() of the model's current state and forward settings, `meta` added to the file's meta."""
        meta = {**forward_meta(model, training_manager.get_forward_args(), schedule_step), **meta}
        self.capture(label, updates, model_tensors(model, ngram_table), meta, extra)

    def capture(self, label: str, updates: int, tensors: dict, meta: dict, extra: dict | None = None):
        """Queue the copies of `tensors` (into a free pinned set) and the file write. `extra` holds host
        tensors written as they are (the final's canonical mask)."""
        self._raise()
        t0 = time.perf_counter()
        buffers = self.free.get()
        wait_ms = 1000 * (time.perf_counter() - t0)
        if set(buffers) != set(tensors) or any(buffers[k].shape != t.shape or buffers[k].dtype != t.dtype
                                               for k, t in tensors.items()):
            self.free.put(buffers)
            raise RuntimeError(f"snapshot {label}: tensors differ from the template "
                               f"{sorted((k, t.dtype, tuple(t.shape)) for k, t in tensors.items())}")
        start = end = None
        if self.cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        t1 = time.perf_counter()
        for name, t in tensors.items():
            buffers[name].copy_(t, non_blocking=self.cuda)
        if self.cuda:
            end.record()
        host_ms = 1000 * (time.perf_counter() - t1)
        meta = dict(self.base_meta, label=label, step=updates, **meta)
        self.work.put((label, buffers, extra or {}, meta, start, end, host_ms, wait_ms))

    def _writer(self):
        while (item := self.work.get()) is not None:
            label, buffers, extra, meta, start, end, host_ms, wait_ms = item
            try:
                if end is not None:
                    while not end.query():
                        time.sleep(0.002)
                copy_ms = start.elapsed_time(end) if end is not None else host_ms
                t0 = time.perf_counter()
                path = self.run_dir / f"{label}{SUFFIX}"
                nbytes = write_snapshot(path, {**buffers, **extra}, meta)
                self.done.put(dict(label=label, bytes=nbytes, copy_ms=copy_ms, wait_ms=wait_ms,
                                   write_s=time.perf_counter() - t0, file=path))
            except BaseException as exc:  # surfaced on the main thread by _raise()
                self.error = exc
            self.free.put(buffers)

    def _raise(self):
        if self.error is not None:
            raise RuntimeError("snapshot writer failed") from self.error

    def poll(self):
        """Print the snapshots written since the last call (main thread only: print0 is not thread-safe)."""
        self._raise()
        while True:
            try:
                r = self.done.get_nowait()
            except queue.Empty:
                return
            step = r["label"].removeprefix("step-")
            self.print0(f"SNAPSHOT saved step={step} bytes={r['bytes']} copy_ms={r['copy_ms']:.1f} "
                        f"wait_ms={r['wait_ms']:.1f} write_s={r['write_s']:.1f} file={r['file'].as_posix()}", console=True)
            for key in ("copy_ms", "wait_ms", "write_s", "bytes"):
                self.totals[key] += r[key]
            self.totals["files"] += 1

    def close(self):
        """Wait for every write, print the rest and the totals."""
        self.work.put(None)
        self.thread.join()
        for buf in self.registered:
            torch.cuda.cudart().cudaHostUnregister(buf.data_ptr())
        self.registered.clear()
        self.poll()
        t = self.totals
        self.print0(f"SNAPSHOT done files={t['files']} bytes={t['bytes']} copy_ms={t['copy_ms']:.1f} "
                    f"wait_ms={t['wait_ms']:.1f} write_s={t['write_s']:.1f} dir={self.run_dir.as_posix()}", console=True)
