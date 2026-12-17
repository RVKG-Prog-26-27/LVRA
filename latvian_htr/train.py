"""
Training script for the neural network.

How to run (see README for the recommended two-stage plan):
    # 1) generate a synthetic set once (uses all CPU cores):
    python make_synth_dataset.py --out data/synth_30k --n 30000
    # 1b) optional: pack it for reading from RAM (after EVERY new generation):
    python packed_lines.py data/synth_30k
    # 2) train on it from scratch (500 examples are held out automatically for validation):
    python train.py --synth-data data/synth_30k --steps 20000
    python train.py --synth-data data/synth_30k --real-data data/real_dataset   # + real scans
    python train.py --synth-data data/synth_30k --x-stride 4                    # ~2x faster (see model.py)
    # without --synth-data the synthetic lines are generated on the fly (every line is new, but a strong CPU is needed)

    # fine-tune on real data starting from a model trained on synthetic data (new optimizer, step counter from 0):
    python train.py --synth-data data/synth_20k --real-data data/real_dataset --resume checkpoints/stage1/crnn_best.pt --lr 3e-4
    # continue an interrupted run EXACTLY where it stopped (optimizer, lr schedule, step, best result are restored):
    python train.py --synth-data data/synth_30k --real-data data/real_dataset --continue-from checkpoints/last.pt

What is "training"? The same cycle is repeated many times:
1) the network is shown an image with text;
2) it tries to read it and makes a mistake;
3) the size of the mistake is calculated (this number is called the loss);
4) the inner numbers of the network (its "weights") are adjusted a little so that the next mistake is smaller.

Real data (--real-data):
  * --real-val-fraction of the lines (10% by default) is NEVER used for training and serves as the honest validation
    set (split_real in dataset.py; evaluate.py uses the same split). The best checkpoint (crnn_best.pt) is chosen by
    the CER on these real lines; if there are no real lines, by the synthetic validation.
  * --real-share is the wanted share of real lines in the training data (0.3 = 30%). The real training lines are
    repeated as many times as needed (folder mode) or drawn with this probability (on-the-fly mode). Since there are
    few real lines, they are AUGMENTED on every read (augment.py; switch off with --no-real-augment), so a repeated
    line is never exactly the same picture.
  * --real-weights data/real_weights.csv (made by confusions.py): lines where the last model confused look-alike
    letters (a/o, n/r, u/a ...) are drawn up to 4x as often (hard example mining).

Every picture goes through dataset.image_to_uint8, which converts it to black and white (PREPROCESS_MODE).

What is written to --checkpoint-dir:
  crnn_step<N>.pt   weights + meta (alphabet hash, preprocessing mode) - this is what infer.py / the server read;
  crnn_best.pt      the best weights by validation;
  last.pt           the FULL training state (for --continue-from; overwritten at every checkpoint, ~3x bigger);
  train_log.csv     step, loss, lr, speed - one row per --log-every steps;
  validation_log.csv  step, set, loss, CER, WER - one row per validation set at every checkpoint;
  run_config.json   all settings, versions, data sizes and the git commit of the run (for comparing experiments).

Speed:
  * data: a ready-made set is read from disk by several workers that are NOT restarted every epoch;
  * bucketing: a batch holds lines of similar width -> almost no padding;
  * mixed precision (fp16 on tensor cores) + channels_last + cudnn.benchmark + fused Adam;
  * no CPU<->GPU synchronisation at every step just to print the loss;
  * the log shows how long a step waits for data ("data wait") - the bottleneck is visible at once.
"""

import argparse   # reads command line settings (--steps 2000 etc.)
import csv
import json
import os
import random
import subprocess
import time

import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from alphabet import NUM_CLASSES, alphabet_hash, decode_greedy
from dataset import (BW_BG_SIZE, BW_BLANK_INK, BW_MAX_T, BW_MIN_T, DEFAULT_REAL_VAL_FRACTION, PREPROCESS_MODE,
                     BucketBatchSampler, LineFolderDataset, SyntheticBucketStream, collate_batch, image_to_uint8,
                     diacritic_oversample, split_real, warn_if_preprocess_differs)
from metrics import cer, wer
from model import CRNN, check_num_classes, load_checkpoint, load_checkpoint_meta, save_checkpoint
from packed_lines import open_line_dataset   # data/<set>/packed/ -> reading from RAM (see packed_lines.py)
from synthetic_data import load_words, make_sample


class PlateauScheduler:
    """Lowers the learning rate when the average loss stops improving.
    The loss is accumulated on the GPU (no .item() at every step) and converted to a number once per `every` steps."""

    def __init__(self, optimizer, every=200, factor=0.5, patience=3, min_lr=1e-6):
        self.optimizer = optimizer
        self.every = every  # how often (in steps) the loss is checked
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=factor, patience=patience, min_lr=min_lr
        )
        self.total, self.count = 0.0, 0

    def update(self, step, loss):
        self.total = self.total + loss.detach()
        self.count += 1
        if step % self.every == 0:
            avg = float(self.total) / self.count
            self.scheduler.step(avg)
            lr = self.optimizer.param_groups[0]["lr"]
            print(f"[scheduler] step {step}: avg loss={avg:.4f}, lr={lr:.2e}")
            self.total, self.count = 0.0, 0

    def state_dict(self) -> dict:
        return {"scheduler": self.scheduler.state_dict(), "total": float(self.total), "count": self.count}

    def load_state_dict(self, state: dict):
        self.scheduler.load_state_dict(state["scheduler"])
        self.total, self.count = state["total"], state["count"]


def default_workers() -> int:
    # Reading PNG files from disk needs 4-6 workers; generation on the fly needs more (up to 12).
    n = os.cpu_count() or 2
    return max(1, min(8, n - 2))


def loader_kwargs(args, device) -> dict:
    # persistent_workers: workers live during the whole training (restarting them costs seconds on Windows).
    # prefetch_factor: every worker prepares several batches ahead while the GPU is busy.
    kw = dict(num_workers=args.num_workers, pin_memory=device.type == "cuda")
    if args.num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4, timeout=600)
    return kw


def make_val_batches(items, batch_size: int) -> list:
    """Validation batches are prepared once and kept in memory (there are few of them).
    items: anything indexable that returns (uint8 image, text)."""
    items = sorted((items[i] for i in range(len(items))), key=lambda s: s[0].shape[-1])
    return [collate_batch(items[i:i + batch_size]) for i in range(0, len(items), batch_size)]


def make_synth_val_batches(n: int, batch_size: int, seed: int) -> list:
    """A fixed synthetic validation set for the on-the-fly mode. The global random state is restored
    afterwards, so the training stream does not depend on the validation size."""
    state = random.getstate()
    random.seed(seed + 777)
    try:
        words = load_words()
        items = []
        for _ in range(n):
            img, text = make_sample(words)
            items.append((image_to_uint8(img), text))
    finally:
        random.setstate(state)
    return make_val_batches(items, batch_size)


def apply_real_weights(dataset: LineFolderDataset, indices: list[int], path: str) -> list[int]:
    """Hard example mining: a line with weight k (column 'weight' of `path`, see confusions.py) is put k times into
    the list of real training indices, so it is drawn k times as often. Lines missing from the file keep weight 1.
    The share of real lines in the batches does not change (--real-share is computed from the repeated list)."""
    weights = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            weights[row["filename"]] = max(1, int(round(float(row["weight"]))))
    out = []
    for i in indices:                          # indices may already repeat lines (--diacritic-boost)
        out += [i] * weights.get(dataset.samples[i][0], 1)
    unique = set(indices)
    known = sum(dataset.samples[i][0] in weights for i in unique)
    print(f"Real line weights from {path}: {known}/{len(unique)} training lines found, "
          f"{sum(1 for i in unique if weights.get(dataset.samples[i][0], 1) > 1)} of them drawn more often; "
          f"{len(out)} draws instead of {len(indices)}")
    if known < len(unique) // 2:
        print("WARNING: most training lines are not in the weights file. Was it made from an older labels.csv "
              "(renumbered files)? Make it again with confusions.py.")
    return out


def load_real(args):
    """Real lines: (train dataset with augmentation, evaluation dataset without it, train indices, validation indices).
    Both datasets read the same labels.csv, so the same indices point to the same lines.
    Returns (None, None, [], []) if --real-data is not given."""
    if not args.real_data:
        return None, None, [], []
    real_eval = LineFolderDataset(args.real_data, as_uint8=True)
    real_train = LineFolderDataset(args.real_data, as_uint8=True, augment=not args.no_real_augment,
                                   augment_strength=args.augment_strength)
    r_train, r_val = split_real(real_eval, args.real_val_fraction)
    if args.real_val_fraction > 0 and not r_val:
        print(f"WARNING: the real data set is too small for a validation part "
              f"({len(real_eval)} lines); all of it is used for training")
    print(f"Real data: {len(real_eval)} lines from {args.real_data}: {len(r_train)} for training "
          f"({'augmented' if not args.no_real_augment else 'NOT augmented'}), "
          f"{len(r_val)} held out for validation (fraction {args.real_val_fraction})")
    if r_train and args.diacritic_boost > 0:
        n_lines = len(r_train)
        r_train = diacritic_oversample(real_eval, r_train, args.diacritic_boost, args.seed)
        print(f"Diacritic oversampling (--diacritic-boost {args.diacritic_boost}): {n_lines} training lines -> "
              f"{len(r_train)} draws (lines with ā č ē ģ ī ķ ļ ņ š ū ž are shown more often)")
    if r_train and args.real_weights:          # look-alike letters; combines with --diacritic-boost (weights multiply)
        r_train = apply_real_weights(real_eval, r_train, args.real_weights)
    return real_train, real_eval, r_train, r_val


def build_folder_loader(args, device):
    """"Ready-made set" mode: train in circles on the images of --synth-data (+ --real-data)."""
    synth = open_line_dataset(args.synth_data, as_uint8=True)
    t0 = time.perf_counter()
    synth_w = synth.widths()
    print(f"Synthetic set: {len(synth)} lines from {args.synth_data} (widths read in {time.perf_counter() - t0:.1f}s)")

    # Validation examples: a separate --val-data folder or --val-size examples held out from the set.
    # The network does NOT learn from them - they show whether it learns to read or just memorises the images.
    order = list(range(len(synth)))
    random.Random(12345).shuffle(order)
    if args.val_data:
        synth_val = open_line_dataset(args.val_data, as_uint8=True)
        train_idx = order
    else:
        n_val = min(args.val_size, len(synth) // 10)
        synth_val = Subset(synth, order[:n_val])
        train_idx = order[n_val:]
    train_idx.sort()

    parts, widths = [Subset(synth, train_idx)], [synth_w[i] for i in train_idx]
    val_sets = {"synth": make_val_batches(synth_val, args.batch_size)}
    n_synth_val = len(synth_val)

    real_train, real_eval, r_train, r_val = load_real(args)
    if real_train is not None:
        if r_train and args.real_share > 0:
            # Repeat the real lines so that they make about --real-share of the training data.
            n_synth = len(train_idx)
            repeat = max(1, round(args.real_share / (1 - args.real_share) * n_synth / len(r_train)))
            real_w = real_train.widths()
            for _ in range(repeat):
                parts.append(Subset(real_train, r_train))
                widths += [real_w[i] for i in r_train]
            actual = repeat * len(r_train) / (n_synth + repeat * len(r_train))
            print(f"Real lines are repeated {repeat}x: they make {actual:.0%} of the training data "
                  f"(wanted {args.real_share:.0%})")
        if r_val:
            val_sets["real"] = make_val_batches(Subset(real_eval, r_val), args.batch_size)
    train_set = parts[0] if len(parts) == 1 else ConcatDataset(parts)
    print(f"Training on {len(train_set)} lines; validation: {n_synth_val} synthetic"
          + (f" + {len(r_val)} real lines" if r_val else " lines"))

    sampler = BucketBatchSampler(widths, args.batch_size, seed=args.seed)
    loader = DataLoader(train_set, batch_sampler=sampler, collate_fn=collate_batch, **loader_kwargs(args, device))
    return loader, val_sets, len(train_set)


def build_stream_loader(args, device):
    """"Endless generation" mode: synthetic lines are drawn on the fly, every line is new."""
    real_train, real_eval, r_train, r_val = load_real(args)
    share = args.real_share if r_train else 0.0
    if share:
        print(f"Share of real lines in the batches = {share:.0%}")
    stream = SyntheticBucketStream(args.batch_size, real=real_train, real_fraction=share, real_indices=r_train)

    val_sets = {"synth": make_synth_val_batches(args.val_size, args.batch_size, args.seed)}
    if r_val:
        val_sets["real"] = make_val_batches(Subset(real_eval, r_val), args.batch_size)
    # batch_size=None: the batches are already assembled in the workers.
    return DataLoader(stream, batch_size=None, **loader_kwargs(args, device)), val_sets, None


@torch.no_grad()
def validate(model, batches, device, use_amp, ctc_loss):
    """Average loss, CER and WER (greedy decoding) on validation batches."""
    model.eval()
    total_loss, n = 0.0, 0
    refs, hyps = [], []
    for images, targets, target_lengths, widths, texts in batches:
        images = images.to(device).float().div_(255.0)
        if device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            log_probs = model(images)
        input_lengths = model.output_lengths(widths)
        loss = ctc_loss(log_probs, targets.to(device), input_lengths, target_lengths)
        total_loss += loss.item() * len(texts)
        n += len(texts)
        best = log_probs.argmax(dim=2).t().cpu()          # [B, T]
        for row, length, text in zip(best, input_lengths.tolist(), texts):
            hyps.append(decode_greedy(row[:length].tolist()))
            refs.append(text)
    model.train()
    return total_loss / max(n, 1), cer(refs, hyps), wer(refs, hyps)


def resolve_x_stride(args):
    """Returns (x_stride, source state or None, full training state or None).
    --continue-from restores everything from a last.pt file; --resume loads only the weights of a checkpoint.
    The architecture must be the one the checkpoint was trained with: x_stride is taken from the checkpoint,
    and a different explicit --x-stride is an error."""
    if args.continue_from and args.resume:
        raise SystemExit("Use either --continue-from (full state) or --resume (weights only), not both.")
    full, state, ckpt_stride, source = None, None, None, None
    if args.continue_from:
        full = torch.load(args.continue_from, map_location="cpu")
        state, ckpt_stride, source = full["model"], full["x_stride"], args.continue_from
    elif args.resume:
        state, ckpt_stride = load_checkpoint(args.resume)
        source = args.resume
    if state is not None:
        meta = full.get("meta") if full else load_checkpoint_meta(source)
        check_num_classes(state, NUM_CLASSES, source, meta, alphabet_hash())
        warn_if_preprocess_differs(meta, source)
    if args.x_stride is None:
        return (ckpt_stride or 2), state, full
    if ckpt_stride is not None and args.x_stride != ckpt_stride:
        raise SystemExit(f"--x-stride {args.x_stride} does not match the checkpoint ({ckpt_stride}). "
                         "Omit --x-stride to continue with the checkpoint's value.")
    return args.x_stride, state, full


def make_meta() -> dict:
    """Small facts stored in every checkpoint: what alphabet and what input preprocessing it was trained with."""
    return {"alphabet_hash": alphabet_hash(), "num_classes": NUM_CLASSES, "preprocess": PREPROCESS_MODE}


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=os.path.dirname(os.path.abspath(__file__)))
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def write_run_config(args, x_stride, device, continued_from_step: int | None):
    """run_config.json: everything needed to understand (and repeat) a run. For --continue-from the new settings
    are appended to the existing file instead of replacing it."""
    path = os.path.join(args.checkpoint_dir, "run_config.json")
    info = {
        "args": vars(args), "x_stride": x_stride, "device": str(device),
        "torch": torch.__version__, "git_commit": git_commit(), "meta": make_meta(),
        "preprocess_params": {"mode": PREPROCESS_MODE, "bg_size": BW_BG_SIZE, "min_t": BW_MIN_T, "max_t": BW_MAX_T,
                              "blank_ink": BW_BLANK_INK},
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if continued_from_step is not None and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
        config.setdefault("continued", []).append({"from_step": continued_from_step, **info})
    else:
        config = info
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=1, default=str)


class CsvLog:
    """A tiny CSV writer that flushes after every row (so the file is readable while training runs)."""

    def __init__(self, path: str, header: list[str], append: bool):
        new = not (append and os.path.exists(path))
        self.f = open(path, "a" if append else "w", encoding="utf-8", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(header)
            self.f.flush()

    def row(self, *values):
        self.w.writerow(values)
        self.f.flush()

    def close(self):
        self.f.close()


def train(args):
    """The main training function. args are the settings passed by the user."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Calculating on cuda: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True          # pick the fastest convolutions for every width
        torch.backends.cuda.matmul.allow_tf32 = True   # TF32 on Ampere (for the parts outside autocast)
        torch.backends.cudnn.allow_tf32 = True
    else:
        print("!" * 70)
        print("WARNING: CUDA is not available, training runs on the CPU - dozens of times slower.")
        print("Check: python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"")
        print("If the version has no '+cu...', torch without CUDA is installed - reinstall it from pytorch.org.")
        print("!" * 70)
        torch.set_num_threads(os.cpu_count())
    use_amp = device.type == "cuda" and not args.no_amp

    # --- model (first: the checkpoint decides x_stride) ---
    x_stride, state, full_state = resolve_x_stride(args)
    model = CRNN(num_classes=NUM_CLASSES, x_stride=x_stride)
    if state is not None:
        model.load_state_dict(state)
        print(f"Loaded {'full training state' if full_state else 'weights'}: "
              f"{args.continue_from or args.resume} (x_stride={x_stride})")

    # --- data ---
    if args.synth_data:
        loader, val_sets, epoch_size = build_folder_loader(args, device)
    else:
        loader, val_sets, epoch_size = build_stream_loader(args, device)
    select = "real" if "real" in val_sets else "synth"   # the checkpoint is chosen by this validation set
    print(f"Data workers: {args.num_workers}; best checkpoint is chosen by the '{select}' validation set; "
          f"input preprocessing: {PREPROCESS_MODE}")

    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)   # faster for fp16 convolutions

    # Optimizer - the "adjuster". fused=True - the whole Adam step in one CUDA kernel.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    plateau = PlateauScheduler(optimizer)
    ctc_loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    # GradScaler: in fp16 small gradients can "vanish"; the scaler multiplies the loss before backward and divides
    # the gradients back. If gradients become inf/nan, the step is skipped automatically.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"Mixed precision (fp16): {'on' if use_amp else 'off'}, x_stride={x_stride}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    step = 0
    best_key, no_improve = None, 0   # best validation result (CER, loss) and how many checks without improvement
    if full_state is not None:        # continue an interrupted run exactly where it stopped
        optimizer.load_state_dict(full_state["optimizer"])
        plateau.load_state_dict(full_state["plateau"])
        scaler.load_state_dict(full_state["scaler"])
        step, best_key, no_improve = full_state["step"], full_state["best_key"], full_state["no_improve"]
        print(f"Continuing from step {step} (best so far: {best_key}); lr={optimizer.param_groups[0]['lr']:.2e}")
        if step >= args.steps:
            raise SystemExit(f"--steps {args.steps} is not greater than the step reached ({step}); raise --steps.")
    write_run_config(args, x_stride, device, step if full_state is not None else None)
    train_log = CsvLog(os.path.join(args.checkpoint_dir, "train_log.csv"),
                       ["step", "loss", "lr", "ms_per_step", "data_wait_pct", "time"], append=full_state is not None)
    val_log = CsvLog(os.path.join(args.checkpoint_dir, "validation_log.csv"),
                     ["step", "set", "loss", "cer", "wer", "time"], append=full_state is not None)
    model.train()
    batches = iter(loader)
    t_last, data_time = time.perf_counter(), 0.0
    bad_total = 0
    vram_total = torch.cuda.get_device_properties(0).total_memory / 2**30 if device.type == "cuda" else 0
    while step < args.steps:
        t0 = time.perf_counter()
        images, targets, target_lengths, widths, texts = next(batches)
        data_time += time.perf_counter() - t0

        # uint8 -> float [0..1] on the GPU (4x fewer bytes travel over the bus).
        images = images.to(device, non_blocking=True).float().div_(255.0)
        if device.type == "cuda":
            images = images.contiguous(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            log_probs = model(images)  # [T, B, C] float32 (see model.forward)
        T = log_probs.size(0)

        # The images were padded; for every example this is its real number of steps after the CNN.
        input_lengths = model.output_lengths(widths)
        if input_lengths.max().item() > T:
            raise RuntimeError(f"input_lengths bigger than T: max={input_lengths.max().item()}, T={T}")
        bad = (input_lengths < target_lengths).sum().item()   # computed on the CPU, the GPU is not awaited
        if bad:
            bad_total += bad
            print(f"WARNING: {bad}/{len(texts)} examples have T < text length (their loss is zeroed)")

        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)                       # restore the real gradients before clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        plateau.update(step, loss)
        if step % args.log_every == 0:
            now = time.perf_counter()
            dt = now - t_last
            epoch_info = f"epoch {step * args.batch_size / epoch_size:.1f}  " if epoch_size else ""
            # VRAM: how much video memory is used now / at the peak. If the peak is close to the card's size,
            # Windows may quietly put data into ordinary RAM ("shared GPU memory") and a step becomes 10-20x slower.
            mem_info = (f"  VRAM {torch.cuda.memory_reserved() / 2**30:.1f}/{vram_total:.0f} GB "
                        f"(peak {torch.cuda.max_memory_reserved() / 2**30:.1f})") if device.type == "cuda" else ""
            print(f"{step}/{args.steps}  {epoch_info}loss={loss.item():.4f}  "
                  f"{dt / args.log_every * 1000:.0f} ms/step  "
                  f"(data wait {data_time / dt * 100:.0f}%)  "
                  f"ETA {(args.steps - step) * dt / args.log_every / 60:.0f} min{mem_info}")
            train_log.row(step, f"{loss.item():.5f}", f"{optimizer.param_groups[0]['lr']:.3e}",
                          f"{dt / args.log_every * 1000:.0f}", f"{data_time / dt * 100:.0f}", time.strftime("%H:%M:%S"))
            t_last, data_time = now, 0.0
        if step % args.checkpoint_every == 0 or step == args.steps:
            ckpt_path = os.path.join(args.checkpoint_dir, f"crnn_step{step}.pt")
            save_checkpoint(model, ckpt_path, step, make_meta())
            print(f"saved checkpoint -> {ckpt_path}")
            results = {}
            for name, val_batches in val_sets.items():
                results[name] = validate(model, val_batches, device, use_amp, ctc_loss)
                v_loss, v_cer, v_wer = results[name]
                print(f"[validation:{name}] step {step}: loss={v_loss:.4f}  CER={v_cer:.3f}  WER={v_wer:.3f}")
                val_log.row(step, name, f"{v_loss:.5f}", f"{v_cer:.5f}", f"{v_wer:.5f}", time.strftime("%H:%M:%S"))
            v_loss, v_cer, _ = results[select]
            # The best checkpoint by validation (CER first, loss on a tie) -> crnn_best.pt
            if best_key is None or (v_cer, v_loss) < best_key:
                best_key, no_improve = (v_cer, v_loss), 0
                best_path = os.path.join(args.checkpoint_dir, "crnn_best.pt")
                save_checkpoint(model, best_path, step, make_meta())
                print(f"[validation] new best -> {best_path}")
            else:
                no_improve += 1
                print(f"[validation] no improvement for {no_improve} check(s) "
                      f"(best CER={best_key[0]:.3f}, loss={best_key[1]:.4f})")
                if args.early_stop and no_improve >= args.early_stop:
                    print(f"Early stop: validation did not improve {no_improve} times in a row. "
                          f"Best weights: {os.path.join(args.checkpoint_dir, 'crnn_best.pt')}")
                    break
            # The full state is saved AFTER the best-result bookkeeping, so --continue-from restores it correctly.
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "plateau": plateau.state_dict(), "scaler": scaler.state_dict(), "step": step,
                        "best_key": best_key, "no_improve": no_improve, "x_stride": x_stride,
                        "meta": make_meta()}, os.path.join(args.checkpoint_dir, "last.pt"))
            t_last = time.perf_counter()     # the validation time is not counted in ms/step

    train_log.close()
    val_log.close()
    print("Complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)         # learning steps
    parser.add_argument("--batch-size", type=int, default=64)      # examples in one step
    parser.add_argument("--lr", type=float, default=1e-3)          # the speed of learning (1e-3 = 0.001)
    parser.add_argument("--synth-data", type=str, default=None,
                        help="folder with a ready-made synthetic set (labels.csv + images/), see "
                             "make_synth_dataset.py. If omitted, synthetic lines are generated on the fly")
    parser.add_argument("--val-data", type=str, default=None,
                        help="a separate synthetic validation folder (optional)")
    parser.add_argument("--val-size", type=int, default=500,
                        help="number of synthetic validation examples (held out from --synth-data when --val-data "
                             "is not given; generated with a fixed seed in the on-the-fly mode)")
    parser.add_argument("--real-data", type=str, default=None,
                        help="folder with real lines (labels.csv + images/), e.g. data/real_dataset")
    parser.add_argument("--real-val-fraction", type=float, default=DEFAULT_REAL_VAL_FRACTION,
                        help="share of real lines held out for validation and never trained on (0 = use all of "
                             "them for training, then the real CER is not measured). Same default in evaluate.py")
    parser.add_argument("--real-share", type=float, default=0.3,
                        help="wanted share (0..0.95) of real lines in the training data; the real training lines are "
                             "repeated (folder mode) or drawn with this probability (on-the-fly mode). 0 = real "
                             "lines are used only for validation")
    parser.add_argument("--diacritic-boost", type=float, default=0.0,
                        help="show real training lines rich in Latvian diacritics (ā č ē ģ ī ķ ļ ņ š ū ž) more often: "
                             "weight 1 + boost * (diacritic share / average share), capped at 1 + 3*boost. "
                             "0 = off; 1.0 is a reasonable start. Validation lines are never affected")
    parser.add_argument("--no-real-augment", action="store_true",
                        help="do not augment the real training lines (see augment.py)")
    parser.add_argument("--real-weights", type=str, default=None,
                        help="CSV filename,weight (made by confusions.py --weights-out): real training lines with "
                             "weight k are drawn k times as often (lines with look-alike letter errors)")
    parser.add_argument("--augment-strength", type=float, default=1.0,
                        help="multiplies the probability of every augmentation of the real lines (0.5 = gentler)")
    parser.add_argument("--num-workers", type=int, default=default_workers())  # parallel data helpers
    parser.add_argument("--x-stride", type=int, default=None, choices=[2, 4],
                        help="width squeeze in the CNN: 4 is ~2x faster (see model.py). Default: 2 for a new model, "
                             "the checkpoint's value with --resume")
    parser.add_argument("--no-amp", action="store_true", help="turn mixed precision (fp16) off")
    parser.add_argument("--log-every", type=int, default=500)       # how often to print the loss
    parser.add_argument("--checkpoint-every", type=int, default=1000)  # how often to save the weights
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")  # where to save
    parser.add_argument("--resume", type=str, default=None,
                        help="load only the WEIGHTS of this checkpoint and start a new training (fine-tuning: new "
                             "optimizer, step 0)")
    parser.add_argument("--continue-from", type=str, default=None,
                        help="a last.pt file: continue an interrupted run exactly where it stopped (weights, "
                             "optimizer, lr schedule, step counter, best result). --steps is the TOTAL step count")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--early-stop", type=int, default=0,
                        help="stop if validation did not improve N checks in a row (0 = off)")
    args = parser.parse_args()
    if not 0 <= args.real_share <= 0.95:
        parser.error("--real-share must be between 0 and 0.95")

    # Fix the "randomness" so that a run can be repeated with the same result.
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train(args)
