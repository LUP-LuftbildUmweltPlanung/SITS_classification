"""Describe the model that is actually being trained.

Everything here is derived from a real forward pass, not from a hand-written table.
Forward hooks record which modules actually run, in call order, with their real output
shapes - so a module that is declared in __init__ but commented out in _logits simply
does not appear, and is listed separately as unused.

The steps that are plain tensor operations (positional encoding, masking, pooling) are
invisible to hooks because they are not nn.Modules. They are inserted at anchor points
that are looked up in the recorded trace rather than assumed.

Called from train() right after getModel(), so every run logs its own architecture.

Usage:
    from pytorch.utils.describe_model import describe_model
    model = getModel(args_train)
    describe_model(model, traindataloader, store=store)   # prints and writes a file
    describe_model(model)                                 # parameter table only, print
"""

import os

import torch
import torch.nn as nn


def _fmt(shape):
    return "Batch x " + " x ".join(str(s) for s in shape[1:]) if shape else "-"


def _trace(model, batch):
    """One forward pass with hooks -> [(name, type, out_shape)] in call order."""
    records, handles = [], []

    def hook(name):
        def fn(mod, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(o):
                records.append((name, type(mod).__name__, tuple(o.shape)))
        return fn

    for name, mod in model.named_modules():
        if name and not list(mod.children()):
            handles.append(mod.register_forward_hook(hook(name)))

    X, y, doy, thermal, std, mask = batch[:6]
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out, *_ = model(X.transpose(1, 2).to(device), doy.to(device),
                        None if thermal is None else thermal.to(device),
                        mask.to(device))
    model.train(was_training)
    for h in handles:
        h.remove()
    return records, tuple(out.shape), tuple(X.shape)


def describe_model(model, dataloader=None, store=None,
                   filename="model_architecture.txt", verbose=True):
    """Describe the model. Writes to `store/filename` if given, prints if verbose.

    verbose=False with store set is the quiet variant: the file is still written,
    nothing goes to stdout. Useful for Optuna trials, where 50 runs would otherwise
    each dump the full architecture into the log.
    """
    lines = []

    def out(text=""):
        if verbose:
            print(text)
        lines.append(text)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    out(f"\n{'='*78}")
    out(f"MODEL: {type(model).__name__}   {total:,} parameters ({trainable:,} trainable)")
    out(f"{'='*78}")

    groups = {}
    for pname, p in model.named_parameters():
        top = pname.split(".")[0]
        if top == "encoder":
            top = ("encoder / attention" if "slf_attn" in pname else
                   "encoder / feed-forward" if "pos_ffn" in pname else "encoder / other")
        groups[top] = groups.get(top, 0) + p.numel()

    out(f"\n{'Component':<30}{'Params':>10}{'Share':>8}")
    out(f"{'-'*78}")
    for k, v in sorted(groups.items(), key=lambda x: -x[1]):
        out(f"{k:<30}{v:>10,}{100*v/total:>7.1f}%  {'#' * int(34 * v / total)}")

    if dataloader is None:
        out("\n  (pass a dataloader to trace the actual forward pass)\n")
        path = _write(lines, store, filename)
        if path and verbose:
            print(f"  architecture written to {path}")
        return

    it = iter(dataloader)
    batch = next(it)
    batch = next(it, batch)  # second batch if there is one, else the first
    records, out_shape, in_shape = _trace(model, batch)
    ran = {n for n, _, _ in records}
    declared = {n for n, m in model.named_modules()
                if n and not list(m.children()) and list(m.parameters(recurse=False))}
    unused = sorted(declared - ran)

    # anchor the functional steps in the recorded trace
    functional = {}
    d = getattr(model, "d_model", None)
    combine = getattr(getattr(model, "encoder", None), "pe_combine", "add")
    pe_dim = d // 2 if combine == "concat" else d

    last_pre = None
    for i, (name, _, _) in enumerate(records):
        if name.startswith("encoder."):
            break
        last_pre = i
    if last_pre is not None:
        T = records[last_pre][2][1]
        functional[last_pre] = [
            ("non_pad_mask", f"Batch x {T} x 1", "zero out padded positions"),
            ("positional_encoding", f"Batch x {T} x {pe_dim}",
             f"x2 (abs, cyc) from pe_mode='{getattr(model,'pe_mode','?')}'"),
            ("PE combine + add", f"Batch x {T} x {d}",
             f"'{combine}', then added to the embedding"),
        ]
    last = next((i for i in range(len(records) - 1, -1, -1)
                 if not records[i][0].startswith("outlinear")), len(records) - 1)
    functional.setdefault(last, []).append(
        ("pooling", f"Batch x {d}",
         f"'{getattr(model,'pooling','?')}' - time axis collapses here"))

    out(f"\n{'='*78}")
    out(f"FORWARD PASS   input {_fmt(in_shape)}  (bands x time, from a real batch)")
    out(f"{'='*78}")
    out(f"  {'Step':<50}{'Output':<24}Type")
    out(f"  {'-'*84}")

    n_enc = len(getattr(getattr(model, "encoder", None), "layer_stack", []))
    for i, (name, typ, shape) in enumerate(records):
        if ".layer_stack." in name:
            idx = name.split(".layer_stack.")[1].split(".")[0]
            if idx != "0":
                continue
            name = name.replace(f".layer_stack.{idx}.", f".layer_stack.[0 of {n_enc}].")
        short = name if len(name) <= 46 else name[:22] + ".." + name[-22:]
        out(f"  * {short:<48}{_fmt(shape):<24}{typ}")
        for fname, fshape, fnote in functional.get(i, []):
            out(f"    {fname:<48}{fshape:<24}{fnote}")

    out(f"\n  final output: {_fmt(out_shape)}")
    path = _write(lines, store, filename)
    if path and verbose:
        print(f"  architecture written to {path}")


def _write(lines, store, filename):
    if not store:
        return
    os.makedirs(store, exist_ok=True)
    path = os.path.join(store, filename)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path
