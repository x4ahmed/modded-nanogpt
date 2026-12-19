"""The model has one full bank. Only the early dense GEMMs see a row prefix."""
EARLY = 2048
FULL = 2816
SWITCH = 595  # zero-based trainer step, printed update 596


def width(step):
    return EARLY if step < SWITCH else FULL


def prepare(model, step):
    """Run once per optimizer step, outside the compiled forward and after cache refresh."""
    h = width(step)
    model.active_mlp = h
    if h == EARLY:
        # The full warmup exercises both widths. An in-place backward only overwrites
        # active rows, so discard the wide warmup's inactive gradients before training.
        if step == 0 and hasattr(model, "mlp_bank_grad"):
            model.mlp_bank_grad[:, :, h:].zero_()
        # The row caches need only a view. Repack both column caches once per
        # update so _scaled_mm sees a compact column-major right operand.
        model.early_up_col = model._mlp_up_f8_col[:, :h].transpose(1, 2).contiguous().transpose(1, 2)
        model.early_down_col = model._mlp_down_f8[:, :h].transpose(1, 2).contiguous().transpose(1, 2)
