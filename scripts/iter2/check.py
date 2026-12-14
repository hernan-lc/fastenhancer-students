"""Check that the new supervision is localized and leaves input pairing intact."""
import numpy as np
import torch

from scripts.iter2.train import Active, BATCH, FS, Mixed, OUT, ROOM, WINDOW, protect, write


def check():
    orig = Mixed()
    ds = Active(150)
    n = 0
    changed = 0
    for i in range(BATCH * 4):
        x, t, label = orig[i]
        ds.rt = 0.15
        u, s, vi, gate = ds[i]
        for a, b in zip((x, t, label), (u, s, vi)):
            np.testing.assert_array_equal(a, b)
        ds.rt = 0.28
        u, s, vi, gate2 = ds[i]
        for a, b in zip((x, label, gate), (u, vi, gate2)):
            np.testing.assert_array_equal(a, b)
        if i % BATCH in range(4, 7):
            n += int(gate.any())
            changed += int(not np.array_equal(s, t))
            if i % BATCH in (5, 6):
                assert not gate[-3:].any()
        else:
            assert not gate.any()
            np.testing.assert_array_equal(s, t)
    assert n == 12 and changed > 0
    x = torch.ones(BATCH, FS)
    gate = torch.zeros(BATCH, FS // WINDOW, dtype=torch.bool)
    gate[ROOM, :5] = True
    assert protect(x, x, gate) == 0
    y = (x * 0.5).requires_grad_()
    loss = protect(y, x, gate)
    loss.backward()
    assert torch.isfinite(y.grad).all()
    assert torch.equal(y.grad < 0, gate.repeat_interleave(WINDOW, dim=1))
    assert not torch.any(y.grad > 0)
    write(OUT / "check.json", dict(identical_input_and_teacher=4*BATCH,
                                   identical_original_rt150=4*BATCH, active_rooms=n,
                                   changed_targets_rt280=changed,
                                   gradient_only_on_active=True, loss_half=float(loss.detach())))


if __name__ == "__main__":
    check()
