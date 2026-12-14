"""Post-pass calibration with isolated room speech and hard negative classes."""
import json
import time

import numpy as np
import torch

from scripts.v10.train import aligned, batch, model, objective, room_example, root, work


def batches():
    pools = {}
    rng = np.random.default_rng(10104)
    for r in map(json.loads, (root/"train.jsonl").open()):
        key = r["case"]
        if key == "speech_noise" and r["index"] < 7680 and r["reverb"]:
            key = "room"
        pools.setdefault(key, []).append(r)
    for pool in pools.values():
        rng.shuffle(pool)
    for _ in range(192):
        for key, count in (("room", 4), ("clean_only", 2), ("noise_only", 4),
                           ("pause_mix", 3), ("speech_noise", 3)):
            for _ in range(count):
                row = pools[key].pop()
                start = int(rng.integers(47745))
                if key == "pause_mix":
                    a, b = row["pause"]
                    start = int(rng.integers(max(0, b-48000), min(47744, a)+1))
                yield dict(row, start=start)


if __name__ == "__main__":
    torch.manual_seed(10104)
    rows = list(batches())
    assert len(rows) == len({r["index"] for r in rows}) == 192*batch
    (root/"protect.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    net = model("medium", work/"medium-t85-992.pth").eval().cuda()
    for module in net.modules():
        if isinstance(module, torch.nn.RNNBase):
            module.train()
    opt = torch.optim.AdamW(net.parameters(), betas=(.9, .99))
    for step in range(1, 193):
        start = time.monotonic()
        block = rows[(step-1)*batch:step*batch]
        xs = [torch.from_numpy(np.stack(a)).cuda() for a in zip(*map(room_example, block))]
        opt.param_groups[0]["lr"] = 2e-7 * min(step/16, 1)
        opt.zero_grad(set_to_none=True)
        z = aligned(net, xs[0])
        loss, err = objective(z, *xs, .5, None)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(step=step, loss=loss.item(), nmse=err.mean().item(),
                              norm=norm.item(), seconds=time.monotonic()-start),
                         allow_nan=False), flush=True)
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    torch.save(net.state_dict(), work/"medium-protect-192.pth")
