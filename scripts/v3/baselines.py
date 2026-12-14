from common import init, model, torch, w

for size in ("tiny", "base", "small"):
    for tag in ["pub", "v2"] if size != "small" else ["pub"]:
        m = model(size, init(size, tag))
        torch.save({"model": m.state_dict()}, w / f"{size}-{tag}.pth")
