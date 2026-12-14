from run_model import checked, work, out

for n in ("tiny-pub", "base-pub", "small-cal-nodec"):
    f = n + ".pth"
    p = checked("work/" + f)
    if not (work / f).exists():
        (work / f).symlink_to(p)
    assert (work / f).resolve() == p
for n in (
    "tiny-v2",
    "tiny-v3",
    "tiny-rf50",
    "base-v2",
    "base-v3",
    "base-rf",
    "small-pub",
    "small-v3",
    "small-cal-enc",
):
    for ext in [".jsonl", ".summary.json"]:
        f = "metrics/" + n + ext
        (out / f).symlink_to(checked(f))
