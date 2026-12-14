from search import load, mix, screen


def projections():
    a, b = map(load, ["base-v2", "base-rf"])
    for name, region in [
        ("proj", ("rf_pre", "rf_post")),
        ("first", "rf_block.0"),
        ("last", "rf_block.2"),
    ]:
        yield "base-" + name, mix(b, a, 0.5, region)


if __name__ == "__main__":
    screen(projections())
