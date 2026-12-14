from search import load, mix, screen


def selective():
    s, p, z = map(load, ["small-cal-enc", "small-a4-partial50", "small-v3"])
    front = mix(s, z, 1, "encoder.2", True)
    yield "small-front-rf", mix(front, p, -0.125, "rf", True)
    yield "small-front-dec", mix(front, p, -0.5, "dec", True)
    yield "small-mid", mix(s, z, 0.5, "encoder.1", True)


if __name__ == "__main__":
    screen(selective())
