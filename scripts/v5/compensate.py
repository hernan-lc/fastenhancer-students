"""Restore part of the last RF block to offset the loss of early SI-SDR."""

from search import screen, load, mix
from common import state
from run_model import work

if __name__ == "__main__":
    local = state(work / "base-local.pth")
    screen([("base-comp", mix(local, load("base-v2"), 0.2, "rf_block.2"))])
