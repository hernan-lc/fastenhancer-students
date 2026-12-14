import sys
import shutil
from streaming import Stream as session
from pairs import work, out, v
from v3 import eval as ev


if __name__ == "__main__":
    ev.a = out
    ev.w = work
    for name in sys.argv[1:]:
        p = work / (name + ".onnx")
        size, tag = name.split("-", 1)
        if tag in ("v2", "v3", "pub"):
            shutil.copyfile(
                v / (size + ".onnx" if tag == "v3" else "work/" + p.name), p
            )
        ev.evaluate(name, session(p))
