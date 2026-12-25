"""Render README loops from the checked-in figures. Requires librsvg and ffmpeg."""
import ctypes as c
import math
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).parent / "assets"
ET.register_namespace("", "http://www.w3.org/2000/svg")
LIB = c.CDLL("librsvg-2.so.2")
PTR = c.c_void_p


def bind(name, result, *args):
    func = getattr(LIB, name)
    func.restype, func.argtypes = result, args
    return func


load = bind("rsvg_handle_new_from_data", PTR, c.c_char_p, c.c_size_t, PTR)
pixbuf = bind("rsvg_handle_get_pixbuf", PTR, PTR)
pixels = bind("gdk_pixbuf_get_pixels", PTR, PTR)
release = bind("g_object_unref", None, PTR)


def raster(root, width, height):
    svg = ET.tostring(root)
    handle = load(svg, len(svg), None)
    if not handle:
        raise ValueError("Invalid SVG")
    buf = pixbuf(handle)
    if not buf:
        release(handle)
        raise ValueError("SVG rasterization failed")
    try:
        return c.string_at(pixels(buf), width * height * 4)
    finally:
        release(buf)
        release(handle)


def smooth(t):
    x = min(1, max(0, t))
    return x*x*(3-2*x)


def frame(source, t):
    root = ET.fromstring(source)
    root.insert(0, ET.Element("rect", width="100%", height="100%", fill="#0d1117"))
    for node in root.findall(".//{*}style"):
        node.text = node.text.split("@media")[0]
    for node in root.iter():
        kind = node.get("class", "")
        if kind.startswith("bar"):
            lag = float(node.get("style").split(":")[1][:-1])
            width = float(node.get("width"))
            pct = smooth((t-lag)/1.1) * smooth((6-t)/.55)
            current = width * (.05 + .95*pct)
            if "reverse" in kind:
                node.set("x", str(float(node.get("x")) + width-current))
            node.set("width", str(current))
        elif kind == "cell":
            lag = float(node.get("style").split(":")[1][:-1])
            focus = math.sin(math.pi*max(0, min(1, (t-lag)/2)))**2
            node.set("stroke", "#a0ffeb")
            node.set("stroke-width", str(4*focus))
            node.set("fill-opacity", str(.72+.28*focus))
        elif kind == "step":
            lag = int(node.get("style").split(":")[1][:-1])
            focus = math.sin(math.pi*max(0, min(1, (t-lag)/2)))
            node.set("transform", f"translate(0 {-5*focus:.2f})")
            panel = node.find("{*}rect")
            panel.set("style", panel.get("style") + f";stroke-width:{1.6+3*focus};fill-opacity:{.64+.36*focus}")
            x, y = int(panel.get("x")), int(panel.get("y"))
            if lag < t < lag + 2:
                color = panel.get("style").split("stroke:")[1].split(";")[0]
                ET.SubElement(node, "rect", x=str(x+14), y=str(y+int(panel.get("height"))-11),
                              width=str((int(panel.get("width"))-28)*(t-lag)/2),
                              height="4", rx="2", fill=color)
        elif kind in ("route flow", "line signal"):
            node.set("stroke-dasharray", "10 14")
            node.set("stroke-dashoffset", str(-48*t))
        elif kind in ("check", "outcome", "verify"):
            start = {"check": 0, "outcome": 2, "verify": 4}[kind]
            lit = math.sin(math.pi*max(0, min(1, (t-start)/2)))
            if kind == "outcome":
                node.set("opacity", str(.74+.26*lit))
            else:
                node.set("stroke-width", str(1+3*lit))
                node.set("stroke", "#ffd17a" if kind == "check" else "#69e7c5")
    return root


def render(path):
    source = path.read_bytes()
    root = ET.fromstring(source)
    w, h = int(root.get("width")), int(root.get("height"))
    duration = {"training": 14, "pools": 8}.get(path.stem, 6)
    fps = 10
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-",
           "-filter_complex", "split[x][y];[x]palettegen[p];[y][p]paletteuse=dither=none:diff_mode=rectangle",
           "-loop", "0", str(path.with_suffix(".gif"))]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(fps*duration):
            # Start on a complete chart so static previews retain the results.
            t = (i/fps + (3 if path.stem in ("recovery", "timeouts", "bfcl") else 0)) % duration
            proc.stdin.write(raster(frame(source, t), w, h))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(path)
    print(path.name, fps*duration, "frames", flush=True)


if __name__ == "__main__":
    for directory in ("charts", "pipeline"):
        for asset in sorted((ROOT / directory).glob("*.svg")):
            render(asset)
