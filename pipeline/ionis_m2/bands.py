"""The one table of band codes and names. Labels come from here and are never typed by hand: step 9's record once called code 109, 15 m, "10 m"."""

NAMES = {100: "2200 m", 101: "630 m", 102: "160 m", 103: "80 m", 104: "60 m", 105: "40 m", 106: "30 m", 107: "20 m", 108: "17 m", 109: "15 m", 110: "12 m", 111: "10 m"}


def name(code):
    return NAMES[int(code)]


def code(label):
    return {n: c for c, n in NAMES.items()}[label]
