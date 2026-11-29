"""WCAG 2.1 Contrast Checker for DENTRACE v4 'Clinic' Light & 'Operatory' Dark Palettes.

Verifies >= 4.5:1 for normal/body text and >= 3.0:1 for large text, UI borders,
button states (normal, hover, focus, disabled), tint panels, signal notices, and
dark radiograph viewer colors.
"""

import sys


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    hex_str = hex_str.lstrip("#")
    return tuple(int(hex_str[i : i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def linearize(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_str: str) -> float:
    r, g, b = [v / 255.0 for v in hex_to_rgb(hex_str)]
    return 0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b)


def contrast_ratio(hex1: str, hex2: str) -> float:
    l1, l2 = luminance(hex1), luminance(hex2)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def main() -> None:
    # Light "clinic"
    L_BG = "#F4F7F7"
    L_SURF = "#FFFFFF"
    L_SURF2 = "#ECF2F2"
    L_INK = "#11222B"
    L_MUTED = "#4A5D66"
    L_RULE = "#D5DEDF"
    L_UI_BORDER = "#7E8E95"
    L_PRIMARY = "#0C5C63"
    L_PRIMARY_HOVER = "#08454A"
    L_PRIMARY_CONTRAST = "#FFFFFF"
    L_TINT = "#E3EEEE"
    L_SIGNAL = "#B3361F"

    # Dark "operatory"
    D_BG = "#0A1418"
    D_SURF = "#101C22"
    D_SURF2 = "#16252C"
    D_INK = "#E6EFEE"
    D_MUTED = "#9DB0B2"
    D_RULE = "#22343A"
    D_UI_BORDER = "#5A727A"
    D_PRIMARY = "#5CCBC6"
    D_PRIMARY_HOVER = "#7ED9D5"
    D_PRIMARY_CONTRAST = "#08262A"
    D_TINT = "#12262B"
    D_SIGNAL = "#FF8F70"

    # Radiograph clinical viewer (always dark)
    V_BG = "#0A1114"
    V_PANEL = "#101B20"
    V_INK = "#E6EFEE"
    V_MUTED = "#9DB0B2"

    checks = [
        # Light "clinic" theme
        ("Light: ink on bg", L_INK, L_BG, 4.5),
        ("Light: ink on surface", L_INK, L_SURF, 4.5),
        ("Light: ink on surface-2", L_INK, L_SURF2, 4.5),
        ("Light: ink on tint", L_INK, L_TINT, 4.5),
        ("Light: muted on bg", L_MUTED, L_BG, 4.5),
        ("Light: muted on surface", L_MUTED, L_SURF, 4.5),
        ("Light: muted on tint", L_MUTED, L_TINT, 4.5),
        ("Light: primary text on bg", L_PRIMARY, L_BG, 4.5),
        ("Light: primary text on surface", L_PRIMARY, L_SURF, 4.5),
        ("Light: primary text on tint", L_PRIMARY, L_TINT, 4.5),
        ("Light: signal on bg", L_SIGNAL, L_BG, 4.5),
        ("Light: signal on surface", L_SIGNAL, L_SURF, 4.5),
        ("Light: signal on tint", L_SIGNAL, L_TINT, 4.5),
        ("Light btn primary (contrast on primary)", L_PRIMARY_CONTRAST, L_PRIMARY, 4.5),
        ("Light btn primary hover (contrast on hover)", L_PRIMARY_CONTRAST, L_PRIMARY_HOVER, 4.5),
        ("Light btn primary focus ring on bg", L_PRIMARY, L_BG, 3.0),
        ("Light btn secondary (ink on surface)", L_INK, L_SURF, 4.5),
        ("Light btn secondary hover (ink on tint)", L_INK, L_TINT, 4.5),
        ("Light btn disabled (muted on surface-2)", L_MUTED, L_SURF2, 4.5),
        ("Light UI border on bg (controls/inputs)", L_UI_BORDER, L_BG, 3.0),
        ("Light UI border on surface (controls/inputs)", L_UI_BORDER, L_SURF, 3.0),

        # Dark "operatory" theme
        ("Dark: ink on bg", D_INK, D_BG, 4.5),
        ("Dark: ink on surface", D_INK, D_SURF, 4.5),
        ("Dark: ink on surface-2", D_INK, D_SURF2, 4.5),
        ("Dark: ink on tint", D_INK, D_TINT, 4.5),
        ("Dark: muted on bg", D_MUTED, D_BG, 4.5),
        ("Dark: muted on surface", D_MUTED, D_SURF, 4.5),
        ("Dark: muted on tint", D_MUTED, D_TINT, 4.5),
        ("Dark: primary text on bg", D_PRIMARY, D_BG, 4.5),
        ("Dark: primary text on surface", D_PRIMARY, D_SURF, 4.5),
        ("Dark: primary text on tint", D_PRIMARY, D_TINT, 4.5),
        ("Dark: signal on bg", D_SIGNAL, D_BG, 4.5),
        ("Dark: signal on surface", D_SIGNAL, D_SURF, 4.5),
        ("Dark: signal on tint", D_SIGNAL, D_TINT, 4.5),
        ("Dark btn primary (contrast on primary)", D_PRIMARY_CONTRAST, D_PRIMARY, 4.5),
        ("Dark btn primary hover (contrast on hover)", D_PRIMARY_CONTRAST, D_PRIMARY_HOVER, 4.5),
        ("Dark btn primary focus ring on bg", D_PRIMARY, D_BG, 3.0),
        ("Dark btn secondary (ink on surface)", D_INK, D_SURF, 4.5),
        ("Dark btn secondary hover (ink on tint)", D_INK, D_TINT, 4.5),
        ("Dark btn disabled (muted on surface-2)", D_MUTED, D_SURF2, 4.5),
        ("Dark UI border on bg (controls/inputs)", D_UI_BORDER, D_BG, 3.0),
        ("Dark UI border on surface (controls/inputs)", D_UI_BORDER, D_SURF, 3.0),

        # Viewer & Okabe-Ito
        ("Viewer: ink on viewer bg", V_INK, V_BG, 4.5),
        ("Viewer: muted on viewer panel", V_MUTED, V_PANEL, 4.5),
        ("Viewer: deep caries (#D55E00) on viewer", "#D55E00", V_BG, 4.5),
        ("Viewer: caries (#E69F00) on viewer", "#E69F00", V_BG, 4.5),
        ("Viewer: periapical (#56B4E9) on viewer", "#56B4E9", V_BG, 4.5),
        ("Viewer: impacted (#CC79A7) on viewer", "#CC79A7", V_BG, 4.5),
    ]

    print("=" * 78)
    print("DENTRACE v4 'CLINIC' LIGHT & 'OPERATORY' DARK WCAG 2.1 CONTRAST AUDIT")
    print("=" * 78)
    print(f"Note: Decorative structural rules --rule are {L_RULE} (light) / {D_RULE} (dark).")
    all_ok = True
    for label, fg, bg, req in checks:
        ratio = contrast_ratio(fg, bg)
        ok = ratio >= req
        if not ok:
            all_ok = False
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {label:<46} {fg} / {bg} -> {ratio:5.2f}:1 (req >= {req:.1f}:1)")

    print("=" * 78)
    if not all_ok:
        print("FAILED: One or more v4 pairs violate WCAG 2.1 contrast.")
        sys.exit(1)
    print(f"PASSED: All {len(checks)} pairs meet WCAG 2.1 AA thresholds.")


if __name__ == "__main__":
    main()
