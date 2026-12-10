"""Four hand-made plays (yards, LOS at y=0) to test the names and the drawing
before real tracked data exists. The expected name is what a coach would call it."""

DEFENSE = [(-3.5, 1), (-1.2, 1), (1.2, 1), (3.5, 1),      # D-line
           (-4, 5), (0, 5), (4, 5),                       # linebackers
           (-17, 6), (17, 6), (-8, 12), (8, 12)]          # corners, safeties


def P(x, y, *path):
    """A player at (x, y); path points after the start are optional."""
    return {"x": x, "y": y, "path": [(x, y), *path] if path else None}


def pass_pro():
    return [P(x, -1, (x, -2)) for x in (-3.2, -1.6, 0, 1.6, 3.2)]


SMASH = {
    "expect": "Gun Trips Right · Smash",
    "offense": pass_pro() + [
        P(0, -5),                                   # QB
        P(-1.5, -5, (-4, -3), (-10, -1.5)),         # RB flat
        P(-18, -1, (-18, 13)),                      # X go
        P(18, -1, (18, 5), (17.3, 4.2)),            # Z hitch
        P(13, -1.5, (13, 5.5), (18, 10.5)),         # H corner
        P(8, -1.5, (8, 13)),                        # Y seam
    ],
    "defense": DEFENSE,
}

MESH = {
    "expect": "Gun Doubles · Mesh",
    "offense": pass_pro() + [
        P(0, -5),
        P(1.5, -5, (5, -4.5), (9, -2)),             # RB swing
        P(-18, -1, (-18, 13)),                      # X go
        P(18, -1, (18, 13)),                        # Z go
        P(-9, -1.5, (-7, 1.5), (8, 2.5)),           # H drag
        P(9, -1.5, (7.5, 1.2), (-8, 2)),            # Y drag
    ],
    "defense": DEFENSE,
}

TEXAS = {
    "expect": "Pistol Doubles · Texas / Dagger",
    "offense": pass_pro() + [
        P(0, -4),                                   # QB
        P(0, -7, (3.5, -5), (1.5, 3)),              # RB angle
        P(-18, -1, (-18, 11), (-17.2, 10)),         # X curl
        P(-10, -1.5, (-10, 13)),                    # H seam
        P(18, -1, (18, 11), (8, 11)),               # Z dig
        P(4.8, -1, (5.5, 14)),                        # Y (tight end) seam
    ],
    "defense": DEFENSE,
}

POWER = {
    "expect": "I-Form Pro Right · Power Right",
    "offense": [
        P(-3.2, -1, (-3.4, 1)),                     # LT
        P(-1.6, -1, (-1.4, -3), (4, -3), (5.2, 0.8)),  # LG pulls
        P(0, -1, (-1, 1)),                          # C
        P(1.6, -1, (0.8, 1)),                       # RG down
        P(3.2, -1, (2.4, 1)),                         # RT down
        P(0, -2),                                   # QB under center
        P(0, -4.5, (6.2, -0.3)),                      # FB kick-out
        P(0, -7, (1, -5), (4, -1.5), (5, 0.5), (5.5, 6)),  # TB carry
        P(4.8, -1, (4, 1)),                         # Y (tight end) down
        P(-18, -1, (-18, 3)),                       # X block
        P(18, -1, (18, 3)),                         # Z block
    ],
    "defense": DEFENSE,
}

ALL = [SMASH, MESH, TEXAS, POWER]
