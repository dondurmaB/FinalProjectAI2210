"""The look shared by the report figures and the slide figures: colours and axis lines.

Used by src/report_tables.py (small figures on white, for the PDF report) and src/presentation_figures.py
(large figures for the projector). With one definition, a model has the same colour everywhere, and a
change made here reaches both sets of figures.

The idea of the style: the data should stand out and everything else should step back. So the axis frame
is almost removed, the grid is light grey and lies behind the data, and the text is dark and neutral.
"""

# Neutral colours, from dark to light.
INK = "#0b0b0b"    # main text
MUTED = "#52514e"  # secondary text, axis lines and reference lines
GRID = "#e4e3df"   # grid lines

# One fixed colour per model, the same in every figure.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
MODEL_COLOURS = {"GRU": BLUE, "Transformer": ORANGE, "LightGBM": AQUA}


def style_axes(ax, grid="x", grid_width=0.8) -> None:
    """Give one matplotlib axes the shared look.

    grid        "x" draws vertical grid lines, at the ticks of the x-axis (right for our figures, where the
                score is on the x-axis); "y" draws horizontal ones; None draws no grid
    grid_width  thickness of the grid lines; the large slide figures use a slightly thicker line
    """
    for side in ("top", "right", "left"):  # "spines" are the four lines of the frame; keep only the bottom one
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)  # length 0: keep the labels, hide the small tick marks
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=grid_width)
    ax.set_axisbelow(True)  # draw the grid behind the data
