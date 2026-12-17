"""Common figure style for the research note: font sizes chosen so that text is ~target pt once the
figure is scaled to the text width of the note (textwidth inches). setup(W) returns the factor by which
explicit font sizes (written for a 10 pt reference) must be multiplied."""
import matplotlib as mpl
TEXTWIDTH = 6.7    # inches (A4, 2 cm margins)


def setup(width_in, target=9.0, frac=1.0):
    s = width_in/(TEXTWIDTH*frac)
    mpl.rcParams.update({'font.size': target*s, 'axes.titlesize': (target+0.5)*s, 'axes.labelsize': target*s,
                         'xtick.labelsize': (target-1)*s, 'ytick.labelsize': (target-1)*s,
                         'legend.fontsize': (target-1.5)*s, 'figure.titlesize': (target+1)*s,
                         'lines.linewidth': 1.2*s**0.5, 'lines.markersize': 4.5*s**0.5})
    return target*s/10.0
