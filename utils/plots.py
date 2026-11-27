import matplotlib

matplotlib.use("Agg")  # zapis do plikow, bez otwierania okien

import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS_DIR

PLOTS_DIR = RESULTS_DIR / "plots"

# przebiegi dla wszystkich instancji
PLOT_INSTANCES = [
    "berlin52_n153_uncorr_06",
    "berlin52_n510_uncorr_07",
    "ch150_n149_uncorr-similar-weights_09",
    "ch150_n447_uncorr-similar-weights_06",
    "a280_n279_bounded-strongly-corr_08",
    "a280_n837_bounded-strongly-corr_04",
    "d493_n2460_uncorr-similar-weights_10",
]

# kolory serii (stala kolejnosc) i kolory tekstu/siatki
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "figure.figsize": (9, 5),
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "lines.linewidth": 1.5,
})


# odczyt CSV
def load_history(path):
    return pd.read_csv(path, sep=";")


def is_ea(df):
    return "nr_pokolenia" in df.columns


def save(fig, name):
    file_path = PLOTS_DIR / f"{name}.png"
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file_path)
    plt.close(fig)


# EA: srednia z uruchomien - best / avg / worst w kolejnych pokoleniach
def plot_ea_generations(path):
    df = load_history(path)
    mean = df.groupby("nr_pokolenia")[["najlepsza_ocena", "srednia_ocen", "najgorsza_ocena"]].mean()
    ffe = (mean.index + 1) * df["pop_size"].iloc[0]

    fig, ax = plt.subplots()
    ax.plot(ffe, mean["najlepsza_ocena"], color=COLORS[0], label="best")
    ax.plot(ffe, mean["najgorsza_ocena"], color=COLORS[1], label="worst")
    ax.plot(ffe, mean["srednia_ocen"], color=COLORS[2], label="avg")
    ax.set_xlabel("liczba ocen (FFE)")
    ax.set_ylabel("ocena G(x, y)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)  # nad wykresem, nie zaslania danych
    save(fig, path.stem)


# EA: wszystkie uruchomienia po kolei na jednej osi - best / avg / worst kazdego pokolenia, kolejne uruchomienia jedno za drugim
def plot_ea_runs(path):
    df = load_history(path).sort_values(["uruchomienie", "nr_pokolenia"]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    # kazde uruchomienie rysowane osobno, zeby linie nie laczyly konca jednego z poczatkiem nastepnego
    for run, run_df in df.groupby("uruchomienie"):
        first = run == 0
        ax.plot(run_df.index, run_df["najlepsza_ocena"], color=COLORS[0], label="best" if first else None)
        ax.plot(run_df.index, run_df["najgorsza_ocena"], color=COLORS[1], label="worst" if first else None)
        ax.plot(run_df.index, run_df["srednia_ocen"], color=COLORS[2], label="avg" if first else None)

    # granice miedzy uruchomieniami
    starts = df.index[df["nr_pokolenia"] == 0]
    for start in starts[1:]:
        ax.axvline(start - 0.5, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")

    ax.set_xlabel("kolejne pokolenia wszystkich uruchomień")
    ax.set_ylabel("ocena G(x, y)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)  # nad wykresem, nie zaslania danych
    save(fig, f"{path.stem}_uruchomienia")


# SA: najlepsza dotad ocena z uruchomien - najlepsze uruchomienie / srednia / najgorsze uruchomienie oraz temperatura
def plot_sa(path):
    df = load_history(path)
    stats = df.groupby("iteracja")["najlepsza_ocena"].agg(["max", "mean", "min"])
    temp = df.groupby("iteracja")["temperatura"].mean()
    ffe = stats.index + 2

    fig, (ax_value, ax_temp) = plt.subplots(2, 1, sharex=True, figsize=(9, 6),
                                            gridspec_kw={"height_ratios": [3, 1]})
    ax_value.plot(ffe, stats["max"], color=COLORS[0], label="najlepsze uruchomienie")
    ax_value.plot(ffe, stats["min"], color=COLORS[1], label="najgorsze uruchomienie")
    ax_value.plot(ffe, stats["mean"], color=COLORS[2], label="średnia z uruchomień")
    ax_value.set_ylabel("ocena G(x, y)")
    ax_value.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)  # nad wykresem, nie zaslania danych

    ax_temp.plot(ffe, temp.values, color=TEXT_SECONDARY)
    ax_temp.set_xlabel("liczba ocen (FFE)")
    ax_temp.set_ylabel("temperatura")

    save(fig, path.stem)


# EA, EA greedy i SA na wspolnej osi FFE: najlepsza dotad ocena, srednia z uruchomien
def plot_comparison(inst):
    fig, ax = plt.subplots()
    for marker, color, label in [("_random_tour", COLORS[0], "EA"), ("_greedy_tour", COLORS[2], "EA greedy"),
                                 ("_sa_", COLORS[1], "SA")]:
        paths = sorted(RESULTS_DIR.glob(f"{inst}{marker}*.csv"))
        if not paths:
            continue
        df = load_history(paths[0])
        if is_ea(df):
            df["najlepsza_dotad"] = df.groupby("uruchomienie")["najlepsza_ocena"].cummax()
            curve = df.groupby("nr_pokolenia")["najlepsza_dotad"].mean()
            ffe = (curve.index + 1) * df["pop_size"].iloc[0]
        else:
            curve = df.groupby("iteracja")["najlepsza_ocena"].mean()
            ffe = curve.index + 2
        ax.plot(ffe, curve.values, color=color, label=label)
    ax.set_xlabel("liczba ocen (FFE)")
    ax.set_ylabel("najlepsza dotąd ocena G(x, y)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, f"{inst}_porownanie_ffe")


def main():
    csv_paths = sorted(path for path in RESULTS_DIR.glob("*.csv")
                       if any(path.stem.startswith(f"{inst}_") for inst in PLOT_INSTANCES))
    if not csv_paths:
        print(f"Brak plikow CSV dla instancji z PLOT_INSTANCES w {RESULTS_DIR}")
        return

    # EA: dwa wykresy na plik, SA: jeden
    for path in csv_paths:
        if is_ea(load_history(path)):
            plot_ea_generations(path)
            plot_ea_runs(path)
        else:
            plot_sa(path)

    for inst in PLOT_INSTANCES:
        plot_comparison(inst)

    print(f"Wykresy zapisane w {PLOTS_DIR}")


if __name__ == "__main__":
    main()