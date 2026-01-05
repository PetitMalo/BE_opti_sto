import matplotlib.pyplot as plt
import numpy as np


def generator(size: int, prob: float = 0.04):
    """Generates a NumPy array of given size with random integers."""

    A = np.random.choice(2, size=(size, size), p=[1 - prob, prob])
    np.fill_diagonal(A, 1)

    return A


def manual_select(A: np.ndarray, n_select: int = 8):

    norms = np.linalg.norm(A, axis=0, ord=1)
    print(norms)
    indices = np.argpartition(norms, -n_select)[-n_select:]

    selected_tests = A[:, indices]

    return selected_tests


def init_alea(A: np.ndarray, n_t: int):
    """
    Choisit aléatoirement n_t tests.

    Parameters
    ----------
    A : np.ndarray (n, p)
        Matrice d'affectation
    n_t : int
        Nombre de tests sélectionnés

    Returns
    -------
    X : np.ndarray (n,)
        Vecteur binaire indiquant les tests choisis
    X_1 : np.ndarray
        Indices des tests sélectionnés
    X_0 : np.ndarray
        Indices des tests non sélectionnés
    N : int
        Performance du jeu de tests
    """
    n, p = A.shape

    X = np.zeros(n, dtype=int)

    I = np.random.permutation(n)

    selected = I[n - n_t :]
    X[selected] = 1

    X_0 = I[: n - n_t]
    X_1 = selected

    N = np.sum(np.minimum(A @ X, 1))

    return X, X_1, X_0, N


def metropolis(
    n: int,
    n_t: int,
    A: np.ndarray,
    T: float,
    Xin: np.ndarray,
    Xin_1: np.ndarray,
    Xin_0: np.ndarray,
    Nin: int,
):
    X = Xin.copy()
    Xout_1 = Xin_1.copy()
    Xout_0 = Xin_0.copy()

    # Swap one element from current state
    i_1 = np.random.randint(n_t)
    i_0 = np.random.randint(n - n_t)
    X[Xin_1[i_1]] = 0
    X[Xin_0[i_0]] = 1

    N = np.sum(np.minimum(A @ X, 1))

    if N > Nin + T * np.log(np.random.rand()):
        Xout = X
        Xout_1[i_1] = Xin_0[i_0]
        Xout_0[i_0] = Xin_1[i_1]
        Nout = N
    else:
        Xout = Xin
        Nout = Nin

    return (Xout, Xout_1, Xout_0, Nout)


def centers_to_bins(centers: np.ndarray) -> np.ndarray:
    step = np.diff(centers).mean()
    bins = np.concatenate(
        [
            [centers[0] - step / 2],
            centers[:-1] + step / 2,
            [centers[-1] + step / 2],
        ]
    )
    return bins


def gibbs(
    n: int,
    p: float,
    n_t: int,
    A: np.ndarray,
    T: float,
    N_hist: np.ndarray,
    t_iter: int,
    n_part: int,
) -> np.ndarray:
    """
    Estimate the Gibbs distribution of the cost function using Metropolis dynamics.

    This function computes an empirical histogram of visited energy levels
    obtained by running multiple independent Metropolis chains at a fixed
    temperature. For each chain, an initial transient phase is discarded,
    and the subsequent trajectory is used to estimate visit frequencies
    of predefined energy classes.

    Parameters
    ----------
    n : int
        Problem size (number of tests).
    p : float
        Probability for a component to be covered by a test (used only for labeling).
    n_t : int
        Number of admissible tests in the configuration.
    A : np.ndarray
        Assignment matrix.
    T : float
        Temperature of the Metropolis dynamics.
    N_hist : np.ndarray
        1D array containing the histogram bin centers (energy levels).
    t_iter : int
        Length of each Markov chain (both transient and recorded phase).
    n_part : int
        Number of independent Markov chains (particles).

    Returns
    -------
    proba : np.ndarray
        Empirical probability distribution over the energy levels defined in N_hist.
    """
    n_classes = len(N_hist)
    proba = np.zeros(n_classes, dtype=float)
    norm = 1.0 / (n_part * t_iter)

    for _ in range(n_part):
        NN = np.zeros(t_iter, dtype=float)

        Xin, Xin_1, Xin_0, NN[0] = init_alea(A, n_t)

        # Transient phase
        for t in range(1, t_iter):
            Xin, Xin_1, Xin_0, NN[t] = metropolis(
                n, n_t, A, T, Xin, Xin_1, Xin_0, NN[t - 1]
            )

        # Restart trajectory recording
        NN[0] = NN[-1]

        for t in range(1, t_iter):
            Xin, Xin_1, Xin_0, NN[t] = metropolis(
                n, n_t, A, T, Xin, Xin_1, Xin_0, NN[t - 1]
            )

        bins = centers_to_bins(N_hist)
        hist, _ = np.histogram(NN, bins=bins)
        proba += norm * hist

    return proba


def main():
    n = 80
    n_t = 8
    T = 1.0
    A = generator(n, prob=0.04)

    for T in [100.0, 10.0, 1.0, 0.1, 0.01, 0.001, 0.0]:
        Xin, Xin_1, Xin_0, Nin = init_alea(A, 8)

        for i in range(50):
            Xin, Xin_1, Xin_0, Nin = metropolis(
                n=n,
                n_t=n_t,
                A=A,
                T=T,
                Xin=Xin,
                Xin_1=Xin_1,
                Xin_0=Xin_0,
                Nin=Nin,
            )

        print("Temperature:", T)
        print("Energy:", Nin)

    # Paramètres
    n = 80
    n_t = 8
    T = 1
    A = generator(n, prob=0.04)
    N_hist = np.arange(0, n + 1)
    n_part = 50

    # Stockage des distances
    delta_1_list = []
    delta_2_list = []
    t_list = []

    proba_old = None

    for t_iter in np.logspace(1.0, 3.5, num=15, dtype=int):
        print("Iterations:", t_iter)
        Xin, Xin_1, Xin_0, Nin = init_alea(A, n_t)

        # Estimation de la distribution
        proba_new = gibbs(
            n=n,
            p=0.04,
            n_t=n_t,
            A=A,
            T=T,
            N_hist=N_hist,
            t_iter=t_iter,
            n_part=n_part,
        )

        # Calcul de la distance si ce n'est pas la première
        if proba_old is not None:
            delta_1 = np.linalg.norm(proba_new - proba_old, 1)
            delta_2 = np.linalg.norm(proba_new - proba_old, 2)
            delta_1_list.append(delta_1)
            delta_2_list.append(delta_2)
            t_list.append(t_iter)
            print(f"Distance to previous distribution: {delta_1:.4f}, {delta_2:.4f}")

        proba_old = proba_new.copy()

    fig, ax1 = plt.subplots(figsize=(8, 5))

    # Axe gauche : delta_1_list
    ax1.plot(t_list, delta_1_list, marker="o", color="tab:blue", label="L1 distance")
    ax1.set_xlabel("Number of iterations (log scale)")
    ax1.set_ylabel("L1 distance", color="tab:blue")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, which="both", ls="--")

    # Axe droit : delta_2_list
    ax2 = ax1.twinx()
    ax2.plot(t_list, delta_2_list, marker="s", color="tab:red", label="L2 distance")
    ax2.set_ylabel("L2 distance", color="tab:red")
    ax2.set_yscale("log")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    # Légende combinée
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

    plt.title(f"Convergence of Gibbs Distribution, T={T}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
