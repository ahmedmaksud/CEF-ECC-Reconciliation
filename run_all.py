"""
Wrapper for the CEF key-reconciliation experiments.

This is the orchestration code. It does not modify any of the original scripts;
it imports the numerical functions from lib/ and stages the base CEF y-data the way lib.get_y_dataprev expects. All output goes to results/.

Phases:
  data   generate and cache the base CEF y-data -> myYdata.npy / myYprimedata.npy
  recon  reconciliation over a realistic SNR_x band, three quantization regimes:
           CEF             SVD-CEF, coarse bins (few bits/output, many outputs)
           DEF (bound)     direct quantization, coarse bins, unlimited samples (ideal)
           DEF (practical) direct quantization forced to fine bins (L/N bits), realistic
  ecc    Reed-Solomon code-rate sweep: eta and net secret fraction vs k/n
  aes    AES-256 EAX key agreement on the reconciled CEF key

  python run_all.py --preset quick
  python run_all.py --only data recon --workers 8
"""

import os

for _v in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import contextlib
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from Crypto.Cipher import AES

warnings.filterwarnings("ignore", module="matplotlib")

from lib import module_SVD_CEF_advanced as CEFA
from lib import module_ECC_RCHM as ECC

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

BASE_SEED = 12345
N_COL = {8: 0, 16: 1, 32: 2}  # column layout expected by lib.get_y_dataprev
N_AXIS = 3
SNRS_ALL = CEFA.get_range()  # 41 log-spaced points, fixed by lib
BAND_IDX = list(range(6, 21))  # SNR_x ~ [16, 1e4]: the reconciliation regime
SNRS = [SNRS_ALL[i] for i in BAND_IDX]
YD, YP = (
    "myYdata.npy",
    "myYprimedata.npy",
)  # CWD-relative; the harness runs from results/

OVER = 3  # published over-quantization bits
PMM_CEF = 2  # CEF coarse rate (few bits/output, robust)
PMM_DEF = 8  # practical DEF fine rate = L/N (128/16), fragile
CHUNK, ECC_SIZE, SHA_CHUNK = 3, 1, 8

E_PMM, E_CHUNK = 6, 8  # ecc sweep: front-end rate, RS message symbols k
E_PARITY = [1, 3, 5, 7]  # n-k with distinct t=floor((n-k)/2)=0,1,2,3
E_SNR_IDX = [15, 18, 20]  # informative points (SNR_x ~ 1e3, 4e3, 1e4)

PRESETS = {
    "smoke": dict(R=128, N_set=[16]),
    "quick": dict(R=2048, N_set=[16]),
    "full": dict(R=131072, N_set=[16, 32]),
}


def _seed(task_id):
    np.random.seed(BASE_SEED + task_id)


def _train(N, pll):
    return (
        CEFA.train_y_partition(N, 2**pll),
        CEFA.train_y_midpoint(N, 2**pll),
        ECC.G_train_y_partition(2**pll),
        ECC.G_train_y_midpoint(2**pll),
    )


@contextlib.contextmanager
def _quiet():
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        yield


# ----------------------------------------------------------------------- data
def _npz(p):
    return os.path.splitext(p)[0] + ".npz"


def _datagen_worker(payload):
    task_id, N, j, SNRx, r_arg = payload
    _seed(task_id)
    yy, yyprime = CEFA.get_y_data(
        N, SNRx, r_arg
    )  # r_arg realizations -> N*r_arg = R samples
    return j, N_COL[N], yy[:, 0].copy(), yyprime[:, 0].copy()


def _have_data(R, N_set):
    for p in (YD, YP):
        if not os.path.exists(p) and os.path.exists(_npz(p)):
            with np.load(_npz(p)) as z:
                np.save(p, z["data"])
    if not (os.path.exists(YD) and os.path.exists(YP)):
        return False
    Y = np.load(YD, mmap_mode="r")
    if Y.shape[0] < R:
        return False
    return all(np.any(Y[:R, BAND_IDX][:, :, N_COL[N]]) for N in N_set)


def phase_data(R, N_set, workers, force):
    for N in N_set:
        if R % N:
            raise SystemExit(f"R ({R}) must be divisible by N={N}")
    if not force and _have_data(R, N_set):
        print(f"data: reuse {YD} ({np.load(YD, mmap_mode='r').shape})")
        return
    tasks, tid = [], 0
    for N in N_set:
        for j in BAND_IDX:
            tasks.append((BASE_SEED + tid, N, j, SNRS_ALL[j], R // N))
            tid += 1
    Y = np.zeros((R, len(SNRS_ALL), N_AXIS))
    Yp = np.zeros((R, len(SNRS_ALL), N_AXIS))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_datagen_worker, t) for t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="data"):
            j, col, yy, yyprime = f.result()
            Y[:, j, col] = yy
            Yp[:, j, col] = yyprime
    np.save(YD, Y)
    np.save(YP, Yp)
    np.savez_compressed(_npz(YD), data=Y)
    np.savez_compressed(_npz(YP), data=Yp)
    print(f"data: generated {YD} shape={Y.shape}")


# --------------------------------------------------------------------- recon
def _recon_worker(payload):
    task_id, N, SNRx, R, parts_c, parts_f = payload
    _seed(task_id)
    pc, mc, Gpc, Gmc = parts_c
    pf, mf, Gpf, Gmf = parts_f
    out = np.full(
        6, np.nan
    )  # [cef_qber, cef_eta, defU_qber, defU_eta, defP_qber, defP_eta]
    try:
        with _quiet():
            fr = ECC.get_corrected_bits(
                N, SNRx, R, PMM_CEF + OVER, PMM_CEF, CHUNK, ECC_SIZE, pc, mc, Gpc, Gmc
            )
        out[0], out[1] = fr[5], fr[9]  # CEF qber, eta
        out[2], out[3] = fr[11], fr[15]  # DEF (upper bound) qber, eta
    except ZeroDivisionError:
        pass
    try:
        with _quiet():
            fr = ECC.get_corrected_bits(
                N, SNRx, R, PMM_DEF + OVER, PMM_DEF, CHUNK, ECC_SIZE, pf, mf, Gpf, Gmf
            )
        out[4], out[5] = fr[11], fr[15]  # DEF (practical) qber, eta
    except ZeroDivisionError:
        pass
    return N, SNRx, out


def run_recon(N_set, R, workers):
    parts_c = {N: _train(N, PMM_CEF + OVER) for N in N_set}
    parts_f = {N: _train(N, PMM_DEF + OVER) for N in N_set}
    tasks, tid = [], 0
    for N in N_set:
        for SNRx in SNRS:
            tasks.append((1_000_000 + tid, N, SNRx, R, parts_c[N], parts_f[N]))
            tid += 1
    res = {N: np.zeros((len(SNRS), 6)) for N in N_set}
    pos = {round(float(s), 9): k for k, s in enumerate(SNRS)}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_recon_worker, t) for t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="recon"):
            N, SNRx, v = f.result()
            res[N][pos[round(float(SNRx), 9)]] = v

    cols = [
        "CEF_qber",
        "CEF_eta",
        "DEFbound_qber",
        "DEFbound_eta",
        "DEFpract_qber",
        "DEFpract_eta",
    ]
    with open("recon_metrics.csv", "w") as fh:
        fh.write("N,SNRx," + ",".join(cols) + "\n")
        for N in sorted(res):
            for k, SNRx in enumerate(SNRS):
                fh.write(
                    f"{N},{SNRx:.6g}," + ",".join(f"{v:.6g}" for v in res[N][k]) + "\n"
                )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.axhspan(0.01, 0.11, color="orange", alpha=0.12)
    lstyle = ["-", "--", ":"]
    marker = ["o", "s", "D"]
    for i, N in enumerate(sorted(res)):
        d = res[N]
        ls, mk = lstyle[i % 3], marker[i % 3]
        sfx = f" (N={N})" if len(res) > 1 else ""
        ax1.loglog(
            SNRS,
            np.clip(d[:, 0], 1e-6, None),
            ls,
            marker=mk,
            ms=4,
            color="red",
            label="SVD-CEF" + sfx,
        )
        ax1.loglog(
            SNRS,
            np.clip(d[:, 4], 1e-6, None),
            ls,
            marker=mk,
            ms=4,
            color="blue",
            label="DEF (practical)" + sfx,
        )
        ax1.loglog(
            SNRS,
            np.clip(d[:, 2], 1e-6, None),
            ls,
            marker=mk,
            ms=4,
            color="gray",
            label="DEF (upper bound)" + sfx,
        )
        ax2.semilogx(
            SNRS, d[:, 1], ls, marker=mk, ms=4, color="red", label="SVD-CEF" + sfx
        )
        ax2.semilogx(
            SNRS,
            d[:, 5],
            ls,
            marker=mk,
            ms=4,
            color="blue",
            label="DEF (practical)" + sfx,
        )
        ax2.semilogx(
            SNRS,
            d[:, 3],
            ls,
            marker=mk,
            ms=4,
            color="gray",
            label="DEF (upper bound)" + sfx,
        )
    ntitle = ", ".join(str(N) for N in sorted(res))
    ax1.set_xlabel(r"$SNR_x$")
    ax1.set_ylabel("raw key error rate (QBER)")
    ax1.grid(which="both")
    ax1.legend(fontsize=7)
    ax1.set_title(f"before reconciliation (N={ntitle})")
    ax2.set_xlabel(r"$SNR_x$")
    ax2.set_ylabel(r"bit-recovery rate $\eta$")
    ax2.grid(which="both")
    ax2.legend(fontsize=7)
    ax2.set_title("after Reed-Solomon reconciliation")
    fig.tight_layout()
    fig.savefig("fig_recon.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------- ecc
def _ecc_worker(payload):
    task_id, SNRx, parity, N, R, parts = payload
    _seed(task_id)
    p, m, Gp, Gm = parts
    try:
        with _quiet():
            fr = ECC.get_corrected_bits(
                N, SNRx, R, E_PMM + OVER, E_PMM, E_CHUNK, parity, p, m, Gp, Gm
            )
        return SNRx, parity, fr[9], fr[5]  # CEF eta, raw key BER
    except ZeroDivisionError:
        return SNRx, parity, np.nan, np.nan


def run_ecc(N_set, R, workers):
    N = 16 if 16 in N_set else N_set[0]
    snrs = [SNRS_ALL[i] for i in E_SNR_IDX]
    parts = _train(N, E_PMM + OVER)
    tasks, tid = [], 0
    for SNRx in snrs:
        for q in E_PARITY:
            tasks.append((3_000_000 + tid, SNRx, q, N, R, parts))
            tid += 1
    eta = {round(float(s), 9): {} for s in snrs}
    qber = {round(float(s), 9): {} for s in snrs}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_ecc_worker, t) for t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="ecc"):
            SNRx, q, e, p = f.result()
            eta[round(float(SNRx), 9)][q] = e
            qber[round(float(SNRx), 9)][q] = p

    rate = [E_CHUNK / (E_CHUNK + q) for q in E_PARITY]
    with open("ecc_metrics.csv", "w") as fh:
        fh.write("SNRx,parity,code_rate,CEF_eta,CEF_qber,net_secret_fraction\n")
        for s in snrs:
            for q in E_PARITY:
                e = eta[round(float(s), 9)][q]
                fh.write(
                    f"{s:.6g},{q},{E_CHUNK/(E_CHUNK+q):.4f},{e:.6g},"
                    f"{qber[round(float(s), 9)][q]:.6g},{e*max(E_CHUNK-q,0)/E_CHUNK:.6g}\n"
                )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for s in snrs:
        e = [eta[round(float(s), 9)][q] for q in E_PARITY]
        net = [
            eta[round(float(s), 9)][q] * max(E_CHUNK - q, 0) / E_CHUNK for q in E_PARITY
        ]
        ax1.plot(rate, e, "-o", label=rf"$SNR_x={s:.0f}$")
        ax2.plot(rate, net, "-o", label=rf"$SNR_x={s:.0f}$")
    ax1.set_xlabel("code rate $k/n$")
    ax1.set_ylabel(r"bit-recovery rate $\eta$")
    ax1.grid(True)
    ax1.legend(fontsize=8)
    ax1.set_title(f"RS reconciliation (k={E_CHUNK}, N={N})")
    ax2.set_xlabel("code rate $k/n$")
    ax2.set_ylabel("net secret fraction")
    ax2.grid(True)
    ax2.legend(fontsize=8)
    ax2.set_title("efficiency vs syndrome leakage")
    fig.tight_layout()
    fig.savefig("fig_ecc.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------- aes
def _aes_agree(keysA, keysB):
    ok = tried = 0
    for kA, kB in zip(keysA, keysB):
        if len(kA) not in (16, 24, 32):
            continue
        tried += 1
        try:
            c = AES.new(kA, AES.MODE_EAX)
            ct, tag = c.encrypt_and_digest(b"reconciled-key!!")
            d = AES.new(kB, AES.MODE_EAX, nonce=c.nonce)
            d.decrypt(ct)
            d.verify(tag)
            ok += 1
        except Exception:
            pass
    return ok, tried


def _aes_worker(payload):
    task_id, N, SNRx, R, parts = payload
    _seed(task_id)
    p, m, Gp, Gm = parts
    try:
        with _quiet():
            fr = ECC.get_corrected_bits(
                N, SNRx, R, E_PMM + OVER, E_PMM, CHUNK, ECC_SIZE, p, m, Gp, Gm
            )
            kA, kB = ECC.get_bytes_AB(fr[0], fr[1], 32)  # CEF reconciled 256-bit keys
        ok, tried = _aes_agree(kA, kB)
    except ZeroDivisionError:
        ok = tried = 0
    return N, SNRx, ok, tried


def run_aes(N_set, R, workers):
    N = 16 if 16 in N_set else N_set[0]
    parts = _train(N, E_PMM + OVER)
    tasks, tid = [], 0
    for SNRx in SNRS:
        tasks.append((2_000_000 + tid, N, SNRx, R, parts))
        tid += 1
    res = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_aes_worker, t) for t in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="aes"):
            _, SNRx, ok, tried = f.result()
            res[round(float(SNRx), 9)] = (ok, tried)
    with open("aes_metrics.csv", "w") as fh:
        fh.write("N,SNRx,CEF_agree,CEF_blocks\n")
        for SNRx in SNRS:
            ok, tried = res[round(float(SNRx), 9)]
            fh.write(
                f"{N},{SNRx:.6g},{ok/tried if tried else float('nan'):.6g},{tried}\n"
            )
    rate = [
        (
            res[round(float(s), 9)][0] / res[round(float(s), 9)][1]
            if res[round(float(s), 9)][1]
            else np.nan
        )
        for s in SNRS
    ]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx(SNRS, rate, "-o", color="red", label="SVD-CEF")
    ax.set_xlabel(r"$SNR_x$")
    ax.set_ylabel("AES-256 key-agreement rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(which="both")
    ax.legend()
    ax.set_title(f"operational key agreement (N={N})")
    fig.tight_layout()
    fig.savefig("fig_aes.png", dpi=200)
    plt.close(fig)


def _read_csv(path):
    import csv

    cols = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                cols.setdefault(k, []).append(
                    float(v) if v not in ("", "nan") else np.nan
                )
    return cols


def _h2(p):
    return 0.0 if not (0 < p < 1) else -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def _eta_theory(p, k, parity):
    # frame error rate: errors fall only on the k data symbols (Alice's syndrome is noiseless)
    import math

    t = parity // 2
    ps = 1 - (1 - p) ** 8  # 8-bit (GF(2^8)) symbol error probability
    return sum(math.comb(k, i) * ps**i * (1 - ps) ** (k - i) for i in range(t + 1))


def run_analysis(*_):
    # post-processing only: reads recon_metrics.csv and ecc_metrics.csv

    # (1) reconciliation efficiency f = leaked / H(A|B) = ((n-k)/k) / h(p), vs SNR_x
    rec = _read_csv("recon_metrics.csv")
    keep = [n == 16 for n in rec["N"]]  # efficiency view uses a single block size
    snr = np.array([s for s, k in zip(rec["SNRx"], keep) if k])
    cefq = [p for p, k in zip(rec["CEF_qber"], keep) if k]
    defq = [p for p, k in zip(rec["DEFpract_qber"], keep) if k]
    leak_recon = ECC_SIZE / CHUNK
    f_cef = np.array([leak_recon / _h2(p) if _h2(p) > 0 else np.nan for p in cefq])
    f_def = np.array([leak_recon / _h2(p) if _h2(p) > 0 else np.nan for p in defq])

    # (2) f vs code rate and analytical-vs-empirical eta, from the ecc sweep
    ecc = _read_csv("ecc_metrics.csv")
    snrs_e = sorted(set(ecc["SNRx"]))
    by_snr = {s: {"q": [], "rate": [], "eta": [], "qber": []} for s in snrs_e}
    for s, q, r, e, p in zip(
        ecc["SNRx"], ecc["parity"], ecc["code_rate"], ecc["CEF_eta"], ecc["CEF_qber"]
    ):
        by_snr[s]["q"].append(int(q))
        by_snr[s]["rate"].append(r)
        by_snr[s]["eta"].append(e)
        by_snr[s]["qber"].append(p)

    with open("analysis_metrics.csv", "w") as fh:
        fh.write("SNRx,parity,code_rate,p_bit,f_efficiency,eta_empirical,eta_theory\n")
        for s in snrs_e:
            p = np.nanmean(by_snr[s]["qber"])
            for q, r, e in zip(by_snr[s]["q"], by_snr[s]["rate"], by_snr[s]["eta"]):
                f = (q / E_CHUNK) / _h2(p) if _h2(p) > 0 else np.nan
                fh.write(
                    f"{s:.6g},{q},{r:.4f},{p:.6g},{f:.6g},{e:.6g},"
                    f"{_eta_theory(p, E_CHUNK, q):.6g}\n"
                )

    # figure: efficiency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.semilogx(snr, f_cef, "-o", color="red", label="SVD-CEF")
    ax1.semilogx(snr, f_def, "-^", color="blue", label="DEF (practical)")
    ax1.axhline(1.0, color="k", ls="--", lw=1)
    ax1.set_ylim(0, 5)
    ax1.set_xlabel(r"$SNR_x$")
    ax1.set_ylabel(r"efficiency $f=\mathrm{leaked}/H(A|B)$")
    ax1.grid(which="both")
    ax1.legend(fontsize=8)
    ax1.set_title(f"reconciliation efficiency (RS {CHUNK+ECC_SIZE},{CHUNK})")
    for s in snrs_e:
        rate = by_snr[s]["rate"]
        p = np.nanmean(by_snr[s]["qber"])
        fvals = [
            (q / E_CHUNK) / _h2(p) if _h2(p) > 0 else np.nan for q in by_snr[s]["q"]
        ]
        ax2.plot(rate, fvals, "-o", label=rf"$SNR_x={s:.0f}$")
    ax2.axhline(1.0, color="k", ls="--", lw=1)
    ax2.set_xlabel("code rate $k/n$")
    ax2.set_ylabel(r"efficiency $f$")
    ax2.grid(True)
    ax2.legend(fontsize=8)
    ax2.set_title("efficiency vs code rate")
    fig.tight_layout()
    fig.savefig("fig_efficiency.png", dpi=200)
    plt.close(fig)

    # figure: analytical vs empirical recovery rate
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(snrs_e)))
    for s, c in zip(snrs_e, colors):
        rate = by_snr[s]["rate"]
        p = np.nanmean(by_snr[s]["qber"])
        th = [_eta_theory(p, E_CHUNK, q) for q in by_snr[s]["q"]]
        ax.plot(rate, th, "-", color=c, label=rf"theory $SNR_x={s:.0f}$")
        ax.plot(rate, by_snr[s]["eta"], "o", color=c)
    ax.set_xlabel("code rate $k/n$")
    ax.set_ylabel(r"bit-recovery rate $\eta$")
    ax.grid(True)
    ax.legend(fontsize=8)
    ax.set_title("RS frame-error model (lines) vs empirical (markers)")
    fig.tight_layout()
    fig.savefig("fig_eta_model.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default="full")
    ap.add_argument(
        "--only",
        nargs="+",
        choices=["data", "recon", "ecc", "aes", "analysis"],
        default=["data", "recon", "ecc", "aes", "analysis"],
    )
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--R", type=int, help="override Monte-Carlo trials / data rows")
    ap.add_argument(
        "--N", type=int, nargs="+", choices=[8, 16, 32], help="override N set"
    )
    ap.add_argument(
        "--force-data", action="store_true", help="regenerate base CEF y-data"
    )
    args = ap.parse_args()

    cfg = PRESETS[args.preset]
    R = args.R if args.R else cfg["R"]
    N_set = args.N if args.N else cfg["N_set"]

    os.makedirs(RESULTS, exist_ok=True)
    os.chdir(RESULTS)  # lib.get_y_dataprev loads myYdata.npy CWD-relative

    print(
        f"preset={args.preset} workers={args.workers} R={R} N_set={N_set} "
        f"SNR band=[{SNRS[0]:.0f},{SNRS[-1]:.0f}] phases={','.join(args.only)}"
    )

    if "data" in args.only:
        phase_data(R, N_set, args.workers, args.force_data)
    if "recon" in args.only:
        run_recon(N_set, R, args.workers)
    if "ecc" in args.only:
        run_ecc(N_set, R, args.workers)
    if "aes" in args.only:
        run_aes(N_set, R, args.workers)
    if "analysis" in args.only:
        run_analysis()


if __name__ == "__main__":
    main()
