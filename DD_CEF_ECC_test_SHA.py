import numpy as np
from lib import module_SVD_CEF_basic as CEF
from lib import module_SVD_CEF_advanced as CEFA
from lib import module_ECC_RCHM as ECC
from tqdm import tqdm

# %%

"""
This code sums up experiment on SKG using hashing after emplying error correction
for both CEF and DEF
"""
SNRx_set = CEFA.get_range()
N_set = [8, 16, 32]
R = 100000  # 327680

pll = 9  # total bits (including over quantized bits) for SKG
pmmprime = 6  # SKG bits for each realization
chunk_size, ECC_size = 3, 1
SHA_chunksize = 8


def get_BER_and_count_SHA(
    N,
    SNRx,
    R,
    pll,
    pmmprime,
    chunk_size,
    ECC_size,
    partition,
    midpoint,
    G_partition,
    G_midpoint,
    SHA_chunksize,
):

    # get bit stream of both CEF and classical for Alice and Bob after error correction
    finres = ECC.get_corrected_bits(
        N,
        SNRx,
        R,
        pll,
        pmmprime,
        chunk_size,
        ECC_size,
        partition,
        midpoint,
        G_partition,
        G_midpoint,
    )

    G_bitsA, G_bitsB = finres[2], finres[3]

    # get group of bytes ready for feeding in SHA
    G_bytesA, G_bytesB = ECC.get_bytes_AB(G_bitsA, G_bitsB, SHA_chunksize)
    finbitsA, finbitsB = ECC.get_SHA_bits_from_bytes(G_bytesA, G_bytesB)

    print("chunksize: ", SHA_chunksize)
    print("CEF BER:", np.count_nonzero(finres[0] - finres[1]) / len(finres[0]))
    print(
        "classical BER before encryption: ",
        np.count_nonzero(G_bitsA - G_bitsB) / len(G_bitsA),
    )
    print(
        "classical BER after encryption: ",
        np.count_nonzero(finbitsA - finbitsB) / len(finbitsA),
    )

    DEF_BER_bdoubleprime = np.count_nonzero(finbitsA - finbitsB) / len(finbitsA)
    DEF_totalbdoubleprime = len(finbitsA)

    temp1 = finres[4:]
    temp1.append(DEF_BER_bdoubleprime)
    temp1.append(DEF_totalbdoubleprime)

    return temp1


# CEF_SER,    CEF_BER_b,    CEF_totalb,    CEF_BER_bprime,    CEF_totalbprime,
# CEF_eta,    DEF_SER,      DEF_BER_b,     DEF_totalb,        DEF_BER_bprime,
# DEF_totalbprime,          DEF_eta        DEF_BER_bdoubleprime     DEF_totalbdoubleprime
i = -1
data = np.zeros((len(N_set), len(SNRx_set), 14))
for N in N_set:
    i += 1
    print(i)

    partition = CEFA.train_y_partition(N, 2**pll)  # 1D array for partition
    midpoint = CEFA.train_y_midpoint(N, 2**pll)  # 1D array for midpoints
    G_partition = ECC.G_train_y_partition(2**pll)  # 1D array for partition
    G_midpoint = ECC.G_train_y_midpoint(2**pll)  # 1D array for midpoints

    j = -1
    for SNRx in tqdm(SNRx_set):
        j += 1
        print(j)
        temp = get_BER_and_count_SHA(
            N,
            SNRx,
            R,
            pll,
            pmmprime,
            chunk_size,
            ECC_size,
            partition,
            midpoint,
            G_partition,
            G_midpoint,
            SHA_chunksize,
        )
        data[i, j, :] = temp

np.save("data", np.array(data))
