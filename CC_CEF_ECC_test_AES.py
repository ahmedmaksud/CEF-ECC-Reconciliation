import numpy as np
import sys
from lib import module_SVD_CEF_basic as CEF
from lib import module_SVD_CEF_advanced as CEFA
from lib import module_ECC_RCHM as ECC
from tqdm import tqdm
from Crypto.Cipher import AES
import random
import string

# %%
SNRx_set = CEFA.get_range()
N_set = [8, 16, 32]
R = 100000  # 327680

pll = 7  # total bits (including over quantized bits) for SKG
pmmprime = 4  # SKG bits for each realization
chunk_size, ECC_size = 3, 1
# SHA_chunksize=8


def randStr(
    chars=string.ascii_lowercase + string.ascii_uppercase + string.digits, N=10
):
    return "".join(random.choice(chars) for _ in range(N))


def encrypt(msg, keyA):
    try:
        cipher = AES.new(keyA, AES.MODE_EAX)
        nonce = cipher.nonce
        ciphertext, tag = cipher.encrypt_and_digest(msg.encode("ascii"))
        return nonce, ciphertext, tag
    except ValueError:
        print("gotcha")
        return 0, 0, 0


def decrypt(nonce, ciphertext, tag, keyB):
    try:
        cipher = AES.new(keyB, AES.MODE_EAX, nonce=nonce)
        plaintext = cipher.decrypt(ciphertext)
        try:
            cipher.verify(tag)
            return plaintext.decode("ascii")
        except:
            return False
    except ValueError:
        print("gotcha again")
        return False


def get_bin_from_str(msg):
    res = "".join(format(ord(i), "08b") for i in msg)
    return res


def get_AES_bits_from_bytes(G_bytesA, G_bytesB):

    from tqdm import tqdm
    import numpy as np

    digestA = ""
    digestB = ""

    flag = 0
    for i in tqdm(range(len(G_bytesA))):

        keyA = G_bytesA[i]
        keyB = G_bytesB[i]

        msg = randStr(N=32)
        nonce, ciphertext, tag = encrypt(msg, keyA)

        if nonce == 0 and ciphertext == 0 and tag == 0:
            print("gotcha again again")
            pass
        else:
            plaintext = decrypt(nonce, ciphertext, tag, keyB)

            if not plaintext:
                pass
            else:
                digestA += msg
                digestB += plaintext

                digbitA = get_bin_from_str(
                    digestA
                )  # convert all the hex to binary string
                digbitB = get_bin_from_str(digestB)
                flag = 1

    if flag:
        finbitsA = np.zeros(len(digbitA))
        finbitsB = np.zeros(len(digbitB))

        for i in tqdm(range(len(digbitA))):
            finbitsA[i] = int(digbitA[i])  # convert binary string to np array
            finbitsB[i] = int(digbitB[i])

        return finbitsA, finbitsB

    else:
        return np.zeros(10), np.zeros(10)


def get_BER_and_count_AES(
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
    G_bytesA, G_bytesB = ECC.get_bytes_AB(G_bitsA, G_bitsB, 32)
    finbitsA, finbitsB = get_AES_bits_from_bytes(G_bytesA, G_bytesB)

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


# %%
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
        temp = get_BER_and_count_AES(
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
        data[i, j, :] = temp

np.save("ddata", np.array(data))
