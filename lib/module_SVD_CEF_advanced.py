def bisectionMethod(N, target, a=-1, b=1, tol=1e-12):  # checked
    """
    Bisection search algorithm based on CDF_Y
    """

    from lib import module_SVD_CEF_basic as CEF

    c = (a + b) / 2

    while abs(CEF.cdf_y(N, c) - target) > tol:
        if (CEF.cdf_y(N, c) - target) < 0 and (CEF.cdf_y(N, a) - target) < 0:
            a = c
        else:
            b = c
        c = (a + b) / 2

    return c


###############################################################################


def T2_inv(w, B):  # checked
    """
    This function transforms a uniform distribution [-1,1] into a triangular distribution [-B,B]
    """

    import numpy as np

    if any(abs(w) > 1):
        raise Exception("uniform distribution out of bound")

    return B * ((np.sign(w) * 1) - (np.sign(w)) * (np.sqrt(1 - np.sign(w) * w)))


###############################################################################


def T1(y, N):  # checked
    """
    This function transforms pdf-y [-1,1] to a uniform RV [-1,1]
    """

    import numpy as np
    import math
    from lib import module_SVD_CEF_basic as CEF

    if any(abs(y) > 1):
        raise Exception("y distribution out of bound")

    C = (math.gamma(N / 2)) / ((math.sqrt(math.pi)) * (math.gamma((N - 1) / 2)))

    return np.sign(y) * 2 * C * CEF.cos_integral(N - 2, np.arcsin(abs(y)))


###############################################################################


def normal_to_uniform(x, B=2):
    """
    This function converts unit variance Normal RV to uniform RV [-B/2,B/2]
    """

    import numpy as np
    from scipy import special

    y = (B / 2) * special.erf(x / np.sqrt(2))  # Q(f) = 0.5 - 0.5 erf(f/sqrt(2))

    return y


###############################################################################


def train_y_partition(N, Nb):
    """
    This function computes the boundaries of equiprobable quantizer given N and # of partitions Nb
    """

    import numpy as np

    partition = np.linspace(0, 1, Nb + 1)
    partition = partition[1:-1]

    for i in range(len(partition)):
        partition[i] = bisectionMethod(N, target=partition[i])

    partition = np.insert(np.append(partition, [1]), 0, -1)
    # partition=np.reshape(partition,(len(partition),1))

    return partition


###############################################################################


def train_y_midpoint(N, Nb):
    """
    This function computes the boundaries of equiprobable quantizer given N and # of partitions Nb
    """

    import numpy as np

    partition = np.linspace(0, 1, Nb + 1)
    midpoint = 0.5 * (partition[0:-1] + partition[1:])

    for i in range(len(midpoint)):
        midpoint[i] = bisectionMethod(N, target=midpoint[i])

    return midpoint


###############################################################################


def get_ind_partition(x, partition):
    """
    returns the indices of partitions where the elements of x falls
    """

    import numpy as np

    return np.clip((np.digitize(x, partition) - 1), 0, len(partition) - 2)


###############################################################################


def get_DN(N):
    """
    function to find Dn in CEF_application_V1
    """

    import math

    return (((math.gamma(N / 2)) ** 3) * (math.gamma((3 * N - 7) / (2)))) / (
        math.pi * ((math.gamma((N - 1) / 2)) ** 3) * (math.gamma((3 * N - 6) / 2))
    )


###############################################################################


def get_y_data(N, SNR, R):
    """
    Generates sets of y and y^' given the experiment parameters using CEF
    """

    import numpy as np
    from lib import module_SVD_CEF_basic as CEF

    M, L, K, Ny = N, N, N, 1
    yy = np.zeros([Ny * K * R, 1])
    yyprime = np.zeros([Ny * K * R, 1])
    for i in range(R):
        x = CEF.gen_x(N)
        xprime = CEF.add_noise(x, SNR)
        Q = CEF.gen_Q(M, N, L, K, x)
        Y = CEF.get_Y(Q, x)
        Yprime = CEF.get_Y(Q, xprime)
        Yprime = CEF.orient_Y(Y, Yprime)

        yy[Ny * K * i : Ny * K * (i + 1), 0:1] = np.reshape(Y[0:Ny, :], [Ny * K, 1])
        yyprime[Ny * K * i : Ny * K * (i + 1), 0:1] = np.reshape(
            Yprime[0:Ny, :], [Ny * K, 1]
        )

    return yy, yyprime


###############################################################################


def get_y_data_URP(N, SNR, R):
    """
    Generates sets of y and y^' given the experiment parameters using URP
    """

    import numpy as np
    from lib import module_SVD_CEF_basic as CEF

    M, L, K, Ny = N, N, N, 1
    yy = np.zeros([Ny * K * R, 1])
    yyprime = np.zeros([Ny * K * R, 1])
    for i in range(R):
        x = CEF.gen_x(N)
        xprime = CEF.add_noise(x, SNR)
        Q = CEF.gen_single_Q(M, N, L)
        Y = CEF.get_Y_URP(Q, x)
        Yprime = CEF.get_Y_URP(Q, xprime)
        Yprime = CEF.orient_Y(Y, Yprime)

        yy[Ny * K * i : Ny * K * (i + 1), 0:1] = np.reshape(Y[0:Ny, :], [Ny * K, 1])
        yyprime[Ny * K * i : Ny * K * (i + 1), 0:1] = np.reshape(
            Yprime[0:Ny, :], [Ny * K, 1]
        )

    return yy, yyprime


###############################################################################


def get_SER(yy, yyprime, N, pM, inv_noise_var, mode):
    """
    Generates sets SER given the experiment parameters for CEF and URP
    """

    import numpy as np
    from lib import module_SVD_CEF_basic as CEF
    import matplotlib.pyplot as plt

    wid = 1
    D = 2 / pM
    sym_set = np.array([(D / 2) + D * (i) for i in range(int(pM / 2))])
    sym_set = np.append(-np.flip(sym_set), sym_set)

    if mode == "CEF":
        print("CEF")
        w = T1(yy, N)
        wprime = T1(yyprime, N)
        plt.hist(w, 128)
        plt.show()
    elif mode == "not CEF":
        print("not CEF")
        w = normal_to_uniform(yy, 2)
        wprime = normal_to_uniform(yyprime, 2)
        plt.hist(w, 128)
        plt.show()
    else:
        raise Exception("No scheme defined")

    idx = np.random.randint(0, pM, np.shape(yy))
    sym = sym_set[idx]
    my = (((sym + w) + wid) % (2 * wid)) - wid
    myprime = CEF.add_noise(my, inv_noise_var)
    symprime = (((myprime - wprime) + wid) % (2 * wid)) - wid

    idxprime = np.argmin(abs(symprime - sym_set), axis=1)
    idxprime = np.reshape(idxprime, np.shape(yy))

    return np.count_nonzero(idx - idxprime) / len(idx)


###############################################################################


def get_range(low=1, high=1e8, count=41):
    """
    Get logarithmic range from low to high, number of slots is count
    """

    import numpy as np

    temp = np.linspace(np.log10(low), np.log10(high), count)
    return 10 ** (temp)


###############################################################################


def moving_average(x, w):
    """
    Moving avg snippet for plotting
    """

    import numpy as np

    temp = np.convolve(x, np.ones(w), "same") / w
    temp[-1] = x[-1]
    return temp


###############################################################################


def get_y_dataprev(N, SNRx, R):
    """
    Get previously generated data given N,SNR,R
    """

    import numpy as np

    yprimedata = np.load("myYprimedata.npy")
    ydata = np.load("myYdata.npy")

    SNRx_set = get_range()
    N_set = np.array([8, 16, 32])
    ind_N = np.where(N_set == N)[0][0]
    ind_snr = np.where(SNRx_set == SNRx)[0][0]

    yy = ydata[0:R, ind_snr : ind_snr + 1, ind_N]
    yyprime = yprimedata[0:R, ind_snr : ind_snr + 1, ind_N]

    return yy, yyprime


###############################################################################


def get_binary(yy, pll):
    """
    Get pll bit binary of vector yy
    """

    import numpy as np

    aa = "{0:0" + str(pll) + "b}"
    idx_stack = np.zeros((np.shape(yy)[0], pll))
    for i in range(np.shape(yy)[0]):
        idx_stack[i : i + 1, :] = np.array(list(aa.format(int(yy[i]))))
    return idx_stack


###############################################################################


def grayCode(n):
    """
    creates a list of gray code indices of n bits
    """

    result = [0]
    for i in range(n):
        for n in reversed(result):
            result.append(1 << i | n)
    return result


###############################################################################


def get_indAB_over(SNRx, N, pmmprime, pll, R, partition, midpoint):

    from functools import reduce
    import numpy as np

    pMprime = 2**pmmprime
    # yy,yyprime=get_y_data(N,SNRx,R)
    yy, yyprime = get_y_dataprev(N, SNRx, R)

    # idx_stack=np.zeros((np.shape(yy)[0],pll))
    ind_A = get_ind_partition(yy, partition)
    idx_stack = get_binary(ind_A, pll)

    #    for i in range(np.shape(yy)[0]):
    #        idx_stack[i:i+1,:]=np.array(list('{0:09b}'.format(int(ind_A[i]))))#####pll

    binary_indA = idx_stack[:, 0:pmmprime]
    copoint = idx_stack[:, pmmprime:]

    temp_binary = np.arange(pMprime)
    binary = get_binary(temp_binary, pmmprime)

    #    binary=np.zeros((pMprime,pmmprime))
    #    for i in range(pMprime):
    #        binary[i:i+1,:]=np.array(list('{0:06b}'.format(i)))####################pmmprime

    ind_B = np.zeros((np.shape(yy)[0], 1))
    main_ind_A = np.zeros((np.shape(yy)[0], 1))
    for j in range(np.shape(yy)[0]):
        main_ind_A[j] = reduce(lambda a, b: 2 * a + b, binary_indA[j, :])

    for i in range(np.shape(yy)[0]):
        temp = copoint[i : i + 1, :]
        temp = np.repeat(temp, pMprime, axis=0)
        temp = np.append(binary, temp, axis=1)

        idd = np.zeros((pMprime, 1))

        for j in range(pMprime):
            idd[j] = reduce(lambda a, b: 2 * a + b, temp[j, :])

        B_points = midpoint[idd.astype(int)]
        ind_B[i] = np.argmin(abs(B_points - yyprime[i]))
    # print('asdfasdf')

    return main_ind_A, ind_B


def get_SER_over(SNRx, N, pmm, pmmprime, pll, R, inv_noise_var, partition, midpoint):

    import numpy as np
    from lib import module_SVD_CEF_basic as CEF
    import matplotlib.pyplot as plt

    pM, pMprime = 2**pmm, 2**pmmprime
    DM = 2 / pM
    DMprime = 2 / pMprime

    sym_set = np.array([(DM / 2) + DM * (i) for i in range(int(pM / 2))])
    sym_set = np.append(-np.flip(sym_set), sym_set)

    mask_set = np.array(
        [(DMprime / 2) + DMprime * (i) for i in range(int(pMprime / 2))]
    )
    mask_set = np.append(-np.flip(mask_set), mask_set)

    z1, z2 = get_indAB_over(SNRx, N, pmmprime, pll, R, partition, midpoint)
    idx_A = np.random.randint(0, pM, np.shape(z1))
    sym_A = sym_set[idx_A]
    mask_A = mask_set[z1.astype(int)]

    wid = 1
    my = (((sym_A + mask_A) + wid) % (2 * wid)) - wid
    myprime = CEF.add_noise(my, inv_noise_var)

    mask_B = mask_set[z2.astype(int)]
    symprime = (((myprime - mask_B) + wid) % (2 * wid)) - wid
    plt.hist(symprime, 256)
    plt.show()

    idxprime = np.argmin(abs(symprime - sym_set), axis=1)
    idxprime = np.reshape(idxprime, np.shape(z1))

    return np.count_nonzero(idx_A - idxprime) / len(idx_A)
