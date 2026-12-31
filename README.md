# ECC-Based Key Reconciliation for CEF Secret-Key Generation

Information-reconciliation code for the secret-key-generation (SKG) pipeline built on Continuous Encryption Functions (CEF).
This stage takes the correlated-but-mismatched key bits produced at Alice and Bob and reconciles them into an identical shared key using a Reed-Solomon code in a Slepian-Wolf configuration, then confirms agreement with SHA-512 hashing and AES-256 EAX.
It builds on the SVD-CEF secret-key-generation front end developed in earlier work:

> A. Maksud and Y. Hua, "Secret Key Generation by Continuous Encryption Before Quantization," *IEEE Signal Processing Letters*, vol. 29, pp. 1497-1501, 2022. [doi:10.1109/LSP.2022.3184253](https://doi.org/10.1109/LSP.2022.3184253)

---

<p align="center">
  <img src="results/fig_ecc.png" width="560"><br>
  <sub>Reed-Solomon code-rate sweep at fixed channel vector size (N = 16).
  Left: fraction of key blocks recovered, eta, versus code rate k/n.
  Right: net secret fraction after subtracting the published parity, which is maximized at an interior code rate.
  More parity raises the recovery rate but leaks more side information, so the usable secret rate has an optimum.</sub>
</p>

---

## Key result

Alice and Bob derive a bit string each from their own noisy estimate of a reciprocal channel feature of size `N`.
The two strings are highly correlated but not equal.
Reed-Solomon coding in a Slepian-Wolf configuration lets Bob correct his string to match Alice's; Alice publishes only the parity symbols of her codeword, and Bob decodes out the discrepancies, revealing at least the conditional entropy H(A|B) rather than the key itself.
SHA-512 hashing and AES-256 EAX authenticated encryption then confirm that Alice's and Bob's reconciled keys are identical.
The leaked parity is quantified below (the reconciliation efficiency).

The experiments are run over the SNR_x band where the raw key error rate is a meaningful one to ten percent, the regime in which reconciliation is actually used (key reconciliation in QKD operates below an eleven percent error rate).
For N = 16, SVD-CEF spreads the key over many decorrelated outputs and can therefore use a coarse quantizer, which keeps the raw key error low. it falls from 11 percent at SNR_x = 16 to zero by SNR_x = 6e3, and the fraction of recovered key blocks (eta) rises from 0.11 to near 1.
Direct quantization at a realistic fixed key length has only N components, so it is forced into finer bins, and its raw error rate stays between 6 and 34 percent across the same band while reconciliation recovers far fewer blocks (eta 0.01 to 0.26).
At SNR_x = 100 the SVD-CEF key has a 2.3 percent error rate against 26 percent for practical direct quantization.
An idealized direct quantizer with unlimited independent samples is shown as an upper bound.
AES-256 EAX key agreement on the reconciled SVD-CEF key climbs to 0.94 by SNR_x = 1e4, and the code-rate sweep above shows the reconciliation tradeoff at SNR_x = 4e3; eta rises from 0.14 to 0.83 as the rate k/n falls from 0.89 to 0.53, while the net secret fraction peaks near rate 0.62.
These results are from the `full` preset (R = 131072 trials per point).

---

## Overview

In physical-layer SKG, Alice draws a secret vector $\mathbf{x}_A\sim\mathcal{N}(0,\mathbf{I}_N)$ and Bob observes $\mathbf{x}_B=\mathbf{x}_A+\mathbf{w}$ with $\mathbf{w}\sim\mathcal{N}(0,\mathrm{SNR}_x^{-1}\mathbf{I}_N)$.
Each node maps its vector through a public continuous encryption function to an output $y_k$, and quantizes $y_k$ with a $2^{m+\ell}$-level equiprobable quantizer; the $m$ most significant bits form key symbols and the $\ell$ least significant bits are published to align the two quantizers.
The SVD-CEF front end is compared against direct quantization of $\mathbf{x}$ (DEF).
Because the SVD-CEF output is spread across many decorrelated samples, a coarse quantizer suffices and the key is robust; direct quantization has only $N$ components, so producing a key of the same length forces it into finer, more error-prone bins.
The comparison fixes the key length at $L = 128$ bits, so direct quantization must spend $L/N = 8$ bits per component (fine and fragile) while SVD-CEF spreads the same 128 bits over many outputs at a coarse 2 bits each.
The plots report per-bit and per-block rates set by these resolutions, so they are independent of the total key length; the trial count $R$ only sets the statistical precision.
An idealized direct quantizer with unlimited independent samples is shown as an upper bound.

Because $\mathbf{x}_B\neq\mathbf{x}_A$, the quantized key symbols of Alice and Bob differ in a few positions.
The reconciliation problem is to remove those differences while revealing as little as possible.
Reed-Solomon coding over $\mathrm{GF}(2^8)$ provides the side information; the published parity of an $\mathrm{RS}(n,k)$ code reveals $n-k$ symbols per block, which is the price paid to correct up to $\lfloor (n-k)/2\rfloor$ symbol errors per block.

---

## Method

```
        Alice                                     Bob
        x_A ~ N(0, I_N)                           x_B = x_A + w        (SNR_x)
          | CEF / DEF front end, public Q            | same front end
          v                                          v
        y_A  ---- publish l LSBs per sample ----->  y_B ~ y_A
          | 2^(m+l)-level quantizer, Gray coded      | same quantizer
          v   keep m MSBs -> key bytes               v
        a (bytes)                                   b ~ a   (a few symbol errors)
          | RS(n,k) over GF(2^8)                     |
          | parity p of a  --------------------->    | RS decode [b|p]
          v                                          v   (Berlekamp-Massey, Chien, Forney)
        a                                            a_hat = a    (eta = blocks recovered)
          | SHA-512 key confirmation                 | SHA-512
          v                                          v
        key_A  ======= AES-256 EAX confirms =======  key_B

   Eve sees: public Q, the l published LSBs, the RS parity   (leak at least H(A|B)) a privacy-amplification step would hash the key down by that leak (not included here)
```

1. **Front end.** Each node computes $y_k$ from its vector through the public CEF (or DEF) and quantizes to $2^{m+\ell}$ levels, publishing the $\ell$ LSBs and keeping the $m$ MSBs as a key symbol.
Gray coding limits a one-level quantizer slip to a single bit error.
2. **Pack.** The key bits are grouped into bytes, the symbols of $\mathrm{GF}(2^8)$.
3. **Syndrome (Alice).** For each $k$-symbol block, Alice forms the $\mathrm{RS}(n,k)$ codeword and sends only the $n-k$ parity symbols.
4. **Decode (Bob).** Bob appends Alice's parity to his own $k$ data symbols and runs Reed-Solomon decoding (syndrome computation, Berlekamp-Massey error locator, Chien search, Forney values), correcting up to $t=\lfloor (n-k)/2\rfloor$ symbol errors and recovering Alice's block.
Blocks with more than $t$ errors are dropped; the recovered fraction is $\eta$.
5. **Key confirmation (hash).** The reconciled keys are hashed with SHA-512; matching digests at Alice and Bob confirm the keys agree, and any residual mismatch avalanches to about half the bits.
Removing the $`n-k`$ leaked parity symbols per block ($`\ge H(A|B)`$) would require a privacy-amplification step that hashes the key down by that amount; it is not performed here.
6. **Key confirmation (cipher).** Alice encrypts under her reconciled key with AES-256 in EAX mode and Bob decrypts under his; the authentication tag verifies only if the two keys are identical, so the verification rate is the operational key-agreement rate.

---

## Results

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/fig_recon.png" width="430"><br>
      <sub>Reconciliation versus channel quality for block sizes N = 16 and 32 (line style per N), over the SNR_x band where the raw key error is one to ten percent (shaded).
      Left: raw key error rate before reconciliation.
      Right: bit-recovery rate eta after Reed-Solomon decoding.
      SVD-CEF (2 bits per output, coarse and robust) stays close to the unlimited-sample upper bound and far above practical direct quantization (8 = L/N bits per component, fine and fragile).</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/fig_aes.png" width="430"><br>
      <sub>Operational key agreement (N = 16): fraction of 256-bit reconciled SVD-CEF key blocks for which AES-256 EAX decryption verifies, versus SNR_x.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/fig_efficiency.png" width="430"><br>
      <sub>Reconciliation efficiency f = leaked bits / H(A|B).
      Left: versus SNR_x for the RS(4,3) recon code; f crosses 1 (dashed) where reconciliation becomes feasible.
      Right: versus code rate from the ecc sweep.
      Lower f is closer to the Slepian-Wolf bound.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/fig_eta_model.png" width="430"><br>
      <sub>Analytical frame-error model (lines) versus empirical bit-recovery rate (markers) for the RS code-rate sweep.
      They agree in the operating regime; the theory sits slightly below at low parity, where RS miscorrection adds recovered blocks.</sub>
    </td>
  </tr>
</table>

Two analyses (in the `analysis` phase) characterize the reconciliation against coding theory.
The **reconciliation efficiency** models the Alice-Bob mismatch as a BSC with crossover $p$ (the raw key error rate), so the Slepian-Wolf leakage bound is $H(A|B)=k\,h(p)$ symbols and the RS parity leaks $n-k$, giving

$$f=\frac{n-k}{k\,h(p)}\quad(f\ge 1\text{ is required};\ f\to 1\text{ is optimal}).$$

This $f$ is the redundancy a privacy-amplification step would hash away to leave a shorter secret key; the code quantifies it but does not perform that compression.

The **recovery rate** is a frame-error calculation.
Alice's parity is public and noiseless, so the symbol errors fall only on Bob's $k$ data symbols, and a block decodes when at most $t=\lfloor (n-k)/2\rfloor$ of them are in error:

$$\eta_{\text{theory}}=\sum_{i=0}^{t}\binom{k}{i}p_s^{\,i}(1-p_s)^{k-i},\qquad p_s=1-(1-p)^8.$$

The **net secret fraction** plotted in the code-rate sweep combines the two: each recovered block yields $k$ symbols but leaks $n-k$, so

$$\text{net}=\eta\,\frac{k-(n-k)}{k}=\eta\left(1-\frac{n-k}{k}\right).$$

It is unimodal in the code rate because $\eta$ rises with parity while the per-block secret fraction $(k-(n-k))/k$ falls linearly to zero, so the product peaks at an interior rate.
This counts leaked symbols one-for-one, assuming near-uniform key symbols; the $h(p)$-refined version is the efficiency $f$ above.

The per-point metrics are written to `results/recon_metrics.csv`, `results/ecc_metrics.csv`, `results/aes_metrics.csv`, and `results/analysis_metrics.csv`.

---

## Repository structure

```
.
├── lib/
│   ├── module_SVD_CEF_basic.py     CEF front-end primitives: gen_x, add_noise, gen_Q, get_Y
│   ├── module_SVD_CEF_advanced.py  quantizer training, over-quantization, Gray coding, y-data
│   ├── module_ECC_RCHM.py          reconciliation: RS_encode/RS_decode (Slepian-Wolf),
│   │                               get_corrected_bits, SHA-512 / AES key confirmation
│   └── module_ReedSolo.py          Reed-Solomon codec over GF(2^8)
├── run_all.py                      Orchestrator: data | recon | ecc | aes | analysis phases;
│                                   reuses lib and the cached data, edits no original script
├── DD_CEF_ECC_test_SHA.py          original experiment script: reconciliation + SHA
├── CC_CEF_ECC_test_AES.py          original experiment script: reconciliation + AES-EAX
├── test_ReedSolo.py                small RS encode / corrupt / correct demo
├── results/                        figures, metric CSVs, compressed base data (.npz)
├── requirements.txt
└── README.md
```

The CEF front-end modules under `lib/` are reused from the author's earlier CEF work; the Reed-Solomon codec in `lib/module_ReedSolo.py` is a reference implementation of the standard GF(2^8) algorithms.
The reconciliation path (`module_ECC_RCHM.py`) and the DD/CC experiment scripts are the original contribution; `run_all.py` is a separate harness that drives them without modifying any original script.

---

## Reproducing

```bash
pip install -r requirements.txt
python run_all.py --preset quick
```

`run_all.py` runs five phases in parallel and writes every figure and table into `results/`: `data` generates and caches the base CEF y-data, `recon` compares SVD-CEF against practical and idealized direct quantization over a realistic SNR_x band, `ecc` sweeps the Reed-Solomon code rate, `aes` measures AES-256 key agreement, and `analysis` post-processes the metrics into the reconciliation efficiency and frame-error-model figures.

| preset  | R (trials per point) | N      | runtime  |
|---------|----------------------|--------|----------|
| `smoke` | 128                  | 16     | seconds  |
| `quick` | 2048                 | 16     | minutes  |
| `full`  | 131072               | 16, 32 | long     |

Useful flags: `--only data recon ecc aes` runs a subset of phases, `--workers N` sets the process count, `--N 16 32` selects the block sizes, `--R` overrides the trial count, and `--force-data` regenerates the base data.

The base CEF y-data is the expensive part, so the driver caches it.
It is committed in compressed form as `results/myYdata.npz` and `results/myYprimedata.npz`, decompressed to `.npy` on first use, and regenerated by the `data` phase if absent.
The raw `.npy` copies are not tracked.

---

## Citation

This reconciliation module has no publication of its own.
The SVD-CEF secret-key-generation front end it builds on is described in:

```bibtex
@ARTICLE{9800701,
  author={Maksud, Ahmed and Hua, Yingbo},
  journal={IEEE Signal Processing Letters}, 
  title={Secret Key Generation by Continuous Encryption Before Quantization}, 
  year={2022},
  volume={29},
  number={},
  pages={1497-1501},
  keywords={Quantization (signal);Biometrics (access control);Security;Encryption;Communication system security;Signal to noise ratio;Sensitivity;Biometric security;continuous encryption;network security;quantization;secret key generation;wireless security},
  doi={10.1109/LSP.2022.3184253}}
```
