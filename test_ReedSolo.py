"""
Reed-Solomon over GF(2^8): encode, corrupt one symbol, correct it.
This is the codec used for Slepian-Wolf reconciliation in lib/module_ECC_RCHM.py (RS_encode / RS_decode).
Alice's parity is the syndrome that lets Bob correct his mismatched copy back to Alice's.
"""

from lib import module_ReedSolo as RS

RS.init_tables()

k = 3  # message symbols (bytes)
nsym = 2  # parity symbols (n - k); corrects up to nsym // 2 errors
message = [0xAB, 0x34, 0xDE]

codeword = RS.rs_encode_msg(message, nsym)
print("message :", [hex(b) for b in message])
print("codeword:", [hex(b) for b in codeword])

received = list(codeword)
received[1] ^= 0x5A  # corrupt one symbol in transit
print("received:", [hex(b) for b in received])

synd = RS.rs_calc_syndromes(received, nsym)
print("syndromes:", synd, "(nonzero means an error is present)")

corrected_msg, corrected_ecc = RS.rs_correct_msg(received, nsym)
print("corrected:", [hex(b) for b in corrected_msg + corrected_ecc])
assert list(corrected_msg) == message
print("recovered the original message")
