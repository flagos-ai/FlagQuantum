# Factorized chemistry

THC SELECT and address-selected Givens rotations belong in select_thc.py and
thc_rotations.py. Shared register arithmetic, phase gradients and QROM remain
Compiler responsibilities. Verify tests/reference/qualtran/test_select_thc.py,
test_thc_rotations.py and the complete test_thc_qrom.py consumer together.
Historical multiplexers package exports bind these same canonical classes.
