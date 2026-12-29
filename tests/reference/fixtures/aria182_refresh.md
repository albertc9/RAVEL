# Aria 1.8.2 refresh fixture

Generated from the hidden-Dense chain of `test_hidden_dense.py` with the code of
commit `429f8aa`, which is Aria 1.8.2, using the public `convert()` API, KU5P at
5 ns, P8/D4, C verification with 8 samples. The ZIP is the actual schema-10 generated
source project; it contains no vendor outputs. Its constant matrices share whole
terms only, its second convolution records an arithmetic schedule, and its Dense
matrix stage builds two products per multiplier from the operand types. The
regression checks that a later generation refreshes it to the same design files
and that the result stays bit-exact.
