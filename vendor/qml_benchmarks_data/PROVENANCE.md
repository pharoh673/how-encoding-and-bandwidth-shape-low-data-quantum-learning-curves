# Vendored qml-benchmarks data generators

Source: https://github.com/XanaduAI/qml-benchmarks
Commit: 95e5a07e8e9e75ba7e24e67fb32b030112a1309a (the commit checked out in C:\Users\Final\qml_benchmarks_pkg)
Files:  src/qml_benchmarks/data/hidden_manifold.py, src/qml_benchmarks/data/two_curves.py
License: Apache-2.0 (LICENSE copied verbatim from the repository)

The two .py files are byte-identical to the upstream files at that commit (LF line endings).
They are not modified. qlowdata/data.py loads them by file path (the folder is named qml_benchmarks_data so it can never shadow the qml_benchmarks package installed in the venv) and calls them under a fixed `np.random.seed(...)`,
saving and restoring NumPy's global RNG state around the call.

SHA256 (also checked by scripts/verify_env.py):
b269787d47d0f2a04bb397c8e4649ff576eef354882361cecb5a3e2faef3ca4b  hidden_manifold.py
4290f5359030bc10388044e2ecb3010343c6a75ac7879d0a021ac0f68b45bff0  two_curves.py
1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6  LICENSE
