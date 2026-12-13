# Large data files

The repository holds the programs, the small data and certificate files they read and write, and the saved outputs.
Twenty-eight larger binary files (about 405 MB in all; the largest is 51 MB) are not in the repository. They are in the
data archive `linearizing_ha_models_data.zip` of the Zenodo record of this text. The same file is attached to the GitHub release v1.0 of this repository. The archive's paths start with
`code/data/`, so unpacking it at the repository root puts every file where the programs look for it:

    python3 -I -B -c "import zipfile; zipfile.ZipFile('linearizing_ha_models_data.zip').extractall('.')"

All files are numpy `.npz` archives of plain numeric arrays (and one-line text labels); they load with
`numpy.load(path, allow_pickle=False)`. No program needs pickle.

Every command in `README.md` under "How to check", and every command in `code/README.md` not marked "needs the data
archive", runs without these files.

## Which programs need which files

| File (path in the archive and in the repository) | Size (bytes) | md5 | Read by | Written by | Statements |
|---|---|---|---|---|---|
| `code/data/transversality_centre_rho090.npz` | 17349954 | 82496e53eb6a001eae3bc70ba2ac7d90 | `transversality/kernel_enclosure.py`, `cell_sweep.py`, `combine_cells.py`, `float_spot_check.py` | `transversality/centre_egm.py` (floating point; any centre that passes the exact checks certifies) | Propositions 44, 45 |
| `code/data/transversality_residual_rho090_sup.npz` | 17273860 | 0d45bcf8a245471f1dd91322181ed87e | `transversality/float_spot_check.py` | `transversality/combine_cells.py` | Proposition 45 (combined cell bounds) |
| `code/data/transversality/centre_nz401_na2400_p3.npz` | 15422754 | 57460352f511ea9c255316aed40045c7 | `transversality/elayer_float.py` | `transversality/centre_egm.py` | floating-point (T) margins of Section 9 |
| `code/data/transversality_centre_rho092.npz` | 17992354 | 262a2a02baa244084b9c4adfec43f136 | `transversality_rho/kernel_enclosure.py`, `cell_sweep*.py`, `combine_cells*.py` (environment variable `CENTRE`) and `elayer_float.py` | `transversality_rho/centre_egm.py` | Proposition 46 |
| `code/data/transversality_centre_rho093.npz` | 17992354 | 3b93bc22b89bf4be774e99252309e909 | as above | as above | Proposition 47 |
| `code/data/transversality_centre_rho094.npz` | 17992354 | 49b47f0c06b5ef6d60de7ce8681e37c9 | as above | as above | Proposition 48 |
| `code/data/transversality_centre_rho095.npz` | 17349954 | 2fbab833f5238877d08ec076e21aeee4 | as above | as above | Proposition 49 |
| `code/data/transversality_centre_rho096.npz` | 17992354 | 6b6b76726f290f17c1c4ea9c0f3edfe9 | as above | as above | Proposition 50 |
| `code/data/transversality_centre_rho097.npz` | 51304354 | 4936e50d533b7ec38e9b0583605459ba | as above | as above | Proposition 51 |
| `code/data/transversality_residual_rho092_sup.npz` | 17913860 | cae92ac50b858b062fc415b074b8cbc1 | none (saved certificate) | `transversality_rho/combine_cells.py` | Proposition 46 |
| `code/data/transversality_residual_rho093_sup.npz` | 17913860 | 9f4f21c4300f3110975a04607fa29a13 | none (saved certificate) | `transversality_rho/combine_cells.py` | Proposition 47 |
| `code/data/transversality_residual_rho094_sup.npz` | 17913860 | 8df03b3f0fc5e27e9b26ef5666d1f918 | none (saved certificate) | `transversality_rho/combine_cells.py` | Proposition 48 |
| `code/data/transversality_residual_rho095_sup.npz` | 17913860 | ae3223cd3093867abeeffc2a374fa761 | none (saved certificate) | `transversality_rho/combine_cells.py` | Proposition 49 |
| `code/data/transversality_residual_rho096_sup.npz` | 35827460 | 62058ccd08125879e6ddee7e9c55aec6 | none (saved certificate) | `transversality_rho/combine_cells.py` | Proposition 50 |
| `code/data/transversality_residual_rho097_sup.npz` | 51187460 | ba58ae65ce5f1845edeb687d0e2d125f | none (saved certificate) | `transversality_rho/combine_cells_offset.py` | Proposition 51 |
| `code/data/grid_invertibility/W1J_DF.npz` | 20577878 | 3c2d9a62ef42b46bc0c2fca78baf446b | `grid_invertibility/closing_test.py`, `grid_invertibility_l1_l2/l1_closing.py`, `adapted_norm_bound.py`, `adapted_norm_float.py` | `grid_invertibility/jacobian_enclosure.py` | Proposition 23, Corollary 24, Theorem 35, Corollary 37 |
| `code/data/grid_invertibility/J.npz` | 10336627 | 44ede1f33ff60b00a53410ca9e7a5851 | none (its md5 is recorded by `closing_test.py` when present) | `grid_invertibility/jacobian_enclosure.py` | Proposition 23 (the enclosure of J) |
| `code/data/grid_invertibility/W1J_KJ.npz` | 9836681 | 7be80107ddba787c8d2094e80c555890 | none (saved enclosure) | `grid_invertibility/jacobian_enclosure.py` | Proposition 23 (window lemma form of rho_N) |
| `code/data/grid_invertibility/W1J_F_blk0.npz` | 1522779 | 07936e4099d2dafad5f93bdb7659e45c | none (saved enclosure of the fake-news matrix, columns 0-99) | `grid_invertibility/jacobian_enclosure.py` | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk1.npz` | 1524412 | 7f36f13c8005533dfe5cb4d3894e8b6f | as above (columns 100-199) | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk2.npz` | 1523998 | 0ac4c1712d6c31f44fa78e57c7597e1b | as above | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk3.npz` | 1524306 | dcce4ab2740fc8534020693f8427e565 | as above | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk4.npz` | 1524728 | feee2788ea611adbecfb4e13ad7ee93b | as above | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk5.npz` | 1523588 | 5aebc8f13699732b69496c9bcf242298 | as above | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk6.npz` | 1524867 | 821693d8d69c1bcdf6115975162e66a4 | as above | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk7.npz` | 1523922 | 6d6e5bdc396c7b5661f4e2c75bdcce97 | as above | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk8.npz` | 1524253 | a05ff771b919d47a35d6d2033adf5e60 | as above | as above | Proposition 23 |
| `code/data/grid_invertibility/W1J_F_blk9.npz` | 1524589 | 6ad7ff9af4f465fb434a0b47bb7fed04 | as above (columns 900-999) | as above | Proposition 23 |

The grid-economy files above can also be regenerated from the repository alone with
`python3 -I -B code/grid_invertibility/jacobian_enclosure.py` (about 5 minutes; a different BLAS or mathematical
library can change the last bits of the enclosures, not their validity). The centres of the (T) certificates are
floating-point fixed points: a regenerated centre differs in the last bits and certifies equally if it passes the
exact checks of `combine_cells.py`; the certificates in `code/data/transversality_*.json` are for the stored centres.

## Not stored anywhere

The kernel and sweep arrays of the (T) certificates (0.1 to 0.7 GB each, about 6 GB in all) are not stored; the
commands in `code/README.md` regenerate them in `code/data/transversality/` and `code/data/transversality_rho/`
(about 15 to 25 core-minutes per value of rho).
