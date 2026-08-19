# Photonic neural network simulator :)

Optical neural nets from meshes of Mach-Zehnder interferometers. How much hardware
imperfection can one absorb before it breaks!? :O The project is completly Pure NumPy, and the backward pass through the mesh was derived by hand (Wirtinger calculus), checked
against finite differences to 1e-10. Decompositions exact to 1e-15.

This is by no means new physics and is simply a reproduction of known physics (see references section). The goal to make something that is correct and is
checkable :D

```bash
pip3 install -r requirements.txt
python3 tests/test_core.py    # 16 checks, ~4 sec
./run_all.sh                  # ~6 min
```

## Function

The project requires a weight matrix as a a starting point. When run, it will take `W` factoring `W = UΣVᵀ`, turn each unitary into physical MZI phases (Clements or
Reck), then propogate a series of complex fields through the mesh. I also designed it to simulate phase error, imperfect couplers,
loss, thermal crosstalk, finite drivers, and shot noise. The simulator will reports its accuracy, and can also train the
phases directly, or calibrate against one simulated chip.

Task: sklearn digits, 16 modes to 24 to 10. 717 MZIs.

| | |
|---|---|
| Weights to mesh | 93.6% to 93.6%, error 3.7e-15 |
| Training phases directly | 96.0% :) |
| Phase error budget | 0.077 rad |
| Coupler error budget | 0.057 rad, and not trimmable |
| Loss budget | 0.10 dB/MZI raw, unbounded with gain calibration |
| Drivers | 6 bits floor |
| Calibrating one chip at 0.2 rad | 17.6% to 94.1% :D |

## Layout

```
photonic/
  mzi.py            MZI transfer matrix, imperfect couplers
  decomposition.py  Clements and Reck, reconstruction, topologies
  mesh.py           column-scheduled forward sim, crosstalk, quantisation, VJP
  layers.py         SVD layer (V mesh, attenuators, U mesh), modReLU, absorber
  network.py        coherent ONN, photodetection, backprop, imperfection model
  theory.py         error laws, phase-invariant matrix distance
  budget.py         insertion loss to photons per inference
  optim.py  data.py  train.py  storage.py
experiments/
  run_baseline.py    digital training, mapping to mesh, native phase training
  run_theory.py      error laws, controlled width scaling, crosstalk
  run_validation.py  reproduction of published results, driver resolution
  run_sweeps.py      phase, coupler, loss, shot noise, in-situ, size
  run_budget.py      accuracy at fixed laser power
  make_figures.py
tests/test_core.py   decomposition exactness, every gradient, the error laws
results/             raw JSON behind every figure
```

## Validation

Reproduces Burgwal 2017 <3 Haar unitaries want most MZIs near the cross state (more so as N
grows), imperfect couplers are unable to get there, so settings are functionnaly unreachable. 3.8% of MZIs at N=8,
18.7% at N=64.

![unreachable](figures/fig12_unreachable.png)

Thus it is essential for the calibration to re-optimize phases. This process kills ~90%. Unfortunatly, however the rest is irreducible
and grows with N. Which is what Hamerly 2022 fixes architecturally.

![achievable](figures/fig13_achievable_dac.png)

## Error law

```
r = σ·sqrt((2M+N)/N)   ->   σ√N (phase),  σ√(2(N-1)) (coupler)
```

`∂T/∂θ` and `∂T/∂φ` both have Frobenius norm 1; the mesh is unitary so it preserves each
kick. Good to 3.4% over 16x in N. Same for Clements and Reck. 

![error laws](figures/fig9_error_laws.png)

Tolerance falls as 1/√N. Six curves that fan out against σ collapse onto one when rescaled
by theory :D Design target is matrix fidelity.

![collapse](figures/fig10_collapse.png)

## Loss is a power problem

One gain calibration flattens accuracy out to 1 dB/MZI. The damage was the activation
threshold drifting. What kills it is photons. Clements holds 93% to 0.4 dB/MZI; Reck is at
67% by 0.3, because twice the depth is twice the dB. Pick Clements for the link budget.

![link budget](figures/fig4_link_budget.png)

## Calibration beats robustness

Noise-aware training gives 9%. Calibrating the actual chip gets back everything :) Crosstalk
is deterministic, so it goes too: 51.8% to 94.7% at γ=0.12.

![in situ](figures/fig6_in_situ.png)

Bug I caught: plain Frobenius distance overstates correlated error 4x, because much of it is
a global phase the detectors can't see. Now `min_φ ‖e^{iφ}A − B‖_F`.

## Limitations

This project is monochromatic, has never been checked against a real chip, and O(N⁴) build (fine to N≈64).
The crosstalk kernel is also predominantly an educated guess. Sweeps use modReLU, and the loss result is really
an activation result, so that's load-bearing. Natrually the 16-64 modes on 10 classes won't beat a standard GPU, and the scaling laws transfer :P

## Refferences

- Shen, Y. et al. Deep learning with coherent nanophotonic circuits. *Nature Photonics* **11**, 441-446 (2017). Architecture.
- Clements, W. R. et al. Optimal design for universal multiport interferometers. *Optica* **3**, 1460-1465 (2016). Rectangular mesh.
- Reck, M., Zeilinger, A., Bernstein, H. J. & Bertani, P. Experimental realization of any discrete unitary operator. *Phys. Rev. Lett.* **73**, 58 (1994). Triangular mesh.
- Burgwal, R. et al. Using an imperfect photonic network to implement random unitaries. *Optics Express* **25**, 28236-28245 (2017). Unreachable splitting ratios.
- Hamerly, R. et al. Asymptotically fault-tolerant programmable photonics. *Nature Communications* **13** (2022). Residual error vs mesh size.

MIT LICENSE :D
