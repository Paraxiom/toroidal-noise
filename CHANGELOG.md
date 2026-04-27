# Changelog

## 0.2.0 — 2026-04-27

### Added
- `effective_gamma(gamma, grid_n, alpha)` — public function exposing the
  phenomenological spectral-gap-to-dephasing mapping
  `γ · λ₁ / (λ₁ + α)` independently of the `toroidal_dephasing` Kraus
  construction. Composing it with `dephasing(...)` is the recommended
  pattern when the reader should see the parameterization explicitly.

### Changed
- **`toroidal_dephasing` now delegates to `dephasing(effective_gamma(...))`**
  rather than reconstructing Kraus operators in-place. Output is identical;
  the architecture is cleaner and the delegation contract is verified by
  test.
- **Documentation reframed as phenomenological.** README, lib.rs docs, and
  Cargo.toml description no longer describe the spectral-gap-to-dephasing
  mapping as a derivation from physical first principles. It is presented
  as a tunable parameterization for studying lattice-geometry-dependent
  dephasing in simulations; `alpha` is documented as a knob, not a
  calibrated coupling. A "Limitations and caveats" section has been added.

### Removed
- Citation to Zenodo DOI 10.5281/zenodo.18516477. That DOI refers to a
  separate work in language-model logit-bias research and was not an
  appropriate reference for a quantum-noise channel.
- Implicit physics claims around "noise suppression" framing. The same
  mathematical content is preserved but described as a parameter mapping,
  not an effect.

### Notes
- All previous behavioral tests pass against the delegated implementation.
- Sibling release: [`pennylane-toroidal-noise`](https://pypi.org/project/pennylane-toroidal-noise/0.2.0/)
  v0.2.0 (Python, delegates to `qml.PhaseDamping`).

## 0.1.0 — 2026-02-19

Initial release. Single-qubit dephasing, amplitude damping, depolarizing,
and toroidal-dephasing channels with self-implemented Kraus operators.
