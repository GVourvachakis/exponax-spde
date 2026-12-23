# Deviations from Exponax

## ETDRK for complex Fourier symbols

Exponax through 0.2.1 takes the real part of each ETDRK contour coefficient.
[Kassam and Trefethen (2005)](https://doi.org/10.1137/S1064827502410633)
justify the shortcut by real-operator symmetry. With dispersion or advection,
discarding the imaginary weights can reduce a nonlinear step to first order
even when its linear propagator is exact
([C1](https://github.com/GVourvachakis/exponax-spde/blob/d49aa890f298886e6428e86c706993e7fa8cc009/tests/test_stochastic/test_complex_etdrk.py#L104)).
A contour node can also cancel the argument of a direct quotient
([C3](https://github.com/GVourvachakis/exponax-spde/blob/d49aa890f298886e6428e86c706993e7fa8cc009/tests/test_stochastic/test_complex_etdrk.py#L149)).

The private scalar ETDRK1–4 integrator uses Exponax's linear symbols and
nonlinear functions. Real modes keep Exponax 0.2.1's contour weights bit for
bit, with the original radius and node count. A wholly real symbol uses the
stock integrator directly. At complex modes the coefficients use Taylor
series for φ near zero and exponential quotients elsewhere
([Cox and Matthews (2002)](https://doi.org/10.1006/jcph.2002.6995),
[Klein and Roidot (2011)](https://doi.org/10.1137/100816663),
[Ashi, Cummings and Matthews (2009)](https://doi.org/10.1016/j.apnum.2008.03.039)).
The stochastic step adds the exact finite-grid linear convolution.

[Stochastic Korteweg–de Vries](steppers/nonlinear.md#kortewegde-vries)
uses the correction. Its defaults differ from Exponax's
`KortewegDeVries` in three settings: `hyper_diffusivity=0` instead of
0.01, `order=4` instead of 2, and a conservative single-channel flux.
[β-plane quasi-geostrophic flow](steppers/nonlinear.md#beta-plane-quasi-geostrophic)
also uses the corrected drift. Linear advection–diffusion uses its exact propagator. The separate
block-linear kernel keeps its complex weights.

The cnoidal-wave check demonstrates spectral accuracy for an analytic
deterministic solution, while stochastic spatial rates depend on the
regularity of the noise.

With Exponax 0.2.1, `experimental.wrap_additive` warns for odd-derivative polynomial
steppers with complex symbols. Their order, contour radius and number of
nodes are unavailable as public attributes, so the wrapper retains the
supplied stock drift. Real-symbol wraps and linear-only wraps are unaffected.

The weekly upstream check exercises stock ETDRK4 on a nonlinear
Korteweg–de Vries fixture. Its strict expected failure becomes a failed
check when stock order reaches 3.8, prompting review of the upstream fix.
The local correction is removed one minor release after Exponax publishes
a fixed release.
