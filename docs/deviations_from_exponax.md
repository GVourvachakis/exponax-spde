# Deviations from Exponax

## ETDRK for complex Fourier symbols

Exponax through 0.2.1 takes the real part of each ETDRK contour coefficient.
Kassam and Trefethen use the real-operator symmetry to justify this shortcut.
With dispersion or advection the weights can be complex. Discarding their
imaginary parts can reduce a nonlinear step to first order even when its
linear propagator is exact. A contour node can also cancel the argument
exactly, making the direct quotient singular.
[Kassam and Trefethen (2005)](https://doi.org/10.1137/S1064827502410633)

The private scalar ETDRK1–4 integrator uses Exponax's linear symbols and
nonlinear functions. Real modes keep Exponax 0.2.1's contour weights bit for
bit, with the original radius and node count. A wholly real symbol uses the
stock integrator directly. At complex modes the coefficients are formed
from the full complex φ functions using Taylor series near zero and
exponential quotients elsewhere. The exact additive kick and its covariance
are unchanged.
[Cox and Matthews (2002)](https://doi.org/10.1006/jcph.2002.6995),
[Klein and Roidot (2011)](https://doi.org/10.1137/100816663),
[Ashi, Cummings and Matthews (2009)](https://doi.org/10.1016/j.apnum.2008.03.039)

The correction is intended for scalar nonlinear complex-symbol drift,
including the Korteweg–de Vries and β-plane steppers. Linear advection–diffusion
already uses its exact propagator. The separate block-linear kernel already
keeps its complex weights.

With Exponax 0.2.1, `wrap_additive` warns for odd-derivative polynomial
steppers with complex symbols. Their order, contour radius and number of
nodes are unavailable as public attributes, so the wrapper retains the
supplied stock drift. Real-symbol wraps and linear-only wraps are unaffected.

The weekly upstream check exercises stock ETDRK4 on a nonlinear
Korteweg–de Vries fixture. Its strict expected failure becomes a failed
check when stock order reaches 3.8, prompting review of the upstream fix.
The local correction is removed one minor release after Exponax publishes
a fixed release.
