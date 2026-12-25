# Water-wave helper gates (#253)

Registered 23 December 2026 before implementation. W1–W5 are
deterministic. No random keys or accelerator runs are needed.

## Conventions

Use consistent units for height, water depth and wavelength. Define the
Ursell number as $HL^2/h^3$. For the limiting height use Fenton's equation
(32), with $x=L/h$, or Miche's $H/L=0.140\tanh(2\pi h/L)$.
Use cell data for one period without a duplicate endpoint. Interpolate
a zero up-crossing from the last nonpositive sample to the next
positive sample, including the wraparound segment.

Let $m$ be the elliptic parameter, $\kappa=2K(m)/L$, and
$s=4\kappa^2(3E/K-2+m)$. Use $c=b\bar u-ds$ and
$A=12m\kappa^2d/b$ for KdV. Use $c=(a+b\bar u)/(1+gs)$ and
$A=12m\kappa^2gc/b$ for BBM. Use
$u=\bar u+A\thinspace\mathrm{cn}^2(\kappa x|m)-(A/m)(E/K-1+m)$,
calculating $A/m$ directly.

## Gates

- W1. Use 20 logarithmically spaced parameters from 1e-6 to 0.1,
  19 linearly spaced from 0.15 to 0.95 and $m=1-10^{-j}$ for
  $j=2,\ldots,12$. Compare at 33 equally spaced arguments from $-3K$
  to $3K$ against 50-digit mpmath. Require maximum absolute error of
  cn² and E/K and relative error of K each at most 1e-14.
  Recover the quantities from the public cnoidal profile's crest
  and trough and the amplitude relation, with zero mean.
- W2. Fit check against these $(h/L,H/h)$ pairs from Williams (1981),
  Table 7. Maximum relative error 0.5%. Report the signed range of
  Miche's relative discrepancies separately as a diagnostic.

      0.032378 0.78591   0.040606 0.77545   0.048871 0.76546   0.057167 0.75585
      0.065487 0.74651   0.073826 0.73732   0.082176 0.72813   0.098895 0.70931
      0.115609 0.68940   0.132290 0.66822   0.148920 0.64593   0.165486 0.62284
      0.198411 0.57582   0.231071 0.52986   0.263505 0.48677   0.29576  0.44746
      0.32789  0.41218   0.40787  0.34044   0.56723  0.24816   0.80599  0.17500

- W3. With unit depth, $b=3/2$ and $d=1/6$, check
  $U=(16/3)mK^2$ with relative error at most 1e-12
  for $m$ in 0.01, 0.4, 0.9 and 0.9995, with $L=7$ and zero mean.
- W4. Use 161 periodic points and 8,192 ETDRK4 steps per period
  at zero supplied kicks. Use $b=1.5$, $d=g=1/6$ and $a=1$.
  Compare return in maximum norm divided by $|A|$ to 1e-8.
  Use the exact computed speed to set the period.

  | Equation | m | L | Mean |
  | --- | ---: | ---: | ---: |
  | KdV | 0.9 | 7 | 0 |
  | KdV | 0.9995 | 25 | 0.1 |
  | BBM | 0.6 | 9 | 0 |
  | BBM | 0.99 | 22 | 0 |
  | BBM | 0.9 | 15 | 0.2 |

- W5. Test $2.3\cos(kx+\phi)$ on a period of length 9 with
  161 samples, three waves, and phases 0, 0.37 and 1.6 radians.
  The number of waves is three, lengths sum to the period and each
  height lies between $2a\cos(k\Delta x/2)$ and $2a$, allowing
  1e-12 for round-off. An all-positive record has empty outputs.

[Fenton (1990), equation (32)](https://www.johndfenton.com/Papers/Fenton90a-Nonlinear-wave-theories-Original.pdf)
· [Williams (1981)](https://doi.org/10.1098/rsta.1981.0159)
· [Miche (1944), equation (55), p. 390](https://gallica.bnf.fr/ark:/12148/bpt6k1342208m/f390.item)
· [DLMF §22.20, arithmetic–geometric mean](https://dlmf.nist.gov/22.20).
