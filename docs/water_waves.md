# Water waves

**New in 0.7.0 (unreleased).** These deterministic helpers describe regular
waves of crest-to-trough height $H$ and wavelength $L$ in water of depth $h$.
Use any consistent units. The
[wave-theory tutorial](examples/water_wave_theories.ipynb) uses all of them
except the Benjamin–Bona–Mahony wave.

| Function | Result | Source |
| --- | --- | --- |
| `ursell_number` | $U_r=HL^2/h^3$ | Definition |
| `limiting_height` | Highest steady wave, `criterion="fenton"` or `"miche"` | [Fenton (1990), eq. 32](https://www.johndfenton.com/Papers/Fenton90a-Nonlinear-wave-theories-Original.pdf); [Miche (1944), eq. 55](https://gallica.bnf.fr/ark:/12148/bpt6k1342208m/f390.item) |
| `individual_waves` | Height and length of each wave in a periodic record | Zero up-crossings, linear interpolation |
| `kdv_cnoidal_wave` | Exact periodic Korteweg–de Vries wave and its speed | Formulas below |
| `bbm_cnoidal_wave` | Exact periodic Benjamin–Bona–Mahony wave and its speed | Formulas below |

Fenton's fit stays within 0.5% of the limiting heights computed by
[Williams (1981)](https://doi.org/10.1098/rsta.1981.0159). Miche's formula is
up to 12% higher in shallow water and agrees within 1% in deep water.

## Exact periodic waves

Let $m$ be the elliptic parameter, $K$ and $E$ the complete elliptic
integrals, $\kappa=2K/L$ and $s=4\kappa^2(3E/K-2+m)$. With spatial mean
$\bar u$, both waves have the form

$$
u=\bar u+A\left[\operatorname{cn}^2(\kappa(x-ct)\,|\,m)-\frac{E/K-1+m}{m}\right].
$$

| Equation | Speed $c$ | Height $A$ |
| --- | --- | --- |
| $u_t+b\,uu_x+d\,u_{xxx}=0$ | $b\bar u-ds$ | $12m\kappa^2d/b$ |
| $u_t+a\,u_x+b\,uu_x-g\,u_{xxt}=0$ | $(a+b\bar u)/(1+gs)$ | $12m\kappa^2gc/b$ |

For surface elevation in units of the depth and $\sqrt{h/g}$, use $b=3/2$ and
$d=1/6$ in the frame moving at $\sqrt{gh}$. The parameter then follows from
$U_r=\tfrac{16}{3}mK^2$. Use double precision when $m$ is close to 1.

The [registered checks](https://github.com/GVourvachakis/exponax-spde/blob/main/validation/preregistrations/issue-253.md)
compare the elliptic functions with 50-digit values and return each wave after
one period of the package's own steppers.

::: exponax_spde.water_waves.ursell_number
::: exponax_spde.water_waves.limiting_height
::: exponax_spde.water_waves.individual_waves
::: exponax_spde.water_waves.kdv_cnoidal_wave
::: exponax_spde.water_waves.bbm_cnoidal_wave
