# Time integration schemes

- [ETDRK drift orders](noise_model.md#drift-order) describe the deterministic
  integration used with the stochastic increment.
- [Multiplicative Euler–Maruyama and Milstein](noise_model.md#multiplicative-noise-and-milstein)
  are available for periodic Allen–Cahn. Milstein needs trace-class noise.
- [Taming](noise_model.md#drift-order) controls the Allen–Cahn cubic and caps
  deterministic accuracy at order one.
- [Lie and Strang splitting](noise_model.md#exact-flow-allencahn-splitting)
  for Allen–Cahn use an exact reaction flow with additive noise.

::: exponax_spde.TamedPolynomialNonlinearFun
::: exponax_spde.TamingOrderWarning
::: exponax_spde.strang_split_step
