# Rates Quant Modelling 
This repo aims to illustrate the problem with some models used in practice 

# Constraints formulated the first generation of quant modelling
- Affine models like Vasicek, Hull-White, Heston were built to give a closed form for bond prices, a characteristic function via Riccati Equations, Swaptions via Jamshidian Trick.
- SABR : Asymptotic Expansion for  implied volatility.
- Quasi-Gaussian : A finite Markov State, So a low dimensional grid.

Each was selected because a calibration needs thousands of model prices, so these models might have gave up some realism for speed. Now the computational constraint has been relaxed greatly. What has remained is **identification**. the question now is : **Can the model's parameters actually be pinned down (uniquely recovered) fom data we have?** 

A model can be solved numerically at almost any complexity (quadruplet of params for SABR...) but it cannot be told apart from neighbouring models by the instruments the market quotes. The quoted market instruments may simply not contain enough information to distinguish your model from a nearby one with different parameters. We say the map from the param. vector to prices : $\theta \rightarrow P_{mkt}$ is flat or nearly flat in certain directions. for example : 
- **SABR** :$\beta \text{ vs. } \rho \text{ the correlation}$ : The parameter $\beta$ CEV exponent controlling the backbone (ATM vol) and the correlation $\rho$ are hard to separate, changing both together produces nearly the same quoted smile. The calibration surface is along a ridge, so data can't tell them apart.
- **LSV mixing weight** : The weight blending local vol. and stoc. vol is weakly identified, the quoted smile can be matched with many different mixes, so the data do not pin down the weight.

In each case the flatness is a property of the quoted instruments rather than of the optimiser, it is intrinsic to the information content of market quotes. The objective function is genuinely a flat valley.

So the binding constraint shifted from computation to identifying power of available market data.


# What Solvability of this generation of models provides :
- Prices are arbitrage free by construction, it is structural to the approach rather than a statistical reason. The structure guarantees it (positive definiteness, martingale conditions, consistent bond prices across maturities), relying on numerical fitting, arbitrage-freeness may only hold statistically rather than a structural theorem. Numerical/Simulation models can produce prices that violate static or dynamic no-arbitrage which opens the door to getting picked off especially in quasi-algorithmic markets.
- Errors bounded in advance : A closed form or expansion based method comes with analytic error bounds (truncation error of an asymptotic expansion, discretization error of a lattice, fourier inversion error...) We know how accurate the price is a priori.  

