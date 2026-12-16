# Poisson regression and GLM: R material

Files for the group work in R.

- install-check.R: run once before the course. It installs brms and the other packages and checks that a model compiles. On Windows install Rtools first; on macOS install the Xcode command line tools (xcode-select --install).
- practical.R: the script for the group work. Replace every ___ with your own code.
- cvd-migrants.csv: fictitious deaths and person years from cardiovascular disease by migrant status and age group.
- dose-cohort.csv: cancer cases and person years by dose group in three cohorts.

Keep all four files in one folder and set it as the working directory (RStudio: Session > Set Working Directory > To Source File Location).

The folder fits holds the four brms models that practical.R fits, already estimated. Keep it next to practical.R: brm() with file = "fits/..." then loads a stored model in seconds instead of compiling and sampling it. If your formula, data or priors differ from the stored model, brms fits it again.
