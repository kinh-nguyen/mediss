# Poisson regression practical: install check.
# Run this script once, at least two days before the session, on the laptop you
# will bring. It installs the packages, then fits one tiny model to show that
# your computer can compile Stan models. The whole run takes 5 to 15 minutes.
#
# Before running it you need a C++ toolchain:
#   Windows: install Rtools for your R version from https://cran.r-project.org/bin/windows/Rtools/
#   macOS:   open the Terminal and run  xcode-select --install
#   Linux:   install the build-essential (or equivalent) package
# Full instructions: https://github.com/stan-dev/rstan/wiki/RStan-Getting-Started

pkgs <- c("brms", "ggplot2", "loo", "sf", "spdep", "spData")
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) install.packages(missing)

library(brms)
test_data <- data.frame(y = rpois(20, 3))
fit <- brm(y ~ 1, data = test_data, family = poisson(),
           chains = 2, iter = 500, refresh = 0, seed = 1)

if (inherits(fit, "brmsfit")) {
  cat("\nAll good. Your laptop is ready for the Poisson regression practical.\n")
} else {
  cat("\nThe test model did not fit. Bring the error message to the lecturer before the session.\n")
}
