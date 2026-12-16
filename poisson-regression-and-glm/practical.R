# Poisson Regression and GLM: student script for Group work 3, 4 and 5.
#
# Put this script, cvd-migrants.csv and dose-cohort.csv in the same folder, and
# set that folder as the working directory
# (RStudio: Session > Set Working Directory > To Source File Location).
# Replace every ___ with your own code and run the script one block at a time.
#
# Each brms model compiles once, which takes about a minute. The file = argument
# stores the fitted model in the folder fits, so running the line again is instant.

library(brms)
library(ggplot2)
options(brms.file_refit = "on_change")  # refit only when the model or data change
dir.create("fits", showWarnings = FALSE)

fit_args <- list(chains = 4, iter = 2000, warmup = 1000, cores = 4,
                 seed = 2026, refresh = 0)

# Priors. The intercept is a log rate per person year. A rate of 1 per 1,000
# person years is log(0.001), about -6.9.
pri <- c(prior(normal(-7, 3), class = "Intercept"),
         prior(normal(0, 2.5), class = "b"))

# ===========================================================================
# Group work 3. From likelihood to a fitted Poisson model
# ===========================================================================

# Step 1. Likelihood of lambda when we observed k = 4 events
lambda <- seq(0.1, 12, by = 0.1)
lik <- dpois(___, lambda)
plot(lambda, lik, type = "l", xlab = "lambda", ylab = "Likelihood of lambda given k = 4")
lambda[which.max(lik)]

# Step 2. CVD deaths among migrants and non migrants
cvd <- read.csv("cvd-migrants.csv")
cvd   # migrant 1 = yes; age70 1 = aged 70 or more; deaths; py person years

# Crude rate ratio, migrants against non migrants
with(cvd, (sum(deaths[migrant == 1]) / sum(py[migrant == 1])) /
          (sum(deaths[migrant == 0]) / sum(py[migrant == 0])))

# Step 3. Maximum likelihood with glm: crude, then adjusted for age
m_crude_ml <- glm(deaths ~ migrant + offset(log(py)), family = poisson(), data = cvd)
exp(coef(m_crude_ml))
m_adj_ml <- glm(___, family = poisson(), data = cvd)
exp(cbind(RR = coef(m_adj_ml), confint.default(m_adj_ml)))

# Step 4. Likelihood ratio test for migrant status, given age
m_age_ml <- glm(deaths ~ age70 + offset(log(py)), family = poisson(), data = cvd)
anova(m_age_ml, m_adj_ml, test = "Chisq")

# Step 5. The adjusted model in brms
m_cvd <- do.call(brm, c(list(
  formula = deaths ~ migrant + age70 + offset(log(py)),
  data = cvd, family = poisson(), prior = pri,
  file = "fits/cvd-adj"), fit_args))
exp(fixef(m_cvd)[, c("Estimate", "Q2.5", "Q97.5")])

# ===========================================================================
# Group work 4. Dose and cancer rates in three cohorts
# ===========================================================================

d <- read.csv("dose-cohort.csv")
str(d)
# dose: dose group 1 (lowest) to 8 (highest); obs: observed cases;
# py: person years; kohort: 1, 2 or 3 (the column exp is not used today)

# Step 1. Pool the cohorts and fill the worksheet table
tab <- aggregate(cbind(obs, py) ~ dose, data = d, FUN = sum)
tab$rate <- ___                                # rate per 100,000 person years
tab$rr   <- tab$rate / tab$rate[tab$dose == 1] # rate ratio against dose 1
print(tab, digits = 3)

# Step 2. Dose as a factor, person years as the exposure
m_cat <- do.call(brm, c(list(
  formula = obs ~ factor(dose) + offset(___),
  data = d, family = poisson(), prior = pri,
  file = "fits/dose-cat"), fit_args))
exp(fixef(m_cat)[-1, c("Estimate", "Q2.5", "Q97.5")])

# Step 3. Dose as a linear term, adjusted for cohort. We use this model again in Group work 5.
m_lin_adj <- do.call(brm, c(list(
  formula = ___,
  data = d, family = poisson(), prior = pri,
  file = "fits/dose-lin-cohort"), fit_args))
exp(fixef(m_lin_adj)["dose", c("Estimate", "Q2.5", "Q97.5")])

# Step 4. Compare the mean and the variance of the counts
mean(d$obs)
var(d$obs)

# ===========================================================================
# Group work 5. Negative binomial refit and checks
# ===========================================================================

# Step 1. The same model as m_lin_adj with a negative binomial outcome
m_nb <- do.call(brm, c(list(
  formula = obs ~ dose + factor(kohort) + offset(log(py)),
  data = d, family = ___,
  prior = c(pri, prior(gamma(2, 0.1), class = "shape")),
  file = "fits/dose-lin-cohort-nb"), fit_args))
exp(fixef(m_nb)["dose", c("Estimate", "Q2.5", "Q97.5")])

# Step 2. Posterior predictive checks: each point is an observed count, each bar
# the range of counts the model simulates for that row.
outside <- function(fit) {   # share of observed counts outside the 95% predictive interval
  pred <- posterior_predict(fit)
  lo <- apply(pred, 2, quantile, 0.025); hi <- apply(pred, 2, quantile, 0.975)
  y <- fit$data[[1]]
  mean(y < lo | y > hi)
}
pp_check(m_lin_adj, type = "intervals") + ggtitle("Poisson")
pp_check(___, type = "intervals") + ggtitle("Negative binomial")
outside(m_lin_adj)   # about 5% is what a good model leaves outside
outside(___)

# Step 3. Compare the two models by leave one out cross validation
loo_compare(list(Poisson = loo(m_lin_adj), NB = loo(___)))
