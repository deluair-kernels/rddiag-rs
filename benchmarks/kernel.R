args <- commandArgs(TRUE)
data <- read.csv(args[1], colClasses="numeric")
h <- as.numeric(args[2])
start <- proc.time()[3]
u <- data$x/h
active <- abs(u)<1
y <- data$y[active]
u <- u[active]
w <- 1-abs(u)
d <- as.numeric(u>=0)
X <- cbind(1,d,u,d*u)
fit <- lm.wfit(X,y,w)
bread <- chol2inv(qr.R(fit$qr))
tau <- fit$coefficients[2]
se <- sqrt(sum((drop(X %*% bread[,2])*w*fit$residuals)^2))
elapsed <- (proc.time()[3]-start)*1000
cat(sprintf("%.17g %.17g %.17g %d\n", elapsed,tau,se,length(y)))
