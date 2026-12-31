args <- commandArgs(trailingOnly=TRUE)
n <- as.integer(args[1])
series <- as.integer(args[2])
m <- 16L
w <- 21L
x <- matrix(readBin(args[3], "double", n*m*series, endian="little"), nrow=m)
# Independent base R implementation. Prefixes restart at each series.
rolling <- function(v) {
    cs <- c(0, cumsum(v))
    cs[(w+1):(n+1)] - cs[1:(n-w+1)]
}
run <- function() {
    out <- matrix(0, 4, series*(n-w+1))
    for (i in seq_len(series)) {
        block <- x[, (i-1)*n+seq_len(n)]
        q <- apply(block, 1, rolling) / w
        u <- (apply(block*block, 1, rolling) - w*q*q)/(w*(w-1))
        a <- rowMeans(q)
        b <- rowMeans(u)
        d <- rowSums((q-a)^2)/(m-1)
        total <- b+(1+1/m)*d
        stopifnot(all(is.finite(total)), all(u>=0), all(b>0))
        out[, (i-1)*(n-w+1)+seq_len(n-w+1)] <- rbind(a,b,d,total)
    }
    out
}
for (i in 1:12) {
    start <- Sys.time()
    y <- run()
    elapsed <- as.numeric(difftime(Sys.time(), start, units="secs"))
    if (i>3) cat(sprintf("%.17g\n", elapsed*1000))
}
writeBin(as.vector(y), args[4], endian="little")
