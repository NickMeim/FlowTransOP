args <- commandArgs(trailingOnly = TRUE)
v <- readBin(args[1], "double", n = file.size(args[1]) / 8, endian = "little")
d <- density(v, from = min(v), to = max(v), n = 512)
q <- quantile(v, c(.25, .5, .75), names = FALSE)
iqr <- q[3] - q[1]
write.csv(data.frame(r = d$x, density = d$y, q1 = q[1], median = q[2], q3 = q[3],
                     low = min(v[v >= q[1] - 1.5 * iqr]), high = max(v[v <= q[3] + 1.5 * iqr]),
                     n = length(v)), args[2], row.names = FALSE)
