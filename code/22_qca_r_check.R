# Step 22: cross-check of the Python fsQCA engine (step 21) with the R QCA package.
# Reads output/results/qca_calibrated_data.csv, recomputes necessity, the SAVE truth table and
# the intermediate solution, and writes output/results/qca_r_crosscheck.csv.
suppressMessages(library(QCA))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
res <- file.path(normalizePath(file.path(here, "..")), "output", "results")

d <- read.csv(file.path(res, "qca_calibrated_data.csv"))
C <- c("PHOTO", "POS", "STAGE", "VICIN", "IMMED")  # primary 5-condition set
py_nec <- read.csv(file.path(res, "qca_necessity.csv"))
py_nec <- py_nec[py_nec$outcome == "SAVE", ]
py_tt <- read.csv(file.path(res, "qca_truth_table_save.csv"), colClasses = c(configuration = "character"))
py_sol <- read.csv(file.path(res, "qca_solutions.csv"))
py_sol <- py_sol[py_sol$spec == "primary" & py_sol$outcome == "SAVE" & py_sol$solution_type == "intermediate", ]

out <- list()
add <- function(item, key, py, r) {
  out[[length(out) + 1]] <<- data.frame(item = item, key = key, python = py, r = r,
                                        abs_diff = abs(py - r), stringsAsFactors = FALSE)
}

# necessity (present conditions)
nec <- pof(d[, C], d$SAVE, relation = "necessity")$incl.cov
for (cn in C) {
  p <- py_nec[py_nec$cond == cn, ]
  add("necessity_consistency", cn, p$consistency, nec[cn, "inclN"])
  add("necessity_coverage", cn, p$coverage, nec[cn, "covN"])
  add("necessity_RoN", cn, p$RoN, nec[cn, "RoN"])
}

# truth table
tt <- truthTable(d, outcome = "SAVE", conditions = C, incl.cut = .80, pri.cut = .65, n.cut = 20)
rt <- tt$tt
rt$configuration <- apply(rt[, C], 1, function(x) paste(x, collapse = ""))
for (i in seq_len(nrow(rt))) {
  p <- py_tt[py_tt$configuration == rt$configuration[i], ]
  add("truth_table_n", rt$configuration[i], p$n, as.numeric(rt$n[i]))
  add("truth_table_incl", rt$configuration[i], p$incl, as.numeric(rt$incl[i]))
  add("truth_table_PRI", rt$configuration[i], p$PRI, as.numeric(rt$PRI[i]))
  add("truth_table_OUT", rt$configuration[i], p$sufficient, as.numeric(rt$OUT[i] == "1"))
}

# intermediate solution
mi <- minimize(tt, include = "?", dir.exp = "~STAGE,VICIN,IMMED")
r_paths <- mi$i.sol$C1P1$solution[[1]]
norm <- function(x) paste(sort(strsplit(gsub(" ", "", x), "\\*")[[1]]), collapse = "*")
r_norm <- sapply(r_paths, norm)
py_norm <- sapply(py_sol$path[py_sol$path != "SOLUTION"], norm)
# tied minimal models: python counts them in n_models; R keeps them inside C1P1$solution
# (mi$i.sol itself lists chart areas C1P1/C1P2/..., not models)
py_nmodels <- py_sol$n_models[!is.na(py_sol$n_models)][1]
add("n_intermediate_models", "SAVE", py_nmodels, length(mi$i.sol$C1P1$solution))
add("n_paths", "SAVE", length(py_norm), length(r_norm))
for (pn in union(py_norm, r_norm)) {
  inpy <- pn %in% py_norm
  inr <- pn %in% r_norm
  add("path_present", pn, as.numeric(inpy), as.numeric(inr))
  if (inpy && inr) {
    # R expression in the same literal order as the original string
    expr <- r_paths[r_norm == pn][1]
    f <- pof(paste0(expr, " -> SAVE"), data = d)$incl.cov
    p <- py_sol[sapply(py_sol$path, function(z) z != "SOLUTION" && norm(z) == pn), ]
    add("path_consistency", pn, p$cons, f[1, "inclS"])
    add("path_PRI", pn, p$PRI, f[1, "PRI"])
    add("path_raw_coverage", pn, p$raw_coverage, f[1, "covS"])
  }
}
u <- Reduce(pmax, lapply(r_paths, function(e) as.numeric(compute(e, data = d))))
f <- pof(u, d$SAVE, relation = "sufficiency")$incl.cov
ps <- py_sol[py_sol$path == "SOLUTION", ]
add("solution_consistency", "SAVE", ps$solution_cons, f[1, "inclS"])
add("solution_coverage", "SAVE", ps$solution_cov, f[1, "covS"])

res_df <- do.call(rbind, out)
res_df$match <- res_df$abs_diff < 1e-3
write.csv(res_df, file.path(res, "qca_r_crosscheck.csv"), row.names = FALSE)
cat("R QCA version:", as.character(packageVersion("QCA")), "\n")
cat("items:", nrow(res_df), " matching (|diff| < 1e-3):", sum(res_df$match), "\n")
print(res_df[!res_df$match, ], row.names = FALSE)
cat("R intermediate paths:", paste(r_paths, collapse = " + "), "\n")
