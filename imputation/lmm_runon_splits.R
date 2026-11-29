#!/usr/bin/env Rscript

# Usage:
# Rscript lmm_runon_splits.R --splits_dir /path/to/run_root/data_splits --rate 10 --out_dir /path/to/run_root/data_splits

suppressPackageStartupMessages({
  if (!requireNamespace("optparse", quietly = TRUE)) install.packages("optparse", repos = "https://cloud.r-project.org")
  if (!requireNamespace("data.table", quietly = TRUE)) install.packages("data.table", repos = "https://cloud.r-project.org")
  if (!requireNamespace("lme4", quietly = TRUE)) install.packages("lme4", repos = "https://cloud.r-project.org")
  library(optparse)
  library(data.table)
  library(lme4)
})

option_list <- list(
  make_option(c("--splits_dir"), type="character", default="data_splits",
              help="Base directory containing test_frac_* subfolders with train_split_*.csv"),
  make_option(c("--rate"), type="integer", default=10,
              help="Test fraction rate selecting subfolder test_frac_{rate} (e.g., 10)"),
  make_option(c("--splits"), type="character",
              help="Comma-separated split IDs. By default read every training split in the rate folder."),
  make_option(c("--source"), type="character", help="Source map name for a single directed pair"),
  make_option(c("--target"), type="character", help="Target map name for a single directed pair"),
  make_option(c("--out_dir"), type="character", default="linear_models_outputs",
              help="Output base directory for per-model imputation CSVs")
)
opt <- parse_args(OptionParser(option_list=option_list))
splits_dir <- opt$splits_dir
rate <- opt$rate
out_dir <- opt$out_dir
if (is.null(opt$source) != is.null(opt$target) ||
    (!is.null(opt$source) && identical(opt$source, opt$target))) {
  stop("Supply both --source and --target for a distinct pair, or omit both.")
}

selected_pair <- !is.null(opt$source)

tf_dir <- file.path(splits_dir, sprintf("test_frac_%d", rate))
if (!dir.exists(tf_dir)) {
  stop(sprintf("Folder not found: %s", tf_dir))
}
selected_splits <- opt[["splits"]]
if (is.null(selected_splits)) {
  split_files <- list.files(tf_dir, pattern="^train_split_.*\\.csv$", full.names=TRUE)
} else {
  if (!grepl("^[1-9][0-9]*(,[1-9][0-9]*)*$", selected_splits)) stop("Invalid --splits list")
  split_ids <- unique(strsplit(selected_splits, ",", fixed=TRUE)[[1]])
  split_files <- file.path(tf_dir, sprintf("train_split_r%d_s%s.csv", rate, split_ids))
  missing_files <- split_files[!file.exists(split_files)]
  if (length(missing_files)) stop("Missing training split: ", missing_files[1])
}
if (!length(split_files)) {
  stop(sprintf("No train_split_*.csv files in %s", tf_dir))
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

for (csv_path in split_files) {
  dat <- data.table::fread(csv_path, data.table = FALSE)

  # Identify score/map columns
  score_cols <- grep("_score$", names(dat), value = TRUE)
  sources <- targets <- score_cols
  if (selected_pair) {
    sources <- paste0(opt$source, "_score")
    targets <- paste0(opt$target, "_score")
    if (!all(c(sources, targets) %in% score_cols)) stop("Requested map missing in ", csv_path)
  }
  if (length(score_cols) < 2) next

  if ("str_aa_mut" %in% names(dat)) dat$str_aa_mut <- as.factor(dat$str_aa_mut)
  if ("domain" %in% names(dat))     dat$domain     <- as.factor(dat$domain)

  # Split number
  split_num <- sub(".*_s([0-9]+)\\..*", "\\1", basename(csv_path))

  # Output dir for this split
  out_split_dir <- file.path(out_dir, sprintf("linear_model_output_%d", rate), sprintf("split_%s", split_num))
  dir.create(out_split_dir, recursive = TRUE, showWarnings = FALSE)

  # Identify non-numeric columns (excluding score/se columns)
  non_numeric_cols <- c()
  for (col in names(dat)) {
    if (!grepl("_score$|_se$", col) && !is.numeric(dat[[col]])) {
      non_numeric_cols <- c(non_numeric_cols, col)
    }
  }
  # Always include these specific columns if they exist
  important_cols <- c("hgvs_pro", "domain", "str_aa_mut", "aa_pos")
  non_numeric_cols <- unique(c(non_numeric_cols, intersect(important_cols, names(dat))))

  # Loop over ordered pairs
  for (from_col in sources) {
    for (to_col in targets) {
      if (from_col == to_col) next

      # Train on rows with both observed
      train_idx <- !is.na(dat[[from_col]]) & !is.na(dat[[to_col]])
      if (!selected_pair && !any(train_idx)) next
      train_data <- dat[train_idx, , drop = FALSE]

      # Predict only for rows where target is missing but source present
      pred_idx <- is.na(dat[[to_col]]) & !is.na(dat[[from_col]])
      if (!selected_pair && !any(pred_idx)) next
      newdata <- dat[pred_idx, , drop = FALSE]

      # Ensure numeric for modeling
      train_data[[from_col]] <- as.numeric(train_data[[from_col]])
      train_data[[to_col]]   <- as.numeric(train_data[[to_col]])
      newdata[[from_col]]    <- as.numeric(newdata[[from_col]])

      # Define SE columns for this pair
      from_se <- paste0(sub("_score$", "", from_col), "_se")
      to_se <- paste0(sub("_score$", "", to_col), "_se")

      # Define columns to keep for output
      keep_cols <- c(non_numeric_cols, from_col, to_col)
      if (from_se %in% names(dat)) keep_cols <- c(keep_cols, from_se)
      if (to_se %in% names(dat)) keep_cols <- c(keep_cols, to_se)
      keep_cols <- intersect(keep_cols, names(dat))  # Only existing columns

      fits <- list(
        basic_linear = function() lm(as.formula(paste(to_col, "~", from_col)), data = train_data),
        oneparam_linear = function() nls(as.formula(paste(to_col, "~ 1 - B*(1 -", from_col, ")")),
                                         start = list(B = 1), data = train_data)
      )
      if (selected_pair || "domain" %in% names(dat)) {
        fits$full_interaction_linear <- function() {
          lm(as.formula(paste(to_col, "~", from_col, "*domain")), data = train_data)
        }
      }
      if (selected_pair || all(c("domain", "str_aa_mut") %in% names(dat))) {
        fits$full_interaction_mixed <- function() {
          lmer(as.formula(paste(to_col, "~", from_col, "*domain + (1 | str_aa_mut)")),
               data = train_data, REML = TRUE)
        }
        fits$mixed_random <- function() {
          lmer(as.formula(paste(to_col, "~", from_col, "+ domain + (1 +", from_col, "| str_aa_mut)")),
               data = train_data, REML = TRUE)
        }
      }

      for (model in names(fits)) {
        tryCatch({
          out <- dat[, keep_cols, drop = FALSE]
          if (nrow(newdata)) {
            preds <- tryCatch({
              fit <- fits[[model]]()
              if (model %in% c("full_interaction_mixed", "mixed_random")) {
                predict(fit, newdata = newdata, allow.new.levels = TRUE)
              } else {
                predict(fit, newdata = newdata)
              }
            }, error = identity)
            if (inherits(preds, "error")) {
              if (!selected_pair) stop(preds)
              out$regression_error <- conditionMessage(preds)
              message(sprintf("Error in %s %s->%s (split %s): %s",
                              model, from_col, to_col, split_num, conditionMessage(preds)))
            } else {
              out[[to_col]][pred_idx] <- preds
            }
          }
          out$map_pair <- rep(paste0(from_col, "_to_", to_col), nrow(out))
          filename <- sprintf("%s_%s_to_%s_s%s_r%d.csv", model, from_col, to_col, split_num, rate)
          data.table::fwrite(out, file.path(out_split_dir, filename))
        }, error = function(e) {
          if (selected_pair) stop(e)
          cat(sprintf("Error in %s %s->%s: %s\n", model, from_col, to_col, conditionMessage(e)))
        })
      }
    }
  }
}

cat("Done.\n")
