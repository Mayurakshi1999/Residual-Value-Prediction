# ==============================================================================
# Group 11: Residual Value of Off-Lease Assets
# Objective: Predict Realised_Resale_Price_INR using Regression, CART, RF, PCA & ANN
# ==============================================================================

# 1. Load Required Libraries

# Ensure packages are installed: install.packages(c("tidyverse", "caret", "rpart", "rpart.plot", "randomForest", "nnet", "corrplot"))
library(tidyverse)
library(caret)
library(rpart)
library(rpart.plot)
library(randomForest)
library(nnet)
getwd()
# 2. Load & Clean Dataset
df <- read.csv("E:/IIMV/Term 4/DSBD/project/Equipment_Resale_Regression_5000.csv", stringsAsFactors = FALSE)

# Handle missing values & categorical variables
df <- df %>%
  mutate(
    Attachments = ifelse(is.na(Attachments) | Attachments == "", "None", Attachments),
    # Keep Tyres_Condition as numeric; only convert true categories to factors:
    across(c(Make, Model, Equipment_Type, Attachments, 
             Auction_Location, Auction_Channel, Buyer_Type, Colour, Specification), as.factor)
  )

# Separate ID and non-predictor metadata
metadata_cols <- c("Asset_ID", "Data_Status", "Source_Basis")
df_model <- df %>% select(-all_of(metadata_cols))

# 3. Data Splitting (80% Train, 20% Test)
set.seed(42)
train_idx <- createDataPartition(df_model$Realised_Resale_Price_INR, p = 0.8, list = FALSE)
train_data <- df_model[train_idx, ]
test_data  <- df_model[-train_idx, ]

cat("Training rows:", nrow(train_data), "| Testing rows:", nrow(test_data), "\n")

# ==============================================================================
# METHOD 1: Baseline Linear Regression
# ==============================================================================
lm_model <- lm(Realised_Resale_Price_INR ~ ., data = train_data)
lm_preds <- predict(lm_model, newdata = test_data)

lm_rmse <- RMSE(lm_preds, test_data$Realised_Resale_Price_INR)
lm_r2   <- R2(lm_preds, test_data$Realised_Resale_Price_INR)
cat("\n[Linear Regression] RMSE:", round(lm_rmse, 2), " | R2:", round(lm_r2, 4))

# ==============================================================================
# METHOD 2: Decision Tree (CART) for Interpretable Value Bands
# ==============================================================================
cart_model <- rpart(Realised_Resale_Price_INR ~ ., data = train_data, method = "anova",
                    control = rpart.control(cp = 0.01, maxdepth = 5))

# Plot the tree rules
rpart.plot(cart_model, main = "CART Decision Tree for Resale Value Bands", roundint = FALSE)

cart_preds <- predict(cart_model, newdata = test_data)
cart_rmse <- RMSE(cart_preds, test_data$Realised_Resale_Price_INR)
cart_r2   <- R2(cart_preds, test_data$Realised_Resale_Price_INR)
cat("\n[CART Tree] RMSE:", round(cart_rmse, 2), " | R2:", round(cart_r2, 4))

# ==============================================================================
# METHOD 3: Random Forest
# ==============================================================================
set.seed(42)
rf_model <- randomForest(Realised_Resale_Price_INR ~ ., data = train_data, 
                         ntree = 200, importance = TRUE)

rf_preds <- predict(rf_model, newdata = test_data)
rf_rmse <- RMSE(rf_preds, test_data$Realised_Resale_Price_INR)
rf_r2   <- R2(rf_preds, test_data$Realised_Resale_Price_INR)
cat("\n[Random Forest] RMSE:", round(rf_rmse, 2), " | R2:", round(rf_r2, 4))

# Variable Importance Plot
varImpPlot(rf_model, main = "Random Forest Feature Importance")

# ==============================================================================
# STRETCH METHOD 1: PCA on Correlated Inspection Scores
# ==============================================================================
inspection_cols <- sprintf("Inspection_%02d", 1:20)

# Run PCA on training inspection scores
pca_res <- prcomp(train_data[, inspection_cols], center = TRUE, scale. = TRUE)

# Select components capturing 85%+ variance
var_explained <- cumsum(pca_res$sdev^2 / sum(pca_res$sdev^2))
num_pcs <- min(which(var_explained >= 0.85))

cat("\n[PCA] Reduced 20 inspection scores down to", num_pcs, "Principal Components (Variance Explained:", round(var_explained[num_pcs]*100, 2), "%)\n")

# Transform Train & Test Inspection Scores into PC columns
train_pcs <- as.data.frame(pca_res$x[, 1:num_pcs])
colnames(train_pcs) <- paste0("PC_Inspection_", 1:num_pcs)

test_pcs <- as.data.frame(predict(pca_res, newdata = test_data[, inspection_cols])[, 1:num_pcs])
colnames(test_pcs) <- paste0("PC_Inspection_", 1:num_pcs)

# Replace raw inspection scores with PC components
train_pca_df <- cbind(train_data %>% select(-all_of(inspection_cols)), train_pcs)
test_pca_df  <- cbind(test_data %>% select(-all_of(inspection_cols)), test_pcs)

# Regression with PCA features
lm_pca_model <- lm(Realised_Resale_Price_INR ~ ., data = train_pca_df)
lm_pca_preds <- predict(lm_pca_model, newdata = test_pca_df)
cat("[Linear Regression with PCA] RMSE:", round(RMSE(lm_pca_preds, test_pca_df$Realised_Resale_Price_INR), 2), 
    " | R2:", round(R2(lm_pca_preds, test_pca_df$Realised_Resale_Price_INR), 4), "\n")

# ==============================================================================
# STRETCH METHOD 2: Artificial Neural Network (ANN)
# ==============================================================================
# Preprocess for ANN: Dummy encode factors & scale numeric features
ann_recipe <- preProcess(train_data, method = c("center", "scale"))
train_scaled <- predict(ann_recipe, train_data)
test_scaled  <- predict(ann_recipe, test_data)

set.seed(42)
ann_model <- nnet(Realised_Resale_Price_INR ~ ., data = train_scaled, 
                  size = 5, decay = 0.01, linout = TRUE, trace = FALSE, maxit = 500)

ann_preds_scaled <- predict(ann_model, newdata = test_scaled)

# De-scale predictions back to INR scale
ann_preds <- ann_preds_scaled * sd(train_data$Realised_Resale_Price_INR) + mean(train_data$Realised_Resale_Price_INR)
ann_rmse  <- RMSE(ann_preds, test_data$Realised_Resale_Price_INR)
ann_r2    <- R2(ann_preds, test_data$Realised_Resale_Price_INR)
cat("[ANN Model] RMSE:", round(ann_rmse, 2), " | R2:", round(ann_r2, 4), "\n")

# ==============================================================================
# Model Comparison Summary
# ==============================================================================
results_table <- data.frame(
  Model = c("Linear Regression", "CART Decision Tree", "Random Forest", "Linear Regression (PCA)", "ANN"),
  RMSE_INR = c(lm_rmse, cart_rmse, rf_rmse, RMSE(lm_pca_preds, test_pca_df$Realised_Resale_Price_INR), ann_rmse),
  R_Squared = c(lm_r2, cart_r2, rf_r2, R2(lm_pca_preds, test_pca_df$Realised_Resale_Price_INR), ann_r2)
)

print(results_table)