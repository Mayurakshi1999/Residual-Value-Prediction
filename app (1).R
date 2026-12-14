# ============================================================================
# ASSET VALUE | Residual Value Decision Intelligence
# Group 11 - Decision Science / Business Analytics
# ============================================================================
# This app estimates the resale value of off-lease equipment. It trains five
# candidate models once at startup, compares them, explains what drives
# resale value, and lets a user simulate a valuation for a specific asset.
# ============================================================================

library(shiny)
library(bslib)
library(tidyverse)
library(caret)
library(rpart)
library(randomForest)
library(nnet)
library(plotly)
library(DT)

# ----------------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------------
# Keep the CSV in the same folder as this app.R.
df <- read.csv("Equipment_Resale_Regression_5000.csv", stringsAsFactors = FALSE)

df <- df %>%
  mutate(
    Attachments = ifelse(is.na(Attachments) | Attachments == "", "None", Attachments),
    across(c(Make, Model, Equipment_Type, Attachments, Auction_Location,
             Auction_Channel, Buyer_Type, Colour, Specification, Accident_Damage), as.factor)
  )

metadata_cols <- c("Asset_ID", "Data_Status", "Source_Basis")
df_model <- df %>% select(-all_of(metadata_cols))

set.seed(42)
train_idx <- createDataPartition(df_model$Realised_Resale_Price_INR, p = 0.80, list = FALSE)
train_data <- df_model[train_idx, ]
test_data  <- df_model[-train_idx, ]

# Full modelling formula
full_formula <- Realised_Resale_Price_INR ~ .

# User-facing valuation model: only variables the user can realistically enter.
# This avoids silently filling missing user inputs with a random training row.
valuation_formula <- Realised_Resale_Price_INR ~ Make + Equipment_Type + Age_Years +
  Meter_or_Hours_Reading + Original_List_Price_INR + Overall_Inspection_Score

# ----------------------------------------------------------------------------
# 2. HELPERS
# ----------------------------------------------------------------------------
fmt_inr <- function(x) {
  ifelse(is.na(x), "—", paste0("₹", format(round(x), big.mark = ",", scientific = FALSE)))
}

fmt_num <- function(x, digits = 3) formatC(x, format = "f", digits = digits)

# A single KPI tile built on bslib's value_box(), so every tile in a row is
# guaranteed the same height and grid behaviour instead of hand-rolled CSS.
kpi_box <- function(title, value, note, icon_name, bg) {
  value_box(
    title = title,
    value = value,
    p(note, class = "kpi-note"),
    showcase = icon(icon_name),
    theme = value_box_theme(bg = bg, fg = "white"),
    height = "148px"
  )
}

# One "finding" tile used on the Findings tab. Each call produces its own
# self-contained <div>, avoiding markup where several tiles collapse into one.
finding_box <- function(number, title, text) {
  div(class = "finding",
      div(class = "finding-number", number),
      div(class = "finding-body", h4(title), p(text))
  )
}

# Baseline models. These are trained once at startup; model controls in the UI
# can retrain the selected model on demand.
train_baseline_models <- function() {
  set.seed(42)
  lm <- lm(full_formula, data = train_data)

  cart <- rpart(
    full_formula, data = train_data, method = "anova",
    control = rpart.control(cp = 0.01, maxdepth = 5)
  )

  rf <- randomForest(
    full_formula, data = train_data, ntree = 200, importance = TRUE
  )

  inspection_cols <- sprintf("Inspection_%02d", 1:20)
  pca_res <- prcomp(train_data[, inspection_cols], center = TRUE, scale. = TRUE)
  var_explained <- cumsum(pca_res$sdev^2 / sum(pca_res$sdev^2))
  num_pcs <- min(which(var_explained >= 0.85))

  train_pcs <- as.data.frame(pca_res$x[, 1:num_pcs, drop = FALSE])
  test_pcs <- as.data.frame(predict(pca_res, newdata = test_data[, inspection_cols])[, 1:num_pcs, drop = FALSE])
  names(train_pcs) <- names(test_pcs) <- paste0("PC_Inspection_", seq_len(num_pcs))

  train_pca <- cbind(train_data %>% select(-all_of(inspection_cols)), train_pcs)
  test_pca  <- cbind(test_data %>% select(-all_of(inspection_cols)), test_pcs)
  lm_pca <- lm(full_formula, data = train_pca)

  # ANN using the same preprocessing logic as the submitted analysis.
  ann_recipe <- preProcess(train_data, method = c("center", "scale"))
  train_scaled <- predict(ann_recipe, train_data)
  test_scaled <- predict(ann_recipe, test_data)
  set.seed(42)
  ann <- nnet(
    full_formula, data = train_scaled, size = 5, decay = 0.01,
    linout = TRUE, trace = FALSE, maxit = 300
  )
  ann_scaled_preds <- as.numeric(predict(ann, newdata = test_scaled))
  ann_preds <- ann_scaled_preds * sd(train_data$Realised_Resale_Price_INR) +
    mean(train_data$Realised_Resale_Price_INR)

  preds <- list(
    `Linear Regression` = predict(lm, test_data),
    `CART Decision Tree` = predict(cart, test_data),
    `Random Forest` = predict(rf, test_data),
    `Linear Regression (PCA)` = predict(lm_pca, test_pca),
    `ANN` = ann_preds
  )

  metrics <- tibble(
    Model = names(preds),
    RMSE = sapply(preds, function(p) RMSE(p, test_data$Realised_Resale_Price_INR)),
    R_Squared = sapply(preds, function(p) R2(p, test_data$Realised_Resale_Price_INR))
  )

  list(lm = lm, cart = cart, rf = rf, pca = pca_res, num_pcs = num_pcs,
       lm_pca = lm_pca, ann = ann, ann_recipe = ann_recipe,
       metrics = metrics, rf_preds = preds[["Random Forest"]])
}

models <- train_baseline_models()
metrics_df <- models$metrics
best_idx <- which.min(metrics_df$RMSE)
best_model_name <- metrics_df$Model[best_idx]
best_model_r2 <- metrics_df$R_Squared[best_idx]
best_model_rmse <- metrics_df$RMSE[best_idx]

# A dedicated interactive valuation model.
set.seed(42)
valuation_rf <- randomForest(valuation_formula, data = train_data, ntree = 300, importance = TRUE)
valuation_test_pred <- predict(valuation_rf, test_data)
valuation_rmse <- RMSE(valuation_test_pred, test_data$Realised_Resale_Price_INR)
valuation_r2 <- R2(valuation_test_pred, test_data$Realised_Resale_Price_INR)

# ----------------------------------------------------------------------------
# 3. UI
# ----------------------------------------------------------------------------
ui <- page_navbar(
  title = div(class = "brand", icon("chart-line"), span("ASSET VALUE")),
  theme = bs_theme(
    version = 5, bg = "#F5F7FA", fg = "#1B2B3A", primary = "#0F3A5F",
    secondary = "#0EA5B7", success = "#12805A", warning = "#D97706",
    base_font = font_google("Inter"), heading_font = font_google("Manrope"),
    code_font = font_google("JetBrains Mono")
  ),
  fillable = FALSE,
  header = tagList(
    tags$head(
      tags$style(HTML('
        :root{
          --navy:#0F3A5F; --navy-dark:#0A2540; --teal:#0EA5B7; --green:#12805A;
          --amber:#D97706; --bg:#F5F7FA; --ink:#1B2B3A; --muted:#64748B;
          --border:#E2E8F0; --card-radius:15px;
        }
        body{ background:var(--bg); color:var(--ink); }
        .navbar{ background:linear-gradient(90deg,var(--navy-dark),var(--navy))!important;
                 box-shadow:0 4px 18px rgba(10,37,64,.18); }
        .navbar-brand{ color:#fff!important; font-weight:800; letter-spacing:.4px; }
        .brand{ display:flex; align-items:center; gap:10px; }
        .brand i{ color:var(--teal); }
        .navbar .nav-link{ color:rgba(255,255,255,.82)!important; font-weight:600; }
        .navbar .nav-link.active{ color:#fff!important; border-bottom:3px solid var(--teal); }

        .page-title{ color:var(--navy); font-weight:800; font-size:1.9rem; margin:22px 0 4px; }
        .page-subtitle{ color:var(--muted); margin-bottom:20px; font-size:1rem; }
        .section-title{ color:var(--navy); font-weight:750; font-size:1.1rem;
                         margin:26px 0 12px; display:flex; gap:9px; align-items:center; }
        .section-title i{ color:var(--teal); }

        .hero{ background:linear-gradient(135deg,var(--navy-dark),#17698E); color:#fff;
               border-radius:18px; padding:30px 32px; margin:20px 0 26px;
               box-shadow:0 12px 30px rgba(15,58,95,.18); }
        .hero h1{ font-weight:800; font-size:2rem; margin-bottom:10px; }
        .hero p{ opacity:.9; max-width:820px; font-size:1.02rem; margin-bottom:0; }

        .card{ border:1px solid var(--border)!important; border-radius:var(--card-radius)!important;
               box-shadow:0 5px 18px rgba(24,52,78,.06); background:#fff; }
        .card-header{ background:#fff!important; color:#173F68!important; font-weight:700;
                      border-bottom:1px solid #EDF2F6!important; }

        .bslib-value-box .value-box-title{ font-size:.72rem!important; text-transform:uppercase;
                      letter-spacing:.6px; font-weight:700!important; opacity:.9; }
        .bslib-value-box .value-box-value{ font-size:1.5rem!important; font-weight:800!important; }
        .kpi-note{ font-size:.78rem; opacity:.85; margin:0; }

        .story{ padding:22px; border-radius:14px; background:#fff; border:1px solid var(--border); height:100%; }
        .story h4{ color:var(--navy); font-weight:750; margin-top:0; }
        .story .number{ font-size:1.7rem; font-weight:800; color:var(--teal); }

        .callout{ border-left:5px solid var(--teal); background:#F0F8FA; padding:16px 18px;
                   border-radius:0 12px 12px 0; margin:14px 0; }
        .callout strong{ color:var(--navy); }
        .callout.muted{ border-left-color:#CBD5E1; background:#F8FAFC; color:var(--muted); }

        .finding-grid{ display:grid; grid-template-columns:repeat(2,1fr); gap:14px; margin-bottom:8px; }
        .finding{ display:flex; gap:14px; padding:18px 20px; border-radius:13px; background:#fff;
                   border:1px solid var(--border); }
        .finding-number{ font-weight:800; font-size:1.05rem; color:var(--teal); flex:0 0 auto; }
        .finding-body h4{ margin:0 0 6px; color:var(--navy); font-size:1rem; font-weight:750; }
        .finding-body p{ margin:0; color:var(--muted); }
        @media(max-width:900px){ .finding-grid{ grid-template-columns:1fr; } }

        .recommendation{ background:#fff; border:1px solid var(--border); border-radius:14px;
                          padding:20px; height:100%; box-shadow:0 5px 18px rgba(24,52,78,.05); }
        .recommendation h4{ color:var(--navy); font-weight:750; }
        .rec-icon{ font-size:1.6rem; color:var(--teal); margin-bottom:10px; }

        .impact{ background:linear-gradient(135deg,#F4FBF8,#EAF7F1); border:1px solid #CBEBDD;
                  border-radius:15px; padding:22px; }
        .impact h3{ color:var(--green); font-weight:800; }

        .predictor{ background:linear-gradient(135deg,var(--navy-dark),#17698E); color:#fff;
                    border-radius:17px; padding:26px; margin-bottom:18px; }
        .predictor h2{ font-weight:800; font-size:1.5rem; }
        .prediction-box{ text-align:center; padding:30px 20px; }
        .prediction-label{ color:var(--muted); text-transform:uppercase; letter-spacing:1px;
                            font-size:.74rem; font-weight:700; }
        .prediction-value{ color:var(--navy); font-size:2.5rem; font-weight:900; margin:10px 0; }
        .prediction-placeholder{ color:var(--muted); font-size:1.4rem; font-weight:700; margin:10px 0; }

        .small-note{ color:var(--muted); font-size:.82rem; }
        .tune-controls{ display:grid; grid-template-columns:1fr 1fr; gap:22px 28px; align-items:start; }
        .tune-action-row{ display:flex; align-items:center; gap:18px; flex-wrap:wrap;
                           margin-top:18px; padding-top:16px; border-top:1px solid var(--border); }
        @media(max-width:800px){ .tune-controls{ grid-template-columns:1fr; } }

        .btn-primary{ background:var(--navy)!important; border-color:var(--navy)!important;
                      border-radius:9px!important; font-weight:700!important; }
        .form-control,.form-select{ border-radius:9px!important; border-color:#D6E0E8!important; }
        .form-control:focus,.form-select:focus{ border-color:var(--teal)!important;
                      box-shadow:0 0 .18rem rgba(14,165,183,.25)!important; }
        table.dataTable thead th{ background:var(--navy)!important; color:#fff!important; }
        .accordion-button:not(.collapsed){ color:var(--navy)!important; background:#F0F8FA!important; }
        .accordion-button:focus{ box-shadow:0 0 0 .2rem rgba(14,165,183,.2)!important; }
      '))
    )
  ),

  # --------------------------------------------------------------------------
  # TAB 1 - BUSINESS PROBLEM
  # --------------------------------------------------------------------------
  nav_panel(
    title = "Business Problem", icon = icon("bullseye"),
    div(class = "page-title", "Residual Value Decision Intelligence"),
    div(class = "page-subtitle", "From asset data to a defensible resale-value decision"),
    div(class = "hero",
        h1("How much will an off-lease asset be worth?"),
        p("When equipment comes off lease, the business must decide how to price, remarket and dispose of the asset. The challenge is to estimate resale value consistently rather than relying only on judgement or historical averages.")),
    div(class = "section-title", icon("route"), "The decision journey"),
    layout_column_wrap(
      width = 1/3,
      div(class = "story", div(class = "number", "01"), h4("Business problem"), p("Residual value varies with asset characteristics, age, usage, condition and market context. A weak valuation can lead to avoidable pricing and recovery decisions.")),
      div(class = "story", div(class = "number", "02"), h4("Analytical question"), p("Can historical asset information be used to predict realised resale price with sufficient accuracy for decision support?")),
      div(class = "story", div(class = "number", "03"), h4("Decision outcome"), p("Create a transparent, interactive valuation tool that compares models, identifies value drivers and produces a model-based resale benchmark."))
    ),
    div(class = "section-title", icon("database"), "Project scope"),
    layout_column_wrap(
      width = 1/4,
      kpi_box("Asset records", format(nrow(df), big.mark = ","), "Synthetic academic observations", "layer-group", "#0F3A5F"),
      kpi_box("Input variables", ncol(df_model) - 1, "Predictors excluding target", "table-columns", "#0EA5B7"),
      kpi_box("Train / test", "80% / 20%", "Holdout evaluation design", "code-compare", "#12805A"),
      kpi_box("Models tested", "5", "Regression, trees, PCA & ANN", "diagram-project", "#D97706")
    ),
    div(class = "callout", strong("Decision Science lens: "), "The objective is not simply to maximise predictive accuracy. The model must also support a repeatable business decision: valuation, pricing, remarketing and asset-planning.")
  ),

  # --------------------------------------------------------------------------
  # TAB 2 - DATA & ANALYSIS
  # --------------------------------------------------------------------------
  nav_panel(
    title = "Data & Analysis", icon = icon("chart-column"),
    div(class = "page-title", "Data & Analysis"),
    div(class = "page-subtitle", "Explore the asset portfolio and understand the patterns behind realised resale value"),
    layout_sidebar(
      sidebar = sidebar(
        width = 280,
        title = div(icon("filter"), "Analysis Filters"),
        selectInput("eda_type", "Equipment Type", c("All", sort(unique(as.character(df$Equipment_Type))))),
        selectInput("eda_make", "Make", c("All", sort(unique(as.character(df$Make))))),
        selectInput("eda_location", "Auction Location", c("All", sort(unique(as.character(df$Auction_Location))))),
        selectInput("eda_buyer", "Buyer Type", c("All", sort(unique(as.character(df$Buyer_Type)))))
      ),
      div(class = "section-title", icon("magnifying-glass-chart"), "Portfolio snapshot"),
      uiOutput("eda_kpis"),
      div(class = "section-title", icon("chart-simple"), "Relationships in the data"),
      layout_column_wrap(
        width = 1/2, heights_equal = "row",
        card(full_screen = TRUE, card_header("Original Price vs Realised Resale Price"), plotlyOutput("eda_scatter", height = "380px")),
        card(full_screen = TRUE, card_header("Resale Value by Equipment Type"), plotlyOutput("eda_box", height = "380px")),
        card(full_screen = TRUE, card_header("Age vs Realised Resale Price"), plotlyOutput("eda_age", height = "380px")),
        card(full_screen = TRUE, card_header("Inspection Score vs Realised Resale Price"), plotlyOutput("eda_inspection", height = "380px"))
      )
    )
  ),

  # --------------------------------------------------------------------------
  # TAB 3 - MODEL COMPARISON
  # --------------------------------------------------------------------------
  nav_panel(
    title = "Model Comparison", icon = icon("brain"),
    div(class = "page-title", "Model Performance & Decision Trade-offs"),
    div(class = "page-subtitle", "Compare predictive accuracy and understand the trade-off between complexity and interpretability"),
    layout_column_wrap(
      width = 1/2, heights_equal = "row",
      card(card_header("Model evaluation (lower RMSE, higher R² is better)"), DTOutput("metrics_table")),
      card(card_header("R² comparison"), plotlyOutput("r2_plot", height = "330px"))
    ),
    div(class = "section-title", icon("sliders"), "Interactive model controls"),
    card(
      card_header("Re-run a model with different settings"),
      div(class = "tune-controls",
          div(
            selectInput("tune_model", "Model to re-run", choices = c("Random Forest", "CART Decision Tree", "ANN", "PCA Regression")),
            conditionalPanel("input.tune_model == 'Random Forest'",
              sliderInput("rf_trees", "Number of trees", min = 50, max = 500, value = 200, step = 25)),
            conditionalPanel("input.tune_model == 'CART Decision Tree'",
              sliderInput("cart_depth", "Maximum tree depth", min = 2, max = 10, value = 5, step = 1)),
            conditionalPanel("input.tune_model == 'ANN'",
              sliderInput("ann_size", "Hidden neurons", min = 1, max = 15, value = 5, step = 1)),
            conditionalPanel("input.tune_model == 'PCA Regression'",
              sliderInput("pca_variance", "Variance retained (%)", min = 70, max = 99, value = 85, step = 1))
          ),
          div(class = "callout muted",
              icon("circle-info"), strong(" What this does: "),
              "Retrains only the selected model on the same 80/20 split, using the parameter you choose, and reports its out-of-sample RMSE and R² so you can see the effect of that setting.")
      ),
      div(class = "tune-action-row",
          actionButton("run_tuned", "Run selected model", icon = icon("play"), class = "btn-primary"),
          uiOutput("tuned_result")
      )
    ),
    div(class = "section-title", icon("scale-balanced"), "How to read the metrics"),
    div(class = "callout", strong("R²: "), "Higher is better. It indicates how much variation in resale price is explained by the model. ", strong("RMSE: "), "Lower is better. It measures the typical size of prediction error in INR.")
  ),

  # --------------------------------------------------------------------------
  # TAB 4 - FINDINGS
  # --------------------------------------------------------------------------
  nav_panel(
    title = "Findings", icon = icon("lightbulb"),
    div(class = "page-title", "What the Analysis Tells Us"),
    div(class = "page-subtitle", "Translate model output into decision-relevant findings"),
    uiOutput("finding_cards"),
    div(class = "section-title", icon("ranking-star"), "Top value drivers — Random Forest"),
    card(card_header("Feature importance (% increase in MSE)"), plotlyOutput("importance_plot", height = "440px")),
    div(class = "section-title", icon("comment-dots"), "Management interpretation"),
    div(class = "impact", h3("Why this matters"), p("A valuation model is most useful when it changes a decision. The feature-importance view helps managers focus attention on the variables most associated with predictive performance, while the model comparison establishes whether the added complexity of machine learning is justified by better out-of-sample accuracy."))
  ),

  # --------------------------------------------------------------------------
  # TAB 5 - VALUATION SIMULATOR
  # --------------------------------------------------------------------------
  nav_panel(
    title = "Valuation Simulator", icon = icon("calculator"),
    div(class = "page-title", "Interactive Valuation Simulator"),
    div(class = "page-subtitle", "Create a model-based resale benchmark for a specific off-lease asset"),
    div(class = "predictor",
        h2("Estimate Residual Value"),
        p("Enter the asset characteristics available to a decision maker. The simulator uses a dedicated Random Forest valuation model trained on these same inputs.")),
    layout_sidebar(
      sidebar = sidebar(
        width = 300,
        title = div(icon("sliders"), "Asset profile"),
        selectInput("pred_make", "Make", choices = sort(unique(as.character(train_data$Make)))),
        selectInput("pred_type", "Equipment Type", choices = sort(unique(as.character(train_data$Equipment_Type)))),
        numericInput("pred_age", "Age (years)", value = 5, min = 0, max = 30, step = 1),
        numericInput("pred_hours", "Meter / hours reading", value = 5000, min = 0, max = 100000, step = 100),
        numericInput("pred_list_price", "Original list price (₹)", value = 5000000, min = 0, step = 100000),
        numericInput("pred_score", "Overall inspection score", value = 75, min = 0, max = 100, step = 1),
        sliderInput("pred_trees", "RF trees", min = 100, max = 600, value = 300, step = 50),
        actionButton("calculate_value", "Calculate resale value", icon = icon("wand-magic-sparkles"), class = "btn-primary w-100")
      ),
      layout_column_wrap(
        width = 1/2, heights_equal = "row",
        card(card_header(div(icon("indian-rupee-sign"), "Model-based valuation")),
             div(class = "prediction-box",
                 div(class = "prediction-label", "Estimated resale value"),
                 uiOutput("prediction_display"))),
        card(card_header("Model validation for this simulator"), uiOutput("valuation_validation"))
      )
    ),
    div(class = "small-note", "Important: This is a decision-support estimate, not a guaranteed market price. Actual realised value may differ because of market conditions, auction dynamics and information not captured in the model.")
  ),

  # --------------------------------------------------------------------------
  # TAB 6 - RECOMMENDATIONS
  # --------------------------------------------------------------------------
  nav_panel(
    title = "Recommendations", icon = icon("chess-knight"),
    div(class = "page-title", "From Prediction to Business Action"),
    div(class = "page-subtitle", "Recommended ways to embed the model into the asset-resale decision process"),
    layout_column_wrap(
      width = 1/3, heights_equal = "row",
      div(class = "recommendation", div(class = "rec-icon", icon("tag")), h4("1. Pricing benchmark"), p("Use the predicted resale value as an objective reference point when setting an auction reserve or evaluating an expected recovery value.")),
      div(class = "recommendation", div(class = "rec-icon", icon("clock-rotate-left")), h4("2. Early intervention"), p("Run valuation periodically during the asset lifecycle to identify assets whose expected residual value is deteriorating and may require a different remarketing strategy.")),
      div(class = "recommendation", div(class = "rec-icon", icon("clipboard-check")), h4("3. Condition-led decisions"), p("Capture inspection and usage information systematically. Better input quality should support more consistent valuation decisions.")),
      div(class = "recommendation", div(class = "rec-icon", icon("gavel")), h4("4. Auction strategy"), p("Combine predicted value with auction location, channel and buyer context when deciding how an asset should be marketed.")),
      div(class = "recommendation", div(class = "rec-icon", icon("chart-line")), h4("5. Portfolio planning"), p("Aggregate expected residual values across assets to support replacement, disposal and recovery planning.")),
      div(class = "recommendation", div(class = "rec-icon", icon("rotate")), h4("6. Continuous learning"), p("Refresh the model as new realised-sale outcomes become available and monitor whether prediction error changes over time."))
    ),
    div(class = "section-title", icon("triangle-exclamation"), "Decision governance"),
    div(class = "callout", strong("Recommended operating principle: "), "Use the model as a consistent benchmark, not as an automatic decision maker. Human review should remain in place for exceptional assets, thin markets and cases where important information is unavailable.")
  ),

  # --------------------------------------------------------------------------
  # TAB 7 - SOURCES
  # --------------------------------------------------------------------------
  nav_panel(
    title = "Sources", icon = icon("book"),
    div(class = "page-title", "Data, Methodology & Transparency"),
    div(class = "page-subtitle", "Make the analytical chain auditable and presentation-ready"),
    accordion(
      open = TRUE,
      accordion_panel(
        "Dataset disclosure", icon = icon("database"),
        p("The project dataset contains 5,000 observations and is used as a synthetic academic dataset for this analysis. The app does not represent the observations as verified real-world transactions. The source-basis fields in the dataset should be used when describing the dataset in the presentation.")
      ),
      accordion_panel(
        "Analytical methodology", icon = icon("flask"),
        tags$ul(
          tags$li("80% training / 20% testing split with set.seed(42)."),
          tags$li("Linear Regression as a baseline model."),
          tags$li("CART Decision Tree for interpretable segmentation."),
          tags$li("Random Forest for nonlinear ensemble prediction and feature importance."),
          tags$li("PCA to reduce the 20 inspection variables before regression."),
          tags$li("Artificial Neural Network as a flexible nonlinear model."),
          tags$li("RMSE and R² used for out-of-sample model evaluation.")
        )
      ),
      accordion_panel(
        "R packages used", icon = icon("cubes"),
        p("shiny, bslib, tidyverse, caret, rpart, randomForest, nnet, plotly and DT.")
      ),
      accordion_panel(
        "Interpretation note", icon = icon("circle-info"),
        p("Feature importance indicates how useful a variable is to the Random Forest's predictive performance; it should not be interpreted as proof of causality. Similarly, correlation or model association does not by itself establish that changing a variable will cause resale value to change.")
      )
    ),
    div(class = "callout", strong("Presentation recommendation: "), "When presenting external facts about leasing, auctions or residual-value management, add the specific external source beside the claim. Keep the dataset disclosure separate from external business context.")
  )
)

# ----------------------------------------------------------------------------
# 4. SERVER
# ----------------------------------------------------------------------------
server <- function(input, output, session) {

  # ----- EDA filters -----
  filtered_df <- reactive({
    x <- df
    if (input$eda_type != "All") x <- x %>% filter(as.character(Equipment_Type) == input$eda_type)
    if (input$eda_make != "All") x <- x %>% filter(as.character(Make) == input$eda_make)
    if (input$eda_location != "All") x <- x %>% filter(as.character(Auction_Location) == input$eda_location)
    if (input$eda_buyer != "All") x <- x %>% filter(as.character(Buyer_Type) == input$eda_buyer)
    x
  })

  output$eda_kpis <- renderUI({
    x <- filtered_df()
    layout_column_wrap(
      width = 1/4,
      kpi_box("Records selected", format(nrow(x), big.mark = ","), "Current filter selection", "list-check", "#0F3A5F"),
      kpi_box("Average resale", fmt_inr(mean(x$Realised_Resale_Price_INR, na.rm = TRUE)), "Mean realised value", "coins", "#0EA5B7"),
      kpi_box("Median resale", fmt_inr(median(x$Realised_Resale_Price_INR, na.rm = TRUE)), "Less sensitive to outliers", "chart-simple", "#12805A"),
      kpi_box("Avg. age", paste0(round(mean(x$Age_Years, na.rm = TRUE), 1), " yrs"), "Average asset age", "hourglass-half", "#D97706")
    )
  })

  output$eda_scatter <- renderPlotly({
    x <- filtered_df()
    p <- ggplot(x, aes(Original_List_Price_INR, Realised_Resale_Price_INR, color = Age_Years,
                       text = paste0("Make: ", Make, "<br>Equipment: ", Equipment_Type, "<br>Age: ", Age_Years,
                                   " years<br>Original: ₹", format(round(Original_List_Price_INR), big.mark = ","),
                                   "<br>Resale: ₹", format(round(Realised_Resale_Price_INR), big.mark = ",")))) +
      geom_point(alpha = .65, size = 2.4) +
      scale_x_continuous(labels = scales::label_number(scale = 1e-6, suffix = "M")) +
      scale_y_continuous(labels = scales::label_number(scale = 1e-6, suffix = "M")) +
      labs(x = "Original list price (₹)", y = "Realised resale price (₹)", color = "Age") +
      theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank())
    ggplotly(p, tooltip = "text")
  })

  output$eda_box <- renderPlotly({
    x <- filtered_df()
    p <- ggplot(x, aes(x = Equipment_Type, y = Realised_Resale_Price_INR, fill = Equipment_Type,
                       text = paste0("Equipment: ", Equipment_Type, "<br>Resale: ₹", format(round(Realised_Resale_Price_INR), big.mark = ",")))) +
      geom_boxplot(outlier.alpha = .2, show.legend = FALSE) + coord_flip() +
      scale_y_continuous(labels = scales::label_number(scale = 1e-6, suffix = "M")) +
      labs(x = NULL, y = "Resale value (₹)") +
      theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank())
    ggplotly(p, tooltip = "text")
  })

  output$eda_age <- renderPlotly({
    x <- filtered_df()
    p <- ggplot(x, aes(Age_Years, Realised_Resale_Price_INR,
                       text = paste0("Age: ", Age_Years, " years<br>Resale: ₹", format(round(Realised_Resale_Price_INR), big.mark = ",")))) +
      geom_point(alpha = .45, size = 2) + geom_smooth(method = "lm", se = FALSE) +
      scale_y_continuous(labels = scales::label_number(scale = 1e-6, suffix = "M")) +
      labs(x = "Age (years)", y = "Realised resale value (₹)") +
      theme_minimal(base_size = 12)
    ggplotly(p, tooltip = "text")
  })

  output$eda_inspection <- renderPlotly({
    x <- filtered_df()
    p <- ggplot(x, aes(Overall_Inspection_Score, Realised_Resale_Price_INR,
                       text = paste0("Inspection score: ", Overall_Inspection_Score, "<br>Resale: ₹", format(round(Realised_Resale_Price_INR), big.mark = ",")))) +
      geom_point(alpha = .45, size = 2) + geom_smooth(method = "lm", se = FALSE) +
      scale_y_continuous(labels = scales::label_number(scale = 1e-6, suffix = "M")) +
      labs(x = "Overall inspection score", y = "Realised resale value (₹)") +
      theme_minimal(base_size = 12)
    ggplotly(p, tooltip = "text")
  })

  # ----- Model comparison -----
  output$metrics_table <- renderDT({
    tbl <- metrics_df %>%
      arrange(RMSE) %>%
      transmute(Model, RMSE = fmt_inr(RMSE), `R²` = fmt_num(R_Squared, 4))
    datatable(
      tbl, rownames = FALSE,
      options = list(dom = "t", paging = FALSE, ordering = FALSE, autoWidth = TRUE),
      class = "stripe hover"
    ) %>%
      formatStyle("Model", target = "row",
                  backgroundColor = styleEqual(best_model_name, "#EAF7F1"))
  })

  output$r2_plot <- renderPlotly({
    chart <- metrics_df %>% arrange(R_Squared) %>% mutate(Model = factor(Model, levels = Model))
    plot_ly(chart, x = ~R_Squared, y = ~Model, type = "bar", orientation = "h",
            text = ~sprintf("%.3f", R_Squared), textposition = "outside",
            marker = list(color = "#0EA5B7"),
            hovertemplate = "<b>%{y}</b><br>R²: %{x:.4f}<extra></extra>") %>%
      layout(xaxis = list(title = "R²", range = c(0, max(chart$R_Squared) + .12)),
             yaxis = list(title = ""), showlegend = FALSE,
             margin = list(l = 170, r = 60, t = 10, b = 50))
  })

  tuned_model <- eventReactive(input$run_tuned, {
    withProgress(message = "Running selected model...", value = .1, {
      if (input$tune_model == "Random Forest") {
        set.seed(42)
        m <- randomForest(full_formula, data = train_data, ntree = input$rf_trees, importance = TRUE)
        pred <- predict(m, test_data)
        list(name = "Random Forest", rmse = RMSE(pred, test_data$Realised_Resale_Price_INR),
             r2 = R2(pred, test_data$Realised_Resale_Price_INR), param = paste(input$rf_trees, "trees"))
      } else if (input$tune_model == "CART Decision Tree") {
        m <- rpart(full_formula, data = train_data, method = "anova", control = rpart.control(cp = .01, maxdepth = input$cart_depth))
        pred <- predict(m, test_data)
        list(name = "CART Decision Tree", rmse = RMSE(pred, test_data$Realised_Resale_Price_INR),
             r2 = R2(pred, test_data$Realised_Resale_Price_INR), param = paste("max depth", input$cart_depth))
      } else if (input$tune_model == "ANN") {
        rec <- preProcess(train_data, method = c("center", "scale")); tr <- predict(rec, train_data); te <- predict(rec, test_data)
        set.seed(42); m <- nnet(full_formula, data = tr, size = input$ann_size, decay = .01, linout = TRUE, trace = FALSE, maxit = 300)
        pr <- as.numeric(predict(m, te)); pr <- pr * sd(train_data$Realised_Resale_Price_INR) + mean(train_data$Realised_Resale_Price_INR)
        list(name = "ANN", rmse = RMSE(pr, test_data$Realised_Resale_Price_INR),
             r2 = R2(pr, test_data$Realised_Resale_Price_INR), param = paste(input$ann_size, "hidden neurons"))
      } else {
        cols <- sprintf("Inspection_%02d", 1:20); pc <- prcomp(train_data[, cols], center = TRUE, scale. = TRUE)
        n <- min(which(cumsum(pc$sdev^2 / sum(pc$sdev^2)) >= input$pca_variance / 100))
        trpc <- as.data.frame(pc$x[, 1:n, drop = FALSE]); tepc <- as.data.frame(predict(pc, newdata = test_data[, cols])[, 1:n, drop = FALSE])
        names(trpc) <- names(tepc) <- paste0("PC_Inspection_", seq_len(n))
        tr <- cbind(train_data %>% select(-all_of(cols)), trpc); te <- cbind(test_data %>% select(-all_of(cols)), tepc)
        m <- lm(full_formula, data = tr); pr <- predict(m, te)
        list(name = "PCA Regression", rmse = RMSE(pr, test_data$Realised_Resale_Price_INR),
             r2 = R2(pr, test_data$Realised_Resale_Price_INR), param = paste(n, "components"))
      }
    })
  })

  output$tuned_result <- renderUI({
    if (is.null(input$run_tuned) || input$run_tuned == 0) {
      return(div(class = "callout muted", icon("circle-info"), " Choose a model and its setting above, then press ", strong("Run selected model"), "."))
    }
    z <- tuned_model()
    req(z)
    div(class = "callout",
        strong(paste0(z$name, " — ", z$param)), br(),
        strong("R²: "), fmt_num(z$r2, 4), "   |   ", strong("RMSE: "), fmt_inr(z$rmse))
  })

  # ----- Findings -----
  output$finding_cards <- renderUI({
    rf <- models$rf
    imp <- importance(rf)
    if ("%IncMSE" %in% colnames(imp)) {
      imp_df <- tibble(Feature = rownames(imp), Importance = as.numeric(imp[, "%IncMSE"])) %>% filter(is.finite(Importance)) %>% arrange(desc(Importance))
    } else {
      imp_df <- tibble(Feature = rownames(imp), Importance = as.numeric(imp[, "IncNodePurity"])) %>% filter(is.finite(Importance)) %>% arrange(desc(Importance))
    }
    top1 <- imp_df$Feature[1]; top2 <- imp_df$Feature[2]
    div(class = "finding-grid",
        finding_box("01", "Model selection",
                    paste0(best_model_name, " achieved the lowest RMSE among the five tested approaches. Its test R² is ", fmt_num(best_model_r2, 3), " and its RMSE is ", fmt_inr(best_model_rmse), ".")),
        finding_box("02", "Value drivers",
                    paste0("Random Forest identifies ", top1, " and ", top2, " among the strongest predictive variables in the model. This is a predictive-importance result, not a causal claim.")),
        finding_box("03", "Decision implication",
                    "A consistent valuation benchmark can reduce reliance on purely subjective asset-by-asset pricing. The strongest business use is as a reference point for reserve-price, remarketing and portfolio decisions."),
        finding_box("04", "Model risk",
                    "Prediction error remains material in any real resale environment. Auction dynamics, market liquidity and omitted information can create deviations from model estimates; human review should therefore remain part of the process.")
    )
  })

  output$importance_plot <- renderPlotly({
    imp <- importance(models$rf)
    if ("%IncMSE" %in% colnames(imp)) {
      z <- tibble(Feature = rownames(imp), Importance = as.numeric(imp[, "%IncMSE"]))
    } else {
      z <- tibble(Feature = rownames(imp), Importance = as.numeric(imp[, "IncNodePurity"]))
    }
    z <- z %>% filter(is.finite(Importance)) %>% arrange(desc(Importance)) %>% head(10) %>% arrange(Importance)
    plot_ly(z, x = ~Importance, y = ~factor(Feature, levels = Feature), type = "bar", orientation = "h",
            text = ~sprintf("%.1f%%", Importance), textposition = "outside",
            marker = list(color = "#0F3A5F"),
            hovertemplate = "<b>%{y}</b><br>Importance: %{x:.2f}<extra></extra>") %>%
      layout(xaxis = list(title = "Importance (% increase in MSE)"), yaxis = list(title = ""),
             showlegend = FALSE, margin = list(l = 190, r = 70, t = 10, b = 55))
  })

  # ----- Valuation simulator -----
  prediction_value <- reactiveVal(NULL)

  observeEvent(input$calculate_value, {
    withProgress(message = "Calculating valuation...", value = .2, {
      set.seed(42)
      m <- randomForest(valuation_formula, data = train_data, ntree = input$pred_trees, importance = TRUE)
      row <- data.frame(
        Make = factor(input$pred_make, levels = levels(train_data$Make)),
        Equipment_Type = factor(input$pred_type, levels = levels(train_data$Equipment_Type)),
        Age_Years = input$pred_age,
        Meter_or_Hours_Reading = input$pred_hours,
        Original_List_Price_INR = input$pred_list_price,
        Overall_Inspection_Score = input$pred_score
      )
      val <- tryCatch(as.numeric(predict(m, row)), error = function(e) NA_real_)
      prediction_value(val)
    })
  })

  output$prediction_display <- renderUI({
    val <- prediction_value()
    if (is.null(val)) {
      return(tagList(
        div(class = "prediction-placeholder", "—"),
        div(class = "small-note", "Set the asset profile in the sidebar and press Calculate.")
      ))
    }
    if (is.na(val)) {
      return(div(class = "callout muted", "Unable to calculate a value for this combination of inputs."))
    }
    tagList(
      div(class = "prediction-value", fmt_inr(val)),
      div(class = "callout", strong("Decision use: "), "Treat this estimate as a benchmark for valuation and auction planning. It should be reviewed alongside current market evidence and asset-specific information.")
    )
  })

  output$valuation_validation <- renderUI({
    layout_column_wrap(
      width = 1/2,
      kpi_box("Simulator R²", fmt_num(valuation_r2, 3), "Holdout test performance", "square-root-variable", "#0F3A5F"),
      kpi_box("Simulator RMSE", fmt_inr(valuation_rmse), "Holdout error in INR", "ruler", "#0EA5B7"),
      kpi_box("Training records", format(nrow(train_data), big.mark = ","), "80% of project data", "database", "#12805A"),
      kpi_box("RF trees default", "300", "Adjustable in simulator", "tree", "#D97706")
    )
  })
}

shinyApp(ui, server)
