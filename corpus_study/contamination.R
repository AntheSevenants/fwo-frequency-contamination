# I hate scientific notation
options(scipen = 999)

library(dplyr)
library(readr)
library(magrittr)
library(tidyr)
library(lme4)
library(effects)
library(ggeffects)
library(scales)
library(ggplot2)

# ----
# For use in the article
# ----
article <- data.frame(property = character(), value = numeric())

# ----
# Dataset loading
# ----

# Load in the full dataset (without ambiguity annotation)
df_full <- read_tsv("data/pijpops_vandevelde_2016/datasets/dataset-structcont-nastap11.txt")
df_full$Construction <- factor(df_full$Construction)
df_full$Register <- factor(df_full$Register)
df_full$Variety <- factor(df_full$Variety)
df_full$Quantifier <- factor(df_full$Quantifier)
df_full$Phrase <- factor(df_full$Phrase)
df_full$S <- factor(df_full$S, levels = c("with -s", "without -s"))

# Add full dataset length to article dataset
article <- article %>% add_row(property = "dataset_full_n",
                               value = df_full %>% nrow())

# Load in the partitive genitive dataset (WITH ambiguity annotation)
df_scoped <- read_tsv("data/pijpops_vandevelde_2016/datasets/dataset-structcont-nastap38.txt")
df_scoped$S <- factor(df_scoped$S)

# Check how many attestations are ambiguous
xtabs(~ AmbiguousResolved, df_scoped)
# Filter for ambiguous attestations
df_ambiguous <- df_scoped[df_scoped$AmbiguousResolved == "yes", ]
# Take the IDs of the ambiguous attestations
ambiguous_ids <- df_ambiguous$Id
length(ambiguous_ids) # For the paper or whatever

# Now, take out the ambiguous instances
df_full <- df_full[!df_full$Id %in% ambiguous_ids, ]

# Add filtered dataset length to article dataset
article <- article %>% add_row(property = "dataset_filtered_n",
                               value = df_full %>% nrow())

# Clean up
remove(df_ambiguous)
remove(df_scoped)
df <- df_full
remove(df_full)

# Ready

# ----
# Exploration
# ----

# Let's check out how many lemmas we have
# I only do the factor coercion now, because else we get factor levels
# that are removed due to the ambiguity filter
df$Adjective <- factor(df$Adjective)

levels(df$Adjective)
length(levels(df$Adjective))

article <- article %>% add_row(property = "adjectives_count_n",
                               value = length(levels(df$Adjective)))

# Observations per adjective
adj_counts <- df %>% count(Adjective, sort = TRUE)
adj_counts %>% print(n = 90)
adj_counts <- adj_counts %>% rename(`adj_n` = `n`)

# Attach to dataframe
df <- left_join(df, adj_counts, by = "Adjective")

# Observations per phrase
phrase_counts <- df %>% count(Phrase, sort = TRUE)
phrase_counts %>% print(n = 90)
phrase_counts <- phrase_counts %>% rename(`phrase_n` = `n`)

df <- left_join(df, phrase_counts, by = "Phrase")

# Compute frequency of part-gen and non-part-gen usage
adj_ctx_freqs <- df %>%
  count(Adjective, Construction, name = "count") %>%
  complete(
    Adjective,
    Construction = c("non-part-gen", "part-gen"),
    fill = list(count = 0)
  )

p_tx_df <- df %>%
  filter(Construction == "part-gen") %>%
  group_by(Adjective, S) %>%
  summarise(n = n()) %>%
  mutate(p_tx = n / sum(n)) %>%
  ungroup() %>%
  filter(S == "without -s") %>%
  select(Adjective, p_tx)

# Now, compute some ratios and probabilities
ratios <- adj_ctx_freqs %>%
  pivot_wider(names_from = Construction, values_from = count) %>%
  mutate(
    a_smooth = `part-gen` + 1,
    b_smooth = `non-part-gen` + 1,
    
    p_a   = `a_smooth` / (`a_smooth` + `b_smooth`),
    p_b   = `b_smooth` / (`a_smooth` + `b_smooth`),
    ratio = log((`b_smooth`) / (`a_smooth`))
  )
# Add p(TX)
ratios <- left_join(ratios, p_tx_df, by = "Adjective")
ratios <- ratios %>%
  mutate(p_tx = replace_na(p_tx, 0))

# Compute dominance
ratios <- ratios %>%
  mutate(dominance = ifelse(p_a * p_tx > p_b, "A", "B"))

# Now, add all information to the dataframe
df <- left_join(df, ratios, by = "Adjective")
df <- df[df$ratio != Inf, ]

# ----
# Export adjectives list for article
# ----
ratios_friendly <- ratios %>% mutate(
  total = `part-gen` + `non-part-gen`,
  dominance = recode(dominance, "A" = "T", "B" = "C")
)
ratios_friendly <- ratios_friendly %>% arrange(desc(total))
# Remove multiple columns
ratios_friendly <- ratios_friendly %>% select(-c(a_smooth, b_smooth, ratio))
ratios_friendly <- ratios_friendly %>% 
  rename(`p_t` = `p_a`,
         `p_c` = `p_b`)
ratios_friendly <- ratios_friendly %>% 
  relocate(`Adjective`, `total`, `part-gen`, `non-part-gen`)
ratios_friendly <- ratios_friendly %>% 
  rename(`Total` = `total`,
         `Partitive genitive (T)` = `part-gen`,
         `Not partitive genitive (C)` = `non-part-gen`,
         `p(T)` = `p_t`,
         `p(C)` = `p_c`,
         `p(TX)` = `p_tx`,
         `Dominance` = `dominance`)

write.csv(ratios_friendly, "output/adjective_counts.csv", row.names = FALSE)
write.csv(article, "output/article_meta.csv", row.names = FALSE)

# ----
# Dataset splitting
# ---

# part-gen more likely
df_a <- df[df$p_a > df$p_b, ]
# non-part-gen more likely
df_b <- df[df$p_a < df$p_b, ]
df_b$Adjective <- factor(df_b$Adjective)

df_b %>% count(Adjective, sort = TRUE)
xtabs(~ Adjective + S, data = df_b)

# Center variable to help convergence
df$p_a_centr <- df$p_a - mean(df$p_a)

model_mixed <- glmer(
  S ~ p_a_centr * dominance + Variety + Register +
    Frequencylog + (1 | Quantifier) + (1 | Adjective),
  data = df,
  family = "binomial",
  control = glmerControl(optimizer = "bobyqa", optCtrl =
                           list(maxfun = 100000))
)

tidy(model_mixed)

# Generate the effect object
eff <- ggeffect(model_mixed, terms = c("p_a_centr", "dominance"))

# Convert to data frame to manipulate
eff_df <- as.data.frame(eff)

# 'x' in the data frame is the centered value. 
# Add the original scale back: Original = Centered + Mean
mean_p_a <- mean(df$p_a, na.rm = TRUE)
eff_df$original_x <- eff_df$x + mean_p_a

# Plot using the new column
ggplot(eff_df, aes(x = original_x, y = predicted, group = group, color = group)) +
  geom_line() +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high, fill = group), alpha = 0.2, color = NA) +
  scale_y_continuous(labels = scales::percent) + 
  scale_x_continuous(labels = scales::percent) + 
  labs(x = "p(T)", y = "Contamination probability", fill = "Dominance", color = "Dominance")



formatd <- function(number, nsmall=2) {
  ifelse(is.na(number), 
         "", 
         format(round(number, nsmall), nsmall=nsmall))
}

format_num_col <- function(p_value) {
    if (is.na(p_value)) {
      return("")
    }
  
  if (p_value < 0.01) {
    return("<0,01")
  } else {
    return(formatd(p_value, 4))
  }
}
format_num_col <- Vectorize(format_num_col)

format_table <- function(df) {
  df <- df %>% tidy
  
  df$sig <- ifelse(is.na(df$p.value), "", ifelse(df$p.value <= 0.05, "*", ""))
  
  df$estimate <- df$estimate %>% formatd(2)
  df$std.error <- df$std.error %>% formatd(2)
  df$statistic <- df$statistic %>% formatd(2)
  df$p.value <- df$p.value %>% format_num_col()
  
  df <- df %>%
    mutate(term = if_else(effect == "ran_pars", 
                           paste0("(", group, ")"), term))
  df <- df %>% select(-c(effect, group))
  
  colnames(df) <- c("predictor", "coëfficiënt", "standaardfout", "teststatistiek", "p-waarde", " ")
  
  return(df)
}


format_table(model_mixed)

model_mixed %>% ggeffect(c("p_a_centr", "dominance")) %>% plot()
summary(model_mixed, correlation = F)
