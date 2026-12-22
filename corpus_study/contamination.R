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
library(brms)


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

# Inspect ambiguous instances
df_ambiguous[df_ambiguous$Register != "chat",]

# Now, take out the ambiguous instances
df_full <- df_full[!df_full$Id %in% ambiguous_ids, ]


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

# Niet langer bruikbaar wegens circulariteit
# p_tx_df <- df %>%
#   filter(Construction == "part-gen") %>%
#   group_by(Adjective, S) %>%
#   summarise(n = n()) %>%
#   mutate(p_tx = n / sum(n)) %>%
#   ungroup() %>%
#   filter(S == "without -s") %>%
#   select(Adjective, p_tx)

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

# Circulariteit
# # Add p(TX)
# ratios <- left_join(ratios, p_tx_df, by = "Adjective")
# ratios <- ratios %>%
#   mutate(p_tx = replace_na(p_tx, 0))

# Compute dominance
# CIRCULAR !!
# ratios <- ratios %>%
#   mutate(dominance = ifelse(p_a * p_tx > p_b, "A", "B"))
ratios <- ratios %>%
  mutate(dominance = ifelse(p_a > p_b, "A", "B"))

# Now, add all information to the dataframe
df <- left_join(df, ratios, by = "Adjective")
df <- df[df$ratio != Inf, ]

str(df)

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

# Oorspronkelijke model. 
# Maar de niet-alternerende context non-part-gen zit hier ook nog in
# Dus mogen we niet gebruiken
model_mixed_og <- glmer(
  S ~ p_a * dominance + Variety + Register + Frequencylog + 
    (1 | Adjective) + (1 | Quantifier),
  data = df,
  family = "binomial",
  control = glmerControl(optimizer = "bobyqa", optCtrl =
                           list(maxfun = 100000))
)

summary(model_mixed_og)
model_mixed_og %>% ggeffect(terms = c("p_a", "dominance")) %>% plot()

# Nieuw model. Enkel de partitieve genitieven, want die alterneren.
df_alternerend <- df[df$Construction == "part-gen",]

df_alternerend$p_a %>% mean
xtabs(~ dominance, data=df_alternerend)

model_mixed_alternance_only_1 <- glmer(
  S ~ p_a * dominance + Variety + Register + Frequencylog + 
    (1 | Adjective) + (1 | Quantifier),
  data = df_alternerend,
  family = "binomial",
  control = glmerControl(optimizer = "bobyqa", optCtrl =
                           list(maxfun = 100000))
)
summary(model_mixed_alternance_only_1)
model_mixed_alternance_only_1 %>% 
  ggeffect(terms = c("p_a", "dominance")) %>% plot()

# Eens proberen met louter Phrase als random effect
model_mixed_alternance_only_2 <- glmer(
  S ~ p_a * dominance + Variety + Register + Frequencylog + (1 | Phrase),
  data = df_alternerend,
  family = "binomial",
  control = glmerControl(optimizer = "bobyqa", optCtrl =
                           list(maxfun = 100000))
)
summary(model_mixed_alternance_only_2)
model_mixed_alternance_only_2 %>% 
  ggeffect(terms = c("p_a", "dominance")) %>% plot()


# Eens proberen met louter Phrase als random effect
model_mixed_alternance_only_3 <- glmer(
  S ~ p_a + dominance + Variety + Register + Frequencylog + (1 | Phrase),
  data = df_alternerend,
  family = "binomial",
  control = glmerControl(optimizer = "bobyqa", optCtrl =
                           list(maxfun = 100000))
)
summary(model_mixed_alternance_only_3)
model_mixed_alternance_only_3 %>% 
  ggeffect(terms = c("p_a", "dominance")) %>% plot()


model_mixed_alternance_only_4 <- glmer(
  S ~ p_a + dominance + Variety + Register + Frequencylog + 
    (1 | Adjective) + (1 | Quantifier),
  data = df_alternerend,
  family = "binomial",
  control = glmerControl(optimizer = "bobyqa", optCtrl =
                           list(maxfun = 100000))
)
summary(model_mixed_alternance_only_4)
model_mixed_alternance_only_4 %>% 
  ggeffect(terms = c("p_a", "dominance")) %>% plot()
