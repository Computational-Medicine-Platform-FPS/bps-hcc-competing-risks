"""
Script with the fomulas in pandas for the main scores
"""

import numpy as np
import polars as pl

# == ALBI =============================================================
# ALBI = 0.66 × log10(Bilirubin (μmol/L))−0.085 × Albumin (g/L)
# Define the columns
BIL = pl.col("Bilirubin.total")
ALB = pl.col("Albumin")
# Define the score
ALBI_score_raw = 0.66 * np.log10(BIL) - 0.085 * ALB
ALBI_score = pl.when(BIL != 0).then(ALBI_score_raw).otherwise(None)

# == aMAP =============================================================
# aMAP = ({    0.06 × age (years)
#     + 0.89 × sex (Male: 1; Female: 0)
#     + 0.48 × [
#         0.66 x log10 bilirubin (μmol/L)
#         - 0.085 x albumin (g/l)
#         ]
#     - 0.01 × platelets (103/mm3)
#     + 7.4})/ {14.77 × 100
# }
# Define the columns
age = pl.col("age_years")
sex = pl.when(pl.col("gender_concept_name") == "MALE").then(1).otherwise(0)
BIL = pl.col("Bilirubin.total")
ALB = pl.col("Albumin")
PLT = pl.col("Platelets")
# Define the score
age_term = 0.06 * age
sex_term = 0.89 * sex
bil_term = 0.66 * np.log10(BIL)
alb_term = -0.085 * ALB
plt_term = -0.01 * PLT
num = age_term + sex_term + 0.48 * (bil_term + alb_term) + plt_term + 7.4
den = 14.77
aMAP_risk_score_raw = num / den * 100
aMAP_risk_score = pl.when(BIL != 0).then(aMAP_risk_score_raw).otherwise(None)

# == APRI =============================================================
# APRI = (AST / 40) / PLT *100
# Define the columns
AST = pl.col("Aspartate aminotransferase")
PLT = pl.col("Platelets")
# Define the score
APRI = (AST / 40) / PLT * 100
APRI_score = pl.when(PLT != 0).then(APRI).otherwise(None)

# == FIB4 =============================================================
# FIB4 = age * AST / PLT * sqrt(ALT)
# Define the columns
age = pl.col("age_years")
AST = pl.col("Aspartate aminotransferase")
ALT = pl.col("Alanine aminotransferase")
PLT = pl.col("Platelets")
# Define the score
FIB4 = age * AST / PLT * np.sqrt(ALT)
FIB4_score = pl.when(PLT != 0).then(FIB4).otherwise(None)
