# Explainable based approach for air quality classification using Granular Computing - AirQ-RuleGrCEx

This repository contains the implementation of the **Granular Computing (GrC)-based rule extraction approach** proposed in the paper:

> Explainable based approach for the air quality classification on the granular computing rule extraction technique  
> DOI: https://doi.org/10.1016/j.engappai.2024.108096

The objective of this work is to develop an **interpretable air quality classification model** that extracts human-readable rules describing how meteorological conditions affect air quality levels.

## Main features
- Data preprocessing and discretization
- Construction of an information table
- Granular Computing rule extraction (AirQ-RuleGrCEx algorithm)
- Interpretable granular decision tree
- Comparison with baseline machine learning models (Decision tree, Random forest, and CatBoost)

## Dataset
The experiments are conducted on the **Beijing PM2.5 dataset (2010–2014)**, including meteorological variables such as:
- Temperature
- Pressure
- Dew point
- Wind speed
- Wind direction  

Target variable:
- PM2.5 air quality level (Good, Poor, Extremely Poor)

## Output
The model produces a **set of interpretable classification rules** and a **tree-like structure with minimum entropy**, enabling transparent and explainable decision-making.

## Reference
If you use this code, please cite the original paper.
