# Capstone
Physics Informed Neural Network (PINN) on the snap-though and snap-back of bimetallic spherical caps 

**Team:** 28  
**Author:** Dillon Wollberg  
**Course:** SIADS 699 - Capstone Project 

---

## Executive Summary & Overview
This repository contains the codebase, simulation scripts, and data pipeline for predicting the snap-through behavior and optimal geometric parameters of bimetallic thermostatic shells using Physics-Informed Neural Networks (PINNs) and finite-element analysis.

---

## Data Access & Ownership Statement
* **Data Ownership:** The experimental/laboratory dataset used in this project was generated using proprietary equipment and facilities owned by Acron Aviation. 
* **Access & Restrictions:** Due to usage restrictions, raw physical test data and proprietary CAD models cannot be publicly redistributed.
* **Data Access Instructions:** 
  * All synthetic data generated via open-source CalculiX simulations can be reproduced directly using the scripts provided in the `FEA/` directory.
  * All open-source code libraries and external data sources used adhere strictly to their respective redistribution licenses.

---

## Code Reuse & Attribution
* **External Code & Packages:**
  * Any adapted code blocks contain direct in-line attribution with links to original repository sources and documentation in accordance with their respective open-source licenses (GPL/CC-BY-4.0).

---

## Repository Structure & Environment Setup

### Environment Dependencies
The exact dependencies required to run the code are listed in `requirements.txt`. To set up the Python environment:
FEA solver and CAD dependencies:
  ** PrePoMax v3 ** This is where "C:\path\to\ccx_dynamic.exe" comes from.
  ** gmsh ** 

```bash
pip install -r requirements.txt