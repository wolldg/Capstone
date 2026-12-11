# Capstone
Physics Informed Neural Network (PINN) on the snap-though and snap-back of bimetallic spherical caps 

**Team:** 28  
**Author:** Dillon Wollberg  
**Course:** SIADS 699 - Capstone Project 

---

## Executive Summary & Overview
This repository contains the codebase, simulation scripts, and data pipeline for predicting the snap-through behavior of bimetallic thermostatic shells using Physics-Informed Neural Networks (PINNs) and finite-element analysis.

---

## Data Access & Ownership Statement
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

### Using This Repository
notebooks/
* MvK_loss_notes.md
  * An overview of the loss function, named after the Marguerre-von Karman Theory of shallow elastic shells.
* PINN_JK_Validation.ipynb
  * Compares results of the PINN to the parabolic-conic shell from the Jakomin and Kosel research article.
* PINN_Notebook.ipynb
  * Works through an array of shell geometries and presents the snapping temperatures.
  * Demonstrates calibration functions.

FEA/
* README_forming_model.md
  * Describes the cad and FEA process, and shows how to generate the same data.

JK_data_source/
* A dumping location for data generation files for concatenation.

data/
* Stores data for the notebooks.
---
# Getting Started
## Windows PowerShell
```powershell
# One-time: allow local scripts to run (needed to activate the venv)
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
## Mac
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
## Interpreter
After installing the requirements and setting up the virtual environment, there should be an existing interpreter to select in the virtual environment.
---

## References

1. K. Marguerre, "Zur Theorie der gekrümmten Platte großer Formänderung," in
   *Proceedings of the 5th International Congress for Applied Mechanics*,
   Cambridge, MA, 1938, pp. 93–101.
2. S. Timoshenko and S. Woinowsky-Krieger, *Theory of Plates and Shells*,
   2nd ed. New York: McGraw-Hill, 1959.
3. M. Jakomin et al., "Stability of the Shallow Axisymmetric Parabolic-Conic
   Bimetallic Shell by Nonlinear Theory," *Mathematical Problems in
   Engineering*, vol. 2011, Art. no. 145638, 2011.
   [doi:10.1155/2011/145638](https://doi.org/10.1155/2011/145638)