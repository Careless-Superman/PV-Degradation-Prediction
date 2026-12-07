# Machine Learning-Based Prediction of Photovoltaic Module Power Degradation Using Electroluminescence Imaging

ECE8803AI4 Project by Muren Lai

## overview

This project estimates the power loss of a photovoltaic (PV) module from electroluminescence (EL) images. A Random Forest regression model uses 24 numerical features extracted from paired high- (0.8x Isc) and low-current (0.2x Isc) EL images to predict the percentage of maximum power lost relative to a measured reference. No reference power measurement is required when using.

## the Gradio demo

**[Open the online Gradio demo](https://pv-degradation-prediction.onrender.com/)**

because I am poor, the demo is hosted on Render's free tier, so the first visit after inactivity may take a minute or longer to load, please be patient.

- **Predict from images:** Upload two original EL images of the same module, taken at approximately 80% and 20% of its short-circuit current (Isc), or click **Run supplied sample TIFFs** to try the included example.
- **Held-out validation examples:** Compare measured power loss with predictions for modules excluded from training in their respective validation folds.
- **Model evaluation:** View the model comparison and image feature importance.

The supplied TIFF example is from the training dataset and demonstrates functionality, not independent prediction accuracy. The app trains its model at startup.

## Dataset and results

The data come from Sandia National Laboratories' [PV-IV-EL dataset](https://www.sandia.gov/research/datasets/details/photovoltaic-module-current-voltage-and-electroluminescence-image-data-pv-i-2025-04-08/). The main analysis uses 233 calibration-current-matched records from 174 physical modules across 18 designs, evaluated using five-fold cross-validation grouped by physical module.

| Model | MAE (percentage points) | R² |
|---|---:|---:|
| Metadata-only Random Forest | 0.442 | 0.641 |
| EL-only Random Forest (deployed model) | 0.604 | 0.502 |
| Residual hybrid model | 0.443 | 0.637 |

 The model estimates current power loss relative to new, not future degradation or remaining lifetime.

## Notebook and repository

- `PV_project_analysis.ipynb`: this is the executed Jupyter notebook covering data processing, model training, validation and results, the "Jupyter walkthrough" in the deliverable list
- `el_features.csv` and `el_cell_features.csv`: extracted image features
- `IV.zip`, `RefIV.zip` and `AnonDB.csv`: electrical measurements and metadata
- `extract_el_features.py`, `extract_el_cell_features.py` and `final_validation.py`: codes for feature extraction and validation
- `demo/`: resources for Gradio demo to run. to try out the demo simply use the link above, don't need to open anything in that folder

To rerun the notebook, use a clean Python 3.13.5 environment and run the following from the repository root:

```bash
python -m pip install -r requirements.txt
python -m notebook PV_project_analysis.ipynb
```

note: the full EL image archive is over 16 GB and is not included. I extracted the characteristics and used those to train the model. those files are much smaller. however if needed, feel free to go to Sandia to download the original dataset.

## AI usage acknowledgement

of the files uploaded to this repository, I used ChatGPT to assist coding and coding only. topic selection, choosing data source, concept development, structuring the project, building the demo, etc. are my own work. 
