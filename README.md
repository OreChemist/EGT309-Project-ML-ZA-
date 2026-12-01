## Starting the Docker development environment

Requires Docker Desktop. From the project's main folder:

```bash
docker build -t egt309-ml-za .
docker run --rm -p 8888:8888 -v "${PWD}:/app" egt309-ml-za

#this is to run model training 
docker build -t egt309-ml-za .
docker run --rm -v "${PWD}:/app" egt309-ml-za bash run.sh
```

Open the `http://127.0.0.1:8888/lab?token=...` link printed in the terminal, then open `eda.ipynb`.
Autocomplete is switched on by default (JupyterLab autocompletion + jupyterlab-lsp).

## Optional: AI help in JupyterLab (Jupyter AI + Gemini)

Totally optional extra for playing around with `eda.ipynb`. You don't need it to run the pipeline, and it's not in `requirements.txt` or the Docker image. It just adds a chat sidebar and `%%ai` cell magic to JupyterLab. Normal Tab autocomplete works either way.

### Get a Gemini key
Go to [aistudio.google.com](https://aistudio.google.com), sign in, hit **Get API key** then **Create API key**, and copy it. The free tier is enough.

Use your own key and don't commit it to the repo.

### Setup (once)
Make a separate environment outside the repo (PowerShell):

```powershell
python -m venv $env:USERPROFILE\jai-env
& $env:USERPROFILE\jai-env\Scripts\Activate.ps1
pip install -U jupyterlab jupyter-ai langchain-google-genai
pip install -r requirements.txt
```

Run that last line from the project root so the notebook has what it needs.

### Running it
1. Docker also uses port 8888, so stop the container first or add `--port 8889` below.
2. Activate the env and set your key. The key only lasts for that terminal window.

   ```powershell
   & $env:USERPROFILE\jai-env\Scripts\Activate.ps1
   $env:GOOGLE_API_KEY="your-key-here"
   ```
3. From the project root:

   ```powershell
   jupyter lab
   ```
4. Open `eda.ipynb`, click the chat icon on the left, go into its settings, and pick one of the Gemini flash models.

### Using it
Select a cell in the notebook and ask the chat to explain or fix it. You can also use the magic in a cell:

```python
%load_ext jupyter_ai_magics
```
```python
%%ai gemini:<model-name>
show missing values per column with pandas
```

Swap in a model name from the chat settings, since the available ones change.

If you get a quota error, wait a minute and try again. Also clear your notebook outputs before committing.

## Key Features (Feature Importance)

We used **permutation importance** to see which inputs each model relies on. For each feature, we shuffle its values in the test set and measure how much PR-AUC drops. A bigger drop means the model depends on that feature more. This works the same way for all three models, so the results are comparable. Results are saved in `saved_model/feature_importance.csv` and the `feature_importance_*.png` charts.

**Sensors only (main experiment)**
- **Temperature is the strongest signal.** `temp_over_90` is the top feature for logistic regression (0.40) and gradient boosting (0.34). Random forest splits the importance between `temperature` and `temp_over_90`, since they carry nearly the same information.
- **Vibration is the second signal.** `vib_abs_over_80` (0.05 to 0.10) and `vibration_abs` support the 80 mm/s threshold we found in the EDA.
- **`temp_missing` has a small effect** (about 0.02), so whether the temperature reading is missing carries a little information.

**With `predicted_remaining_life`**
- It becomes the top feature for random forest (0.29) and gradient boosting (0.32), and recall rises from about 0.41 to 0.55.
- This column comes from another system and may partly encode the answer, so we report both experiments and use the sensors-only model as the main result.

**Takeaway:** machines running hot (above 90 °C) or with high vibration (above 80 mm/s) are most likely to need maintenance. The small standard deviations (about 0.002) show the rankings are stable.