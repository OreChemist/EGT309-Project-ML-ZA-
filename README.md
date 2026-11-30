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