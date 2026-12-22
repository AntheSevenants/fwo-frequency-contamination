# An agent-based model of constructional contamination

## Simulation

This model was designed for Python 3.12. To operate it, follow these instructions:

First, install the requirements: `pip install -r requirements.txt`

Now, you can run the model in batch using `batch_run.py`:

```
usage: batch_run.py [-h] [--webhook_info WEBHOOK_INFO] profile num_steps iterations
```

- `profile`: can be `article` or `unclear`. For testing purposes, `article` should suffice. The `unclear` profiles zoom in on skewed high ambiguity situations.
- `num_steps`: how long the simulations should run for. In the article this is always `15000`, but any step count is possible of course.
- `iterations`: how many times each parameter combination will be run. Make sure to set this modestly, or you might be waiting for a while :-)

For example, `python batch_run.py article 15000 4`.

Once the simulations are finished, you can run `dashboard.py` to check the output. The sweeps that are used in the article are included in this data file, so you can also just view those without running the simulations yourself.

```
usage: dashboard.py [-h] sweeps_dir figures_dir figures_dir_live
```

- `sweeps_dir`: where the simulation runs are stored, this is always `sweeps/` actually
- `figures_dir`: where cached visualisations will be stored. Make sure this directory exists.
- `figures_dir_live`: this is a development thing. Just pass an empty directory that exists.

For example, `python dashboard.py "sweeps/" "figures/" "figures_live/"`

This will start a webserver. If you open `http://127.0.0.1:8080` in your browser, you can use the interface to check model behaviour across parameters. "Available parameter set" has "coarse-grained" (chunking) and "fine-grained" (misinterpretation) profiles.

The parameters have slightly different names in the source. `a_b_split` refers to $\alpha$, `base_contaminated` refers to $\omega$. `ambiguity_prob` is $\epsilon$.

## Corpus study

Open `contamination.R` in the directory `corpus_study/` with R Studio. Install all the required packages, then run all lines of code. The regression table and plot are made at the end of the script.
