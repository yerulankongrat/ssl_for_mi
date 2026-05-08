# Data

The full OpenBMI motor-imagery data are not committed to this repository.

Download the MI portion of the OpenBMI supporting dataset from GigaDB dataset 100542:

<https://gigadb.org/dataset/100542>

Place the preprocessed files in:

```text
data/openbmi_preprocessed_base/
```

The expected preprocessed layout is:

```text
data/openbmi_preprocessed_base/meta.csv
data/openbmi_preprocessed_base/sess01_subj01_EEG_MI.npz
data/openbmi_preprocessed_base/sess02_subj01_EEG_MI.npz
...
```

A tiny two-session sample for subject 1 is provided in `data/sample_openbmi/` so that data-loading utilities have a concrete example without committing the full dataset.
